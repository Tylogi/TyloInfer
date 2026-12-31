#include "config.h"
#include "dspark.h"
#include "load.h"

#if TYLOINFER_HAS_CUDA
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/executor/kv/read_ahead.h"
#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#include "engine/backends/cuda/kernels/attention/relative.h"
#include "engine/backends/cuda/kernels/inkling2/attention.h"
#include "engine/backends/cuda/kernels/inkling2/loop_mixing.h"
#include "engine/backends/cuda/kernels/projection/low_rank_blend.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/attention/kv/cache.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/projection.h"

#endif
#include "engine/models/causal_model.h"
#include "engine/models/common/load.h"
#include "engine/models/common/mtp.h"
#include "engine/models/common/moe.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/session/snapshot.h"
#include "engine/models/source/model.h"
#include "engine/models/source/model_graph.h"
#include "engine/ops/ffn.h"
#include "engine/ops/loop.h"
#include "engine/state/kv/view.h"
#include "engine/weights/loader.h"
#if TYLOINFER_HAS_CUDA
#endif

#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <optional>
#include <tuple>

namespace tyloi::models::inkling2 {
namespace {

#if TYLOINFER_HAS_CUDA
namespace gpu = tyloi::cuda;
#endif

tensor::Tensor norm(const tensor::Tensor& input, const tensor::Tensor& weight, double epsilon) {
    return ops::rms_norm(input, weight, epsilon, 0);
}
constexpr int max_decode_rows = 32;
using ops::RelativeCache;
struct Controller {
    tensor::Tensor down;
    std::vector<tensor::Tensor> gain_forget;
};

struct Block {
    std::vector<tensor::Tensor> query;
    tensor::Tensor k, v, output, key_taps, value_taps;
    tensor::Tensor q_norm, k_norm, v_norm, ffn_norm, query_clip, relative_clip, relative_bias;
    tensor::Tensor attention_query, ffn_query, loop_query, unit;
    std::array<tensor::Tensor, 4> convolution;
    std::array<Controller, 4> controllers;
    tensor::Tensor router, router_bias, gate_up, down;
    std::int64_t query_heads, kv_heads, top_k, intermediate;
    bool sliding;
};

struct Layer {
    state::KvView cache;
    std::array<tensor::Tensor, 4> history;
};

struct ConvolutionJournal {
    tensor::Tensor previous, input;
};
using LayerJournal = std::array<ConvolutionJournal, 4>;

struct Verification {
    std::int64_t start;
    std::vector<LayerJournal> layers;
};

struct VerificationOutput {
    Decoded decoded;
    std::vector<Verification> journals;
};

struct Request;

#if TYLOINFER_HAS_CUDA
struct TargetGraph {
    gpu::DecodeWindow window{false};
    gpu::BatchDecodeInputs inputs;
    VerificationOutput output;
    std::vector<std::int64_t> reserves;
    std::vector<Request*> states;
    bool verifies_drafts = false;
};

struct TargetGraphs {
    std::unique_ptr<gpu::DecodeStream> stream;
    std::map<std::tuple<std::int64_t, std::int64_t, bool, bool, std::int64_t, std::int64_t>,
             std::unique_ptr<TargetGraph>>
        cells;
    void clear() { cells.clear(); }
};

#else
struct TargetGraphs {
    void clear() {}
};

#endif
struct Model;

struct Request final : State {
    explicit Request(const Model&);
    void preallocate() override;
    std::vector<std::pair<tensor::Device, std::size_t>> preallocate_growth() const override;
    std::vector<std::pair<tensor::Device, std::size_t>> growth(const Input&, const ForwardOptions&) const override;
    BatchGrowth growth_rows(std::int64_t count, std::int64_t tokens, std::int64_t reserve) const;
    std::string session_cache_key() const override;
    void reset(std::int64_t count) override;
    void release_graphs() override { target_graphs.clear(); }
    std::int64_t position() const noexcept override { return cursor; }
    void advance(std::int64_t tokens) noexcept override { cursor += tokens; }
    void set_position_delta(std::int64_t delta) noexcept override { position_delta = delta; }
    bool speculating() const noexcept override { return verification.has_value(); }
    std::int64_t confirmed_prefix() const noexcept override { return speculating() ? 1 : 0; }
    bool retains_partial_prefix(std::int64_t) const noexcept override { return speculating(); }
    void commit_speculative() override;
    void rollback_speculative(std::int64_t accepted) override;
    std::vector<tensor::Tensor> storage() const override;
    std::vector<tensor::Tensor*> graph_state() override;
    bool supports_text_session_state() const override { return true; }
    bool supports_host_text_session_state() const noexcept override { return true; }
    bool supports_paged_text_session_state() const override { return true; }
    TextSessionState capture_text_session_state(const std::vector<std::int64_t>&) const override;
    std::unique_ptr<Restore> prepare_restore(const TextSessionState&, const Mtp*) override;
    tyloi::engine::Metrics metrics() const override;

    const Model& model;
    std::vector<Layer> layers;
    std::optional<Verification> verification;
    TargetGraphs target_graphs;
    std::int64_t cursor = 0, batch = 0, position_delta = 0;
};

struct Model final : CausalModel {
    Config config;
    tensor::Device device, kv_device;
    tensor::ScalarType kv_dtype = tensor::kFloat16;
    int kv_width = 0;
    ModelGraph graph;
    tensor::Tensor embed, head;
    tensor::Tensor embedding_norm, output_norm, output_query;
    std::vector<Block> weights;
    std::unique_ptr<Mtp> draft;

    const auto& metadata() const { return config.metadata; }
    const Block& visit(std::size_t index) const { return weights.at(config.plan->physical_layer(index)); }
    Info info() const override {
        auto result = model_info(metadata());
        result.decode_graph = device.is_cuda();
        result.predictor_graph = device.is_cuda() && draft != nullptr;
        result.batch_graph_weights = GraphWeights::native;
        if (draft && !draft->target_layers().empty())
            result.raw_row_bytes = std::size_t(metadata().hidden_size) * draft->target_layers().size() * sizeof(float);
        return result;
    }
    ModelCapabilities capabilities() const override {
        return {graph.architecture, true, false, false, false, false, false, supports_speculation(), "model"};
    }
    tyloi::engine::Metrics metrics() const override {
        return {{"kv_memory_supported", 1.0},
                {"kv_quantization_supported", 0.0},
                {"relative_kv_int8", double(kv_dtype == tensor::kUInt8)},
                {"vision_available", 0.0},
                {"mtp_available", double(supports_speculation())}};
    }
    Mtp* predictor() const noexcept override { return draft.get(); }
    bool supports_speculation() const override { return draft != nullptr; }
    std::unique_ptr<State> make_state() const override { return std::make_unique<Request>(*this); }
    StepSequence<Prepared> prepare(const std::vector<std::int64_t>&, const engine::MultimodalInput&,
                                   State&) const override {
        throw std::invalid_argument("Inkling supports text input only");
    }
    tensor::Tensor embedding(const tensor::Tensor& ids, int) const override {
        return norm(ops::contiguous(ops::embedding(ids, embed)), embedding_norm, metadata().rms_norm_eps);
    }
    tensor::Tensor normalize(const tensor::Tensor& value, std::int64_t, std::int64_t) const override {
        return norm(ops::contiguous(value), output_norm, metadata().rms_norm_eps);
    }
    tensor::Tensor softcap(const tensor::Tensor& scores) const override {
        const auto cap = metadata().final_logit_softcapping;
        return cap > 0 ? ops::softcap(scores, cap) : scores;
    }
    tensor::Tensor logits(const tensor::Tensor& hidden, bool capped, LogitPrecision) const override {
        auto scores = ops::slice(ops::project(hidden, head), -1, 0, metadata().vocab_size);
        return capped ? softcap(scores) : scores;
    }
    tensor::Tensor forward(Input, State&, const ForwardOptions&) const override;
    StepSequence<Decoded> decode(Input, State&, const ForwardOptions&, const DecodeOptions&) const override;
    std::unique_ptr<Batch> make_batch(const BatchConfig&) const override;
};

std::size_t history_bytes(const Model& model, const Block& block, std::int64_t batch) {
    return std::size_t(batch) * (model.config.taps - 1) * sizeof(float) * 2 *
           (model.metadata().hidden_size + block.kv_heads * model.metadata().head_dim);
}

std::int64_t capacity(const Model& model, const Block& block, std::int64_t position, std::int64_t tokens,
                      std::int64_t reserve) {
    return state::kv_pass_capacity(position, tokens, reserve, model.metadata().max_position_embeddings,
                                   block.sliding ? model.config.window : 0);
}

void ensure_cache(Layer& layer, const Model& model, const Block& block, std::int64_t batch, std::int64_t wanted,
                  std::int64_t position) {
    auto& cache = layer.cache;
    if (cache.defined() && cache.physical_key.size(2) >= wanted)
        return;

#if TYLOINFER_HAS_CUDA
    const gpu::ResidentAllocationScope resident;
#endif

    if (cache.defined()) {
        cache = cache.ring ? state::resize_ring_kv(cache, wanted, position,
                                                   state::kv_window_history(position, model.config.window))
                           : state::grow_kv(cache, wanted, position);
        return;
    }
    cache = state::allocate_kv(batch, block.kv_heads, wanted, model.kv_width, block.sliding, model.kv_device,
                               model.kv_dtype, {}, model.kv_device.is_cpu());
}

Request::Request(const Model& model) : model(model), layers(model.metadata().num_hidden_layers) {}

void Request::reset(std::int64_t count) {
    if (count <= 0)
        throw std::invalid_argument("invalid Inkling state batch");
    release_graphs();
    if (batch != count) {
        for (auto& layer : layers)
            layer = {};
    } else {
        for (auto& layer : layers)
            for (auto& history : layer.history)
                if (history.defined())
                    ops::fill(history, 0);
    }
    cursor = position_delta = 0;
    batch = count;
    verification.reset();
}

void Request::commit_speculative() {
    if (!verification)
        throw std::logic_error("Inkling verification is not active");
    verification.reset();
}

void Request::rollback_speculative(std::int64_t accepted) {
    if (!verification || accepted < 0 || accepted >= cursor - verification->start)
        throw std::invalid_argument("invalid Inkling accepted draft boundary");
    const auto kept = accepted + 1;
    for (std::size_t i = 0; i < layers.size(); ++i)
        for (std::size_t slot = 0; slot < layers[i].history.size(); ++slot) {
            const auto& saved = verification->layers[i][slot];
            ops::retain_convolution(layers[i].history[slot], saved.previous, saved.input, kept);
        }
    // Sliding backing includes every proposed row and the still-live prefix.
    cursor = verification->start + kept;
    verification.reset();
}

std::vector<std::pair<tensor::Device, std::size_t>> Request::growth(const Input& input,
                                                                    const ForwardOptions& options) const {
    const auto [count, tokens] = input.shape();
    auto demand = growth_rows(count, tokens, std::max(options.kv_capacity, input.kv_length));
    auto& bytes = demand.front().second;
    if (input.confirmed)
        for (std::size_t i = 0; i < layers.size(); ++i) {
            const auto& block = model.visit(i);
            const auto channels = 2 * (model.metadata().hidden_size + block.kv_heads * model.metadata().head_dim);
            bytes += std::size_t(count) * tokens * channels * sizeof(float) + history_bytes(model, block, count);
        }
    return demand;
}

BatchGrowth Request::growth_rows(std::int64_t count, std::int64_t tokens, std::int64_t reserve) const {
    if (count <= 0 || tokens <= 0 || (cursor && count != batch) ||
        tokens > model.metadata().max_position_embeddings - cursor)
        throw std::invalid_argument("Inkling state exceeds context or differs from input");
    std::size_t bytes = 0, host = 0, stage = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        const auto& block = model.visit(i);
        const auto wanted = capacity(model, block, cursor, tokens, reserve);
        const bool missing = batch != count || !layer.cache.defined() || layer.cache.physical_key.size(2) < wanted;
        const auto kv = state::kv_bytes(count, block.kv_heads, missing ? wanted : layer.cache.physical_key.size(2),
                                        model.kv_width, block.sliding, model.kv_dtype);
        if (model.kv_device.is_cpu()) {
            if (missing)
                host += kv;
            if (tokens >= 16)
                stage = std::max(stage, kv);
        } else if (missing)
            bytes += kv;
        if (batch != count || !layer.history[0].defined())
            bytes += history_bytes(model, block, count);
    }
    BatchGrowth result{{model.device, bytes + stage}};
    if (host)
        result.emplace_back(model.kv_device, host);
    return result;
}

std::vector<std::pair<tensor::Device, std::size_t>> Request::preallocate_growth() const {
    std::size_t bytes = 0;
    const auto context = model.metadata().max_position_embeddings;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = model.visit(i);
        bytes += state::kv_bytes(1, block.kv_heads, std::min(context, block.sliding ? model.config.window : context),
                                 model.kv_width, block.sliding, model.kv_dtype);
    }
    return {{model.kv_device, bytes}};
}

std::string Request::session_cache_key() const { return model.kv_dtype == tensor::kUInt8 ? ";relative-kv-int8" : ""; }

void Request::preallocate() {
    if (cursor)
        throw std::logic_error("Inkling preallocation requires an idle state");
    if (!batch)
        reset(1);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = model.visit(i);
        const auto context = model.metadata().max_position_embeddings;
        ensure_cache(layers[i], model, block, batch, std::min(context, block.sliding ? model.config.window : context),
                     0);
    }
}

std::vector<tensor::Tensor> state_storage(const std::vector<Layer>& layers) {
    std::vector<tensor::Tensor> roots;
    for (const auto& layer : layers) {
        if (layer.cache.defined()) {
            roots.push_back(layer.cache.physical_key);
            roots.push_back(layer.cache.physical_value);
        }
        for (const auto& history : layer.history)
            if (history.defined())
                roots.emplace_back(history);
    }
    return roots;
}

std::vector<tensor::Tensor> Request::storage() const { return state_storage(layers); }

std::vector<tensor::Tensor*> Request::graph_state() {
    std::vector<tensor::Tensor*> inputs;
    for (auto& layer : layers)
        for (auto& history : layer.history) {
            if (!history.defined())
                throw std::logic_error("Inkling decode graph requires prefilled convolution state");
            inputs.push_back(&history);
        }
    return inputs;
}

std::array<std::int64_t, 4> history_widths(const Model& model, const Block& block) {
    const auto kv = block.kv_heads * model.metadata().head_dim;
    const auto hidden = model.metadata().hidden_size;
    return {kv, kv, hidden, hidden};
}

TextSessionState Request::capture_text_session_state(const std::vector<std::int64_t>& tokens) const {
    if (batch != 1 || verification || cursor <= 0 || tokens.size() != std::size_t(cursor))
        throw std::invalid_argument("invalid Inkling session boundary");
    TextSessionState result;
    result.tokens = tokens;
    result.cache_pos = cursor;
    result.decode_position_delta = position_delta;
    std::vector<HybridBlockSessionState> blocks;
    blocks.reserve(layers.size());
    const auto window = std::min(model.config.window, model.metadata().max_position_embeddings);
    for (const auto& layer : layers) {
        auto& saved = blocks.emplace_back();
        saved.kind = HybridBlockSessionStateKind::AttentionConvolution;
        const auto& cache = layer.cache;
        if (cache.ring && cache.physical_key.size(2) > window) {
            const auto compact = state::resize_ring_kv(cache, window, cursor, state::kv_window_history(cursor, window));
            saved.full_attention = capture_kv(compact, cursor, result.bytes, true);
        } else
            saved.full_attention = capture_kv(cache, cursor, result.bytes, true);
        saved.full_attention.destination = model.device;
        std::array<tensor::Tensor, 4> concatenated;
        for (std::size_t j = 0; j < concatenated.size(); ++j)
            concatenated[j] = layer.history[j];
        saved.convolution = ops::copy(ops::cat(concatenated, -1), tensor::Device{tensor::kCPU});
        result.bytes += session_tensor_bytes(saved.convolution);
    }
    result.payload = std::move(blocks);
    return result;
}

class SessionRestore final : public Restore {
  public:
    SessionRestore(Request& request, const TextSessionState& snapshot)
        : request_(request), saved_(snapshot), next_(request.layers.size()) {
        auto* blocks = std::get_if<std::vector<HybridBlockSessionState>>(&saved_.payload);
        const auto& model = request_.model;
        if (!blocks || blocks->size() != next_.size() || saved_.cache_pos <= 0 ||
            saved_.cache_pos > model.metadata().max_position_embeddings ||
            saved_.tokens.size() != std::size_t(saved_.cache_pos))
            throw std::invalid_argument("invalid Inkling session state");
        for (std::size_t i = 0; i < next_.size(); ++i) {
            auto& saved = blocks->at(i);
            const auto& block = model.visit(i);
            auto& kv = saved.full_attention;
            validate_kv(kv);
            const auto width = 2 * (model.metadata().hidden_size + block.kv_heads * model.metadata().head_dim);
            if (saved.kind != HybridBlockSessionStateKind::AttentionConvolution || saved.recurrent ||
                !kv.k.device().is_cpu() || kv.ring != block.sliding || kv.k.size(1) != block.kv_heads ||
                kv.k.size(3) != model.kv_width || kv.k.scalar_type() != model.kv_dtype ||
                kv.v.size(3) != model.kv_width || kv.v.scalar_type() != model.kv_dtype ||
                kv.k.size(2) != (kv.ring ? kv.capacity : saved_.cache_pos) ||
                kv.capacity > model.metadata().max_position_embeddings ||
                kv.capacity < std::min(saved_.cache_pos, kv.ring ? model.config.window : kv.capacity) ||
                !saved.convolution || !saved.convolution.device().is_cpu() || saved.convolution.dim() != 3 ||
                saved.convolution.size(0) != 1 || saved.convolution.size(1) != model.config.taps - 1 ||
                saved.convolution.size(2) != width || saved.convolution.scalar_type() != tensor::kFloat32)
                throw std::invalid_argument("invalid Inkling session layer");
            kv.destination = model.kv_device;
        }
    }

    BatchGrowth growth() const override {
        BatchGrowth result;
        std::size_t convolutions = 0;
        for (const auto& block : std::get<std::vector<HybridBlockSessionState>>(saved_.payload)) {
            add_kv_restore_growth(result, block.full_attention);
            convolutions += session_tensor_bytes(block.convolution);
        }
        const auto device = request_.model.device;
        const auto current =
            std::find_if(result.begin(), result.end(), [device](const auto& item) { return item.first == device; });
        if (current == result.end())
            result.emplace_back(device, convolutions);
        else
            current->second += convolutions;
        return result;
    }

    void stage() override {

#if TYLOINFER_HAS_CUDA
        const gpu::ResidentAllocationScope resident;
#endif

        const auto& blocks = std::get<std::vector<HybridBlockSessionState>>(saved_.payload);
        for (std::size_t i = 0; i < next_.size(); ++i) {
            const auto& model = request_.model;
            auto& next = next_[i];
            const auto& snapshot = blocks[i].full_attention;
            stage_kv(next.cache, snapshot, model.kv_width, model.kv_dtype, {}, model.kv_device.is_cpu());
            const auto widths = history_widths(model, model.visit(i));
            std::int64_t offset = 0;
            for (std::size_t j = 0; j < widths.size(); ++j) {
                next.history[j] =
                    ops::copy(ops::contiguous(ops::slice(blocks[i].convolution, 2, offset, (offset) + (widths[j]))),
                              model.device);
                offset += widths[j];
            }
        }
    }

    std::vector<tensor::Tensor> storage() const override { return state_storage(next_); }
    void publish() noexcept override {
        request_.release_graphs();
        request_.layers = std::move(next_);
        request_.batch = 1;
        request_.cursor = saved_.cache_pos;
        request_.position_delta = saved_.decode_position_delta;
    }

  private:
    Request& request_;
    TextSessionState saved_;
    std::vector<Layer> next_;
};

std::unique_ptr<Restore> Request::prepare_restore(const TextSessionState& saved, const Mtp* predictor_model) {
    if (predictor_model)
        throw std::invalid_argument("Inkling session predictor is unavailable");
    return std::make_unique<SessionRestore>(*this, saved);
}

tyloi::engine::Metrics Request::metrics() const {
    std::size_t bytes = 0;
    for (const auto& layer : layers)
        if (layer.cache.defined())
            bytes += layer.cache.physical_key.nbytes() + layer.cache.physical_value.nbytes();
    return {{"kv_cache_bytes", double(bytes)},
            {"kv_cache_contexts", double(cursor > 0)},
            {"relative_kv_ram_bytes", model.kv_device.is_cpu() ? double(bytes) : 0.0}};
}

tensor::Tensor convolve(std::span<Layer* const> layers, const Block& block, tensor::Tensor input, int slot,
                        const tensor::Tensor& dynamic = {}, std::span<LayerJournal* const> journals = {}) {
    input = ops::contiguous(ops::cast(input, tensor::kFloat32));
    std::array<tensor::Tensor*, max_decode_rows> histories{};
    for (std::size_t i = 0; i < layers.size(); ++i) {
        auto& history = layers[i]->history[slot];
        if (!history) {
#if TYLOINFER_HAS_CUDA
            const gpu::ResidentAllocationScope resident;
#endif
            history =
                ops::zeros({layers.size() == 1 ? input.size(0) : 1, block.convolution[slot].size(1) - 1, input.size(2)},
                           input.options());
        }
        histories[i] = &history;
        if (!journals.empty())
            (*journals[i])[slot].input = layers.size() == 1 ? input : ops::slice(input, 0, i, i + 1);
    }
    return ops::residual_convolution({histories.data(), layers.size()}, input, block.convolution[slot], dynamic);
}

template <class Staged>
tensor::Tensor attention(std::span<Layer* const> layers, std::span<const std::int64_t> cursors, const Model& model,
                         const Block& block, const std::array<tensor::Tensor, 3>& inputs, bool repeated,
                         const tensor::Tensor& positions, const tensor::Tensor& cache_positions,
                         const tensor::Tensor& lengths, std::span<const std::int64_t> reserves,
                         std::span<LayerJournal* const> journals, Staged&& take_staged) {
    const auto batch = inputs[0].size(0), tokens = inputs[0].size(1), width = model.metadata().head_dim;
    const auto epsilon = model.metadata().rms_norm_eps;
    const bool same = block.sliding && !repeated;
    const auto project_normalized = [&](const tensor::Tensor& input, const tensor::Tensor& norm,
                                        std::span<const tensor::Tensor> weights) {
        const auto source = ops::contiguous(input);
        tensor::Tensor normalized;
        auto result = ops::project_group_rms(source, norm, weights, epsilon, 0, normalized);
        return result.empty() ? ops::project_group(ops::rms_norm(source, norm, epsilon, 0), weights) : result;
    };
    const auto projected = project_normalized(inputs[0], block.q_norm, std::span{block.query}.first(same ? 6 : 4));
    auto query = ops::reshape(ops::cast(projected[0], tensor::kFloat32), {batch, tokens, block.query_heads, width});
    auto relative = ops::reshape(ops::cast(projected[1], tensor::kFloat32),
                                 {batch, tokens, block.query_heads, model.config.relative_dim});
    const auto cache_input = [&](int slot, const tensor::Tensor& input, const tensor::Tensor& norm,
                                 const tensor::Tensor& weight, const tensor::Tensor& taps) {
        if (same)
            return convolve(layers, block, projected[4 + slot], slot, {}, journals);
        const std::array group{weight, taps};
        const auto values = project_normalized(input, norm, std::span{group}.first(block.sliding ? 1 : 2));
        const auto dynamic = block.sliding ? tensor::Tensor{}
                                           : ops::reshape(ops::cast(values[1], tensor::kFloat32),
                                                          {batch, tokens, block.kv_heads, model.config.taps});
        return convolve(layers, block, values[0], slot, dynamic, journals);
    };
    auto key = ops::reshape(cache_input(0, inputs[1], block.k_norm, block.k, block.key_taps),
                            {batch, tokens, block.kv_heads, width});
    auto value = ops::reshape(cache_input(1, inputs[2], block.v_norm, block.v, block.value_taps),
                              {batch, tokens, block.kv_heads, width});
    const bool scaled = !block.sliding && model.config.log_scale_alpha > 0;
    using Norm = ops::LoopProjectionNormalization;
    const std::array norms{Norm{query, block.query_clip, model.config.qk_clip, true, true, scaled},
                           Norm{key, {}, model.config.qk_clip, true, true, false},
                           Norm{value, {}, epsilon, false, true, false},
                           Norm{relative, block.relative_clip, model.config.relative_clip, true, false, scaled}};
    auto normalized =
        ops::normalize_loop_projections(norms, positions, model.config.log_scale_floor, model.config.log_scale_alpha);
    const auto& [half_q, half_k, half_v, rel] = normalized;
    const auto bias = ops::transpose(ops::matmul(rel, ops::transpose(block.relative_bias, 0, 1)), 1, 2);
    const auto sinks = ops::contiguous(ops::transpose(ops::cast(projected[2], tensor::kFloat32), 1, 2));
    std::vector<ops::RelativeCache> caches, backing;
    const auto staged = take_staged();
    for (std::size_t row = 0; row < layers.size(); ++row) {
        auto& layer = *layers[row];
        ensure_cache(layer, model, block, layers.size() == 1 ? batch : 1,
                     capacity(model, block, cursors[row], tokens, reserves[row]), cursors[row]);
        const auto window =
            std::min(layer.cache.physical_key.size(2),
                     block.sliding ? model.config.window : std::max(cursors[row] + tokens, reserves[row]));
        caches.push_back({layer.cache.physical_key, layer.cache.physical_value, window, &layer.cache});
        if (!staged.empty())
            backing.push_back({staged[2 * row], staged[2 * row + 1], window});
    }
    auto attended = ops::relative_attention(half_q, half_k, half_v, lengths, bias, sinks, caches, backing, cursors,
                                            cache_positions);
    return convolve(layers, block, ops::relative_attention_project(attended, projected[3], block.output), 2, {},
                    journals);
}

tensor::Tensor mixture(const Model& model, const Block& block, const tensor::Tensor& input, std::int64_t visit,
                       std::int64_t visits, RouteRows span, std::span<Layer* const> layers,
                       std::span<LayerJournal* const> journals, const tensor::Tensor& residual) {
    const auto flat = ops::contiguous(ops::reshape(input, {-1, input.size(-1)}));
    ops::MoeRouting policy;
    policy.activation = ops::RouterActivation::sigmoid;
    policy.normalize = true;
    policy.scale = model.config.routed_scale;
    const auto selected = ops::topk(ops::project(flat, block.router), block.top_k, policy, block.router_bias);
    auto experts = ops::situ_experts(flat, selected.ids, selected.weights, block.gate_up, block.down,
                                     model.config.situ_beta, model.config.situ_linear_beta, span.offset,
                                     span.total ? span.total : flat.size(0), visit, visits);
    if (!experts.reduced && input.size(1) == 1 && journals.empty() &&
        std::all_of(layers.begin(), layers.end(), [](const auto* layer) { return bool(layer->history[3]); })) {
        std::array<tensor::Tensor*, max_decode_rows> histories{};
        for (std::size_t i = 0; i < layers.size(); ++i)
            histories[i] = &layers[i]->history[3];
        if (auto fused = ops::routed_residual_convolution({histories.data(), layers.size()}, experts.values,
                                                          selected.weights, block.convolution[3], residual))
            return *fused;
    }
    const auto reduced = experts.reduced ? experts.values : ops::weighted_reduce(experts.values, selected.weights);
    return ops::add(
        residual,
        convolve(layers, block, ops::reshape(reduced, {input.size(0), input.size(1), input.size(2)}), 3, {}, journals));
}

tensor::Tensor forward_layers(const Model& model, tensor::Tensor hidden, std::span<Request* const> requests,
                              const tensor::Tensor& positions, const tensor::Tensor& cache_positions,
                              const tensor::Tensor& lengths, std::span<const std::int64_t> reserves,
                              TargetTaps* taps = nullptr, std::span<Verification> journals = {}, RouteRows routes = {});

std::vector<Verification> snapshot_convolutions(std::span<Request* const> states) {
    std::vector<Verification> result;
    result.reserve(states.size());
#if TYLOINFER_HAS_CUDA
    gpu::RecurrentCopyBatch copies;
#endif
    for (const auto* state : states) {
        auto& saved = result.emplace_back(Verification{state->cursor, std::vector<LayerJournal>(state->layers.size())});
        for (std::size_t i = 0; i < state->layers.size(); ++i)
            for (std::size_t slot = 0; slot < 4; ++slot) {
#if TYLOINFER_HAS_CUDA
                const auto& history = state->layers[i].history[slot].dense();
                auto& previous = saved.layers[i][slot].previous;
                previous = gpu::empty_like(history);
                gpu::copy_recurrent_state(previous.dense(), history);
#else
                saved.layers[i][slot].previous = ops::clone(state->layers[i].history[slot]);
#endif
            }
    }
#if TYLOINFER_HAS_CUDA
    copies.flush();
#endif
    return result;
}

VerificationOutput evaluate_target(const Model& model, std::span<Request* const> states, tensor::Tensor hidden,
                                   const tensor::Tensor& positions, const tensor::Tensor& cache_positions,
                                   const tensor::Tensor& lengths, std::span<const std::int64_t> reserves, bool keep_raw,
                                   bool verify, RouteRows routes = {}) {
    const auto batch = hidden.size(0), tokens = hidden.size(1);
    auto journals = verify ? snapshot_convolutions(states) : std::vector<Verification>{};
    TargetTaps taps(keep_raw && model.draft ? model.draft->target_layers() : std::span<const std::int64_t>{}, 1,
                    model.device);
    hidden = forward_layers(model, std::move(hidden), states, positions, cache_positions, lengths, reserves,
                            taps ? &taps : nullptr, journals, routes);
    auto normalized = model.normalize(hidden, batch, tokens);
    tensor::Tensor raw;
    if (keep_raw) {
        taps.capture(model.metadata().num_hidden_layers, normalized);
        raw = taps.finish(hidden);
    }
    return {{.hidden = std::move(normalized), .raw = std::move(raw)}, std::move(journals)};
}

tensor::Tensor Model::forward(Input input, State& state, const ForwardOptions& options) const {
    auto* request = dynamic_cast<Request*>(&state);
    if (!request || &request->model != this)
        throw std::invalid_argument("Inkling state belongs to another model");
    const auto [batch, tokens] = input.shape();
    const auto cursor = request->cursor;
    const auto graph_input = input.cache_positions && input.lengths && input.kv_length > 0 && !input.advance;
    state::RingKvAppend ring_append;
    if (cursor && tokens > 1 && !input.confirmed && !graph_input)
        for (auto& layer : request->layers)
            ring_append.preserve(layer.cache, std::min(config.window, metadata().max_position_embeddings));
    if ((input.confirmed &&
         (!draft || input.confirmed != 1 || !cursor || batch != 1 || tokens <= 1 || input.positions)) ||
        request->verification || input.suffix || ((input.cache_positions || input.lengths) && !graph_input) ||
        input.image_mask || input.bidirectional_prefix || (cursor && request->batch != batch) ||
        tokens > metadata().max_position_embeddings - cursor)
        throw std::invalid_argument("unsupported Inkling forward geometry");
    if (!cursor)
        request->reset(batch);
    auto hidden = ops::contiguous(ops::cast(
        (input.embeddings ? input.embeddings
                          : embedding(ops::reshape(ops::copy(input.ids, device), {batch, tokens}), device.index)),
        tensor::kFloat32));
    if (hidden.size(-1) != metadata().hidden_size)
        throw std::invalid_argument("invalid Inkling input width");
    const auto positions = input.positions ? ops::reshape(ops::cast(input.positions, tensor::kInt64, device), {tokens})
                                           : ops::arange(cursor + request->position_delta,
                                                         cursor + request->position_delta + tokens, device);
    const auto position_options = device;
    const auto cache_positions =
        graph_input ? input.cache_positions : ops::arange(cursor, cursor + tokens, position_options);
    const auto lengths = graph_input ? input.lengths : ops::full(std::array{batch}, cursor + tokens, position_options);
    const auto reserve = std::max(options.kv_capacity, input.kv_length);
    if (graph_input &&
        (!input.positions || batch != 1 || tokens != 1 || cache_positions.numel() != 1 || lengths.numel() != 1))
        throw std::invalid_argument("invalid Inkling decode graph inputs");
    auto output = evaluate_target(*this, std::span{&request, std::size_t{1}}, std::move(hidden), positions,
                                  cache_positions, lengths, std::span{&reserve, std::size_t{1}},
                                  input.raw_hidden != nullptr, input.confirmed != 0);
    if (input.raw_hidden)
        *input.raw_hidden = std::move(output.decoded.raw);
    if (input.confirmed)
        request->verification = std::move(output.journals.front());
    if (!input.positions || input.advance)
        request->advance(tokens);
    ring_append.finish(request->cursor);
    return std::move(output.decoded.hidden);
}

#if TYLOINFER_HAS_CUDA
StepSequence<Decoded> capture_target(const Model& model, TargetGraphs& owner, std::vector<Request*> states,
                                     tensor::Tensor host, std::span<const std::int64_t> requested_reserve, bool raw,
                                     bool project_logits, RouteRows routes) {
    const auto device = model.device;
    const auto batch = host.size(0), width = host.size(1), rows = batch * width;
    const bool verify = width > 1;
    std::vector<std::int64_t> reserves;
    const auto full = std::ranges::find_if(model.weights, [](const Block& block) { return !block.sliding; });
    reserves.reserve(states.size());
    for (std::size_t lane = 0; lane < states.size(); ++lane)
        reserves.push_back(full == model.weights.end()
                               ? 0
                               : capacity(model, *full, states[lane]->cursor, width, requested_reserve[lane]));
    const auto key = std::tuple{batch, width, raw, project_logits, routes.offset, routes.total};
    const auto found = owner.cells.find(key);
    const bool rebuild = found == owner.cells.end() || found->second->reserves != reserves ||
                         found->second->states != states ||
                         !found->second->window.matches(gpu::batch_graph_storage(states));
    gpu::RoutedGraphRequirements experts;
    if (rebuild) {
        for (std::size_t i = 0; i < states.front()->layers.size(); ++i) {
            const auto& block = model.visit(i);
            if (!gpu::routed_graph_requirements({&block.gate_up, 1}, block.down, std::nullopt, device, rows,
                                                block.top_k, 1, &experts))
                co_return;
        }
        co_yield GraphPhase::ready;
        std::vector<std::pair<tensor::Device, std::size_t>> pinned;
        auto growth = gpu::batch_graph_fixed_growth(device, false, std::size_t(rows), experts, &pinned);
        for (std::size_t lane = 0; lane < states.size(); ++lane) {
            Input input{.ids = ops::slice(host, 0, lane, lane + 1), .confirmed = verify ? 1 : 0};
            auto backing = states[lane]->growth(input, ForwardOptions{.kv_capacity = reserves[lane]});
            growth.insert(growth.end(), backing.begin(), backing.end());
            for (const auto& block : states[lane]->layers)
                for (const auto& history : block.history)
                    growth.emplace_back(history.device(), history.nbytes());
        }
        co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth), false, std::move(pinned)};
    }

    if (!owner.stream)
        owner.stream = std::make_unique<gpu::DecodeStream>();
    auto& stream = *owner.stream;
    const auto consumer = gpu::current_stream(device.index);
    auto scope = stream.enter();
    if (rebuild) {
        owner.cells.erase(key);
        for (std::size_t lane = 0; lane < states.size(); ++lane)
            for (std::size_t i = 0; i < states[lane]->layers.size(); ++i) {
                const auto& block = model.visit(i);
                const auto cursor = states[lane]->cursor;
                ensure_cache(states[lane]->layers[i], model, block, 1,
                             capacity(model, block, cursor, width, reserves[lane]), cursor);
            }
        std::erase_if(owner.cells, [](const auto& item) {
            return !item.second->window.matches(gpu::batch_graph_storage(item.second->states));
        });
        auto cell = std::make_unique<TargetGraph>();
        cell->reserves = reserves;
        cell->states = states;
        cell->verifies_drafts = verify;
        cell->window.set_profile_geometry(verify ? (batch > 1 ? "batch_verify" : "inkling_verify") : "inkling_decode",
                                          int(rows));
        if (!owner.cells.empty())
            cell->window.share_pool(owner.cells.begin()->second->window);
        cell->inputs.allocate(cell->window, device, rows);
        owner.cells.emplace(key, std::move(cell));
    }
    auto& cell = *owner.cells.at(key);
    const auto* ids = host.dense().data_ptr<std::int64_t>();
    for (std::int64_t lane = 0; lane < batch; ++lane)
        for (std::int64_t t = 0; t < width; ++t) {
            const auto pos = states[lane]->cursor + t;
            const auto row = lane * width + t;
            cell.inputs.set(row, ids[row], pos + states[lane]->position_delta, pos + 1);
        }
    cell.inputs.upload();
    if (!cell.window.valid()) {
        auto saved = snapshot_convolutions(states);
        const auto restore = [&] {
            gpu::RecurrentCopyBatch copies;
            for (std::size_t lane = 0; lane < saved.size(); ++lane)
                for (std::size_t i = 0; i < saved[lane].layers.size(); ++i)
                    for (std::size_t slot = 0; slot < saved[lane].layers[i].size(); ++slot)
                        gpu::copy_recurrent_state(states[lane]->layers[i].history[slot].dense(),
                                                  saved[lane].layers[i][slot].previous.dense());
            copies.flush();
        };
        auto record = gpu::record_batch_forward(
            cell.window, stream, scope, cell.output,
            [&] {
                const auto& data = cell.inputs.tensor().dense();
                const auto lengths = data.select(0, 2).reshape({batch, width});
                auto hidden = model.embedding(data.select(0, 0).reshape({batch, width}), device.index)
                                  .dense()
                                  .to(tensor::kFloat32);
                auto result =
                    evaluate_target(model, states, std::move(hidden), data.select(0, 1), data.select(0, 2) - 1.0,
                                    lengths.select(1, width - 1).contiguous(), reserves, raw, verify, routes);
                if (project_logits)
                    result.decoded.logits = model.logits(result.decoded.hidden, true, LogitPrecision::model);
                return result;
            },
            restore, {}, {}, [&] { saved.clear(); }, experts.peak_images);
        while (auto step = record.next())
            if (step.graph)
                co_yield *step.graph;
        cell.window.retain(gpu::batch_graph_storage(states));
        scope.reset();
        co_yield GraphPhase::installed;
        scope = stream.enter();
    }
    cell.window.replay_to(stream, consumer);
    for (std::size_t lane = 0; lane < states.size(); ++lane) {
        auto& state = *states[lane];
        if (verify) {
            state.verification = cell.output.journals[lane];
            state.verification->start = state.cursor;
        }
        state.advance(width);
    }
    scope.reset();
    auto result = cell.output.decoded;
    result.initialized = rebuild;
    co_yield std::move(result);
}

StepSequence<Decoded> Model::decode(Input input, State& state, const ForwardOptions& options,
                                    const DecodeOptions& decode) const {
    auto* request = dynamic_cast<Request*>(&state);
    if (!request || &request->model != this || !decode.enabled || !mfq_cuda_graph_capture_supported() || !input.ids ||
        !input.ids.is_cuda() || input.positions || input.cache_positions || input.lengths || input.embeddings ||
        input.image_mask || input.bidirectional_prefix || input.suffix || options.trace || request->cursor <= 0 ||
        request->verification)
        co_return;
    const auto [batch, width] = input.shape();
    if (batch != 1 || request->batch != 1 || width > metadata().max_position_embeddings - request->cursor ||
        (input.confirmed == 1 ? !draft || width < 2 || width > draft->maximum_draft_depth() + 1
                              : input.confirmed || width != 1))
        co_return;
    const auto host = ops::contiguous(ops::cast(
        input.host_ids ? input.host_ids : ops::copy(input.ids, tensor::Device{tensor::kCPU}), tensor::kInt64));
    const auto reserve = std::max(options.kv_capacity, decode.reserve_until);
    auto capture = capture_target(*this, request->target_graphs, {request}, ops::reshape(host, {batch, width}),
                                  std::span{&reserve, std::size_t{1}}, input.raw_hidden != nullptr, false, {});
    while (auto step = capture.next()) {
        if (step.graph)
            co_yield *step.graph;
        else if (step.value)
            co_yield std::move(*step.value);
    }
}

#else
StepSequence<Decoded> Model::decode(Input, State&, const ForwardOptions&, const DecodeOptions&) const { co_return; }

#endif
tensor::Tensor forward_layers(const Model& model, tensor::Tensor hidden, std::span<Request* const> requests,
                              const tensor::Tensor& positions, const tensor::Tensor& cache_positions,
                              const tensor::Tensor& lengths, std::span<const std::int64_t> reserves, TargetTaps* taps,
                              std::span<Verification> verification, RouteRows routes) {
    const auto& config = model.config;
    const auto loop_width = config.loop_end - config.loop_start;
    const auto loop_visits = 1 + (config.plan->execution_layers() - config.plan->weight_layers()) / loop_width;
    std::array<std::int64_t, max_decode_rows> cursors{};
    for (std::size_t i = 0; i < requests.size(); ++i)
        cursors[i] = requests[i]->cursor;
    std::array<Layer*, max_decode_rows> layer_store{};
    std::array<LayerJournal*, max_decode_rows> journal_store{};
    const auto layers = std::span<Layer*>{layer_store.data(), requests.size()};
    const auto mix = [](const std::vector<tensor::Tensor>& history, const tensor::Tensor& value,
                        const tensor::Tensor& queries) {
        const auto width = value.size(-1), heads = queries.numel() / width;
        return ops::reshape(ops::depth_mix(history, value, ops::reshape(queries, {heads, width}), 1e-6f),
                            {value.size(0), value.size(1), heads, width});
    };
    const auto visits = requests.front()->layers.size();
    const auto tokens = hidden.size(1);
#if TYLOINFER_HAS_CUDA
    std::vector<gpu::KvReadAhead::Planes> pinned_layers;
    if (model.kv_device.is_cpu() && hidden.size(0) == std::int64_t(requests.size()) && gpu::DecodeWindow::recording()) {
        pinned_layers.resize(visits);
        for (std::size_t visit = 0; visit < visits; ++visit) {
            auto& planes = pinned_layers[visit];
            const auto& block = model.visit(visit);
            planes.reserve(2 * requests.size());
            for (std::size_t row = 0; row < requests.size(); ++row) {
                const auto& cache = requests[row]->layers[visit].cache;
                if (!cache.defined() ||
                    cache.physical_key.size(2) < capacity(model, block, cursors[row], tokens, reserves[row])) {
                    planes.clear();
                    break;
                }
                planes.push_back(cache.physical_key.dense());
                planes.push_back(cache.physical_value.dense());
            }
        }
    }
    gpu::KvReadAhead read_ahead(model.device, pinned_layers);

#endif
    std::vector<tensor::Tensor> depth, prelude_depth, previous_depth;
    tensor::Tensor prelude, previous_output;
    for (std::size_t i = 0; i < visits; ++i) {
        const auto& block = model.visit(i);
        for (std::size_t row = 0; row < layers.size(); ++row)
            layers[row] = &requests[row]->layers[i];
        const auto physical = config.plan->physical_layer(i);
        const auto first_visit = config.plan->first_visit(physical);
        const auto repeated = i != std::size_t(first_visit);
        if (i == std::size_t(config.loop_start)) {
            prelude = hidden;
            prelude_depth = depth;
        }
        if (repeated && physical == config.loop_start) {
            if (depth.size() <= prelude_depth.size())
                throw std::logic_error("Inkling loop residual state is incomplete");
            previous_depth.assign(depth.begin() + prelude_depth.size() + 1, depth.end());
            previous_output = hidden;
            hidden = prelude;
            depth = prelude_depth;
        }
        const auto messages = repeated ? mix(previous_depth, previous_output, block.loop_query) : tensor::Tensor{};
        const auto mix_rows =
            block.attention_query.defined() ? mix(depth, hidden, block.attention_query) : ops::unsqueeze(hidden, 2);
        const auto controller = [&](const tensor::Tensor& current, int branch) {
            const auto& weights = block.controllers[branch];
            return ops::LoopControl{current,
                                    ops::select(messages, 2, branch),
                                    weights.down,
                                    weights.gain_forget[0],
                                    weights.gain_forget[1],
                                    block.unit};
        };
        std::array<tensor::Tensor, 3> inputs;
        for (int row = 0; row < 3; ++row)
            inputs[row] = ops::select(mix_rows, 2, block.sliding || !block.attention_query.defined() ? 0 : row);
        if (repeated) {
            const std::array controls{controller(inputs[0], 0), controller(inputs[1], 1), controller(inputs[2], 2)};
            const auto blended = ops::loop_controls(controls, 1e-6);
            for (int row = 0; row < 3; ++row)
                inputs[row] = blended[row];
        }
        for (std::size_t row = 0; row < verification.size(); ++row)
            journal_store[row] = &verification[row].layers[i];
        const std::span<LayerJournal* const> journals{journal_store.data(), verification.size()};
#if TYLOINFER_HAS_CUDA
        const auto staged = [&] {
            const auto raw = read_ahead.take(i);
            return std::vector<tensor::Tensor>(raw.begin(), raw.end());
        };
#else
        const auto staged = [&] { return std::vector<tensor::Tensor>{}; };
#endif

        auto current = attention(std::span<Layer* const>{layers.data(), layers.size()},
                                 std::span<const std::int64_t>{cursors.data(), layers.size()}, model, block, inputs,
                                 repeated, positions, cache_positions, lengths, reserves, journals, staged);
        if (physical % config.residual_block == 0)
            depth.push_back(hidden);
        else
            current = ops::add(current, hidden);
        auto ffn = ops::select(mix(depth, current, block.ffn_query), 2, 0);
        if (repeated) {
            ffn = ops::loop_controls(std::array{controller(ffn, 3)}, 1e-6).front();
        }
        auto normalized = norm(ops::contiguous(ffn), block.ffn_norm, model.metadata().rms_norm_eps);
        const auto in_loop = physical >= config.loop_start && physical < config.loop_end;
        const auto route_visit = in_loop ? (static_cast<std::int64_t>(i) - first_visit) / loop_width : 0;
        hidden = mixture(model, block, normalized, route_visit, in_loop ? loop_visits : 1, routes, layers, journals,
                         current);
        ops::schedule_layer(hidden, i);
        if (taps && i + 1 < requests.front()->layers.size())
            taps->capture(i + 1, hidden);
    }
    return ops::select(mix(depth, hidden, model.output_query), 2, 0);
}

class ContinuousBatch final : public Batch {
  public:
    ContinuousBatch(const Model& model, const BatchConfig& config) : model_(model), config_(config) {
        if (!config.slots || config.slots > max_decode_rows || config.cpu_offload)
            throw std::invalid_argument("invalid Inkling continuous batching configuration");
    }
    std::unique_ptr<BatchState> make_state(std::int64_t tokens) override;
    bool supports_sessions() const noexcept override { return true; }
    bool supports_mtp() const noexcept override { return model_.draft != nullptr; }
    bool supports_target_taps() const noexcept override { return true; }
    bool prefers_uniform_verification() const noexcept override { return true; }
    std::size_t prefill_row_bytes() const override { return model_.info().prefill_row_bytes; }
    StepSequence<std::vector<Decoded>> prefill(std::vector<BatchState*> states,
                                               std::vector<tensor::Tensor> ids) override;
    StepSequence<std::vector<Decoded>> verify(std::vector<BatchState*> states, std::vector<tensor::Tensor> ids,
                                              std::span<const VerificationRow> verification) override;
    BatchGrowth activate_growth(const BatchState&) const override;
    void activate(BatchState&) override;
    tensor::Tensor decode(std::span<const BatchRow>, tensor::Tensor ids, const tensor::Tensor&) override;
    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow>, bool) override;
    StepSequence<std::optional<tensor::Tensor>> capture(std::span<const BatchRow>, const tensor::Tensor&, bool,
                                                        const Plan&) override;
    void release(BatchState& state) override;
    bool pause_decode(BatchState& state) override {
#if TYLOINFER_HAS_CUDA
        const auto* target = &request(&state);
        if (graph_ && graph_->valid() && graph_states_.size() == 1 && graph_states_.front() == target)
            return true;
        return std::ranges::any_of(verification_graphs_.cells, [&](const auto& entry) {
            return entry.second->window.valid() && entry.second->states.size() == 1 &&
                   entry.second->states.front() == target;
        });
#else
        return false;
#endif
    }
    bool release_verification_workspace() override;
    void clear() override;
    tyloi::engine::Metrics metrics() const override {
        return {{"continuous_batching_cuda_graph_captures", double(captures_)},
                {"continuous_batching_cuda_graph_replays", double(replays_)},
                {"continuous_batching_mtp_target_graph_replays", double(verification_replays_)},
                {"continuous_batching_mtp_joint_target_graph_replays", double(joint_verification_replays_)},
                {"continuous_batching_mtp_target_graph_tokens", double(verification_rows_)}};
    }

  private:
    struct GraphPlan final : Plan {
        std::vector<Request*> states;
        std::vector<std::int64_t> reserves;
        std::size_t routed_upload_bytes = 0;
        bool greedy = false;
    };

    struct Row final : BatchState {
        explicit Row(const ContinuousBatch& owner) : state(owner.model_), owner(owner) {}
        State* target() noexcept override { return &state; }
        std::int64_t position() const override { return state.position(); }
        std::vector<tensor::Tensor> storage() const override { return state.storage(); }
        std::size_t resident_bytes() const override {
            std::vector<std::shared_ptr<tensor::TensorStorage>> handles;
            for (const auto& tensor : storage()) {
                auto more = tensor.backings();
                handles.insert(handles.end(), more.begin(), more.end());
            }
            return tensor::backing_bytes(handles);
        }
        BatchGrowth initial_growth_bytes() const override {
            return owner.config_.preallocate ? state.preallocate_growth() : BatchGrowth{};
        }
        void initialize() override {
            state.reset(1);
            if (owner.config_.preallocate)
                state.preallocate();
        }
        BatchGrowth prefill_growth_bytes(std::int64_t tokens) const override {
            return state.growth_rows(1, tokens, owner.config_.forward.kv_capacity);
        }

        Request state;
        const ContinuousBatch& owner;
    };

    Request& request(BatchState* state) const {
        auto* candidate = dynamic_cast<Row*>(state);
        if (!candidate || &candidate->owner != this)
            throw std::invalid_argument("Inkling request belongs to another batch");
        return candidate->state;
    }
    std::vector<Request*> active(std::span<const BatchRow> rows) const;
    tensor::Tensor evaluate(tensor::Tensor ids, const tensor::Tensor& positions, const tensor::Tensor& lengths,
                            const std::vector<Request*>& states, std::span<const std::int64_t> reserves) const;

    const Model& model_;
    BatchConfig config_;
#if TYLOINFER_HAS_CUDA
    std::unique_ptr<gpu::DecodeStream> stream_;
    std::unique_ptr<gpu::DecodeWindow> graph_;
    gpu::BatchDecodeInputs inputs_;
    tensor::Tensor output_;
    std::vector<Request*> graph_states_;
    std::vector<std::int64_t> graph_reserves_;
    TargetGraphs verification_graphs_;

#endif
    std::uint64_t captures_ = 0, replays_ = 0;
    std::uint64_t verification_replays_ = 0, joint_verification_replays_ = 0, verification_rows_ = 0;
    bool graph_greedy_ = false;
};

std::unique_ptr<BatchState> ContinuousBatch::make_state(std::int64_t tokens) {
    if (tokens <= 0 || tokens > model_.metadata().max_position_embeddings)
        throw std::invalid_argument("invalid Inkling prompt length");
    return std::make_unique<Row>(*this);
}

StepSequence<std::vector<Decoded>> ContinuousBatch::prefill(std::vector<BatchState*> states,
                                                            std::vector<tensor::Tensor> ids) {
    if (states.empty() || states.size() != ids.size())
        throw std::invalid_argument("invalid Inkling batch prompt");
    std::vector<Decoded> result;
    result.reserve(states.size());
    for (std::size_t i = 0; i < states.size(); ++i) {
        auto& row = request(states[i]);
        tensor::Tensor raw;
        Input input;
        input.ids = std::move(ids[i]);
        if (row.predictor)
            input.raw_hidden = &raw;
        auto hidden = model_.forward(std::move(input), row, config_.forward);
        result.push_back({.hidden = ops::slice(hidden, 1, hidden.size(1) - 1, hidden.size(1)), .raw = std::move(raw)});
    }
    co_yield std::move(result);
}

StepSequence<std::vector<Decoded>> ContinuousBatch::verify(std::vector<BatchState*> rows,
                                                           std::vector<tensor::Tensor> ids,
                                                           std::span<const VerificationRow> verification) {
    if (!model_.draft || rows.empty() || rows.size() > max_decode_rows || rows.size() != ids.size() ||
        rows.size() != verification.size())
        throw std::invalid_argument("invalid Inkling verification cohort");
    std::int64_t total = 0;
    for (std::size_t i = 0; i < verification.size(); ++i) {
        const auto width = ids[i].numel();
        if (width <= 0 || width != std::ssize(verification[i].tokens) ||
            width > model_.draft->maximum_draft_depth() + 1)
            throw std::invalid_argument("invalid Inkling verification width");
        total += width;
    }
    std::vector<Decoded> output;
    output.reserve(rows.size());
    std::int64_t offset = 0;
    for (std::size_t first = 0; first < rows.size();) {
        const auto width = std::int64_t(verification[first].tokens.size());
        const auto end = first + verification_group_size(verification.subspan(first));
        const auto batch = std::int64_t(end - first), count = batch * width;
        std::vector<Request*> states;
        std::vector<std::int64_t> values;
        states.reserve(batch);
        values.reserve(count);
        for (auto i = first; i < end; ++i) {
            auto& row = request(rows[i]);
            if (row.cursor <= 0 || row.batch != 1 || row.verification ||
                width > model_.metadata().max_position_embeddings - row.cursor)
                throw std::invalid_argument("invalid Inkling verification boundary");
            states.push_back(&row);
            values.insert(values.end(), verification[i].tokens.begin(), verification[i].tokens.end());
        }
        const auto host = ops::reshape(ops::tensor(values, tensor::Device{tensor::kCPU}), {batch, width});
        const RouteRows routes{offset, total};
        std::vector<std::int64_t> reserves(states.size(), config_.forward.kv_capacity);
        for (std::size_t i = 0; i < states.size(); ++i) {
            const auto& state = *states[i];
            const auto remaining = verification[first + i].remaining;
            reserves[i] =
                std::max(reserves[i],
                         state.cursor + std::min(remaining, model_.metadata().max_position_embeddings - state.cursor));
        }
        Decoded decoded;
#if TYLOINFER_HAS_CUDA
        if (config_.graph && mfq_cuda_graph_capture_supported()) {
            auto capture = capture_target(model_, verification_graphs_, states, host, reserves, true, true, routes);
            while (auto step = capture.next()) {
                if (step.graph)
                    co_yield *step.graph;
                else if (step.value)
                    decoded = std::move(*step.value);
            }
            if (decoded.hidden) {
                captures_ += decoded.initialized;
                ++replays_;
                if (width > 1) {
                    ++verification_replays_;
                    joint_verification_replays_ += batch > 1;
                    verification_rows_ += count;
                }
            }
        }

#endif
        if (!decoded.hidden) {
            values.clear();
            values.reserve(2 * count + batch);
            for (const auto* state : states)
                for (std::int64_t t = 0; t < width; ++t)
                    values.push_back(state->cursor + state->position_delta + t);
            for (const auto* state : states)
                for (std::int64_t t = 0; t < width; ++t)
                    values.push_back(state->cursor + t);
            for (const auto* state : states)
                values.push_back(state->cursor + width);
            const auto positions = ops::copy(ops::tensor(values, tensor::Device{tensor::kCPU}), model_.device);
            auto embedded =
                ops::cast(model_.embedding(ops::copy(host, model_.device), model_.device.index), tensor::kFloat32);
            auto eval = evaluate_target(model_, states, std::move(embedded), ops::slice(positions, 0, 0, (0) + (count)),
                                        ops::slice(positions, 0, count, (count) + (count)),
                                        ops::slice(positions, 0, 2 * count, (2 * count) + (batch)), reserves, true,
                                        width > 1, routes);
            decoded = std::move(eval.decoded);
            decoded.logits = model_.logits(decoded.hidden, true, LogitPrecision::model);
            for (std::size_t i = 0; i < states.size(); ++i) {
                if (width > 1)
                    states[i]->verification = std::move(eval.journals[i]);
                states[i]->advance(width);
            }
        }
        for (std::int64_t i = 0; i < batch; ++i)
            output.push_back({.hidden = ops::slice(decoded.hidden, 0, i, i + 1),
                              .raw = ops::slice(decoded.raw, 0, i, i + 1),
                              .logits = ops::slice(decoded.logits, 0, i, i + 1),
                              .initialized = decoded.initialized});
        offset += count;
        first = end;
    }
    co_yield std::move(output);
}

BatchGrowth ContinuousBatch::activate_growth(const BatchState& row) const {
    const auto* source = dynamic_cast<const Row*>(&row);
    if (!source || &source->owner != this)
        throw std::invalid_argument("invalid Inkling request state");
    const auto window = std::min(model_.config.window, model_.metadata().max_position_embeddings);
    std::size_t peak = 0;
    for (const auto& layer : source->state.layers) {
        const auto& cache = layer.cache;
        if (cache.ring && cache.physical_key.size(2) > window)
            peak = std::max(peak, state::kv_bytes(cache.batch, cache.heads, window, cache.head_dim, true, cache.dtype));
    }
    return peak ? BatchGrowth{{model_.kv_device, peak}} : BatchGrowth{};
}

void ContinuousBatch::activate(BatchState& row) {
    auto& state = request(&row);
#if TYLOINFER_HAS_CUDA
    const std::array states{&state};
    const auto retained = gpu::batch_graph_storage(states);
    if ((graph_ && graph_states_ == std::vector<Request*>{&state} && graph_->matches(retained)) ||
        std::ranges::any_of(verification_graphs_.cells, [&](const auto& item) {
            return item.second->states == std::vector<Request*>{&state} && item.second->window.matches(retained);
        }))
        return;
#endif
    const auto window = std::min(model_.config.window, model_.metadata().max_position_embeddings);
    const auto position = state.position();

#if TYLOINFER_HAS_CUDA
    const gpu::ResidentAllocationScope resident;
#endif

    for (auto& layer : state.layers) {
        auto& cache = layer.cache;
        if (cache.ring && cache.physical_key.size(2) > window)
            cache = state::resize_ring_kv(cache, window, position, state::kv_window_history(position, window));
    }
}

std::vector<Request*> ContinuousBatch::active(std::span<const BatchRow> rows) const {
    std::vector<Request*> result;
    for (const auto& row : rows)
        if (row.eligible) {
            auto& state = request(row.state);
            if (state.cursor != row.position || state.batch != 1 ||
                state.cursor >= model_.metadata().max_position_embeddings)
                throw std::invalid_argument("invalid Inkling batch decode position");
            result.push_back(&state);
        }
    if (result.size() > max_decode_rows)
        throw std::invalid_argument("Inkling batch has too many active requests");
    return result;
}

tensor::Tensor ContinuousBatch::evaluate(tensor::Tensor ids, const tensor::Tensor& positions,
                                         const tensor::Tensor& lengths, const std::vector<Request*>& states,
                                         std::span<const std::int64_t> reserves) const {
    const auto count = std::int64_t(states.size());
    if (count <= 0 || ids.dim() != 2 || ids.size(0) != count || ids.size(1) != 1)
        throw std::invalid_argument("Inkling batch decode requires one token per active request");
    auto embedded = ops::contiguous(ops::cast(model_.embedding(ids, config_.forward.primary), tensor::kFloat32));
    const auto hidden =
        forward_layers(model_, std::move(embedded), std::span<Request* const>{states.data(), states.size()}, positions,
                       ops::add(lengths, -1), lengths, reserves);
    return ops::reshape(model_.logits(model_.normalize(hidden, count, 1), true, LogitPrecision::model), {count, -1});
}

tensor::Tensor ContinuousBatch::decode(std::span<const BatchRow> rows, tensor::Tensor ids, const tensor::Tensor&) {
    const auto states = active(rows);
    const auto count = std::int64_t(states.size());
    std::vector<std::int64_t> positions, lengths;
    positions.reserve(states.size() * 2);
    lengths.reserve(states.size());
    for (const auto* state : states) {
        positions.push_back(state->position() + state->position_delta);
        lengths.push_back(state->position() + 1);
    }
    positions.insert(positions.end(), lengths.begin(), lengths.end());
    const auto offsets = ops::copy(ops::tensor(positions, tensor::Device{tensor::kCPU}), model_.device);
    const std::vector<std::int64_t> reserves(states.size(), config_.forward.kv_capacity);
    auto logits = evaluate(std::move(ids), ops::slice(offsets, 0, 0, (0) + (count)),
                           ops::slice(offsets, 0, count, (count) + (count)), states, reserves);
    for (auto* state : states)
        state->advance(1);
    return logits;
}

#if TYLOINFER_HAS_CUDA
StepSequence<std::unique_ptr<Batch::Plan>> ContinuousBatch::plan(std::span<const BatchRow> rows, bool greedy) {
    if (!config_.graph || !mfq_cuda_graph_capture_supported())
        co_return;
    auto states = active(rows);
    if (states.empty())
        co_return;
    const auto full =
        std::find_if(model_.weights.begin(), model_.weights.end(), [](const Block& part) { return !part.sliding; });
    std::vector<std::int64_t> reserves;
    reserves.reserve(states.size());
    for (const auto* state : states)
        reserves.push_back(full == model_.weights.end()
                               ? 0
                               : capacity(model_, *full, state->position(), 1, config_.forward.kv_capacity));
    const auto reuse = graph_ && graph_greedy_ == greedy && graph_states_ == states && graph_reserves_ == reserves &&
                       graph_->matches(gpu::batch_graph_storage(states));
    gpu::RoutedGraphRequirements experts;
    if (!reuse) {
        if (!batch_graph_has_runway(rows, config_.minimum))
            co_return;
        for (std::size_t visit = 0; visit < states.front()->layers.size(); ++visit) {
            const auto& block = model_.visit(visit);
            if (!gpu::routed_graph_requirements({&block.gate_up, 1}, block.down, std::nullopt, model_.device,
                                                states.size(), block.top_k, 1, &experts))
                co_return;
        }
        co_yield GraphPhase::ready;
    }
    auto result = std::make_unique<GraphPlan>();
    result->states = std::move(states);
    result->reserves = std::move(reserves);
    result->greedy = greedy;
    result->rebuild = !reuse;
    if (!reuse) {
        result->growth =
            gpu::batch_graph_fixed_growth(model_.device, false, result->states.size(), experts, &result->pinned_growth);
        result->routed_upload_bytes = experts.peak_images;
        for (std::size_t i = 0; i < result->states.size(); ++i) {
            const auto* state = result->states[i];
            const auto growth = state->growth_rows(1, 1, result->reserves[i]);
            result->growth.insert(result->growth.end(), growth.begin(), growth.end());
            for (const auto& layer : state->layers)
                for (const auto& tensor : layer.history)
                    result->growth.emplace_back(tensor.device(), tensor.nbytes());
        }
    }
    co_yield std::unique_ptr<Plan>(std::move(result));
}

StepSequence<std::optional<tensor::Tensor>>
ContinuousBatch::capture(std::span<const BatchRow> rows, const tensor::Tensor&, bool greedy, const Plan& candidate) {
    const auto& plan = static_cast<const GraphPlan&>(candidate);
    const auto states = active(rows);
    if (states != plan.states || greedy != plan.greedy)
        throw std::logic_error("Inkling batch graph membership changed before capture");
    if (!stream_)
        stream_ = std::make_unique<gpu::DecodeStream>();
    const auto consumer = gpu::current_stream(model_.device.index);
    auto scope = stream_->enter();
    const auto count = std::int64_t(states.size());
    if (plan.rebuild) {
        clear();
        for (std::size_t i = 0; i < states.size(); ++i)
            for (std::size_t j = 0; j < states[i]->layers.size(); ++j) {
                const auto& block = model_.visit(j);
                const auto cursor = states[i]->position();
                ensure_cache(states[i]->layers[j], model_, block, 1,
                             capacity(model_, block, cursor, 1, plan.reserves[i]), cursor);
            }
        graph_ = std::make_unique<gpu::DecodeWindow>(false, true);
        graph_->set_profile_geometry("batch_decode", count);
        graph_->prepare_pool();
        inputs_.allocate(*graph_, model_.device, count);
        graph_states_ = states;
        graph_reserves_ = plan.reserves;
        graph_greedy_ = greedy;
    }
    std::size_t next = 0;
    for (const auto& row : rows)
        if (row.eligible) {
            inputs_.set(next, row.token, row.position + states[next]->position_delta, row.position + 1);
            ++next;
        }
    inputs_.upload();
    if (!graph_->valid()) {
        gpu::GraphStateSnapshots saved;
        for (auto* state : states)
            for (auto* history : state->graph_state())
                saved.add(*history);
        if (!saved.empty()) {
            scope.reset();
            co_yield saved.request();
            scope = stream_->enter();
        }
        saved.save();
        const auto restore = [&] { saved.restore(); };
        try {
            auto recording = gpu::record_batch_forward(
                *graph_, *stream_, scope, output_,
                [&] {
                    const auto& inputs = inputs_.tensor().dense();
                    auto logits = evaluate(inputs.select(0, 0).reshape({count, 1}), inputs.select(0, 1),
                                           inputs.select(0, 2), states, plan.reserves);
                    return gpu::batch_graph_readout(std::move(logits), greedy);
                },
                restore, {}, {}, [&] { saved.clear(); }, plan.routed_upload_bytes);
            while (auto step = recording.next())
                if (step.graph)
                    co_yield *step.graph;
            graph_->retain(gpu::batch_graph_storage(states));
            ++captures_;
        } catch (...) {
            clear();
            throw;
        }
    }
    graph_->replay_to(*stream_, consumer);
    for (auto* state : states)
        state->advance(1);
    ++replays_;
    scope.reset();
    co_yield std::optional<tensor::Tensor>(output_);
}

void ContinuousBatch::release(BatchState& state) {
    auto* owner = &request(&state);
    if (std::ranges::find(graph_states_, owner) != graph_states_.end())
        clear();
    std::erase_if(verification_graphs_.cells, [&](const auto& entry) {
        return std::ranges::find(entry.second->states, owner) != entry.second->states.end();
    });
}

bool ContinuousBatch::release_verification_workspace() {
    return std::erase_if(verification_graphs_.cells, [](const auto& entry) { return entry.second->verifies_drafts; }) !=
           0;
}

void ContinuousBatch::clear() {
    graph_.reset();
    inputs_ = {};
    output_ = {};
    graph_states_.clear();
    graph_reserves_.clear();
    verification_graphs_.clear();
}

#else
StepSequence<std::unique_ptr<Batch::Plan>> ContinuousBatch::plan(std::span<const BatchRow>, bool) { co_return; }
StepSequence<std::optional<tensor::Tensor>> ContinuousBatch::capture(std::span<const BatchRow>, const tensor::Tensor&,
                                                                     bool, const Plan&) {
    co_return;
}
void ContinuousBatch::release(BatchState& state) { (void)request(&state); }
bool ContinuousBatch::release_verification_workspace() { return false; }
void ContinuousBatch::clear() {}

#endif
std::unique_ptr<Batch> Model::make_batch(const BatchConfig& config) const {
    return std::make_unique<ContinuousBatch>(*this, config);
}

Block load_block(const Model& model, const weights::Loader& loader, int physical) {
    Block block;
    const auto& config = model.config;
    const auto root = "model.block." + std::to_string(physical) + ".";
    const auto attn = root + "attention.", ffn = root + "mlp.";
    const auto type = model.metadata().layer_types.at(config.plan->first_visit(physical));
    if (type != "sliding_attention" && type != "full_attention")
        throw std::invalid_argument("unsupported Inkling attention layer");
    block.sliding = type == "sliding_attention";
    block.query_heads = config.query_heads.at(physical);
    block.kv_heads = config.kv_heads.at(physical);
    block.intermediate = config.intermediate.at(physical);
    block.top_k = config.top_k.at(physical);
    block.query = loader.group(
        {attn + "query.weight", attn + "relative.query.weight", attn + "sink_projection.weight", attn + "gate.weight"},
        4, nullptr, true);
    block.k = loader.weight(attn + "key.weight");
    block.v = loader.weight(attn + "value.weight");
    if (block.sliding) {
        block.query.push_back(block.k);
        block.query.push_back(block.v);
    }
    block.output = loader.weight(attn + "output.weight");
    block.q_norm = loader.tensor(attn + (block.sliding ? "norm.weight" : "query_input_norm.weight"));
    block.k_norm = block.sliding ? block.q_norm : loader.tensor(attn + "key_input_norm.weight");
    block.v_norm = block.sliding ? block.q_norm : loader.tensor(attn + "value_input_norm.weight");
    if (!block.sliding) {
        block.key_taps = loader.weight(attn + "key_conv_projection.weight");
        block.value_taps = loader.weight(attn + "value_conv_projection.weight");
    }
    block.ffn_norm = loader.tensor(ffn + "norm.weight");
    block.query_clip = ops::contiguous(loader.tensor(attn + "query_clip.weight"));
    block.relative_clip = ops::contiguous(loader.tensor(attn + "relative.clip.weight"));
    block.relative_bias = loader.tensor(attn + "relative.bias.weight");
    block.convolution = {ops::contiguous(loader.tensor(attn + "key_conv.weight")),
                         ops::contiguous(loader.tensor(attn + "value_conv.weight")),
                         ops::contiguous(loader.tensor(attn + "output_conv.weight")),
                         ops::contiguous(loader.tensor(ffn + "output_conv.weight"))};
    if (physical)
        block.attention_query = ops::contiguous(loader.tensor(attn + "residual_query.weight"));
    block.ffn_query = ops::contiguous(loader.tensor(ffn + "residual_query.weight"));
    if (physical >= config.loop_start && physical < config.loop_end) {
        block.loop_query = ops::contiguous(loader.tensor(root + "loop_msg_query.weight"));
        if (model.device.is_cuda())
            block.unit =
                ops::cast(ops::full(std::array{model.metadata().hidden_size}, 1, model.device), tensor::kFloat32);
        constexpr std::array names{"q", "k", "v", "ffn"};
        for (std::size_t i = 0; i < names.size(); ++i) {
            const auto control = root + "loop_" + names[i] + "_ctrl_";
            block.controllers[i] = {
                loader.weight(control + "down.weight"),
                loader.group({control + "gain.weight", control + "forget.weight"}, 2, nullptr, true)};
        }
    }
    const auto hidden = model.metadata().hidden_size, experts = model.metadata().num_experts;
    block.router = loader.weight(ffn + "router.weight");
    if (loader.has(ffn + "router.bias"))
        block.router_bias = loader.tensor(ffn + "router.bias");
#if TYLOINFER_HAS_CUDA
    block.gate_up =
        loader.routed(ffn + "experts.gate_up.weight", physical, experts, 2 * block.intermediate, hidden, "gate_up");
    block.down = loader.routed(ffn + "experts.down.weight", physical, experts, hidden, block.intermediate, "down");
#else
    block.gate_up = loader.weight(ffn + "experts.gate_up.weight");
    block.down = loader.weight(ffn + "experts.down.weight");
#endif

    return block;
}

} // namespace

void load(std::unique_ptr<CausalModel>& owner, std::shared_ptr<const ModelSource> source, std::string_view definition,
          const weights::Loader& loader, weights::LayerPlacementConfig& placement, const LoadOptions& options) {
    validate_model_source(*source);
    auto model = std::make_unique<Model>();
    model->graph = graph(*source);
    model->config = Config::from_json(definition);
    model->device = loader.placement.target;
    auto& metadata = model->config.metadata;
#if TYLOINFER_HAS_CUDA
    const auto memory = gpu::Executor::current().kv_memory();
    const auto kv = memory ? memory->policy() : memory::KvOptions{};
    model->kv_device = kv.placement == "ram" ? tensor::Device{tensor::kCPU} : model->device;
    model->kv_dtype = kv.relative_kv_int8 ? tensor::kUInt8 : tensor::kFloat16;
    model->kv_width = gpu::attention::relative_kv_width(int(metadata.head_dim), model->kv_dtype);

#else
    model->kv_device = model->device;
    model->kv_dtype = tensor::kFloat16;
    model->kv_width = metadata.head_dim;

#endif
    if (model->graph.backbone != metadata.model_type || model->graph.topology.text_layers != metadata.num_hidden_layers)
        throw std::invalid_argument("Inkling graph and config differ");
    if (model->device.is_cpu() || placement.enabled() || loader.placement.tensor.enabled() || options.expert_parallel ||
        options.gpu_layers >= 0 || !options.cpu_offload_layers.empty())
        throw std::invalid_argument("Inkling requires one GPU device");
    if (options.kv_quantization.enabled())
        throw std::invalid_argument("TurboQuant is unsupported by relative attention");
    if (options.context > metadata.max_position_embeddings)
        throw std::invalid_argument("--ctx-size exceeds the Inkling context");
    if (options.context > 0)
        metadata.max_position_embeddings = options.context;
    placement.prepare(metadata.num_hidden_layers);
    model->embed = loader.embedding("model.token_embedding.weight", loader.has("model.output.weight"));
    model->head = loader.has("model.output.weight") ? loader.weight("model.output.weight") : model->embed;
    model->embedding_norm = loader.tensor("model.token_embedding_norm.weight");
    model->output_norm = loader.tensor("model.output_norm.weight");
    model->output_query = ops::contiguous(loader.tensor("model.residual.output_query.weight"));
    for (int physical = 0; physical < model->config.plan->weight_layers(); ++physical) {
        const auto progress = loader.track_layer(physical, model->config.plan->weight_layers());
        model->weights.push_back(load_block(*model, loader, physical));
    }
#if TYLOINFER_HAS_CUDA
    if (!options.dflash2_draft_path.empty())
        model->draft =
            load_dspark(*model, model->config, model->config.padded_vocab, loader, options.dflash2_draft_path);
#else
    if (!options.dflash2_draft_path.empty())
        throw std::invalid_argument("Inkling DSpark predictor is not supported by this backend");
#endif

    owner = std::move(model);
}

} // namespace tyloi::models::inkling2
