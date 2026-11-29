#include "config.h"
#include "dspark.h"
#include "load.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/executor/kv/memory.h"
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
#include "engine/models/causal_model.h"
#include "engine/models/common/load.h"
#include "engine/models/common/mtp.h"
#include "engine/models/common/moe.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/session/snapshot.h"
#include "engine/models/source/model.h"
#include "engine/models/source/model_graph.h"
#include "engine/ops/ffn.h"
#include "engine/state/kv/view.h"
#include "engine/weights/loader.h"
#include "engine/weights/moe/ggml_bank.h"
#include "engine/weights/moe/prepare/projection.h"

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

namespace gpu = tyloi::cuda;
using ::tyloi::cuda::attention::relative_attention;
using ::tyloi::cuda::attention::relative_decode;
using ::tyloi::cuda::attention::RelativeCache;
using ::tyloi::cuda::inkling2::situ_gate_up;
using ::tyloi::cuda::inkling2::residual_depth_mix;
using ::tyloi::cuda::inkling2::normalize_loop_attention_projection;
using ::tyloi::cuda::inkling2::residual_short_convolution;
using ::tyloi::cuda::inkling2::blend_loop_message;

constexpr int max_decode_rows = std::min(gpu::attention::max_relative_cache_rows, gpu::inkling2::max_convolution_rows);

struct Controller { Tensor down; std::vector<Tensor> gain_forget; };

struct Block {
    std::vector<Tensor> query;
    Tensor k, v, output, key_taps, value_taps;
    DenseTensor q_norm, k_norm, v_norm, ffn_norm, query_clip, relative_clip, relative_bias;
    DenseTensor attention_query, ffn_query, loop_query, unit;
    std::array<DenseTensor, 4> convolution;
    std::array<Controller, 4> controllers;
    Tensor router, router_bias, gate_up, down;
    std::int64_t query_heads, kv_heads, top_k, intermediate;
    bool sliding;
};

struct Layer {
    state::KvView cache;
    std::array<Tensor, 4> history;
};

struct ConvolutionJournal {
    DenseTensor previous, input;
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

struct TargetGraph {
    gpu::DecodeWindow window{gpu::options::layer_timings()};
    gpu::BatchDecodeInputs inputs;
    VerificationOutput output;
    std::vector<std::int64_t> reserves;
    std::vector<Request*> states;
};

struct TargetGraphs {
    std::unique_ptr<gpu::DecodeStream> stream;
    std::map<std::tuple<std::int64_t, bool, bool, std::int64_t, std::int64_t>, std::unique_ptr<TargetGraph>> cells;
    void clear() { cells.clear(); }
};

struct Model;

struct Request final : State {
    explicit Request(const Model&);
    void preallocate() override;
    std::vector<std::pair<Device, std::size_t>> preallocate_growth() const override;
    std::vector<std::pair<Device, std::size_t>> growth(const Input&, const ForwardOptions&) const override;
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
    std::vector<Tensor> storage() const override;
    std::vector<Tensor*> graph_state() override;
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
    Device device, kv_device;
    ScalarType kv_dtype = kFloat16;
    int kv_width = 0;
    ModelGraph graph;
    Tensor embed, head;
    DenseTensor embedding_norm, output_norm, output_query;
    std::vector<Block> weights;
    std::unique_ptr<Mtp> draft;

    const auto& metadata() const { return config.metadata; }
    const Block& visit(std::size_t index) const { return weights.at(config.plan->physical_layer(index)); }
    Info info() const override {
        auto result = model_info(metadata());
        result.decode_graph = true;
        result.predictor_graph = draft != nullptr;
        result.batch_graph_weights = GraphWeights::native;
        if (draft && !draft->target_layers().empty())
            result.raw_row_bytes = std::size_t(metadata().hidden_size) * draft->target_layers().size() * sizeof(float);
        return result;
    }
    MfqModelCapabilities capabilities() const override {
        return {graph.architecture, true, false, false, false, false, false, supports_speculation(), "model"};
    }
    tyloi::engine::Metrics metrics() const override {
        return {{"kv_memory_supported", 1.0}, {"kv_quantization_supported", 0.0},
            {"relative_kv_int8", double(kv_dtype == kUInt8)}, {"vision_available", 0.0},
            {"mtp_available", double(supports_speculation())}};
    }
    Mtp* predictor() const noexcept override { return draft.get(); }
    bool supports_speculation() const override { return draft != nullptr; }
    std::unique_ptr<State> make_state() const override { return std::make_unique<Request>(*this); }
    StepSequence<Prepared> prepare(const std::vector<std::int64_t>&, const MfqMultimodalInput&, State&) const override {
        throw std::invalid_argument("Inkling supports text input only");
    }
    Tensor embedding(const Tensor& ids, int) const override {
        return rms_norm_cuda(ops::embedding(ids, embed).dense().contiguous(), embedding_norm, metadata().rms_norm_eps);
    }
    Tensor normalize(const Tensor& value, std::int64_t, std::int64_t) const override {
        return rms_norm_cuda(value.dense().contiguous(), output_norm, metadata().rms_norm_eps);
    }
    Tensor softcap(const Tensor& scores) const override {
        const auto cap = metadata().final_logit_softcapping;
        return cap > 0 ? ops::softcap(scores, cap) : scores;
    }
    Tensor logits(const Tensor& hidden, bool capped, LogitPrecision) const override {
        auto scores = ops::slice(ops::project(hidden, head), -1, 0, metadata().vocab_size);
        return capped ? softcap(scores) : scores;
    }
    Tensor forward(Input, State&, const ForwardOptions&) const override;
    StepSequence<Decoded> decode(Input, State&, const ForwardOptions&, const DecodeOptions&) const override;
    std::unique_ptr<Batch> make_batch(const BatchConfig&) const override;
};

std::size_t history_bytes(const Model& model, const Block& block, std::int64_t batch) {
    return std::size_t(batch) * (model.config.taps - 1) * sizeof(float) *
        2 * (model.metadata().hidden_size + block.kv_heads * model.metadata().head_dim);
}

std::int64_t capacity(const Model& model, const Block& block, std::int64_t position,
        std::int64_t tokens, std::int64_t reserve) {
    const auto context = model.metadata().max_position_embeddings;
    if (block.sliding) return std::min(context, model.config.window + tokens - 1);
    const auto end = std::min(context, std::max(position + tokens, reserve));
    constexpr std::int64_t allocation_chunk = 1024;
    return std::min(context, ((end - 1) / allocation_chunk + 1) * allocation_chunk);
}

void ensure_cache(Layer& layer, const Model& model, const Block& block, std::int64_t batch,
        std::int64_t wanted, std::int64_t position) {
    auto& cache = layer.cache;
    if (cache.defined() && cache.physical_key.size(2) >= wanted) return;
    const gpu::ResidentAllocationScope resident;
    if (cache.defined()) {
        cache = cache.ring
            ? state::resize_ring_kv(cache, wanted, position, std::min(position, model.config.window - 1))
            : state::grow_kv(cache, wanted, position);
        return;
    }
    cache = state::allocate_kv(batch, block.kv_heads, wanted, model.kv_width,
        block.sliding, model.kv_device, model.kv_dtype, {}, model.kv_device.is_cpu());
}

Request::Request(const Model& model) : model(model), layers(model.metadata().num_hidden_layers) {}

void Request::reset(std::int64_t count) {
    if (count <= 0) throw std::invalid_argument("invalid Inkling state batch");
    release_graphs();
    if (batch != count) {
        for (auto& layer : layers) layer = {};
    } else {
        for (auto& layer : layers)
            for (auto& history : layer.history)
                if (history.defined()) history.dense().zero_();
    }
    cursor = position_delta = 0;
    batch = count;
    verification.reset();
}

void Request::commit_speculative() {
    if (!verification) throw std::logic_error("Inkling verification is not active");
    verification.reset();
}

void Request::rollback_speculative(std::int64_t accepted) {
    if (!verification || accepted < 0 || accepted >= cursor - verification->start)
        throw std::invalid_argument("invalid Inkling accepted draft boundary");
    const auto kept = accepted + 1;
    const auto lengths = gpu::full({1}, kept, TensorOptions{}.device(model.device).dtype(kInt64));
    for (std::size_t i = 0; i < layers.size(); ++i)
        for (std::size_t slot = 0; slot < layers[i].history.size(); ++slot) {
            const auto& saved = verification->layers[i][slot];
            gpu::inkling2::retain_convolution_prefix(layers[i].history[slot].dense(), saved.previous, saved.input, lengths);
        }
    // Sliding backing includes every proposed row and the still-live prefix.
    cursor = verification->start + kept;
    verification.reset();
}

std::vector<std::pair<Device, std::size_t>> Request::growth(const Input& input, const ForwardOptions& options) const {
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
    if (count <= 0 || tokens <= 0 || (cursor && count != batch) || tokens > model.metadata().max_position_embeddings - cursor)
        throw std::invalid_argument("Inkling state exceeds context or differs from input");
    std::size_t bytes = 0, host = 0, stage = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        const auto& block = model.visit(i);
        const auto wanted = capacity(model, block, cursor, tokens, reserve);
        const bool missing = batch != count || !layer.cache.defined() || layer.cache.physical_key.size(2) < wanted;
        const auto kv = state::kv_bytes(count, block.kv_heads,
            missing ? wanted : layer.cache.physical_key.size(2), model.kv_width, block.sliding, model.kv_dtype);
        if (model.kv_device.is_cpu()) {
            if (missing) host += kv;
            if (tokens >= 16) stage = std::max(stage, kv);
        } else if (missing) bytes += kv;
        if (batch != count || !layer.history[0].defined()) bytes += history_bytes(model, block, count);
    }
    BatchGrowth result{{model.device, bytes + stage}};
    if (host) result.emplace_back(model.kv_device, host);
    return result;
}

std::vector<std::pair<Device, std::size_t>> Request::preallocate_growth() const {
    std::size_t bytes = 0;
    const auto context = model.metadata().max_position_embeddings;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = model.visit(i);
        bytes += state::kv_bytes(1, block.kv_heads, std::min(context, block.sliding ? model.config.window : context),
            model.kv_width, block.sliding, model.kv_dtype);
    }
    return {{model.kv_device, bytes}};
}

std::string Request::session_cache_key() const {
    return model.kv_dtype == kUInt8 ? ";relative-kv-int8-v1" : "";
}

void Request::preallocate() {
    if (cursor) throw std::logic_error("Inkling preallocation requires an idle state");
    if (!batch) reset(1);
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = model.visit(i);
        const auto context = model.metadata().max_position_embeddings;
        ensure_cache(layers[i], model, block, batch, std::min(context, block.sliding ? model.config.window : context), 0);
    }
}

std::vector<Tensor> state_storage(const std::vector<Layer>& layers) {
    std::vector<Tensor> roots;
    for (const auto& layer : layers) {
        if (layer.cache.defined()) {
            roots.push_back(layer.cache.physical_key);
            roots.push_back(layer.cache.physical_value);
        }
        for (const auto& history : layer.history)
            if (history.defined()) roots.emplace_back(history);
    }
    return roots;
}

std::vector<Tensor> Request::storage() const { return state_storage(layers); }

std::vector<Tensor*> Request::graph_state() {
    std::vector<Tensor*> inputs;
    for (auto& layer : layers)
        for (auto& history : layer.history) {
            if (!history.defined()) throw std::logic_error("Inkling decode graph requires prefilled convolution state");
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
            const auto compact = state::resize_ring_kv(cache, window, cursor, std::min(cursor, window - 1));
            saved.full_attention = capture_kv(compact, cursor, result.bytes, true);
        } else saved.full_attention = capture_kv(cache, cursor, result.bytes, true);
        saved.full_attention.destination = model.device;
        std::array<DenseTensor, 4> concatenated;
        for (std::size_t j = 0; j < concatenated.size(); ++j) concatenated[j] = layer.history[j].dense();
        saved.convolution = gpu::cat(concatenated, -1).to(Device{kCPU});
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
                    saved.convolution.size(2) != width || saved.convolution.scalar_type() != kFloat32)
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
        const auto current = std::find_if(result.begin(), result.end(), [device](const auto& item) {
            return item.first == device;
        });
        if (current == result.end()) result.emplace_back(device, convolutions);
        else current->second += convolutions;
        return result;
    }

    void stage() override {
        const gpu::ResidentAllocationScope resident;
        const auto& blocks = std::get<std::vector<HybridBlockSessionState>>(saved_.payload);
        for (std::size_t i = 0; i < next_.size(); ++i) {
            const auto& model = request_.model;
            auto& next = next_[i];
            const auto& snapshot = blocks[i].full_attention;
            stage_kv(next.cache, snapshot, model.kv_width, model.kv_dtype, {}, model.kv_device.is_cpu());
            const auto widths = history_widths(model, model.visit(i));
            std::int64_t offset = 0;
            for (std::size_t j = 0; j < widths.size(); ++j) {
                next.history[j] = blocks[i].convolution.dense().narrow(2, offset, widths[j]).contiguous().to(model.device);
                offset += widths[j];
            }
        }
    }

    std::vector<Tensor> storage() const override { return state_storage(next_); }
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
    if (predictor_model) throw std::invalid_argument("Inkling session predictor is unavailable");
    return std::make_unique<SessionRestore>(*this, saved);
}

tyloi::engine::Metrics Request::metrics() const {
    std::size_t bytes = 0;
    for (const auto& layer : layers)
        if (layer.cache.defined())
            bytes += layer.cache.physical_key.dense().nbytes() + layer.cache.physical_value.dense().nbytes();
    return {{"kv_cache_bytes", double(bytes)}, {"kv_cache_contexts", double(cursor > 0)},
        {"relative_kv_ram_bytes", model.kv_device.is_cpu() ? double(bytes) : 0.0}};
}

DenseTensor convolve(std::span<Layer* const> layers, const Block& block, DenseTensor input, int slot,
        const DenseTensor& dynamic = {}, std::span<LayerJournal* const> journals = {}) {
    input = input.to(kFloat32).contiguous();
    const auto states = layers.size() == 1 ? input.size(0) : 1;
    std::array<DenseTensor*, max_decode_rows> histories{};
    for (std::size_t i = 0; i < layers.size(); ++i) {
        auto& history = layers[i]->history[slot];
        if (!history.defined()) {
            const gpu::ResidentAllocationScope resident;
            history = gpu::zeros({states, block.convolution[slot].size(1) - 1, input.size(2)}, input.options());
        }
        histories[i] = &history.dense();
        if (!journals.empty())
            (*journals[i])[slot].input = layers.size() == 1 ? input : input.narrow(0, i, 1).contiguous();
    }
    if (layers.size() == 1) {
        return residual_short_convolution(*histories.front(), input, block.convolution[slot], dynamic);
    }
    return residual_short_convolution(std::span<DenseTensor* const>{histories.data(), layers.size()},
        input, block.convolution[slot], dynamic);
}

DenseTensor clip_norm(DenseTensor input, const DenseTensor& weights, float limit) {
    if (auto result = normalize_loop_attention_projection(input, weights, limit, true); result.defined())
        return result;
    if (weights.defined()) input = input * weights;
    const auto norm = gpu::sqrt(gpu::sum(input * input, -1, true)) + 1e-6;
    return input * gpu::clamp_max(limit / norm, 1.0);
}

template<class Staged>
DenseTensor attention(std::span<Layer* const> layers, std::span<const std::int64_t> cursors, const Model& model, const Block& block,
        const std::array<DenseTensor, 3>& inputs, bool repeated, const DenseTensor& positions,
        const DenseTensor& cache_positions, const DenseTensor& lengths, std::span<const std::int64_t> reserves,
        std::span<LayerJournal* const> journals, Staged&& take_staged) {
    const auto [batch, tokens, width] = std::array{inputs[0].size(0), inputs[0].size(1), model.metadata().head_dim};
    const auto epsilon = model.metadata().rms_norm_eps;
    const auto same = block.sliding && !repeated;
    const auto project_normalized = [&](const DenseTensor& input, const DenseTensor& norm, std::span<const Tensor> weights) {
        const auto source = input.contiguous();
        Tensor normalized;
        const auto fused = ops::project_group_rms(source, norm, weights, epsilon, 0.0, normalized);
        if (fused.empty())
            return gpu::ops::project_group(rms_norm_cuda(source, norm, epsilon), weights);
        std::vector<DenseTensor> result;
        result.reserve(fused.size());
        for (const auto& output : fused) result.push_back(output.dense());
        return result;
    };
    const auto projection = project_normalized(inputs[0], block.q_norm, std::span{block.query}.first(same ? 6 : 4));
    auto query = projection[0].to(kFloat32).reshape({batch, tokens, block.query_heads, width}).contiguous();
    auto relative = projection[1].to(kFloat32).reshape({batch, tokens, block.query_heads, model.config.relative_dim}).contiguous();
    const auto projected_cache = [&](int slot, const DenseTensor& input, const DenseTensor& norm,
            const Tensor& weight, const Tensor& taps) {
        if (same) return convolve(layers, block, projection[4 + slot], slot, {}, journals);
        const std::array group{weight, taps};
        const auto outputs = project_normalized(input, norm, std::span{group}.first(block.sliding ? 1 : 2));
        const auto dynamic = block.sliding ? DenseTensor{} : outputs[1].to(kFloat32).reshape(
            {batch, tokens, block.kv_heads, model.config.taps}).contiguous();
        return convolve(layers, block, outputs[0], slot, dynamic, journals);
    };
    auto key = projected_cache(0, inputs[1], block.k_norm, block.k, block.key_taps)
        .reshape({batch, tokens, block.kv_heads, width});
    auto value = projected_cache(1, inputs[2], block.v_norm, block.v, block.value_taps)
        .reshape({batch, tokens, block.kv_heads, width});
    const bool scaled = !block.sliding && model.config.log_scale_alpha > 0;
    using Norm = gpu::attention::ProjectionNormalization;
    const std::array norms{Norm{query, block.query_clip, model.config.qk_clip, true, true, scaled},
        Norm{key, {}, model.config.qk_clip, true, true, false},
        Norm{value, {}, float(epsilon), false, true, false},
        Norm{relative, block.relative_clip, model.config.relative_clip, true, false, scaled}};
    auto normalized = gpu::attention::normalize_attention_projections(norms, positions,
        float(model.config.log_scale_floor), model.config.log_scale_alpha);
    if (!normalized[0].defined()) {
        query = clip_norm(query, block.query_clip, model.config.qk_clip);
        key = clip_norm(key, {}, model.config.qk_clip);
        value = normalize_loop_attention_projection(value, {}, float(epsilon), false);
        relative = clip_norm(relative, block.relative_clip, model.config.relative_clip);
        if (scaled) {
            auto scale = 1.0 + gpu::log(gpu::clamp_min((positions.to(kFloat32) + 1.0) / model.config.log_scale_floor, 1.0)) *
                model.config.log_scale_alpha;
            scale = scale.reshape({positions.numel() / tokens, tokens, 1, 1});
            query = query * scale;
            relative = relative * scale;
        }
        normalized = {query.to(kFloat16).transpose(1, 2).contiguous(),
            key.transpose(1, 2).to(kFloat16).contiguous(), value.transpose(1, 2).to(kFloat16).contiguous(), relative};
    }
    const auto& [half_q, half_k, half_v, rel] = normalized;
    const auto bias = gpu::matmul(rel, block.relative_bias.transpose(0, 1)).transpose(1, 2);
    const auto sinks = projection[2].to(kFloat32).transpose(1, 2).contiguous();
    const auto prepare = [&](std::size_t row, std::int64_t count) {
        const auto cursor = cursors[row];
        const auto reserve = reserves[row];
        auto& layer = *layers[row];
        ensure_cache(layer, model, block, count, capacity(model, block, cursor, tokens, reserve), cursor);
        const auto& k = layer.cache.physical_key.dense(), &v = layer.cache.physical_value.dense();
        const auto window = std::min(k.size(2), block.sliding ? model.config.window : std::max(cursor + tokens, reserve));
        if (window <= 0 || window > std::numeric_limits<int>::max())
            throw std::invalid_argument("Inkling attention window exceeds the kernel range");
        return RelativeCache{k, v, int(window)};
    };
    const auto staged = take_staged();
    DenseTensor attended;
    if (layers.size() == 1 && staged.empty()) {
        auto cache = prepare(0, batch);
        if (model.kv_dtype == kFloat16 && model.kv_device.is_cuda())
            gpu::ops::append_kv(layers.front()->cache, half_k, half_v, cache_positions, cursors.front(), false);
        else gpu::attention::append_relative_kv(half_k, half_v, lengths, cache);
        attended = relative_attention(half_q, cache.key, cache.value, lengths, bias, sinks, cache.window);
    } else {
        std::array<RelativeCache, max_decode_rows> caches, backing;
        for (std::size_t i = 0; i < layers.size(); ++i) {
            caches[i] = prepare(i, 1);
            if (!staged.empty()) backing[i] = {staged[2*i], staged[2*i+1], caches[i].window};
        }
        attended = relative_decode(half_q, half_k, half_v, lengths, bias, sinks,
            std::span<const RelativeCache>{caches.data(), layers.size()},
            std::span<const RelativeCache>{backing.data(), staged.empty() ? 0 : layers.size()});
    }
    auto gated = gpu::attention::apply_attention_gate(attended, projection[3]);
    if (!gated.defined()) {
        attended = attended.transpose(1, 2).reshape({batch, tokens, block.query_heads * width}).contiguous();
        gated = attended * gpu::sigmoid(projection[3]);
    }
    return convolve(layers, block, gpu::ops::project(gated, block.output), 2, {}, journals);
}

bool resident_experts(const Block& block) {
    const auto* gate = block.gate_up.representation<GgmlExpertBank>();
    const auto* down = block.down.representation<GgmlExpertBank>();
    return gate && down && gate->resident_addresses.defined() && down->resident_addresses.defined();
}

DenseTensor mixture(const Model& model, const Block& block, const DenseTensor& input,
        std::int64_t route_visit, std::int64_t route_visits, RouteRows span,
        std::span<Layer* const> layers, std::span<LayerJournal* const> journals, const DenseTensor& residual) {
    const auto flat = input.reshape({-1, input.size(-1)}).contiguous();
    const auto logits = gpu::ops::project(flat, block.router);
    ops::MoeRouting policy;
    policy.activation = ops::RouterActivation::sigmoid;
    policy.normalize = true;
    policy.scale = model.config.routed_scale;
    const auto selected = ops::topk(logits, block.top_k, policy, block.router_bias);
    const auto finish = [&](const DenseTensor& values) {
        if (input.size(1) == 1 && journals.empty() && std::all_of(layers.begin(), layers.end(),
                [](const auto* layer) { return layer->history[3].defined(); })) {
            std::array<DenseTensor*, max_decode_rows> histories{};
            for (std::size_t i = 0; i < layers.size(); ++i) histories[i] = &layers[i]->history[3].dense();
            auto fused = gpu::inkling2::routed_short_convolution_step(
                {histories.data(), layers.size()}, values, selected.weights.dense(), block.convolution[3], residual);
            if (fused.defined()) return fused;
        }
        const auto reduced = ops::weighted_reduce(values, selected.weights).dense().reshape(input.sizes());
        return residual + convolve(layers, block, reduced, 3, {}, journals);
    };
    const auto activate = [&](const DenseTensor& projected) {
        return situ_gate_up(projected.contiguous(), model.config.situ_beta, model.config.situ_linear_beta);
    };
    auto pairs = ops::routed_graph_pairs({&block.gate_up, 1}, block.down, selected.ids.dense(), flat,
        [&](const DenseTensor& gate_up, const DenseTensor&) { return activate(gate_up); },
        static_cast<int>(span.offset), static_cast<int>(span.total ? span.total : flat.size(0)), route_visit, route_visits,
        {model.config.situ_beta, model.config.situ_linear_beta});
    if (pairs.defined()) return finish(pairs);
    const auto* gate = block.gate_up.representation<GgmlExpertBank>();
    const auto* down = block.down.representation<GgmlExpertBank>();
    const auto direct = flat.size(0) <= max_decode_rows && resident_experts(block);
    auto rows = weights::group_expert_rows(selected.ids.dense(), model.metadata().num_experts, direct);
    pairs = ops::routed_prefill_pairs(block.gate_up, block.down, rows, flat, activate);
    if (!pairs.defined()) {
        auto project = gpu::Executor::current().projector(gpu::Executor::current_ffn());
        auto hidden = activate(project.run(block.gate_up, flat, rows));
        pairs = project.run(block.down, std::move(hidden), rows).contiguous();
    }
    if (gate && down && rows.host_ids.defined()) {
        const std::array<const GgmlExpertBank*, 2> banks{gate, down};
        weights::observe_ggml_routes(banks, rows.host_ids, static_cast<int>(span.offset),
            static_cast<int>(span.total ? span.total : flat.size(0)), false,
            route_visit, route_visits);
    }
    return finish(pairs);
}

DenseTensor forward_layers(const Model& model, DenseTensor hidden, std::span<Request* const> requests,
    const DenseTensor& positions, const DenseTensor& cache_positions, const DenseTensor& lengths,
    std::span<const std::int64_t> reserves, TargetTaps* taps = nullptr,
    std::span<Verification> journals = {}, RouteRows routes = {});

std::vector<Verification> snapshot_convolutions(std::span<Request* const> states) {
    std::vector<Verification> result;
    result.reserve(states.size());
    gpu::RecurrentCopyBatch copies;
    for (const auto* state : states) {
        auto& snapshot = result.emplace_back(Verification{state->cursor, std::vector<LayerJournal>(state->layers.size())});
        for (std::size_t i = 0; i < state->layers.size(); ++i)
            for (std::size_t slot = 0; slot < snapshot.layers[i].size(); ++slot) {
                const auto& history = state->layers[i].history[slot].dense();
                auto& saved = snapshot.layers[i][slot].previous;
                saved = gpu::empty_like(history);
                gpu::copy_recurrent_state(saved, history);
            }
    }
    copies.flush();
    return result;
}

VerificationOutput evaluate_target(const Model& model, std::span<Request* const> states, DenseTensor hidden,
        const DenseTensor& positions, const DenseTensor& cache_positions, const DenseTensor& lengths,
        std::span<const std::int64_t> reserves, bool keep_raw, bool verify, RouteRows routes = {}) {
    const auto batch = hidden.size(0), tokens = hidden.size(1);
    auto journals = verify ? snapshot_convolutions(states) : std::vector<Verification>{};
    TargetTaps taps(keep_raw && model.draft ? model.draft->target_layers() : std::span<const std::int64_t>{}, 1, model.device);
    hidden = forward_layers(model, std::move(hidden), states, positions, cache_positions, lengths, reserves,
        taps ? &taps : nullptr, journals, routes);
    auto normalized = model.normalize(hidden, batch, tokens);
    Tensor raw;
    if (keep_raw) {
        taps.capture(model.metadata().num_hidden_layers, normalized);
        raw = taps.finish(hidden);
    }
    return {{.hidden = std::move(normalized), .raw = std::move(raw)}, std::move(journals)};
}

Tensor Model::forward(Input input, State& state, const ForwardOptions& options) const {
    auto* request = dynamic_cast<Request*>(&state);
    if (!request || &request->model != this) throw std::invalid_argument("Inkling state belongs to another model");
    const auto [batch, tokens] = input.shape();
    const auto cursor = request->cursor;
    const auto graph_input = input.cache_positions && input.lengths && input.kv_length > 0 && !input.advance;
    if ((input.confirmed && (!draft || input.confirmed != 1 || !cursor || batch != 1 || tokens <= 1 || input.positions)) ||
            request->verification || input.suffix || ((input.cache_positions || input.lengths) && !graph_input) || input.image_mask ||
            input.bidirectional_prefix || (cursor && request->batch != batch) ||
            tokens > metadata().max_position_embeddings - cursor)
        throw std::invalid_argument("unsupported Inkling forward geometry");
    if (!cursor) request->reset(batch);
    auto hidden = (input.embeddings ? input.embeddings : embedding(
        ops::reshape(ops::copy(input.ids, device), {batch, tokens}), device.index)).dense().to(kFloat32).contiguous();
    if (hidden.size(-1) != metadata().hidden_size)
        throw std::invalid_argument("invalid Inkling input width");
    const auto positions = input.positions ? input.positions.dense().to(device, kInt64).reshape({tokens}) :
        gpu::arange(cursor + request->position_delta, cursor + request->position_delta + tokens,
            TensorOptions{}.device(device).dtype(kInt64));
    const auto position_options = TensorOptions{}.device(device).dtype(kInt64);
    const auto cache_positions = graph_input ? input.cache_positions.dense()
        : gpu::arange(cursor, cursor + tokens, position_options);
    const auto lengths = graph_input ? input.lengths.dense() : gpu::full({batch}, cursor + tokens, position_options);
    const auto reserve = std::max(options.kv_capacity, input.kv_length);
    if (graph_input && (!input.positions || batch != 1 || tokens != 1 || cache_positions.numel() != 1 ||
                        lengths.numel() != 1))
        throw std::invalid_argument("invalid Inkling decode graph inputs");
    auto output = evaluate_target(*this, std::span{&request, std::size_t{1}}, std::move(hidden), positions,
        cache_positions, lengths, std::span{&reserve, std::size_t{1}}, input.raw_hidden != nullptr, input.confirmed != 0);
    if (input.raw_hidden) *input.raw_hidden = std::move(output.decoded.raw);
    if (input.confirmed) request->verification = std::move(output.journals.front());
    if (!input.positions || input.advance) request->advance(tokens);
    return std::move(output.decoded.hidden);
}

std::vector<Tensor> batch_storage(std::span<Request* const> states);

StepSequence<Decoded> capture_target(const Model& model, TargetGraphs& owner, std::vector<Request*> states,
        Tensor host, std::span<const std::int64_t> requested_reserve, bool raw, bool project_logits, RouteRows routes) {
    const auto device = model.device;
    const auto batch = host.size(0), width = host.size(1), rows = batch * width;
    const bool verify = width > 1;
    std::vector<std::int64_t> reserves;
    const auto full = std::ranges::find_if(model.weights, [](const Block& block) { return !block.sliding; });
    reserves.reserve(states.size());
    for (std::size_t lane = 0; lane < states.size(); ++lane)
        reserves.push_back(full == model.weights.end() ? 0 :
            capacity(model, *full, states[lane]->cursor, width, requested_reserve[lane]));
    const auto key = std::tuple{rows, raw, project_logits, routes.offset, routes.total};
    const auto found = owner.cells.find(key);
    const bool rebuild = found == owner.cells.end() || found->second->reserves != reserves ||
        found->second->states != states || !found->second->window.matches(batch_storage(states));
    if (rebuild) {
        gpu::RoutedGraphRequirements experts;
        for (std::size_t i = 0; i < states.front()->layers.size(); ++i) {
            const auto& block = model.visit(i);
            if (!gpu::routed_graph_requirements({&block.gate_up, 1}, block.down, device, rows, block.top_k, 1, &experts))
                co_return;
        }
        co_yield GraphPhase::ready;
        auto growth = gpu::DecodeWindow::fixed_growth(device, gpu::options::layer_timings(), false, 0);
        const auto input_bytes = 3 * std::size_t(rows) * sizeof(std::int64_t);
        growth.emplace_back(device, input_bytes);
        growth.emplace_back(Device{kCPU}, input_bytes);
        growth.insert(growth.end(), experts.tables.begin(), experts.tables.end());
        growth.emplace_back(device, experts.peak_images);
        growth.emplace_back(Device{kCPU}, experts.peak_images);
        for (std::size_t lane = 0; lane < states.size(); ++lane) {
            Input input{.ids = ops::slice(host, 0, lane, lane + 1), .confirmed = verify ? 1 : 0};
            auto backing = states[lane]->growth(input, ForwardOptions{.kv_capacity = reserves[lane]});
            growth.insert(growth.end(), backing.begin(), backing.end());
            for (const auto& block : states[lane]->layers)
                for (const auto& history : block.history)
                    growth.emplace_back(history.device(), history.nbytes());
        }
        co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
    }

    if (!owner.stream) owner.stream = std::make_unique<gpu::DecodeStream>();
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
            return !item.second->window.matches(batch_storage(item.second->states));
        });
        auto cell = std::make_unique<TargetGraph>();
        cell->reserves = reserves;
        cell->states = states;
        cell->window.set_profile_geometry(verify ? (batch > 1 ? "batch_verify" : "inkling_verify") : "inkling_decode", int(rows));
        if (!owner.cells.empty()) cell->window.share_pool(owner.cells.begin()->second->window);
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
        const auto saved = snapshot_convolutions(states);
        const auto restore = [&] {
            gpu::RecurrentCopyBatch copies;
            for (std::size_t lane = 0; lane < states.size(); ++lane)
                for (std::size_t i = 0; i < saved[lane].layers.size(); ++i)
                    for (std::size_t slot = 0; slot < saved[lane].layers[i].size(); ++slot)
                        gpu::copy_recurrent_state(states[lane]->layers[i].history[slot].dense(),
                            saved[lane].layers[i][slot].previous);
            copies.flush();
        };
        auto record = gpu::record_batch_forward(cell.window, stream, scope, cell.output, [&] {
            const auto& data = cell.inputs.tensor().dense();
            const auto lengths = data.select(0, 2).reshape({batch, width});
            auto hidden = model.embedding(data.select(0, 0).reshape({batch, width}), device.index).dense().to(kFloat32);
            auto result = evaluate_target(model, states, std::move(hidden), data.select(0, 1),
                data.select(0, 2) - 1.0, lengths.select(1, width - 1).contiguous(), reserves, raw, verify, routes);
            if (project_logits)
                result.decoded.logits = model.logits(result.decoded.hidden, true, LogitPrecision::model);
            return result;
        }, restore);
        while (auto step = record.next()) if (step.graph) co_yield *step.graph;
        cell.window.retain(batch_storage(states));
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
    if (!request || &request->model != this || !decode.enabled || !mfq_cuda_graph_capture_supported() ||
            !input.ids || !input.ids.is_cuda() || input.positions || input.cache_positions || input.lengths ||
            input.embeddings || input.image_mask || input.bidirectional_prefix || input.suffix || options.trace ||
            request->cursor <= 0 || request->verification)
        co_return;
    const auto [batch, width] = input.shape();
    if (batch != 1 || request->batch != 1 || width > metadata().max_position_embeddings - request->cursor ||
            (input.confirmed == 1 ? !draft || width < 2 || width > draft->maximum_draft_depth() + 1
                                  : input.confirmed || width != 1))
        co_return;
    const auto host = ops::contiguous(ops::cast(input.host_ids ? input.host_ids : ops::copy(input.ids, Device{kCPU}), kInt64));
    const auto reserve = std::max(options.kv_capacity, decode.reserve_until);
    auto capture = capture_target(*this, request->target_graphs, {request}, ops::reshape(host, {batch, width}),
        std::span{&reserve, std::size_t{1}}, input.raw_hidden != nullptr, false, {});
    while (auto step = capture.next()) {
        if (step.graph) co_yield *step.graph;
        else if (step.value) co_yield std::move(*step.value);
    }
}

DenseTensor forward_layers(const Model& model, DenseTensor hidden, std::span<Request* const> requests,
        const DenseTensor& positions, const DenseTensor& cache_positions, const DenseTensor& lengths,
        std::span<const std::int64_t> reserves, TargetTaps* taps, std::span<Verification> verification, RouteRows routes) {
    const auto& config = model.config;
    const auto loop_width = config.loop_end - config.loop_start;
    const auto loop_visits = 1 + (config.plan->execution_layers() - config.plan->weight_layers()) / loop_width;
    std::array<std::int64_t, max_decode_rows> cursors{};
    for (std::size_t i = 0; i < requests.size(); ++i) cursors[i] = requests[i]->cursor;
    std::array<Layer*, max_decode_rows> layer_store{};
    std::array<LayerJournal*, max_decode_rows> journal_store{};
    const auto layers = std::span<Layer*>{layer_store.data(), requests.size()};
    const auto mix = [](const std::vector<DenseTensor>& history, const DenseTensor& value, const DenseTensor& queries) {
        const auto width = value.size(-1), heads = queries.numel() / width;
        return residual_depth_mix(history, value, queries.reshape({heads, width}), 1e-6f)
            .reshape({value.size(0), value.size(1), heads, width});
    };
    const auto visits = requests.front()->layers.size();
    const auto tokens = hidden.size(1);
    std::optional<gpu::ops::KvReadAhead> read_ahead;
    if (model.kv_device.is_cpu() && hidden.size(0) == std::int64_t(requests.size()) && gpu::DecodeWindow::recording()) {
        std::size_t slot_bytes = 0;
        for (std::size_t visit = 0; visit < visits; ++visit) {
            const auto& block = model.visit(visit);
            std::size_t stage = 0;
            for (std::size_t row = 0; row < requests.size(); ++row) {
                const auto& cache = requests[row]->layers[visit].cache;
                const auto rows = std::max(cache.defined() ? cache.physical_key.size(2) : 0,
                    capacity(model, block, cursors[row], tokens, reserves[row]));
                const auto plane = state::kv_bytes(1, block.kv_heads, rows, model.kv_width, block.sliding, model.kv_dtype) / 2;
                stage += 2 * ((plane + 15) & ~std::size_t{15});
            }
            slot_bytes = std::max(slot_bytes, stage);
        }
        read_ahead.emplace(model.device, slot_bytes);
        if (!*read_ahead) read_ahead.reset();
    }
    const auto stage = [&](std::size_t visit) {
        std::array<DenseTensor, 2 * max_decode_rows> incoming;
        const auto& block = model.visit(visit);
        for (std::size_t row = 0; row < requests.size(); ++row) {
            auto& layer = requests[row]->layers[visit];
            ensure_cache(layer, model, block, 1, capacity(model, block, cursors[row], tokens, reserves[row]), cursors[row]);
            incoming[2*row] = layer.cache.physical_key.dense();
            incoming[2*row+1] = layer.cache.physical_value.dense();
        }
        read_ahead->submit(std::span<const DenseTensor>{incoming.data(), 2 * requests.size()});
    };
    if (read_ahead) stage(0);

    std::vector<DenseTensor> depth, prelude_depth, previous_depth;
    DenseTensor prelude, previous_output;
    for (std::size_t i = 0; i < visits; ++i) {
        const auto& block = model.visit(i);
        for (std::size_t row = 0; row < layers.size(); ++row) layers[row] = &requests[row]->layers[i];
        const auto physical = config.plan->physical_layer(i);
        const auto first_visit = config.plan->first_visit(physical);
        const auto repeated = i != std::size_t(first_visit);
        if (i == std::size_t(config.loop_start)) {
            prelude = hidden;
            prelude_depth = depth;
        }
        if (repeated && physical == config.loop_start) {
            if (depth.size() <= prelude_depth.size()) throw std::logic_error("Inkling loop residual state is incomplete");
            previous_depth.assign(depth.begin() + prelude_depth.size() + 1, depth.end());
            previous_output = hidden;
            hidden = prelude;
            depth = prelude_depth;
        }
        const auto messages = repeated ? mix(previous_depth, previous_output, block.loop_query) : DenseTensor{};
        const auto mix_rows = block.attention_query.defined() ? mix(depth, hidden, block.attention_query) : hidden.unsqueeze(2);
        const auto control = [&](DenseTensor current, int branch) {
            if (!repeated) return current;
            const auto message = messages.select(2, branch);
            const auto joined = rms_norm_concat_pair_cuda(current, message, block.unit, 1e-6);
            const auto& controller = block.controllers[branch];
            const auto projection = gpu::ops::project_group(gpu::ops::project(joined, controller.down), controller.gain_forget);
            return blend_loop_message(current, message, projection[0].to(kFloat32), projection[1].to(kFloat32));
        };
        std::array<DenseTensor, 3> inputs;
        for (int row = 0; row < 3; ++row)
            inputs[row] = mix_rows.select(2, block.sliding || !block.attention_query.defined() ? 0 : row);
        const auto pick_control = [&](const DenseTensor& current, const DenseTensor& message, int branch) {
            const auto& weights = block.controllers[branch];
            return gpu::projection::LowRankBlend{current, message, weights.down,
                weights.gain_forget[0], weights.gain_forget[1]};
        };
        if (repeated) {
            const std::array messages_by_branch{messages.select(2, 0), messages.select(2, 1), messages.select(2, 2)};
            const std::array controls{pick_control(inputs[0], messages_by_branch[0], 0),
                pick_control(inputs[1], messages_by_branch[1], 1), pick_control(inputs[2], messages_by_branch[2], 2)};
            const auto blended = gpu::projection::grouped_low_rank_blend(controls, 1e-6f);
            for (int row = 0; row < 3; ++row)
                inputs[row] = blended.defined() ? blended.select(0, row) : control(inputs[row], row);
        }
        for (std::size_t row = 0; row < verification.size(); ++row) journal_store[row] = &verification[row].layers[i];
        const std::span<LayerJournal* const> journals{journal_store.data(), verification.size()};
        const auto staged = [&] {
            if (!read_ahead) return std::vector<DenseTensor>{};
            auto ready = read_ahead->take(int(i));
            if (i + 1 < visits) stage(i + 1);
            return ready;
        };
        auto current = attention(std::span<Layer* const>{layers.data(), layers.size()},
            std::span<const std::int64_t>{cursors.data(), layers.size()}, model, block, inputs,
            repeated, positions, cache_positions, lengths, reserves, journals, staged);
        if (physical % config.residual_block == 0) depth.push_back(hidden);
        else current = current + hidden;
        auto ffn = mix(depth, current, block.ffn_query).squeeze(2);
        if (repeated) {
            const auto message = messages.select(2, 3);
            const std::array controls{pick_control(ffn, message, 3)};
            const auto blended = gpu::projection::grouped_low_rank_blend(controls, 1e-6f);
            ffn = blended.defined() ? blended.select(0, 0) : control(ffn, 3);
        }
        auto normalized = rms_norm_cuda(ffn.contiguous(), block.ffn_norm, model.metadata().rms_norm_eps);
        const auto in_loop = physical >= config.loop_start && physical < config.loop_end;
        const auto route_visit = in_loop ? (static_cast<std::int64_t>(i) - first_visit) / loop_width : 0;
        hidden = mixture(model, block, normalized, route_visit, in_loop ? loop_visits : 1, routes,
            layers, journals, current);
        if (taps && i + 1 < requests.front()->layers.size()) taps->capture(i + 1, hidden);
    }
    return mix(depth, hidden, model.output_query).squeeze(2);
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
    StepSequence<std::vector<Decoded>> prefill(std::vector<BatchState*> states, std::vector<Tensor> ids) override;
    StepSequence<std::vector<Decoded>> verify(std::vector<BatchState*> states, std::vector<Tensor> ids,
        std::span<const VerificationRow> verification) override;
    BatchGrowth activate_growth(const BatchState&) const override;
    void activate(BatchState&) override;
    Tensor decode(std::span<const BatchRow>, Tensor ids, const Tensor&) override;
    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow>, bool) override;
    StepSequence<std::optional<Tensor>> capture(std::span<const BatchRow>, const Tensor&, bool, const Plan&) override;
    void release(BatchState& state) override;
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
        bool greedy = false;
    };

    struct Row final : BatchState {
        explicit Row(const ContinuousBatch& owner) : state(owner.model_), owner(owner) {}
        State* target() noexcept override { return &state; }
        std::int64_t position() const override { return state.position(); }
        std::vector<Tensor> storage() const override { return state.storage(); }
        std::size_t resident_bytes() const override {
            std::vector<std::shared_ptr<TensorStorage>> handles;
            for (const auto& tensor : storage()) {
                auto more = tensor.backings();
                handles.insert(handles.end(), more.begin(), more.end());
            }
            return backing_bytes(handles);
        }
        BatchGrowth initial_growth_bytes() const override {
            return owner.config_.preallocate ? state.preallocate_growth() : BatchGrowth{};
        }
        void initialize() override {
            state.reset(1);
            if (owner.config_.preallocate) state.preallocate();
        }
        BatchGrowth prefill_growth_bytes(std::int64_t tokens) const override {
            return state.growth_rows(1, tokens, owner.config_.forward.kv_capacity);
        }

        Request state;
        const ContinuousBatch& owner;
    };

    Request& request(BatchState* state) const {
        auto* candidate = dynamic_cast<Row*>(state);
        if (!candidate || &candidate->owner != this) throw std::invalid_argument("Inkling request belongs to another batch");
        return candidate->state;
    }
    std::vector<Request*> active(std::span<const BatchRow> rows) const;
    Tensor evaluate(Tensor ids, const DenseTensor& positions, const DenseTensor& lengths,
        const std::vector<Request*>& states, std::span<const std::int64_t> reserves) const;

    const Model& model_;
    BatchConfig config_;
    std::unique_ptr<gpu::DecodeStream> stream_;
    std::unique_ptr<gpu::DecodeWindow> graph_;
    gpu::BatchDecodeInputs inputs_;
    Tensor output_;
    std::vector<Request*> graph_states_;
    std::vector<std::int64_t> graph_reserves_;
    TargetGraphs verification_graphs_;
    std::uint64_t captures_ = 0, replays_ = 0;
    std::uint64_t verification_replays_ = 0, joint_verification_replays_ = 0, verification_rows_ = 0;
    bool graph_greedy_ = false;
};

std::unique_ptr<BatchState> ContinuousBatch::make_state(std::int64_t tokens) {
    if (tokens <= 0 || tokens > model_.metadata().max_position_embeddings)
        throw std::invalid_argument("invalid Inkling prompt length");
    return std::make_unique<Row>(*this);
}

StepSequence<std::vector<Decoded>> ContinuousBatch::prefill(std::vector<BatchState*> states, std::vector<Tensor> ids) {
    if (states.empty() || states.size() != ids.size()) throw std::invalid_argument("invalid Inkling batch prompt");
    std::vector<Decoded> result;
    result.reserve(states.size());
    for (std::size_t i = 0; i < states.size(); ++i) {
        auto& row = request(states[i]);
        Tensor raw;
        Input input;
        input.ids = std::move(ids[i]);
        if (row.predictor) input.raw_hidden = &raw;
        auto hidden = model_.forward(std::move(input), row, config_.forward);
        result.push_back({.hidden = ops::slice(hidden, 1, hidden.size(1) - 1, hidden.size(1)), .raw = std::move(raw)});
    }
    co_yield std::move(result);
}

StepSequence<std::vector<Decoded>> ContinuousBatch::verify(std::vector<BatchState*> rows,
        std::vector<Tensor> ids, std::span<const VerificationRow> verification) {
    if (!model_.draft || rows.empty() || rows.size() > max_decode_rows ||
            rows.size() != ids.size() || rows.size() != verification.size())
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
        auto end = first + 1;
        while (end < rows.size() && std::int64_t(verification[end].tokens.size()) == width) ++end;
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
        const auto host = ops::reshape(ops::tensor(values, Device{kCPU}), {batch, width});
        const RouteRows routes{offset, total};
        std::vector<std::int64_t> reserves(states.size(), config_.forward.kv_capacity);
        for (std::size_t i = 0; i < states.size(); ++i) {
            const auto& state = *states[i];
            const auto remaining = verification[first + i].remaining;
            reserves[i] = std::max(reserves[i], state.cursor +
                std::min(remaining, model_.metadata().max_position_embeddings - state.cursor));
        }
        Decoded decoded;
        if (config_.graph && mfq_cuda_graph_capture_supported()) {
            auto capture = capture_target(model_, verification_graphs_, states, host, reserves, true, true, routes);
            while (auto step = capture.next()) {
                if (step.graph) co_yield *step.graph;
                else if (step.value) decoded = std::move(*step.value);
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
        if (!decoded.hidden) {
            values.clear();
            values.reserve(2 * count + batch);
            for (const auto* state : states)
                for (std::int64_t t = 0; t < width; ++t) values.push_back(state->cursor + state->position_delta + t);
            for (const auto* state : states)
                for (std::int64_t t = 0; t < width; ++t) values.push_back(state->cursor + t);
            for (const auto* state : states) values.push_back(state->cursor + width);
            const auto positions = ops::copy(ops::tensor(values, Device{kCPU}), model_.device).dense();
            auto embedded = model_.embedding(ops::copy(host, model_.device), model_.device.index).dense().to(kFloat32);
            auto eval = evaluate_target(model_, states, std::move(embedded), positions.narrow(0, 0, count),
                positions.narrow(0, count, count), positions.narrow(0, 2 * count, batch), reserves, true, width > 1, routes);
            decoded = std::move(eval.decoded);
            decoded.logits = model_.logits(decoded.hidden, true, LogitPrecision::model);
            for (std::size_t i = 0; i < states.size(); ++i) {
                if (width > 1) states[i]->verification = std::move(eval.journals[i]);
                states[i]->advance(width);
            }
        }
        for (std::int64_t i = 0; i < batch; ++i)
            output.push_back({.hidden = ops::slice(decoded.hidden, 0, i, i + 1),
                .raw = ops::slice(decoded.raw, 0, i, i + 1),
                .logits = ops::slice(decoded.logits, 0, i, i + 1), .initialized = decoded.initialized});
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
    const auto window = std::min(model_.config.window, model_.metadata().max_position_embeddings);
    const auto position = state.position();
    const gpu::ResidentAllocationScope resident;
    for (auto& layer : state.layers) {
        auto& cache = layer.cache;
        if (cache.ring && cache.physical_key.size(2) > window)
            cache = state::resize_ring_kv(cache, window, position, std::min(position, window - 1));
    }
}

std::vector<Request*> ContinuousBatch::active(std::span<const BatchRow> rows) const {
    std::vector<Request*> result;
    for (const auto& row : rows) if (row.eligible) {
        auto& state = request(row.state);
        if (state.cursor != row.position || state.batch != 1 || state.cursor >= model_.metadata().max_position_embeddings)
            throw std::invalid_argument("invalid Inkling batch decode position");
        result.push_back(&state);
    }
    if (result.size() > max_decode_rows) throw std::invalid_argument("Inkling batch has too many active requests");
    return result;
}

Tensor ContinuousBatch::evaluate(Tensor ids, const DenseTensor& positions, const DenseTensor& lengths,
        const std::vector<Request*>& states, std::span<const std::int64_t> reserves) const {
    const auto count = std::int64_t(states.size());
    if (count <= 0 || ids.dim() != 2 || ids.size(0) != count || ids.size(1) != 1)
        throw std::invalid_argument("Inkling batch decode requires one token per active request");
    auto embedded = model_.embedding(ids, config_.forward.primary).dense().to(kFloat32).contiguous();
    const auto hidden = forward_layers(model_, std::move(embedded),
        std::span<Request* const>{states.data(), states.size()}, positions, lengths - 1.0, lengths, reserves);
    return ops::reshape(model_.logits(model_.normalize(hidden, count, 1), true, LogitPrecision::model), {count, -1});
}

Tensor ContinuousBatch::decode(std::span<const BatchRow> rows, Tensor ids, const Tensor&) {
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
    const auto offsets = ops::copy(ops::tensor(positions, Device{kCPU}), model_.device).dense();
    const std::vector<std::int64_t> reserves(states.size(), config_.forward.kv_capacity);
    auto logits = evaluate(std::move(ids), offsets.narrow(0, 0, count), offsets.narrow(0, count, count), states, reserves);
    for (auto* state : states) state->advance(1);
    return logits;
}

std::vector<Tensor> batch_storage(std::span<Request* const> states) {
    std::vector<Tensor> owners;
    for (const auto* state : states) {
        const auto storage = state->storage();
        owners.insert(owners.end(), storage.begin(), storage.end());
    }
    return owners;
}

StepSequence<std::unique_ptr<Batch::Plan>> ContinuousBatch::plan(std::span<const BatchRow> rows, bool greedy) {
    if (!config_.graph || !mfq_cuda_graph_capture_supported()) co_return;
    auto states = active(rows);
    if (states.empty()) co_return;
    const auto full = std::find_if(model_.weights.begin(), model_.weights.end(), [](const Block& part) { return !part.sliding; });
    std::vector<std::int64_t> reserves;
    reserves.reserve(states.size());
    for (const auto* state : states) reserves.push_back(full == model_.weights.end() ? 0 :
        capacity(model_, *full, state->position(), 1, config_.forward.kv_capacity));
    const auto reuse = graph_ && graph_greedy_ == greedy && graph_states_ == states && graph_reserves_ == reserves &&
        graph_->matches(batch_storage(states));
    gpu::RoutedGraphRequirements experts;
    if (!reuse) {
        if (!batch_graph_has_runway(rows, config_.minimum)) co_return;
        for (std::size_t visit = 0; visit < states.front()->layers.size(); ++visit) {
            const auto& block = model_.visit(visit);
            if (!gpu::routed_graph_requirements({&block.gate_up, 1}, block.down, model_.device,
                    states.size(), block.top_k, 1, &experts)) co_return;
        }
        co_yield GraphPhase::ready;
    }
    auto result = std::make_unique<GraphPlan>();
    result->states = std::move(states);
    result->reserves = std::move(reserves);
    result->greedy = greedy;
    result->rebuild = !reuse;
    if (!reuse) {
        result->growth = gpu::DecodeWindow::fixed_growth(model_.device, gpu::options::layer_timings(), false, 0);
        const auto metadata_bytes = 3 * result->states.size() * sizeof(std::int64_t);
        result->growth.emplace_back(model_.device, metadata_bytes);
        result->growth.emplace_back(Device{kCPU}, metadata_bytes);
        result->growth.insert(result->growth.end(), experts.tables.begin(), experts.tables.end());
        result->growth.emplace_back(model_.device, experts.peak_images);
        result->growth.emplace_back(Device{kCPU}, experts.peak_images);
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

StepSequence<std::optional<Tensor>> ContinuousBatch::capture(std::span<const BatchRow> rows,
        const Tensor&, bool greedy, const Plan& candidate) {
    const auto& plan = static_cast<const GraphPlan&>(candidate);
    const auto states = active(rows);
    if (states != plan.states || greedy != plan.greedy)
        throw std::logic_error("Inkling batch graph membership changed before capture");
    if (!stream_) stream_ = std::make_unique<gpu::DecodeStream>();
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
        graph_ = std::make_unique<gpu::DecodeWindow>(gpu::options::layer_timings(), true);
        graph_->set_profile_geometry("batch_decode", count);
        graph_->prepare_pool();
        inputs_.allocate(*graph_, model_.device, count);
        graph_states_ = states;
        graph_reserves_ = plan.reserves;
        graph_greedy_ = greedy;
    }
    std::size_t next = 0;
    for (const auto& row : rows) if (row.eligible) {
        inputs_.set(next, row.token, row.position + states[next]->position_delta, row.position + 1);
        ++next;
    }
    inputs_.upload();
    if (!graph_->valid()) {
        struct Saved { Tensor* target; Tensor value; };
        std::vector<Saved> saved;
        for (auto* state : states)
            for (auto* history : state->graph_state()) saved.push_back({history, ops::clone(*history)});
        const auto restore = [&] {
            for (const auto& item : saved) ops::copy_into(*item.target, item.value);
        };
        try {
            auto recording = gpu::record_batch_forward(*graph_, *stream_, scope, output_, [&] {
                const auto& inputs = inputs_.tensor().dense();
                auto logits = evaluate(inputs.select(0, 0).reshape({count, 1}), inputs.select(0, 1),
                    inputs.select(0, 2), states, plan.reserves);
                return gpu::batch_graph_readout(std::move(logits), greedy);
            }, restore);
            while (auto step = recording.next()) if (step.graph) co_yield *step.graph;
            graph_->retain(batch_storage(states));
            ++captures_;
        } catch (...) {
            clear();
            throw;
        }
    }
    graph_->replay_to(*stream_, consumer);
    for (auto* state : states) state->advance(1);
    ++replays_;
    scope.reset();
    co_yield std::optional<Tensor>(output_);
}

void ContinuousBatch::release(BatchState& state) {
    auto* owner = &request(&state);
    if (std::ranges::find(graph_states_, owner) != graph_states_.end()) clear();
    std::erase_if(verification_graphs_.cells, [&](const auto& entry) {
        return std::ranges::find(entry.second->states, owner) != entry.second->states.end();
    });
}

bool ContinuousBatch::release_verification_workspace() {
    if (verification_graphs_.cells.empty()) return false;
    verification_graphs_.clear();
    return true;
}

void ContinuousBatch::clear() {
    graph_.reset();
    inputs_ = {};
    output_ = {};
    graph_states_.clear();
    graph_reserves_.clear();
    verification_graphs_.clear();
}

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
    block.query = loader.group({attn + "query.weight", attn + "relative.query.weight",
        attn + "sink_projection.weight", attn + "gate.weight"}, 4, nullptr, true);
    block.k = loader.weight(attn + "key.weight");
    block.v = loader.weight(attn + "value.weight");
    if (block.sliding) {
        block.query.push_back(block.k);
        block.query.push_back(block.v);
    }
    block.output = loader.weight(attn + "output.weight");
    block.q_norm = loader.tensor(attn + (block.sliding ? "norm.weight" : "query_input_norm.weight")).dense();
    block.k_norm = block.sliding ? block.q_norm : loader.tensor(attn + "key_input_norm.weight").dense();
    block.v_norm = block.sliding ? block.q_norm : loader.tensor(attn + "value_input_norm.weight").dense();
    if (!block.sliding) {
        block.key_taps = loader.weight(attn + "key_conv_projection.weight");
        block.value_taps = loader.weight(attn + "value_conv_projection.weight");
    }
    block.ffn_norm = loader.tensor(ffn + "norm.weight").dense();
    block.query_clip = loader.tensor(attn + "query_clip.weight").dense().contiguous();
    block.relative_clip = loader.tensor(attn + "relative.clip.weight").dense().contiguous();
    block.relative_bias = loader.tensor(attn + "relative.bias.weight").dense();
    block.convolution = {loader.tensor(attn + "key_conv.weight").dense().contiguous(),
        loader.tensor(attn + "value_conv.weight").dense().contiguous(),
        loader.tensor(attn + "output_conv.weight").dense().contiguous(),
        loader.tensor(ffn + "output_conv.weight").dense().contiguous()};
    if (physical) block.attention_query = loader.tensor(attn + "residual_query.weight").dense().contiguous();
    block.ffn_query = loader.tensor(ffn + "residual_query.weight").dense().contiguous();
    if (physical >= config.loop_start && physical < config.loop_end) {
        block.loop_query = loader.tensor(root + "loop_msg_query.weight").dense().contiguous();
        block.unit = gpu::ones({model.metadata().hidden_size}, block.ffn_norm.options());
        constexpr std::array names{"q", "k", "v", "ffn"};
        for (std::size_t i = 0; i < names.size(); ++i) {
            const auto control = root + "loop_" + names[i] + "_ctrl_";
            block.controllers[i] = {loader.weight(control + "down.weight"),
                loader.group({control + "gain.weight", control + "forget.weight"}, 2, nullptr, true)};
        }
    }
    const auto hidden = model.metadata().hidden_size, experts = model.metadata().num_experts;
    block.router = loader.weight(ffn + "router.weight");
    if (loader.has(ffn + "router.bias")) block.router_bias = loader.tensor(ffn + "router.bias");
    block.gate_up = loader.routed(ffn + "experts.gate_up.weight", physical, experts, 2 * block.intermediate, hidden, "gate_up");
    block.down = loader.routed(ffn + "experts.down.weight", physical, experts, hidden, block.intermediate, "down");
    return block;
}

} // namespace

void load(std::unique_ptr<CausalModel>& owner, std::shared_ptr<const ModelSource> source,
        std::string_view definition, const weights::Loader& loader, LayerPlacementConfig& placement,
        const LoadOptions& options) {
    validate_model_source(*source);
    auto model = std::make_unique<Model>();
    model->graph = graph(*source);
    model->config = Config::from_json(definition);
    model->device = loader.placement.target;
    auto& metadata = model->config.metadata;
    const auto memory = gpu::Executor::current().kv_memory();
    const auto kv = memory ? memory->policy() : engine::KvOptions{};
    model->kv_device = kv.placement == "ram" ? Device{kCPU} : model->device;
    model->kv_dtype = kv.relative_kv_int8 ? kUInt8 : kFloat16;
    model->kv_width = gpu::attention::relative_kv_width(int(metadata.head_dim), model->kv_dtype);
    if (model->graph.backbone != metadata.model_type || model->graph.topology.text_layers != metadata.num_hidden_layers)
        throw std::invalid_argument("Inkling graph and config differ");
    if (!model->device.is_cuda() || placement.enabled() || loader.placement.tensor.enabled() ||
            options.expert_parallel || options.gpu_layers >= 0 || !options.cpu_offload_layers.empty())
        throw std::invalid_argument("Inkling requires one CUDA device");
    if (options.kv_quantization.enabled())
        throw std::invalid_argument("TurboQuant is unsupported by relative attention");
    if (options.context > metadata.max_position_embeddings)
        throw std::invalid_argument("--ctx-size exceeds the Inkling context");
    if (options.context > 0) metadata.max_position_embeddings = options.context;
    placement.prepare(metadata.num_hidden_layers);
    model->embed = loader.embedding("model.token_embedding.weight", loader.has("model.output.weight"));
    model->head = loader.has("model.output.weight") ? loader.weight("model.output.weight") : model->embed;
    model->embedding_norm = loader.tensor("model.token_embedding_norm.weight").dense();
    model->output_norm = loader.tensor("model.output_norm.weight").dense();
    model->output_query = loader.tensor("model.residual.output_query.weight").dense().contiguous();
    for (int physical = 0; physical < model->config.plan->weight_layers(); ++physical)
        model->weights.push_back(load_block(*model, loader, physical));
    if (!options.dflash2_draft_path.empty())
        model->draft = load_dspark(*model, model->config, model->config.padded_vocab, loader, options.dflash2_draft_path);
    owner = std::move(model);
}

} // namespace tyloi::models::inkling2
