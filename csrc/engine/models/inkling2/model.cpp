#include "config.h"
#include "load.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/inkling2/attention.h"
#include "engine/backends/cuda/kernels/inkling2/loop_mixing.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/models/causal_model.h"
#include "engine/models/common/load.h"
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

namespace tyloi::models::inkling2 {
namespace {

namespace gpu = tyloi::cuda;
using ::tyloi::cuda::inkling2::relative_attention;
using ::tyloi::cuda::inkling2::relative_decode;
using ::tyloi::cuda::inkling2::RelativeCache;
using ::tyloi::cuda::inkling2::max_decode_rows;
using ::tyloi::cuda::inkling2::situ_gate_up;
using ::tyloi::cuda::inkling2::residual_depth_mix;
using ::tyloi::cuda::inkling2::normalize_loop_attention_projection;
using ::tyloi::cuda::inkling2::residual_short_convolution;
using ::tyloi::cuda::inkling2::blend_loop_message;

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

struct Model;

struct Request final : State {
    explicit Request(const Model&);
    void preallocate() override;
    std::vector<std::pair<Device, std::size_t>> preallocate_growth() const override;
    std::vector<std::pair<Device, std::size_t>> growth(const Input&, const ForwardOptions&) const override;
    std::size_t growth_rows(std::int64_t count, std::int64_t tokens, std::int64_t reserve) const;
    void reset(std::int64_t count) override;
    std::int64_t position() const noexcept override { return cursor; }
    void advance(std::int64_t tokens) noexcept override { cursor += tokens; }
    void set_position_delta(std::int64_t delta) noexcept override { position_delta = delta; }
    std::vector<Tensor> storage() const override;
    std::vector<Tensor*> graph_state() override;
    bool supports_text_session_state() const override { return true; }
    bool supports_host_text_session_state() const noexcept override { return true; }
    bool supports_paged_text_session_state() const override { return false; }
    TextSessionState capture_text_session_state(const std::vector<std::int64_t>&) const override;
    std::unique_ptr<Restore> prepare_restore(const TextSessionState&, const Mtp*) override;
    tyloi::engine::Metrics metrics() const override;

    const Model& model;
    std::vector<Layer> layers;
    std::int64_t cursor = 0, batch = 0, position_delta = 0;
};

struct Model final : CausalModel {
    Config config;
    Device device;
    ModelGraph graph;
    Tensor embed, head;
    DenseTensor embedding_norm, output_norm, output_query;
    std::vector<Block> weights;

    const auto& metadata() const { return config.metadata; }
    const Block& visit(std::size_t index) const { return weights.at(config.plan->physical_layer(index)); }
    Info info() const override {
        auto result = model_info(metadata());
        result.decode_graph = true;
        return result;
    }
    MfqModelCapabilities capabilities() const override {
        return {graph.architecture, true, false, false, false, false, false, false, "model"};
    }
    tyloi::engine::Metrics metrics() const override {
        return {{"kv_memory_supported", 0.0}, {"kv_quantization_supported", 0.0},
            {"vision_available", 0.0}, {"mtp_available", 0.0}};
    }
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
    if (cache.defined() && !cache.ring) {
        cache = state::grow_kv(cache, wanted, position);
        return;
    }
    auto next = state::allocate_kv(batch, block.kv_heads, wanted, model.metadata().head_dim,
        block.sliding, model.device, kFloat16);
    if (cache.defined() && position > 0) {
        const auto begin = std::max(std::int64_t{0}, position - model.config.window + 1);
        const auto ids = gpu::arange(begin, position, TensorOptions{}.device(model.device).dtype(kInt64));
        const auto from = gpu::remainder(ids, cache.physical_key.size(2));
        const auto to = gpu::remainder(ids, wanted);
        next.physical_key.dense().index_copy_(2, to, cache.physical_key.dense().index_select(2, from));
        next.physical_value.dense().index_copy_(2, to, cache.physical_value.dense().index_select(2, from));
    }
    cache = std::move(next);
}

Request::Request(const Model& model) : model(model), layers(model.metadata().num_hidden_layers) {}

void Request::reset(std::int64_t count) {
    if (count <= 0) throw std::invalid_argument("invalid Inkling state batch");
    if (batch != count) {
        for (auto& layer : layers) layer = {};
    } else {
        for (auto& layer : layers)
            for (auto& history : layer.history)
                if (history.defined()) history.dense().zero_();
    }
    cursor = position_delta = 0;
    batch = count;
}

std::vector<std::pair<Device, std::size_t>> Request::growth(const Input& input, const ForwardOptions& options) const {
    const auto [count, tokens] = input.shape();
    return {{model.device, growth_rows(count, tokens, std::max(options.kv_capacity, input.kv_length))}};
}

std::size_t Request::growth_rows(std::int64_t count, std::int64_t tokens, std::int64_t reserve) const {
    if (count <= 0 || tokens <= 0 || (cursor && count != batch) || tokens > model.metadata().max_position_embeddings - cursor)
        throw std::invalid_argument("Inkling state exceeds context or differs from input");
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& layer = layers[i];
        const auto& block = model.visit(i);
        const auto wanted = capacity(model, block, cursor, tokens, reserve);
        if (batch != count || !layer.cache.defined() || layer.cache.physical_key.size(2) < wanted)
            bytes += state::kv_bytes(count, block.kv_heads, wanted, model.metadata().head_dim, block.sliding, kFloat16);
        if (batch != count || !layer.history[0].defined()) bytes += history_bytes(model, block, count);
    }
    return bytes;
}

std::vector<std::pair<Device, std::size_t>> Request::preallocate_growth() const {
    std::size_t bytes = 0;
    const auto context = model.metadata().max_position_embeddings;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = model.visit(i);
        bytes += state::kv_bytes(1, block.kv_heads, std::min(context, block.sliding ? model.config.window : context),
            model.metadata().head_dim, block.sliding, kFloat16);
    }
    return {{model.device, bytes}};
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
    if (batch != 1 || cursor <= 0 || tokens.size() != std::size_t(cursor))
        throw std::invalid_argument("invalid Inkling session boundary");
    TextSessionState result;
    result.tokens = tokens;
    result.cache_pos = cursor;
    result.decode_position_delta = position_delta;
    std::vector<HybridBlockSessionState> blocks;
    blocks.reserve(layers.size());
    for (const auto& layer : layers) {
        auto& saved = blocks.emplace_back();
        auto& kv = saved.full_attention;
        kv.capacity = layer.cache.physical_key.size(2);
        kv.ring = layer.cache.ring;
        kv.destination = model.device;
        const auto visible = kv.ring ? kv.capacity : cursor;
        kv.k = layer.cache.physical_key.dense().narrow(2, 0, visible).contiguous().to(Device{kCPU});
        kv.v = layer.cache.physical_value.dense().narrow(2, 0, visible).contiguous().to(Device{kCPU});
        result.bytes += session_tensor_bytes(kv.k) + session_tensor_bytes(kv.v);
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
        const auto* blocks = std::get_if<std::vector<HybridBlockSessionState>>(&saved_.payload);
        const auto& model = request_.model;
        if (saved_.mtp || !blocks || blocks->size() != next_.size() || saved_.cache_pos <= 0 ||
                saved_.cache_pos > model.metadata().max_position_embeddings ||
                saved_.tokens.size() != std::size_t(saved_.cache_pos))
            throw std::invalid_argument("invalid Inkling session state");
        for (std::size_t i = 0; i < next_.size(); ++i) {
            const auto& saved = blocks->at(i);
            const auto& block = model.visit(i);
            const auto& kv = saved.full_attention;
            validate_kv(kv);
            const auto width = 2 * (model.metadata().hidden_size + block.kv_heads * model.metadata().head_dim);
            if (saved.kind != HybridBlockSessionStateKind::FullAttention || saved.recurrent ||
                    kv.target_device() != model.device || kv.ring != block.sliding || kv.k.size(1) != block.kv_heads ||
                    kv.k.size(3) != model.metadata().head_dim || kv.k.scalar_type() != kFloat16 ||
                    kv.k.size(2) != (kv.ring ? kv.capacity : saved_.cache_pos) ||
                    kv.capacity > model.metadata().max_position_embeddings ||
                    kv.capacity < std::min(saved_.cache_pos, kv.ring ? model.config.window : kv.capacity) ||
                    !saved.convolution || !saved.convolution.device().is_cpu() || saved.convolution.dim() != 3 ||
                    saved.convolution.size(0) != 1 || saved.convolution.size(1) != model.config.taps - 1 ||
                    saved.convolution.size(2) != width || saved.convolution.scalar_type() != kFloat32)
                throw std::invalid_argument("invalid Inkling session layer");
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
            stage_kv(next.cache, blocks[i].full_attention, model.metadata().head_dim, kFloat16, {});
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
    return {{"kv_cache_bytes", double(bytes)}, {"kv_cache_contexts", double(cursor > 0)}};
}

DenseTensor convolve(std::span<Layer* const> layers, const Block& block, DenseTensor input, int slot,
        const DenseTensor& dynamic = {}) {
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
    }
    if (layers.size() == 1) return residual_short_convolution(*histories.front(), input, block.convolution[slot], dynamic);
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

DenseTensor attention(std::span<Layer* const> layers, std::span<const std::int64_t> cursors, const Model& model, const Block& block,
        const std::array<DenseTensor, 3>& inputs, bool repeated, const DenseTensor& positions,
        const DenseTensor& cache_positions, const DenseTensor& lengths, std::span<const std::int64_t> reserves) {
    const auto [batch, tokens, width] = std::array{inputs[0].size(0), inputs[0].size(1), model.metadata().head_dim};
    const auto epsilon = model.metadata().rms_norm_eps;
    const auto x = rms_norm_cuda(inputs[0].contiguous(), block.q_norm, epsilon);
    const auto same = block.sliding && !repeated;
    const auto k_source = same ? x : rms_norm_cuda(inputs[1].contiguous(), block.k_norm, epsilon);
    const auto v_source = same ? x : rms_norm_cuda(inputs[2].contiguous(), block.v_norm, epsilon);
    const auto projection = gpu::ops::project_group(x, std::span{block.query}.first(same ? 6 : 4));
    auto query = clip_norm(
        projection[0].to(kFloat32).reshape({batch, tokens, block.query_heads, width}).contiguous(),
        block.query_clip, model.config.qk_clip);
    auto relative = clip_norm(
        projection[1].to(kFloat32).reshape({batch, tokens, block.query_heads, model.config.relative_dim}).contiguous(),
        block.relative_clip, model.config.relative_clip);
    const auto dynamic = [&](const Tensor& weight, const DenseTensor& source) {
        return block.sliding ? DenseTensor{} : gpu::ops::project(source, weight).to(kFloat32).reshape(
            {batch, tokens, block.kv_heads, model.config.taps}).contiguous();
    };
    auto key = convolve(layers, block, same ? projection[4] : gpu::ops::project(k_source, block.k), 0,
        dynamic(block.key_taps, k_source)).reshape({batch, tokens, block.kv_heads, width});
    auto value = convolve(layers, block, same ? projection[5] : gpu::ops::project(v_source, block.v), 1,
        dynamic(block.value_taps, v_source)).reshape({batch, tokens, block.kv_heads, width});
    key = clip_norm(key, {}, model.config.qk_clip);
    value = normalize_loop_attention_projection(value, {}, float(epsilon), false);
    if (!block.sliding && model.config.log_scale_alpha > 0) {
        auto scale = 1.0 + gpu::log(gpu::clamp_min((positions.to(kFloat32) + 1.0) / model.config.log_scale_floor, 1.0)) *
            model.config.log_scale_alpha;
        scale = scale.reshape({positions.numel() / tokens, tokens, 1, 1});
        query = query * scale;
        relative = relative * scale;
    }
    const auto bias = gpu::matmul(relative, block.relative_bias.transpose(0, 1)).transpose(1, 2).contiguous();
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
    const auto half_q = query.to(kFloat16).transpose(1, 2).contiguous();
    const auto half_k = key.transpose(1, 2).to(kFloat16).contiguous();
    const auto half_v = value.transpose(1, 2).to(kFloat16).contiguous();
    DenseTensor attended;
    if (layers.size() == 1) {
        auto cache = prepare(0, batch);
        const auto indices = block.sliding ? gpu::remainder(cache_positions, cache.key.size(2)) : cache_positions;
        cache.key.index_copy_(2, indices, half_k);
        cache.value.index_copy_(2, indices, half_v);
        attended = relative_attention(half_q, cache.key, cache.value, lengths, bias, sinks, cache.window);
    } else {
        std::array<RelativeCache, max_decode_rows> caches;
        for (std::size_t i = 0; i < layers.size(); ++i) caches[i] = prepare(i, 1);
        attended = relative_decode(half_q, half_k, half_v, lengths, bias, sinks,
            std::span<const RelativeCache>{caches.data(), layers.size()});
    }
    attended = attended.transpose(1, 2).reshape({batch, tokens, block.query_heads * width}).contiguous();
    return convolve(layers, block, gpu::ops::project(attended * gpu::sigmoid(projection[3]), block.output), 2);
}

bool resident_experts(const Block& block) {
    const auto* gate = block.gate_up.representation<GgmlExpertBank>();
    const auto* down = block.down.representation<GgmlExpertBank>();
    return gate && down && gate->resident_addresses.defined() && down->resident_addresses.defined();
}

DenseTensor mixture(const Model& model, const Block& block, const DenseTensor& input,
        std::int64_t route_visit, std::int64_t route_visits) {
    const auto flat = input.reshape({-1, input.size(-1)}).contiguous();
    const auto logits = gpu::ops::project(flat, block.router);
    ops::MoeRouting policy;
    policy.activation = ops::RouterActivation::sigmoid;
    policy.normalize = true;
    policy.scale = model.config.routed_scale;
    const auto selected = ops::topk(logits, block.top_k, policy, block.router_bias);
    const auto* gate = block.gate_up.representation<GgmlExpertBank>();
    const auto* down = block.down.representation<GgmlExpertBank>();
    const auto direct = flat.size(0) <= max_decode_rows && resident_experts(block);
    auto rows = weights::group_expert_rows(selected.ids.dense(), model.metadata().num_experts, direct);
    auto project = gpu::Executor::current().projector(gpu::Executor::current_ffn());
    auto hidden = situ_gate_up(project.run(block.gate_up, flat, rows).contiguous(),
        model.config.situ_beta, model.config.situ_linear_beta);
    auto pairs = project.run(block.down, std::move(hidden), rows).contiguous();
    if (gate && down && rows.host_ids.defined()) {
        const std::array<const GgmlExpertBank*, 2> banks{gate, down};
        weights::observe_ggml_routes(banks, rows.host_ids, 0, static_cast<int>(flat.size(0)), false,
            route_visit, route_visits);
    }
    return ops::weighted_reduce(pairs, selected.weights).dense().reshape(input.sizes());
}

DenseTensor forward_layers(const Model& model, DenseTensor hidden, std::span<Request* const> requests,
    const DenseTensor& positions, const DenseTensor& cache_positions, const DenseTensor& lengths,
    std::span<const std::int64_t> reserves);

Tensor Model::forward(Input input, State& state, const ForwardOptions& options) const {
    auto* request = dynamic_cast<Request*>(&state);
    if (!request || &request->model != this) throw std::invalid_argument("Inkling state belongs to another model");
    const auto [batch, tokens] = input.shape();
    const auto cursor = request->cursor;
    const auto graph_input = input.cache_positions && input.lengths && input.kv_length > 0 && !input.advance;
    if (input.confirmed || input.suffix || ((input.cache_positions || input.lengths) && !graph_input) || input.image_mask ||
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
    hidden = forward_layers(*this, std::move(hidden), std::span<Request* const>{&request, std::size_t{1}},
        positions, cache_positions, lengths, std::span<const std::int64_t>{&reserve, std::size_t{1}});
    if (input.raw_hidden) *input.raw_hidden = hidden;
    if (!input.positions || input.advance) request->advance(tokens);
    return normalize(hidden, batch, tokens);
}

DenseTensor forward_layers(const Model& model, DenseTensor hidden, std::span<Request* const> requests,
        const DenseTensor& positions, const DenseTensor& cache_positions, const DenseTensor& lengths,
        std::span<const std::int64_t> reserves) {
    const auto& config = model.config;
    const auto loop_width = config.loop_end - config.loop_start;
    const auto loop_visits = 1 + (config.plan->execution_layers() - config.plan->weight_layers()) / loop_width;
    std::array<std::int64_t, max_decode_rows> cursors{};
    for (std::size_t i = 0; i < requests.size(); ++i) cursors[i] = requests[i]->cursor;
    std::array<Layer*, max_decode_rows> layer_store{};
    const auto layers = std::span<Layer*>{layer_store.data(), requests.size()};
    const auto mix = [](const std::vector<DenseTensor>& history, const DenseTensor& value, const DenseTensor& queries) {
        const auto width = value.size(-1), heads = queries.numel() / width;
        return residual_depth_mix(history, value, queries.reshape({heads, width}), 1e-6f)
            .reshape({value.size(0), value.size(1), heads, width});
    };
    std::vector<DenseTensor> depth, prelude_depth, previous_depth;
    DenseTensor prelude, previous_output;
    for (std::size_t i = 0; i < requests.front()->layers.size(); ++i) {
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
            const auto joined = gpu::cat({rms_norm_cuda(current.contiguous(), block.unit, 1e-6),
                rms_norm_cuda(message.contiguous(), block.unit, 1e-6)}, -1);
            const auto& controller = block.controllers[branch];
            const auto projection = gpu::ops::project_group(gpu::ops::project(joined, controller.down), controller.gain_forget);
            return blend_loop_message(current, message, projection[0].to(kFloat32), projection[1].to(kFloat32));
        };
        std::array<DenseTensor, 3> inputs;
        for (int row = 0; row < 3; ++row)
            inputs[row] = control(mix_rows.select(2, block.sliding || !block.attention_query.defined() ? 0 : row), row);
        auto current = attention(std::span<Layer* const>{layers.data(), layers.size()},
            std::span<const std::int64_t>{cursors.data(), layers.size()}, model, block, inputs,
            repeated, positions, cache_positions, lengths, reserves);
        if (physical % config.residual_block == 0) depth.push_back(hidden);
        else current = current + hidden;
        auto ffn = control(mix(depth, current, block.ffn_query).squeeze(2), 3);
        auto normalized = rms_norm_cuda(ffn.contiguous(), block.ffn_norm, model.metadata().rms_norm_eps);
        const auto in_loop = physical >= config.loop_start && physical < config.loop_end;
        const auto route_visit = in_loop ? (static_cast<std::int64_t>(i) - first_visit) / loop_width : 0;
        hidden = current + convolve(layers, block,
            mixture(model, block, normalized, route_visit, in_loop ? loop_visits : 1), 3);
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
    std::size_t prefill_row_bytes() const override { return model_.info().prefill_row_bytes; }
    StepSequence<std::vector<Decoded>> prefill(std::vector<BatchState*> states, std::vector<Tensor> ids) override;
    Tensor decode(std::span<const BatchRow>, Tensor ids, const Tensor&) override;
    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow>, bool) override;
    StepSequence<std::optional<Tensor>> capture(std::span<const BatchRow>, const Tensor&, bool, const Plan&) override;
    void release(BatchState& state) override;
    void clear() override;
    tyloi::engine::Metrics metrics() const override {
        return {{"continuous_batching_cuda_graph_captures", double(captures_)},
            {"continuous_batching_cuda_graph_replays", double(replays_)}};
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
            return {{state.model.device, state.growth_rows(1, tokens, owner.config_.forward.kv_capacity)}};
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
    std::uint64_t captures_ = 0, replays_ = 0;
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
        Input input;
        input.ids = std::move(ids[i]);
        auto hidden = model_.forward(std::move(input), request(states[i]), config_.forward);
        result.push_back({.hidden = ops::slice(hidden, 1, hidden.size(1) - 1, hidden.size(1))});
    }
    co_yield std::move(result);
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

std::vector<Tensor> batch_storage(const std::vector<Request*>& states) {
    std::vector<Tensor> owners;
    for (const auto* state : states) {
        const auto storage = state->storage();
        owners.insert(owners.end(), storage.begin(), storage.end());
    }
    return owners;
}

StepSequence<std::unique_ptr<Batch::Plan>> ContinuousBatch::plan(std::span<const BatchRow> rows, bool greedy) {
    if (!config_.graph || !mfq_cuda_graph_capture_supported() ||
            !std::all_of(model_.weights.begin(), model_.weights.end(), resident_experts))
        co_return;
    auto states = active(rows);
    if (states.empty()) co_return;
    const auto full = std::find_if(model_.weights.begin(), model_.weights.end(), [](const Block& part) { return !part.sliding; });
    std::vector<std::int64_t> reserves;
    reserves.reserve(states.size());
    for (const auto* state : states) reserves.push_back(full == model_.weights.end() ? 0 :
        capacity(model_, *full, state->position(), 1, config_.forward.kv_capacity));
    const auto reuse = graph_ && graph_greedy_ == greedy && graph_states_ == states && graph_reserves_ == reserves &&
        graph_->matches(batch_storage(states));
    if (!reuse) {
        for (const auto& row : rows) if (row.eligible && row.remaining < config_.minimum) co_return;
        co_yield GraphPhase::ready;
    }
    auto result = std::make_unique<GraphPlan>();
    result->states = std::move(states);
    result->reserves = std::move(reserves);
    result->greedy = greedy;
    result->rebuild = !reuse;
    if (!reuse) {
        result->growth = gpu::DecodeWindow::fixed_growth(model_.device, false, false, 0);
        const auto metadata_bytes = 3 * result->states.size() * sizeof(std::int64_t);
        result->growth.emplace_back(model_.device, metadata_bytes);
        result->growth.emplace_back(Device{kCPU}, metadata_bytes);
        for (std::size_t i = 0; i < result->states.size(); ++i) {
            const auto* state = result->states[i];
            result->growth.emplace_back(model_.device, state->growth_rows(1, 1, result->reserves[i]));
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
            auto recording = graph_->begin_capture();
            while (recording->next()) {
                std::exception_ptr failure;
                bool warm = false;
                try {
                    const auto& inputs = inputs_.tensor().dense();
                    auto logits = evaluate(inputs.select(0, 0).reshape({count, 1}), inputs.select(0, 1),
                        inputs.select(0, 2), states, plan.reserves);
                    output_ = gpu::batch_graph_readout(std::move(logits), greedy);
                    warm = recording->finish();
                } catch (...) { failure = std::current_exception(); }
                if (failure) {
                    if (!recording->retry(failure)) std::rethrow_exception(failure);
                    warm = true;
                }
                restore();
                if (warm) {
                    output_ = {};
                    recording->release_warm_outputs();
                    recording->pause();
                    scope.reset();
                    co_yield GraphRequest{GraphPhase::admit, nullptr, recording->growth()};
                    scope = stream_->enter();
                    recording->resume();
                }
            }
            recording->complete();
            graph_->retain_result(output_);
            graph_->retain(batch_storage(states));
            ++captures_;
        } catch (...) {
            restore();
            clear();
            throw;
        }
    }
    graph_->run();
    for (auto* state : states) state->advance(1);
    ++replays_;
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
    scope.reset();
    co_yield std::optional<Tensor>(output_);
}

void ContinuousBatch::release(BatchState& state) {
    if (std::ranges::find(graph_states_, &request(&state)) != graph_states_.end()) clear();
}

void ContinuousBatch::clear() {
    graph_.reset();
    inputs_ = {};
    output_ = {};
    graph_states_.clear();
    graph_reserves_.clear();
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
    if (model->graph.backbone != metadata.model_type || model->graph.topology.text_layers != metadata.num_hidden_layers)
        throw std::invalid_argument("Inkling graph and config differ");
    if (!model->device.is_cuda() || placement.enabled() || loader.placement.tensor.enabled() ||
            options.expert_parallel || options.gpu_layers >= 0 || !options.cpu_offload_layers.empty())
        throw std::invalid_argument("Inkling requires one CUDA device");
    if (options.kv_quantization.enabled())
        throw std::invalid_argument("Inkling relative attention requires FP16 KV blocks");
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
    owner = std::move(model);
}

} // namespace tyloi::models::inkling2
