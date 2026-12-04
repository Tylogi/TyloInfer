#include "dfly2.h"
#include "dfly2_config.h"
#include "config.h"

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/hy4_flash/attention.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/attention/launch.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/rope/rope.h"
#include "engine/models/causal_model.h"
#include "engine/models/common/load.h"
#include "engine/models/session/codec.h"
#include "engine/models/source/hf_source.h"
#include "engine/weights/cache/cache.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>

namespace tyloi::models::hy4_flash {
namespace {

namespace gpu = tyloi::cuda;

struct DraftLayer {
    Dfly2LayerConfig layout;
    DenseTensor input_norm, q_norm, kv_norm, ffn_norm, output_norm, key_b, value_b, sinks;
    Tensor q_a, q_b, kv_a, gate, output;
    Mlp ffn;
};

struct Graph {
    cudaStream_t stream;
    std::int64_t capacity, index_capacity;
    gpu::DecodeWindow window;
    DenseTensor embeddings, anchor_hidden, positions, output;
    std::vector<Dfly2::History> history;

    Graph(cudaStream_t stream, std::int64_t capacity, std::int64_t index_capacity)
        : stream(stream), capacity(capacity), index_capacity(index_capacity), window(stream) {}
};

class DraftState final : public MtpState {
public:
    DraftState(const Dfly2& owner, Dfly2::Gather gather) : MtpState(owner), gather(std::move(gather)) {}
    std::int64_t position() const noexcept override { return cursor; }
    std::vector<Tensor> storage() const override { return hidden.defined() ? std::vector<Tensor>{hidden} : std::vector<Tensor>{}; }
    void release_graphs() noexcept override { graphs = {}; }

    Dfly2::Gather gather;
    DenseTensor hidden;
    std::int64_t cursor = 0;
    std::array<std::shared_ptr<Graph>, engine::mtp::kMaximumBlockwiseDraftDepth> graphs;
};

class DraftRestore final : public Restore {
public:
    DraftRestore(DraftState& state, const MtpSessionState& snapshot, Device device, std::int64_t width)
        : state_(state), source_(snapshot.last_target_hidden), device_(device), position_(snapshot.cache_pos) {
        const auto* layers = std::get_if<std::vector<KvSnapshot>>(&snapshot.payload);
        if (!layers || !layers->empty() || position_ <= 0 || !source_ || !source_.device().is_cpu() ||
                source_.dim() != 3 || source_.size(0) != 1 || source_.size(1) != 1 || source_.size(2) != width ||
                !source_.is_contiguous())
            throw std::invalid_argument("invalid DFly2 session hidden state");
        const auto type = source_.scalar_type();
        if (type != kFloat16 && type != kBFloat16 && type != kFloat32)
            throw std::invalid_argument("invalid DFly2 session hidden state");
    }
    BatchGrowth growth() const override {
        const auto converted = source_.scalar_type() == kBFloat16 ? 0 : source_.numel() * sizeof(std::uint16_t);
        return {{device_, source_.nbytes() + converted}};
    }
    void stage() override {
        const gpu::ResidentAllocationScope resident;
        target_ = source_.dense().to(device_);
        hidden_ = target_.to(kBFloat16);
    }
    std::vector<Tensor> storage() const override { return {target_, hidden_}; }
    Tensor target_hidden() const override { return target_; }
    void publish() noexcept override {
        state_.hidden = std::move(hidden_);
        state_.cursor = position_;
    }
private:
    DraftState& state_;
    Tensor source_;
    Device device_;
    std::int64_t position_;
    DenseTensor target_, hidden_;
};

class Draft final : public Dfly2 {
public:
    Draft(const CausalModel& target, const Config& geometry, const RopeCache& rope, Dfly2Config config,
            Device device, std::string cache_key)
        : target_(target), geometry_(geometry), rope_(rope), config_(std::move(config)),
          device_(device), cache_key_(std::move(cache_key)) {
        for (const auto& layer : config_.layers) {
            index_layers_.push_back(layer.target_index_layer);
            cache_key_ += '/' + std::to_string(layer.target_index_layer);
        }
    }

    std::unique_ptr<MtpState> make_state() const override { return bind({}); }
    std::unique_ptr<MtpState> bind(Gather gather) const override {
        return std::make_unique<DraftState>(*this, std::move(gather));
    }
    std::span<const std::int64_t> index_layers() const override { return index_layers_; }
    std::int64_t recent_window() const override { return config_.recent_window; }
    bool teacher_forced_prompt_prime() const noexcept override { return false; }
    bool target_bootstrap_decode() const noexcept override { return false; }
    bool preserve_output_dtype() const noexcept override { return true; }
    bool blockwise_drafting() const noexcept override { return true; }
    bool retains_partial_target_prefix() const noexcept override { return true; }
    bool supports_session_state(const MtpState& state) const noexcept override { return state.belongs_to(*this); }
    std::string_view session_cache_key() const noexcept override { return cache_key_; }
    bool session_boundary(std::int64_t target, std::int64_t predictor) const noexcept override {
        return target > 0 && target == predictor;
    }
    int maximum_draft_depth() const noexcept override { return engine::mtp::kMaximumBlockwiseDraftDepth; }
    std::int64_t target_context_window() const noexcept override { return 1; }

    void reset(MtpState& value, std::int64_t batch) const override {
        if (batch != 1) throw std::invalid_argument("DFly2 state requires one sequence");
        auto& state = this->state<DraftState>(value);
        state.hidden = {};
        state.cursor = 0;
    }
    MtpStep step(MtpState&, const Tensor&, const Tensor&, const Tensor&, const ForwardOptions&) const override {
        throw std::logic_error("DFly2 requires block drafting");
    }
    void trim_cache_to(MtpState& value, std::int64_t position) const override {
        if (position != state<DraftState>(value).position())
            throw std::invalid_argument("DFly2 retains only the committed target boundary");
    }
    void seed_target_context(MtpState& value, const Tensor& hidden, std::int64_t tokens) const override {
        auto& next = state<DraftState>(value);
        if (next.cursor || tokens < hidden.size(1)) throw std::invalid_argument("invalid DFly2 seed boundary");
        remember(next, hidden, tokens);
    }
    void append_target_context(MtpState& value, const Tensor& hidden, std::int64_t start) const override {
        auto& next = state<DraftState>(value);
        // Prefill can skip rows older than the predictor's entire context window.
        if (start < next.cursor || !hidden || hidden.dim() != 3 ||
                hidden.size(1) < target_context_window() || start > geometry_.metadata.max_position_embeddings ||
                hidden.size(1) > geometry_.metadata.max_position_embeddings - start)
            throw std::invalid_argument("invalid DFly2 target history position");
        remember(next, hidden, start + hidden.size(1));
    }
    MtpSessionState capture_session_state(const MtpState& value, std::int64_t position, const Tensor& hidden) const override {
        const auto& current = state<DraftState>(value);
        if (position <= 0 || position != current.cursor || hidden.dim() != 3 || hidden.size(0) != 1 ||
                hidden.size(1) != 1 || hidden.size(2) != config_.hidden_size)
            throw std::invalid_argument("invalid DFly2 session checkpoint");
        MtpSessionState saved;
        saved.cache_pos = position;
        saved.last_target_hidden = hidden.dense().contiguous().to(Device{kCPU});
        saved.bytes = saved.last_target_hidden.nbytes();
        return saved;
    }
    std::optional<MtpSessionState> capture_host_session_state(
        const MtpState& value, std::int64_t position, const Tensor& hidden) const override {
        return capture_session_state(value, position, hidden);
    }
    std::unique_ptr<Restore> prepare_restore(MtpState& value, const MtpSessionState& snapshot) const override {
        return std::make_unique<DraftRestore>(state<DraftState>(value), snapshot, device_, config_.hidden_size);
    }
    Tensor draft_next(MtpState&, const Tensor& hidden, const Tensor& previous) const override {
        auto corrected = hidden.dense();
        const auto eps = geometry_.metadata.rms_norm_eps;
        if (config_.hidden_correction) {
            const auto embedding = target_.embedding(previous, corrected.device().index).dense().to(corrected.scalar_type());
            const auto joined = gpu::cat({rms_norm_cuda(corrected.contiguous(), correction_hidden_norm, eps),
                rms_norm_cuda(embedding.contiguous(), correction_embedding_norm, eps)}, -1);
            auto residual = mlp(correction, joined.reshape({-1, joined.size(-1)})).dense().reshape(corrected.sizes());
            corrected = corrected + residual.to(corrected.scalar_type());
        }
        return target_.logits(corrected);
    }

    StepSequence<Tensor> draft_block(MtpState& value, const Tensor& anchor, int depth, bool graph,
            const Tensor& features) const override;

    const CausalModel& target_;
    const Config& geometry_;
    const RopeCache& rope_;
    const Dfly2Config config_;
    const Device device_;
    std::string cache_key_;
    std::vector<std::int64_t> index_layers_;
    DenseTensor final_norm, anchor_norm, anchor_hidden_norm, fusion_gate, correction_hidden_norm, correction_embedding_norm;
    Tensor fuse;
    Mlp correction;
    std::vector<DraftLayer> layers;

private:
    void remember(DraftState& state, const Tensor& hidden, std::int64_t end) const {
        if (!hidden || hidden.dim() != 3 || hidden.size(0) != 1 || hidden.size(1) <= 0 ||
                hidden.size(2) != config_.hidden_size)
            throw std::invalid_argument("invalid DFly2 target features");
        state.hidden = hidden.dense().narrow(1, hidden.size(1) - 1, 1).to(kBFloat16).contiguous().clone();
        state.cursor = end;
    }
    DenseTensor block(DenseTensor embedding, const DenseTensor& hidden, const DenseTensor& positions,
        const std::vector<History>& history) const;
};

DenseTensor Draft::block(DenseTensor hidden, const DenseTensor& previous, const DenseTensor& positions,
        const std::vector<History>& history) const {
    const auto& meta = geometry_.metadata;
    const auto tokens = hidden.size(1), nope = meta.head_dim - meta.rotary_dim;
    const auto eps = meta.rms_norm_eps;
    if (config_.fusion == "slot0") {
        const auto anchor = hidden.narrow(1, 0, 1).contiguous();
        const auto joined = gpu::cat({rms_norm_cuda(anchor, anchor_norm, eps),
            rms_norm_cuda(previous, anchor_hidden_norm, eps)}, -1);
        const auto projected = anchor + fusion_gate * gpu::ops::project(joined, fuse);
        hidden = gpu::cat({projected.to(kBFloat16), hidden.narrow(1, 1, tokens - 1)}, 1);
    }
    const auto rotate = [&](const DenseTensor& input) {
        return dsv4_tail_rope_cuda(input.transpose(1, 2), positions, rope_.cos, rope_.sin, meta.rotary_dim);
    };
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& weights = layers[i];
        const auto heads = weights.layout.heads;
        const auto input = rms_norm_cuda(hidden.contiguous(), weights.input_norm, eps);
        const auto low = rms_norm_cuda(gpu::ops::project(input, weights.q_a).contiguous(), weights.q_norm, eps);
        const auto query = gpu::ops::project(low, weights.q_b).to(kFloat32).reshape({1, tokens, heads, meta.head_dim});
        const auto q_plain = query.narrow(3, 0, nope).transpose(1, 2).to(weights.key_b.scalar_type());
        const auto q = gpu::cat({gpu::matmul(q_plain, weights.key_b).to(kFloat32),
            rotate(query.narrow(3, nope, meta.rotary_dim).contiguous())}, -1).contiguous();
        const auto packed = gpu::ops::project(input, weights.kv_a).to(kFloat32);
        const auto k = rms_norm_cuda(packed.narrow(2, 0, geometry_.kv_rank).contiguous(), weights.kv_norm, eps);
        const auto k_rope = rotate(packed.narrow(2, geometry_.kv_rank, meta.rotary_dim).contiguous().unsqueeze(2)).squeeze(1);
        const auto kv = gpu::cat({history[i].first, gpu::cat({k, k_rope}, -1).to(kFloat16)}, 1).contiguous();
        const auto& indices = history[i].second;
        const auto local = gpu::arange(tokens, indices.options());
        const auto suffix = gpu::where(local.unsqueeze(1) >= local.unsqueeze(0),
            local + history[i].first.size(1), -1).unsqueeze(0).expand({1, tokens, tokens});
        const auto selected = gpu::cat({indices.unsqueeze(1).expand({1, tokens, indices.size(1)}), suffix}, 2).contiguous();
        auto result = gpu::hy4_flash::selected_attention(q, kv, selected, weights.sinks, geometry_.kv_rank,
            1.0 / std::sqrt(double(meta.head_dim)));
        result = gpu::matmul(result.transpose(1, 2).to(weights.value_b.scalar_type()), weights.value_b.transpose(1, 2))
            .transpose(1, 2).reshape({1, tokens, heads * geometry_.value_head_dim});
        auto output = gpu::ops::project(result * gpu::sigmoid(gpu::ops::project(input, weights.gate)), weights.output);
        if (weights.output_norm.defined()) output = rms_norm_cuda(output.contiguous(), weights.output_norm, eps);
        hidden = hidden + output.to(hidden.scalar_type());
        const auto normalized = rms_norm_cuda(hidden.contiguous(), weights.ffn_norm, eps);
        auto feed = mlp(weights.ffn, normalized.reshape({tokens, config_.hidden_size})).dense().reshape(hidden.sizes());
        hidden = hidden + feed.to(hidden.scalar_type());
    }
    return rms_norm_cuda(hidden.narrow(1, 1, tokens - 1).contiguous(), final_norm, eps);
}

StepSequence<Tensor> Draft::draft_block(MtpState& value, const Tensor& anchor, int depth, bool graph,
        const Tensor& features) const {
    auto& state = this->state<DraftState>(value);
    if (features && features.defined()) append_target_context(value, features, state.position());
    const auto position = state.position();
    if (!state.gather || !state.hidden.defined() || depth < 1 || depth > maximum_draft_depth() || position <= 0 ||
            position + depth >= geometry_.metadata.max_position_embeddings || anchor.numel() != 1 ||
            anchor.scalar_type() != kInt64 || !anchor.device().is_cuda())
        throw std::invalid_argument("invalid DFly2 anchor or target boundary");
    const auto device = anchor.device();
    const auto width = geometry_.kv_rank + geometry_.metadata.rotary_dim;
    const auto selection_rows = geometry_.index_budget + std::min(position, config_.recent_window);
    const auto history_bytes = std::size_t(selection_rows) * (width * sizeof(std::uint16_t) + sizeof(std::int32_t));
    // The gathered histories coexist until the draft graph consumes them.
    BatchGrowth history_growth{{device, history_bytes * (layers.size() + 1)}};
    co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(history_growth)};
    const auto ids = anchor.dense().reshape({1, 1});
    const auto mask = gpu::full({1, depth}, config_.mask_token_id, ids.options());
    const auto embeddings = target_.embedding(gpu::cat({ids, mask}, 1), device.index).dense().to(kBFloat16);
    const auto positions = gpu::arange(position, position + depth + 1, ids.options());
    std::vector<History> history;
    history.reserve(layers.size());
    std::int64_t rows = 0, index_rows = 0;
    for (const auto& layer : layers) {
        auto next = state.gather(layer.layout.target_kv_layer, layer.layout.target_index_layer, position, config_.recent_window);
        rows = std::max(rows, next.first.size(1));
        index_rows = std::max(index_rows, next.second.size(1));
        history.push_back(std::move(next));
    }
    const auto stream = gpu::current_stream(device.index).stream();
    const auto context = gpu::default_context(device.index);
    const auto* option = gpu::env_lookup("TYLOINFER_DFLASH2_GRAPH");
    if (!graph || !context->supports_async_allocations() || (option && option[0] == '0')) {
        co_yield Tensor(block(embeddings, state.hidden, positions, history));
        co_return;
    }
    const auto capacity = std::int64_t(std::bit_ceil(std::uint64_t(rows)));
    const auto index_capacity = std::int64_t(std::bit_ceil(std::uint64_t(index_rows)));
    auto& cell = state.graphs.at(depth - 1);
    if (cell && (cell->stream != stream || cell->capacity < rows || cell->index_capacity < index_rows)) cell.reset();
    if (!cell) {
        co_yield GraphPhase::ready;
        const auto bytes = embeddings.nbytes() + positions.nbytes() + state.hidden.nbytes() +
            layers.size() * (std::size_t(capacity) * width * sizeof(std::uint16_t) +
                std::size_t(index_capacity) * sizeof(std::int32_t));
        co_yield GraphRequest{GraphPhase::admit, nullptr, {{device, bytes}}};
        const gpu::ResidentAllocationScope resident;
        cell = std::make_shared<Graph>(stream, capacity, index_capacity);
        cell->embeddings = gpu::empty_like(embeddings);
        cell->anchor_hidden = gpu::empty_like(state.hidden);
        cell->positions = gpu::empty_like(positions);
        for (const auto& [cache, indices] : history)
            cell->history.emplace_back(gpu::empty({1, capacity, width}, cache.options()),
                gpu::empty({1, index_capacity}, indices.options()));
        cell->window.prepare_pool();
    }
    cell->embeddings.copy_(embeddings);
    cell->anchor_hidden.copy_(state.hidden);
    cell->positions.copy_(positions);
    for (std::size_t i = 0; i < history.size(); ++i) {
        const auto& [cache, indices] = history[i];
        auto& [fixed_cache, fixed_indices] = cell->history[i];
        fixed_cache.narrow(1, 0, cache.size(1)).copy_(cache);
        fixed_indices.fill_(-1);
        fixed_indices.narrow(1, 0, indices.size(1)).copy_(indices);
    }
    if (!cell->window.valid()) {
        auto recording = cell->window.begin_capture();
        while (recording->next()) {
            std::exception_ptr failure;
            bool warm = false;
            try {
                cell->output = block(cell->embeddings, cell->anchor_hidden, cell->positions, cell->history);
                warm = recording->finish();
            } catch (...) { failure = std::current_exception(); }
            if (failure) {
                if (!recording->retry(failure)) std::rethrow_exception(failure);
                warm = true;
            }
            if (warm) {
                cell->output = {};
                recording->release_warm_outputs();
                recording->pause();
                co_yield GraphRequest{GraphPhase::admit, nullptr, recording->growth()};
                recording->resume();
            }
        }
        recording->complete();
        cell->window.retain_result(cell->output);
    }
    if (!cell->window.enqueue_if_device_only()) cell->window.run();
    co_yield Tensor(cell->output);
}

Mlp draft_ffn(const TransformerWeightLoader& loader, const std::string& prefix) {
    Mlp weights;
    weights.down() = loader.linear(prefix + "down_proj.weight");
    weights.gate_up() = loader.gate_up({prefix + "gate_proj.weight", prefix + "up_proj.weight"}, weights.down());
    return assemble_mlp(loader.weights, std::move(weights), DenseFfnRole::predictor);
}

} // namespace

std::unique_ptr<Dfly2> load_dfly2(const CausalModel& model, const Config& target, const RopeCache& rope,
        const ModelSource& source, const weights::Loader& weights, const std::filesystem::path& path) {
    const std::string prefix = "model.dfly_layers.";
    const HfSource draft_source(std::filesystem::is_regular_file(path) ? path.parent_path() : path, prefix);
    auto config = Dfly2Config::from_sources(source, draft_source);
    if ((config.fusion != "none" && config.fusion != "slot0") || config.recent_window > std::numeric_limits<int>::max())
        throw std::invalid_argument("unsupported DFly2 fusion or local window");
    const auto device = weights.placement.target;
    auto key = prefix_cache_compatibility_key(draft_source, target.metadata.max_position_embeddings, device, "dfly2-v1");
    auto draft = std::make_unique<Draft>(model, target, rope, std::move(config), device, std::move(key));
    const auto loader = weights.cache().loader(draft_source, weights.options, weights.placement);
    const TransformerWeightLoader projections{loader};
    const auto dense = [&](const std::string& name) { return loader.tensor(name).dense().contiguous(); };
    draft->final_norm = dense(prefix + "final_norm.weight");
    if (draft->config_.fusion == "slot0") {
        const auto base = prefix + "mtp_fusion.";
        draft->anchor_norm = dense(base + "enorm.weight");
        draft->anchor_hidden_norm = dense(base + "hnorm.weight");
        draft->fusion_gate = dense(base + "gate");
        draft->fuse = loader.weight(base + "eh_proj.weight");
    }
    if (draft->config_.hidden_correction) {
        const auto base = prefix + "hidden_correction.";
        draft->correction_hidden_norm = dense(base + "hidden_norm.weight");
        draft->correction_embedding_norm = dense(base + "embed_norm.weight");
        draft->correction = draft_ffn(projections, base);
    }
    const auto nope = target.metadata.head_dim - target.metadata.rotary_dim;
    for (std::size_t i = 0; i < draft->config_.layers.size(); ++i) {
        const auto root = prefix + std::to_string(i) + ".", attention = root + "self_attn.";
        auto& layer = draft->layers.emplace_back();
        layer.layout = draft->config_.layers[i];
        layer.input_norm = dense(root + "input_layernorm.weight");
        layer.ffn_norm = dense(root + "post_attention_layernorm.weight");
        layer.q_norm = dense(attention + "q_a_layernorm.weight");
        layer.kv_norm = dense(attention + "kv_a_layernorm.weight");
        layer.sinks = dense(attention + "learnable_sink_param");
        if (loader.has(attention + "post_proj_norm.weight")) layer.output_norm = dense(attention + "post_proj_norm.weight");
        layer.q_a = loader.weight(attention + "q_a_proj.weight");
        layer.q_b = loader.weight(attention + "q_b_proj.weight");
        layer.kv_a = loader.weight(attention + "kv_a_proj_with_mqa.weight");
        layer.gate = loader.weight(attention + "linear_gate.weight");
        layer.output = loader.weight(attention + "o_proj.weight");
        auto expanded = loader.native(attention + "kv_b_proj.weight").dense()
            .reshape({layer.layout.heads, nope + target.value_head_dim, target.kv_rank});
        layer.key_b = expanded.narrow(1, 0, nope).contiguous();
        layer.value_b = expanded.narrow(1, nope, target.value_head_dim).contiguous();
        layer.ffn = draft_ffn(projections, root + "mlp.");
    }
    return draft;
}

} // namespace tyloi::models::hy4_flash
