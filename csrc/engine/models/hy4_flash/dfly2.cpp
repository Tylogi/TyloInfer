#include "engine/weights/loader.h"
#include "dfly2.h"
#include "dfly2_config.h"
#include "config.h"
#include "engine/ops/latent.h"

#if TYLOINFER_HAS_CUDA
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/hy4_flash/attention.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/attention/launch.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/rope/rope.h"

#endif
#include "engine/models/causal_model.h"
#include "engine/models/common/load.h"
#include "engine/models/session/codec.h"
#include "engine/models/source/hf_source.h"
#include "engine/residency.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <limits>
#include <map>
#include <tuple>

namespace tyloi::models::hy4_flash {
namespace {

#if TYLOINFER_HAS_CUDA
namespace gpu = tyloi::cuda;
#endif

tensor::Tensor norm(const tensor::Tensor& value, const tensor::Tensor& weight, double eps) {
    return ops::rms_norm(value, weight, eps, 0, value.device().is_metal() ? value.scalar_type() : tensor::kFloat32);
}

struct DraftLayer {
    Dfly2LayerConfig layout;
    tensor::Tensor input_norm, q_norm, kv_norm, ffn_norm, output_norm, key_b, value_b, sinks;
    tensor::Tensor q_a, q_b, kv_a, gate, output;
    std::vector<tensor::Tensor> projections;
    Mlp ffn;
};

#if TYLOINFER_HAS_CUDA
struct Graph {
    cudaStream_t stream;
    std::int64_t capacity, index_capacity;
    gpu::DecodeWindow window;
    tensor::DenseTensor embeddings, anchor_hidden, positions, output;
    std::vector<Dfly2::History> history;

    Graph(cudaStream_t stream, std::int64_t capacity, std::int64_t index_capacity)
        : stream(stream), capacity(capacity), index_capacity(index_capacity), window(stream) {}
};

#else
struct Graph {};

#endif
class DraftState final : public MtpState {
  public:
    DraftState(const Dfly2& owner, Dfly2::Gather gather) : MtpState(owner), gather(std::move(gather)) {}
    std::int64_t position() const noexcept override { return cursor; }
    std::vector<tensor::Tensor> storage() const override {
        return hidden.defined() ? std::vector<tensor::Tensor>{hidden} : std::vector<tensor::Tensor>{};
    }
    void release_graphs() noexcept override { graphs = {}; }

    Dfly2::Gather gather;
    tensor::Tensor hidden;
    std::int64_t cursor = 0;
    std::array<std::shared_ptr<Graph>, memory::kMaximumBlockwiseDraftDepth> graphs;
};

class DraftRestore final : public Restore {
  public:
    DraftRestore(DraftState& state, const MtpSessionState& snapshot, tensor::Device device, std::int64_t width)
        : state_(state), source_(snapshot.last_target_hidden), device_(device), position_(snapshot.cache_pos) {
        const auto* layers = std::get_if<std::vector<KvSnapshot>>(&snapshot.payload);
        if (!layers || !layers->empty() || position_ <= 0 || !source_ || !source_.device().is_cpu() ||
            source_.dim() != 3 || source_.size(0) != 1 || source_.size(1) != 1 || source_.size(2) != width ||
            !source_.is_contiguous())
            throw std::invalid_argument("invalid DFly2 session hidden state");
        const auto type = source_.scalar_type();
        if (type != tensor::kFloat16 && type != tensor::kBFloat16 && type != tensor::kFloat32)
            throw std::invalid_argument("invalid DFly2 session hidden state");
    }
    BatchGrowth growth() const override {
        const auto converted = source_.scalar_type() == tensor::kBFloat16 ? 0 : source_.numel() * sizeof(std::uint16_t);
        return {{device_, source_.nbytes() + converted}};
    }
    void stage() override {

#if TYLOINFER_HAS_CUDA
        const gpu::ResidentAllocationScope resident;
#endif

        target_ = ops::copy(source_, device_);
        hidden_ = ops::cast(target_, tensor::kBFloat16);
    }
    std::vector<tensor::Tensor> storage() const override { return {target_, hidden_}; }
    tensor::Tensor target_hidden() const override { return target_; }
    void publish() noexcept override {
        state_.hidden = std::move(hidden_);
        state_.cursor = position_;
    }

  private:
    DraftState& state_;
    tensor::Tensor source_;
    tensor::Device device_;
    std::int64_t position_;
    tensor::Tensor target_, hidden_;
};

class Draft final : public Dfly2 {
  public:
    Draft(const CausalModel& target, const Config& geometry, const ops::RopeTable& rope, Dfly2Config config,
          tensor::Device device, std::string cache_key)
        : target_(target), geometry_(geometry), rope_(rope), config_(std::move(config)), device_(device),
          cache_key_(std::move(cache_key)) {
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
    int maximum_draft_depth() const noexcept override { return memory::kMaximumBlockwiseDraftDepth; }
    std::int64_t target_context_window() const noexcept override { return 1; }

    void reset(MtpState& value, std::int64_t batch) const override {
        if (batch != 1)
            throw std::invalid_argument("DFly2 state requires one sequence");
        auto& state = this->state<DraftState>(value);
        state.hidden = {};
        state.cursor = 0;
    }
    MtpStep step(MtpState&, const tensor::Tensor&, const tensor::Tensor&, const tensor::Tensor&,
                 const ForwardOptions&) const override {
        throw std::logic_error("DFly2 requires block drafting");
    }
    void trim_cache_to(MtpState& value, std::int64_t position) const override {
        if (position != state<DraftState>(value).position())
            throw std::invalid_argument("DFly2 retains only the committed target boundary");
    }
    void seed_target_context(MtpState& value, const tensor::Tensor& hidden, std::int64_t tokens) const override {
        auto& next = state<DraftState>(value);
        if (next.cursor || tokens < hidden.size(1))
            throw std::invalid_argument("invalid DFly2 seed boundary");
        remember(next, hidden, tokens);
    }
    void append_target_context(MtpState& value, const tensor::Tensor& hidden, std::int64_t start) const override {
        auto& next = state<DraftState>(value);
        // Prefill can skip rows older than the predictor's entire context window.
        if (start < next.cursor || !hidden || hidden.dim() != 3 || hidden.size(1) < target_context_window() ||
            start > geometry_.metadata.max_position_embeddings ||
            hidden.size(1) > geometry_.metadata.max_position_embeddings - start)
            throw std::invalid_argument("invalid DFly2 target history position");
        remember(next, hidden, start + hidden.size(1));
    }
    MtpSessionState capture_session_state(const MtpState& value, std::int64_t position,
                                          const tensor::Tensor& hidden) const override {
        const auto& current = state<DraftState>(value);
        if (position <= 0 || position != current.cursor || hidden.dim() != 3 || hidden.size(0) != 1 ||
            hidden.size(1) != 1 || hidden.size(2) != config_.hidden_size)
            throw std::invalid_argument("invalid DFly2 session checkpoint");
        MtpSessionState saved;
        saved.cache_pos = position;
        saved.last_target_hidden = ops::copy(ops::contiguous(hidden), tensor::Device{tensor::kCPU});
        saved.bytes = saved.last_target_hidden.nbytes();
        return saved;
    }
    std::optional<MtpSessionState> capture_host_session_state(const MtpState& value, std::int64_t position,
                                                              const tensor::Tensor& hidden) const override {
        return capture_session_state(value, position, hidden);
    }
    std::unique_ptr<Restore> prepare_restore(MtpState& value, const MtpSessionState& snapshot) const override {
        return std::make_unique<DraftRestore>(state<DraftState>(value), snapshot, device_, config_.hidden_size);
    }
    tensor::Tensor corrected_hidden(const tensor::Tensor& hidden, const tensor::Tensor& previous) const {
        auto corrected = hidden;
        const auto eps = geometry_.metadata.rms_norm_eps;
        if (config_.hidden_correction) {
            const auto embedding =
                ops::cast(target_.embedding(previous, corrected.device().index), corrected.scalar_type());
            const auto joined = ops::cat(std::array{norm(ops::contiguous(corrected), correction_hidden_norm, eps),
                                                    norm(ops::contiguous(embedding), correction_embedding_norm, eps)},
                                         -1);
            auto residual = ops::reshape(mlp(correction, ops::reshape(joined, {-1, joined.size(-1)})),
                                         {corrected.size(0), corrected.size(1), corrected.size(2)});
            corrected = ops::add(corrected, ops::cast(residual, corrected.scalar_type()));
        }
        return corrected;
    }
    tensor::Tensor draft_next(MtpState&, const tensor::Tensor& hidden, const tensor::Tensor& previous) const override {
        return target_.logits(corrected_hidden(hidden, previous));
    }
    bool queues_greedy_draft() const noexcept override { return device_.is_metal(); }
    StepSequence<MtpDraft> greedy_draft(const CausalModel&, MtpRow, int, const ForwardOptions&) const override;
    StepSequence<std::vector<MtpDraft>> greedy_draft_batch(const CausalModel&, std::span<const MtpGreedyRow>,
                                                           const ForwardOptions&) const override;

    StepSequence<tensor::Tensor> draft_block(MtpState& value, const tensor::Tensor& anchor, int depth, bool graph,
                                             const tensor::Tensor& features) const override;

    const CausalModel& target_;
    const Config& geometry_;
    const ops::RopeTable& rope_;
    const Dfly2Config config_;
    const tensor::Device device_;
    std::string cache_key_;
    std::vector<std::int64_t> index_layers_;
    tensor::Tensor final_norm, anchor_norm, anchor_hidden_norm, fusion_gate, correction_hidden_norm,
        correction_embedding_norm;
    tensor::Tensor fuse;
    Mlp correction;
    std::vector<DraftLayer> layers;

  private:
    void remember(DraftState& state, const tensor::Tensor& hidden, std::int64_t end) const {
        if (!hidden || hidden.dim() != 3 || hidden.size(0) != 1 || hidden.size(1) <= 0 ||
            hidden.size(2) != config_.hidden_size)
            throw std::invalid_argument("invalid DFly2 target features");
        state.hidden = ops::clone(ops::contiguous(
            ops::cast(ops::slice(hidden, 1, hidden.size(1) - 1, (hidden.size(1) - 1) + (1)), tensor::kBFloat16)));
        state.cursor = end;
    }
    tensor::Tensor block(tensor::Tensor embedding, const tensor::Tensor& hidden, const tensor::Tensor& positions,
                         const std::vector<History>& history) const;
};

tensor::Tensor Draft::block(tensor::Tensor hidden, const tensor::Tensor& previous, const tensor::Tensor& positions,
                            const std::vector<History>& history) const {
    const auto& meta = geometry_.metadata;
    const auto batch = hidden.size(0), tokens = hidden.size(1);
    const auto eps = meta.rms_norm_eps;
    if (config_.fusion == "slot0") {
        const auto anchor = ops::contiguous(ops::slice(hidden, 1, 0, (0) + (1)));
        const auto joined =
            ops::cat(std::array{norm(anchor, anchor_norm, eps), norm(previous, anchor_hidden_norm, eps)}, -1);
        const auto projected = ops::add(anchor, ops::multiply(fusion_gate, ops::project(joined, fuse)));
        hidden = ops::cat(
            std::array{ops::cast(projected, tensor::kBFloat16), ops::slice(hidden, 1, 1, (1) + (tokens - 1))}, 1);
    }
    const auto rotate = [&](const tensor::Tensor& input) {
        return ops::pool_rotary(ops::transpose(input, 1, 2), positions, rope_);
    };
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& weights = layers[i];
        const auto heads = weights.layout.heads;
        const auto input = norm(ops::contiguous(hidden), weights.input_norm, eps);
        const auto projected = device_.is_metal() ? ops::project_group(input, weights.projections)
                                                  : std::vector<tensor::Tensor>{ops::project(input, weights.q_a),
                                                                                ops::project(input, weights.kv_a),
                                                                                ops::project(input, weights.gate)};
        const auto low = norm(ops::contiguous(projected[0]), weights.q_norm, eps);
        auto query = ops::reshape(ops::project(low, weights.q_b), {batch, tokens, heads, meta.head_dim});
        if (!device_.is_metal())
            query = ops::cast(query, tensor::kFloat32);
        const auto q = ops::latent_query_projection(
            query, weights.key_b, positions, rope_,
            device_.is_cuda() ? std::optional<tensor::ScalarType>{tensor::kFloat32} : std::nullopt);
        const auto packed = ops::cast(projected[1], tensor::kFloat32);
        const auto k = norm(ops::contiguous(ops::slice(packed, 2, 0, (0) + (geometry_.kv_rank))), weights.kv_norm, eps);
        const auto k_rope = ops::select(
            rotate(ops::unsqueeze(
                ops::contiguous(ops::slice(packed, 2, geometry_.kv_rank, (geometry_.kv_rank) + (meta.rotary_dim))), 2)),
            1, 0);
        const auto kv = ops::contiguous(ops::cat(
            std::array{history[i].first, ops::cast(ops::cat(std::array{k, k_rope}, -1), tensor::kFloat16)}, 1));
        const auto& indices = history[i].second;
        const auto selected = ops::draft_latent_selection(indices, tokens, history[i].first.size(1));
        auto result = ops::selected_latent_attention(q, kv, selected, weights.sinks, geometry_.kv_rank,
                                                     1.0 / std::sqrt(double(meta.head_dim)));
        result = ops::latent_value_projection(result, weights.value_b, projected[2],
                                              device_.is_cuda() ? tensor::kFloat32 : hidden.scalar_type());
        auto output = ops::project(result, weights.output);
        if (weights.output_norm.defined())
            output = norm(ops::contiguous(output), weights.output_norm, eps);
        hidden = ops::add(hidden, ops::cast(output, hidden.scalar_type()));
        const auto normalized = norm(ops::contiguous(hidden), weights.ffn_norm, eps);
        auto feed = ops::reshape(mlp(weights.ffn, ops::reshape(normalized, {batch * tokens, config_.hidden_size})),
                                 {hidden.size(0), hidden.size(1), hidden.size(2)});
        hidden = ops::add(hidden, ops::cast(feed, hidden.scalar_type()));
    }
    return norm(ops::contiguous(ops::slice(hidden, 1, 1, (1) + (tokens - 1))), final_norm, eps);
}

StepSequence<MtpDraft> Draft::greedy_draft(const CausalModel& model, MtpRow row, int depth,
                                           const ForwardOptions& options) const {
    if (!device_.is_metal() || &model != &target_)
        co_return;
    const auto anchor = ops::read_integers(row.ids);
    if (anchor.size() != 1)
        throw std::invalid_argument("DFly2 greedy anchor must contain one token");
    const std::array rows{MtpGreedyRow{row.state, row.hidden, anchor.front(), depth, row.context}};
    auto pass = greedy_draft_batch(model, rows, options);
    while (auto step = pass.next()) {
        if (step.graph)
            co_yield *step.graph;
        else if (step.value)
            co_yield std::move(step.value->front());
    }
}

StepSequence<std::vector<MtpDraft>>
Draft::greedy_draft_batch(const CausalModel& model, std::span<const MtpGreedyRow> rows, const ForwardOptions&) const {
    if (!device_.is_metal() || &model != &target_ || rows.empty())
        co_return;
    std::map<int, std::vector<std::size_t>> groups;
    std::vector<DraftState*> states;
    std::size_t history_bytes = 0;
    const auto width = geometry_.kv_rank + geometry_.metadata.rotary_dim;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        if (!row.state || !row.state->belongs_to(*this) || row.depth < 1 || row.depth > maximum_draft_depth() ||
            row.anchor < 0 || row.anchor >= geometry_.metadata.vocab_size)
            throw std::invalid_argument("invalid DFly2 greedy batch row");
        auto& current = state<DraftState>(*row.state);
        if (std::find(states.begin(), states.end(), &current) != states.end())
            throw std::invalid_argument("DFly2 greedy batch repeats a request");
        if (row.context)
            append_target_context(current, row.context, current.position());
        if (!current.gather || !current.hidden || current.position() <= 0 ||
            current.position() + row.depth >= geometry_.metadata.max_position_embeddings)
            throw std::invalid_argument("invalid DFly2 greedy target boundary");
        states.push_back(&current);
        groups[row.depth].push_back(i);
        const auto selected = geometry_.index_budget + config_.recent_window;
        history_bytes +=
            2 * std::size_t(selected) * (width * sizeof(std::uint16_t) + sizeof(std::int32_t)) * (layers.size() + 1);
    }
    {
        // GCC 11/12 cannot lower a member-dependent initializer list in co_yield.
        GraphRequest admission{GraphPhase::admit};
        admission.growth.emplace_back(device_, history_bytes);
        co_yield std::move(admission);
    }
    std::vector<MtpDraft> result(rows.size());
    for (const auto& [depth, members] : groups) {
        const auto count = std::int64_t(members.size());
        std::vector<std::int64_t> anchors;
        std::vector<tensor::Tensor> previous, positions;
        std::vector<std::vector<History>> gathered(layers.size());
        for (const auto i : members) {
            const auto& current = *states[i];
            anchors.push_back(rows[i].anchor);
            previous.push_back(current.hidden);
            positions.push_back(
                ops::reshape(ops::arange(current.position(), current.position() + depth + 1, device_), {1, depth + 1}));
            for (std::size_t layer = 0; layer < layers.size(); ++layer) {
                const auto& layout = layers[layer].layout;
                gathered[layer].push_back(current.gather(layout.target_kv_layer, layout.target_index_layer,
                                                         current.position(), config_.recent_window));
            }
        }
        std::vector<History> histories;
        for (const auto& rows : gathered) {
            std::int64_t length = 0, selected = 0;
            for (const auto& [cache, indices] : rows) {
                length = std::max(length, cache.size(1));
                selected = std::max(selected, indices.size(1));
            }
            std::vector<tensor::Tensor> caches, indices;
            for (const auto& [cache, ids] : rows) {
                caches.push_back(
                    cache.size(1) == length
                        ? cache
                        : ops::cat(std::array{cache,
                                              ops::zeros(std::array<std::int64_t, 3>{1, length - cache.size(1), width},
                                                         cache.options())},
                                   1));
                indices.push_back(
                    ids.size(1) == selected
                        ? ids
                        : ops::cat(std::array{ids, ops::cast(
                                                       ops::full(std::array<std::int64_t, 2>{1, selected - ids.size(1)},
                                                                 -1, device_),
                                                       tensor::kInt32)},
                                   1));
            }
            histories.emplace_back(ops::cat(caches, 0), ops::cat(indices, 0));
        }
        auto pending = ops::reshape(ops::tensor(std::span<const std::int64_t>{anchors}, device_), {count, 1});
        auto ids = ops::cat(
            std::array{pending, ops::full(std::array<std::int64_t, 2>{count, depth}, config_.mask_token_id, device_)},
            1);
        auto hidden = block(ops::cast(target_.embedding(ids, device_.index), tensor::kBFloat16), ops::cat(previous, 0),
                            ops::cat(positions, 0), histories);
        std::vector<tensor::Tensor> tokens{pending};
        for (int step = 0; step < depth; ++step) {
            auto corrected = corrected_hidden(ops::slice(hidden, 1, step, step + 1), pending);
            auto logits = target_.logits(corrected);
            pending = ops::reshape(ops::cast(ops::sample_greedy(ops::reshape(logits, {count, -1})), tensor::kInt64),
                                   {count, 1});
            tokens.push_back(pending);
        }
        auto proposals = ops::cat(tokens, 1);
        for (std::size_t lane = 0; lane < members.size(); ++lane)
            result[members[lane]].ids = ops::slice(proposals, 0, lane, lane + 1);
    }
    co_yield std::move(result);
}

StepSequence<tensor::Tensor> Draft::draft_block(MtpState& value, const tensor::Tensor& anchor, int depth, bool graph,
                                                const tensor::Tensor& features) const {
    auto& state = this->state<DraftState>(value);
    if (features && features.defined())
        append_target_context(value, features, state.position());
    const auto position = state.position();
    if (!state.gather || !state.hidden.defined() || depth < 1 || depth > maximum_draft_depth() || position <= 0 ||
        position + depth >= geometry_.metadata.max_position_embeddings || anchor.numel() != 1 ||
        anchor.scalar_type() != tensor::kInt64 || anchor.device().is_cpu())
        throw std::invalid_argument("invalid DFly2 anchor or target boundary");
    const auto device = anchor.device();
    const auto width = geometry_.kv_rank + geometry_.metadata.rotary_dim;
    const auto selection_rows = geometry_.index_budget + std::min(position, config_.recent_window);
    const auto history_bytes = std::size_t(selection_rows) * (width * sizeof(std::uint16_t) + sizeof(std::int32_t));
    // The gathered histories coexist until the draft graph consumes them.
    BatchGrowth history_growth{{device, history_bytes * (layers.size() + 1)}};
    co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(history_growth)};
    const auto ids = ops::reshape(anchor, {1, 1});
    const auto mask = ops::full(std::array<std::int64_t, 2>{1, depth}, config_.mask_token_id, device);
    const auto embeddings =
        ops::cast(target_.embedding(ops::cat(std::array{ids, mask}, 1), device.index), tensor::kBFloat16);
    const auto positions = ops::arange(position, position + depth + 1, device);
    std::vector<History> history;
    history.reserve(layers.size());
    std::int64_t rows = 0, index_rows = 0;
    for (const auto& layer : layers) {
        auto next = state.gather(layer.layout.target_kv_layer, layer.layout.target_index_layer, position,
                                 config_.recent_window);
        rows = std::max(rows, next.first.size(1));
        index_rows = std::max(index_rows, next.second.size(1));
        history.push_back(std::move(next));
    }
#if TYLOINFER_HAS_CUDA
    const auto stream = gpu::current_stream(device.index).stream();
    const auto context = gpu::default_context(device.index);
    if (!graph || !context->supports_async_allocations()) {
        co_yield tensor::Tensor(block(embeddings, state.hidden, positions, history));
        co_return;
    }
    const auto capacity = std::int64_t(std::bit_ceil(std::uint64_t(rows)));
    const auto index_capacity = std::int64_t(std::bit_ceil(std::uint64_t(index_rows)));
    auto& cell = state.graphs.at(depth - 1);
    if (cell && (cell->stream != stream || cell->capacity < rows || cell->index_capacity < index_rows))
        cell.reset();
    if (!cell) {
        co_yield GraphPhase::ready;
        const auto bytes = embeddings.nbytes() + positions.nbytes() + state.hidden.nbytes() +
                           layers.size() * (std::size_t(capacity) * width * sizeof(std::uint16_t) +
                                            std::size_t(index_capacity) * sizeof(std::int32_t));
        {
            GraphRequest admission{GraphPhase::admit};
            admission.growth.emplace_back(device, bytes);
            co_yield std::move(admission);
        }
        const gpu::ResidentAllocationScope resident;
        cell = std::make_shared<Graph>(stream, capacity, index_capacity);
        cell->embeddings = gpu::empty_like(embeddings.dense());
        cell->anchor_hidden = gpu::empty_like(state.hidden.dense());
        cell->positions = gpu::empty_like(positions.dense());
        for (const auto& [cache, indices] : history)
            cell->history.emplace_back(gpu::empty({1, capacity, width}, cache.options()),
                                       gpu::empty({1, index_capacity}, indices.options()));
        cell->window.prepare_pool();
    }
    cell->embeddings.copy_(embeddings.dense());
    cell->anchor_hidden.copy_(state.hidden.dense());
    cell->positions.copy_(positions.dense());
    for (std::size_t i = 0; i < history.size(); ++i) {
        const auto& [cache, indices] = history[i];
        auto& [fixed_cache, fixed_indices] = cell->history[i];
        ops::copy_into(ops::slice(fixed_cache, 1, 0, cache.size(1)), cache);
        ops::fill(fixed_indices, -1);
        ops::copy_into(ops::slice(fixed_indices, 1, 0, indices.size(1)), indices);
    }
    if (!cell->window.valid()) {
        auto recording = cell->window.begin_capture();
        while (recording->next()) {
            std::exception_ptr failure;
            bool warm = false;
            try {
                cell->output = block(cell->embeddings, cell->anchor_hidden, cell->positions, cell->history).dense();
                warm = recording->finish();
            } catch (...) {
                failure = std::current_exception();
            }
            if (failure) {
                if (!recording->retry(failure))
                    std::rethrow_exception(failure);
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
    if (!cell->window.enqueue_if_device_only())
        cell->window.run();
    co_yield tensor::Tensor(cell->output);
#else
    co_yield block(embeddings, state.hidden, positions, history);

#endif
}

Mlp draft_ffn(const TransformerWeightLoader& loader, const std::string& prefix) {
    Mlp weights;
    weights.down() = loader.linear(prefix + "down_proj.weight");
    weights.gate_up() = loader.gate_up({prefix + "gate_proj.weight", prefix + "up_proj.weight"}, weights.down());
    return assemble_mlp(loader.weights, std::move(weights), DenseFfnRole::predictor);
}

} // namespace

std::unique_ptr<Dfly2> load_dfly2(const CausalModel& model, const Config& target, const ops::RopeTable& rope,
                                  const ModelSource& source, const weights::Loader& weights,
                                  const std::filesystem::path& path) {
    const std::string prefix = "model.dfly_layers.";
    const HfSource draft_source(std::filesystem::is_regular_file(path) ? path.parent_path() : path, prefix);
    auto config = Dfly2Config::from_sources(source, draft_source);
    if ((config.fusion != "none" && config.fusion != "slot0") || config.recent_window > std::numeric_limits<int>::max())
        throw std::invalid_argument("unsupported DFly2 fusion or local window");
    const auto device = weights.placement.target;
    auto key = prefix_cache_compatibility_key(draft_source, target.metadata.max_position_embeddings, device, "dfly2");
    auto draft = std::make_unique<Draft>(model, target, rope, std::move(config), device, std::move(key));
    const auto loader = tyloi::weights::Loader(draft_source, weights.residency, weights.options, weights.placement);
    const TransformerWeightLoader projections{loader};
    const auto dense = [&](const std::string& name) { return ops::contiguous(loader.tensor(name)); };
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
        if (loader.has(attention + "post_proj_norm.weight"))
            layer.output_norm = dense(attention + "post_proj_norm.weight");
        layer.projections = device.is_metal()
                                ? loader.group({attention + "q_a_proj.weight", attention + "kv_a_proj_with_mqa.weight",
                                                attention + "linear_gate.weight"})
                                : std::vector<tensor::Tensor>{loader.weight(attention + "q_a_proj.weight"),
                                                              loader.weight(attention + "kv_a_proj_with_mqa.weight"),
                                                              loader.weight(attention + "linear_gate.weight")};
        layer.q_a = layer.projections[0];
        layer.q_b = loader.weight(attention + "q_b_proj.weight");
        layer.kv_a = layer.projections[1];
        layer.gate = layer.projections[2];
        layer.output = loader.weight(attention + "o_proj.weight");
        auto expanded = ops::reshape(loader.native(attention + "kv_b_proj.weight"),
                                     {layer.layout.heads, nope + target.value_head_dim, target.kv_rank});
        layer.key_b = ops::contiguous(ops::slice(expanded, 1, 0, (0) + (nope)));
        layer.value_b = ops::contiguous(ops::slice(expanded, 1, nope, (nope) + (target.value_head_dim)));
        if (device.is_metal()) {
            layer.key_b = ops::cast(layer.key_b, tensor::kFloat16);
            layer.value_b = ops::cast(layer.value_b, tensor::kFloat16);
        }
        std::tie(layer.key_b, layer.value_b) =
            ops::prepare_latent_weights(ops::transpose(layer.key_b, 1, 2), layer.value_b);
        ops::prepare_latent_projection(layer.q_norm, layer.kv_norm, layer.key_b, layer.value_b, rope, target.kv_rank,
                                       target.metadata.rms_norm_eps);
        layer.ffn = draft_ffn(projections, root + "mlp.");
    }
    return draft;
}

} // namespace tyloi::models::hy4_flash
