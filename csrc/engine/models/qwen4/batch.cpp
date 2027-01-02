#include "engine/models/qwen4/batch.h"
#include "engine/models/common/mtp.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/qwen4/model.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/models/qwen4/runtime_family.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace tyloi::models::qwen4 {
namespace {

class Request final : public BatchState {
  public:
    explicit Request(const Model& model) : state(model), model_(model) {}
    bool belongs_to(const Model& model) const noexcept { return state.belongs_to(model); }
    models::State* target() noexcept override { return &state; }
    std::int64_t position() const override { return state.position(); }
    std::size_t resident_bytes() const override {
        for (const auto& [name, value] : state.metrics())
            if (name == "kv_cache_bytes")
                return static_cast<std::size_t>(value);
        return 0;
    }
    BatchGrowth initial_growth_bytes() const override {
        BatchGrowth growth;
        for (std::size_t i = 0; i < model_.layers.size(); ++i) {
            const auto& layer = *model_.layers[i];
            if (layer.gdn)
                add_session_growth(growth, layer.device, layer.gdn->request_cache_growth_bytes(state.layers[i]->gdn));
        }
        return growth;
    }
    void initialize() override {
        state.reset(1);
        for (std::size_t i = 0; i < model_.layers.size(); ++i)
            if (const auto& gdn = model_.layers[i]->gdn)
                gdn->initialize_request_cache(state.layers[i]->gdn, false);
    }
    void reset_for_next_request() override { state.reset(1, true); }
    BatchGrowth prefill_growth_bytes(std::int64_t tokens) const override { return state.batch_growth(tokens); }
    engine::PrefillWorkspaceBytes prefill_workspace_bytes(std::int64_t tokens) const override {
        return state.prefill_workspace_bytes(tokens);
    }
    std::vector<tensor::Tensor> storage() const override { return state.storage(); }
    State state;

  private:
    const Model& model_;
};

struct Rows {
    std::vector<tensor::Tensor> current, full;
    std::vector<std::int64_t> offsets{0};
};

Rows prepare(const Model& model, const std::vector<State*>& states, const std::vector<tensor::Tensor>& ids,
             std::span<const VerificationRow> trees = {}) {
    if (!(!states.empty() && states.size() == ids.size()))
        throw std::runtime_error("invalid Qwen4 batch rows");
    Rows result;
    for (std::size_t row = 0; row < states.size(); ++row) {
        auto& state = *states[row];
        const auto& chunk = ids[row];
        if (!(state.belongs_to(model) && chunk.dim() == 2 && chunk.size(0) == 1 && chunk.size(1) > 0 &&
              state.cache_pos >= 0 && chunk.size(1) <= model.max_position_embeddings() - state.cache_pos))
            throw std::runtime_error("invalid Qwen4 batch input");
        state.begin_forward();
        // The full position history survives the numerical workspace.
        const weights::Resident resident;
        auto current = ops::arange(state.cache_pos, state.cache_pos + chunk.size(1), model.device);
        if (!trees.empty()) {
            const auto depths = ops::tree_depths(trees[row].parents, 16, 8);
            if (depths.size() != std::size_t(chunk.size(1)))
                throw std::invalid_argument("Qwen4 tree rows differ");
            std::vector<int64_t> positions;
            for (int depth : depths)
                positions.push_back(state.cache_pos + depth);
            current = ops::tensor(positions, model.device);
        }
        if (state.decode_position_delta)
            current = ops::add(current, state.decode_position_delta);
        result.current.push_back(current);
        result.full.push_back(state.positions ? ops::cat(std::array<tensor::Tensor, 2>{state.positions, current}, -1)
                                              : current);
        result.offsets.push_back(result.offsets.back() + chunk.size(1));
    }
    return result;
}

// Process each request's mutable attention and PLE state independently while
// projecting and applying the FFN across the combined rows.
tensor::Tensor layer(const Layer& weights, const std::vector<State*>& requests, std::size_t index,
                     const std::vector<tensor::Tensor>& ids, const std::vector<tensor::Tensor>& host, const Rows& rows,
                     tensor::Tensor hidden, bool decode, bool batch_projection,
                     const std::vector<std::int64_t>* confirmed_rows = nullptr,
                     const ops::Residual::Result* previous = nullptr, ops::Residual::Result* deferred = nullptr,
                     std::span<const VerificationRow> trees = {}, Ple::TreeBatch* ple_prefetched = nullptr,
                     tensor::Tensor* attention_input = nullptr) {
    const auto axis = decode ? 0 : 1;
    for (std::size_t row = 0; row < requests.size(); ++row) {
        const auto confirmed = confirmed_rows ? (*confirmed_rows)[row] : std::int64_t{0};
        requests[row]->layers[index]->retained_prefix = confirmed > 0 && ids[row].size(1) <= 8;
    }
    if (weights.ple) {
        std::vector<Ple::BatchRow> ple_rows;
        std::vector<Ple::TreeRow> ple_trees;
        for (std::size_t row = 0; row < requests.size(); ++row) {
            const auto first = decode ? std::int64_t(row) : rows.offsets[row];
            const auto last = decode ? first + 1 : rows.offsets[row + 1];
            auto input = ops::slice(hidden, axis, first, last);
            const auto confirmed = confirmed_rows ? (*confirmed_rows)[row] : std::int64_t{0};
            ple_rows.push_back({&requests[row]->layers[index]->ple, input, ids[row], host[row], confirmed,
                                rows.full[row].size(-1) - ids[row].size(1)});
            if (!trees.empty())
                ple_trees.push_back({&requests[row]->layers[index]->ple, input, trees[row].tokens, trees[row].parents});
        }
        tensor::Tensor packed_ple;
        auto values = trees.empty() ? weights.ple->forward_batch(ple_rows)
                                    : weights.ple->forward_tree_batch(ple_trees, hidden, &packed_ple, ple_prefetched);
        if (packed_ple)
            hidden = ops::add(hidden, packed_ple);
        else {
            for (std::size_t row = 0; row < values.size(); ++row)
                values[row] = ops::add(ple_rows[row].input, values[row]);
            hidden = values.size() == 1 ? ops::contiguous(values.front()) : ops::cat(values, axis);
        }
    }
    auto mix = previous ? weights.attention_gr.pre_after(hidden, previous->residual, previous->gate)
                        : weights.attention_gr.pre(hidden);
    if (attention_input)
        *attention_input = mix.mixed;
    const bool any_speculative = confirmed_rows && std::any_of(confirmed_rows->begin(), confirmed_rows->end(),
                                                               [](std::int64_t value) { return value > 0; });
    const bool project = requests.size() > 1 && batch_projection;
    const auto projections =
        project ? (weights.gdn ? weights.gdn->project_inputs(mix.mixed) : weights.qsa->project_inputs(mix.mixed))
                : std::vector<tensor::Tensor>{};
    std::vector<tensor::Tensor> attended;
    std::vector<ops::Gdn::RequestRow> recurrent;
    std::vector<ops::Gdn::TreeRow> gdn_trees;
    std::vector<ops::Qsa::TreeRow> qsa_trees;
    for (std::size_t row = 0; row < requests.size(); ++row) {
        const auto first = decode ? std::int64_t(row) : rows.offsets[row];
        const auto last = decode ? first + 1 : rows.offsets[row + 1];
        auto input = ops::slice(mix.mixed, axis, first, last);
        std::vector<tensor::Tensor> row_projections;
        if (trees.empty())
            for (const auto& value : projections)
                row_projections.push_back(ops::slice(value, axis, first, last));
        auto& state = *requests[row]->layers[index];
        const auto confirmed = confirmed_rows ? (*confirmed_rows)[row] : std::int64_t{0};
        if (!trees.empty()) {
            if (weights.gdn)
                gdn_trees.push_back({&state.gdn, input, std::move(row_projections), trees[row].parents});
            else
                qsa_trees.push_back({state.qsa.get(), input, std::move(row_projections), trees[row].parents,
                                     requests[row]->decode_position_delta});
        } else if (weights.gdn)
            recurrent.push_back(
                {&state.gdn, input, std::move(row_projections), confirmed, rows.full[row].size(-1) - ids[row].size(1)});
        else
            attended.push_back(weights.qsa->forward(*state.qsa, input, rows.current[row], rows.full[row], true, nullptr,
                                                    std::move(row_projections), !project));
    }
    tensor::Tensor packed_attention;
    if (!trees.empty())
        attended = weights.gdn ? weights.gdn->forward_tree_batch(gdn_trees, !project, projections, &packed_attention)
                               : weights.qsa->forward_tree_batch(qsa_trees, !project, trees.front().tuned_width,
                                                                 projections, &packed_attention);
    else if (weights.gdn)
        attended = weights.gdn->forward_batch(recurrent, !project);
    auto attention = packed_attention       ? std::move(packed_attention)
                     : attended.size() == 1 ? ops::contiguous(attended.front())
                                            : ops::cat(attended, axis);
    if (project)
        attention = weights.gdn ? weights.gdn->project_output(attention) : weights.qsa->project_output(attention);
    auto ffn = weights.ffn_gr.pre_after(attention, mix.residual, mix.gate);
    auto output =
        qwen4::feed_forward(weights, ffn.mixed, 0, 0, 0,
                            {any_speculative || !trees.empty(), !trees.empty() && trees.front().tuned_width >= 3});
    if (deferred) {
        *deferred = std::move(ffn);
        return output;
    }
    const auto destination = !decode && !confirmed_rows && trees.empty() ? ffn.residual : tensor::Tensor{};
    return weights.ffn_gr.post(output, ffn.residual, ffn.gate, destination);
}
} // namespace

Batch::Batch(Model& model, const BatchConfig& config, bool batch_attention_projections)
    : model_(model), batch_attention_projections_(batch_attention_projections) {
    if (!(config.slots > 0 && config.slots <= 32))
        throw std::runtime_error("Qwen4 continuous batching supports 1..32 requests");
    for (const auto& layer : model.layers)
        if (!(layer->device == model.device))
            throw std::runtime_error("Qwen4 continuous batching requires one device");
}

bool Batch::supports_tree_verification(BatchState& state, std::int64_t rows) const noexcept {
    const auto* request = state_if<Request>(&state, model_);
    return request && request->state.supports_tree(rows);
}
BatchGrowth Batch::step_growth(std::span<const BatchGrowthRow> rows, const ForwardOptions& options) const {
    BatchGrowth result;
    for (const auto& row : rows) {
        const auto& request = checked_state<Request>(row.state, model_);
        const auto growth =
            row.tree ? request.state.tree_growth(row.tokens) : models::Batch::step_growth(std::span{&row, 1}, options);
        for (const auto& [device, bytes] : growth)
            add_session_growth(result, device, bytes);
    }
    return result;
}

std::unique_ptr<BatchState> Batch::make_state(std::int64_t) { return std::make_unique<Request>(model_); }
bool Batch::supports_prefill_workspace_loan() const { return model_.device.is_cuda(); }
std::size_t Batch::prefill_row_bytes() const {
    return std::size_t(model_.metadata.hidden_size) * model_.metadata.hc_mult * sizeof(float) * 8;
}

std::vector<State*> Batch::active(std::span<const BatchRow> rows) const {
    std::vector<State*> result;
    for (const auto& row : rows)
        if (row.eligible) {
            auto& request = checked_state<Request>(row.state, model_);
            if (request.position() != row.position)
                throw std::invalid_argument("Qwen4 batch decode position mismatch");
            result.push_back(&request.state);
        }
    return result;
}

StepSequence<std::vector<Decoded>> Batch::prefill(std::vector<BatchState*> batch, std::vector<tensor::Tensor> ids) {
    return forward(std::move(batch), std::move(ids), false);
}

StepSequence<std::vector<Decoded>> Batch::verify(std::vector<BatchState*> batch, std::vector<tensor::Tensor> ids,
                                                 std::span<const VerificationRow> rows) {
    const bool tree = std::ranges::any_of(rows, [](const auto& row) { return !row.parents.empty(); });
    return forward(std::move(batch), std::move(ids), true,
                   tree ? std::vector<VerificationRow>(rows.begin(), rows.end()) : std::vector<VerificationRow>{});
}

StepSequence<std::vector<Decoded>> Batch::forward(std::vector<BatchState*> batch, std::vector<tensor::Tensor> ids,
                                                  bool verify, std::vector<VerificationRow> trees) {
    std::vector<State*> requests;
    requests.reserve(batch.size());
    for (auto* value : batch)
        requests.push_back(&checked_state<Request>(value, model_).state);
    if (!(!requests.empty() && requests.size() == ids.size()))
        throw std::runtime_error(verify ? "invalid Qwen4 verification rows" : "invalid Qwen4 batch rows");
    std::vector<std::int64_t> confirmed;
    if (verify && trees.empty()) {
        confirmed.assign(ids.size(), 0);
        for (std::size_t row = 0; row < requests.size(); ++row) {
            if (!(ids[row].dim() == 2 && ids[row].size(0) == 1 && ids[row].size(1) > 0))
                throw std::runtime_error("invalid Qwen4 verification row");
            if (requests[row]->speculative_start >= 0)
                throw std::runtime_error("Qwen4 verification has a pending speculative pass");
            if (ids[row].size(1) > 1 && requests[row]->cache_pos <= 0)
                throw std::runtime_error("Qwen4 speculative verification requires a non-empty prefix");
        }
        for (std::size_t row = 0; row < requests.size(); ++row) {
            if (ids[row].size(1) <= 1)
                continue;
            confirmed[row] = 1;
            requests[row]->speculative_start = requests[row]->cache_pos;
            requests[row]->speculative_confirmed = 1;
        }
    }
    auto packed = ids.size() == 1 ? ops::contiguous(ids.front()) : ops::cat(ids, 1);
    auto all_ids = verify ? ops::copy(packed, model_.device) : packed;
    auto all_host = verify ? std::move(packed) : ops::copy(all_ids, tensor::Device(tensor::kCPU));
    std::vector<tensor::Tensor> host;
    host.reserve(requests.size());
    std::int64_t offset = 0;
    for (auto& row : ids) {
        const auto end = offset + row.size(1);
        host.push_back(ops::slice(all_host, 1, offset, end));
        if (verify)
            row = ops::slice(all_ids, 1, offset, end);
        offset = end;
    }
    if (!trees.empty()) {
        if (trees.size() != requests.size())
            throw std::invalid_argument("Qwen4 tree batch count differs");
        for (std::size_t row = 0; row < trees.size(); ++row) {
            if (!requests[row]->supports_tree(ids[row].size(1)) ||
                trees[row].tokens.size() != std::size_t(ids[row].size(1)))
                throw std::invalid_argument("Qwen4 tree batch geometry is unsupported");
            if (trees[row].parents.empty()) {
                for (int node = 0; node < ids[row].size(1); ++node)
                    trees[row].parents.push_back(node - 1);
            }
        }
    }
    auto rows = prepare(model_, requests, ids, trees);
    struct TreeGuard {
        std::vector<State*> requests;
        bool published = false;
        ~TreeGuard() {
            if (!published)
                for (auto* state : requests) {
                    try {
                        state->resolve_tree(-1);
                    } catch (...) {
                    }
                }
        }
    } guard;
    if (!trees.empty()) {
        guard.requests = requests;
        for (std::size_t row = 0; row < requests.size(); ++row)
            requests[row]->tree_parents = trees[row].parents;
    }
    // Tree rows already own their host tokens, independently of device-token mirroring.
    const bool ple_prefetch =
        (model_.device.is_metal() || requests.size() == 1) && (!verify || model_.host_tokens || !trees.empty());
    std::vector<std::optional<Ple::TreeBatch>> ple_pipeline(model_.layers.size());
    const auto prefetch_ple = [&](std::size_t index) {
        if (index < model_.layers.size() && model_.layers[index]->ple) {
            std::vector<Ple::TreeRow> packed;
            for (std::size_t row = 0; row < requests.size(); ++row)
                if (trees.empty())
                    model_.layers[index]->ple->prefetch_tokens(requests[row]->layers[index]->ple, host[row]);
                else
                    packed.push_back({&requests[row]->layers[index]->ple, {}, trees[row].tokens, trees[row].parents});
            if (!packed.empty())
                ple_pipeline[index].emplace(model_.layers[index]->ple->prefetch_tree_batch(packed));
        }
    };
    if (ple_prefetch) {
        if (verify) {
            for (std::size_t i = 0; i < model_.layers.size(); ++i)
                prefetch_ple(i);
        } else {
            prefetch_ple(0);
        }
    }
    auto hidden = model_.repeat_hidden(model_.embed_tokens(all_ids), model_.metadata.hc_mult);
    const auto* draft = model_.predictor();
    const bool want_raw = std::ranges::any_of(requests, [](const State* state) { return bool(state->predictor); });
    const auto targets = want_raw && draft ? draft->target_layers() : std::span<const std::int64_t>{};
    const auto tap_tail = targets.empty() || verify ? 0 : draft->target_context_window();
    std::vector<std::uint8_t> tap_rows;
    if (tap_tail)
        for (const auto* state : requests)
            tap_rows.push_back(bool(state->predictor));
    const auto tap_plan = target_tap_plan(model_.config.variant);
    PackedTargetTaps taps(targets, tap_plan.streams(model_.metadata.hc_mult), model_.device, rows.offsets, tap_tail,
                          tap_rows);
    const auto* confirmed_rows = verify && trees.empty() ? &confirmed : nullptr;
    std::optional<ops::Residual::Result> pending;
    for (std::size_t i = 0; i < model_.layers.size(); ++i) {
        co_yield LayerEvent{LayerEvent::Phase::begin,
                            requests.size() > 1 ? LayerEvent::Mode::packed : LayerEvent::Mode::single};
        if (ple_prefetch && !verify)
            prefetch_ple(i + 1);
        tensor::Tensor attention_input;
        std::optional<ops::Residual::Result> next;
        if (!profiling::active() &&
            (model_.device.is_cuda() || (model_.device.is_metal() && rows.offsets.back() <= 64)) &&
            i + 1 < model_.layers.size() && !tap_plan.needs_output(taps, i) && !model_.layers[i + 1]->ple &&
            model_.layers[i + 1]->attention_gr.can_chain(pending ? pending->residual : hidden))
            next.emplace();
        hidden = layer(*model_.layers[i], requests, i, ids, host, rows, std::move(hidden), false, true, confirmed_rows,
                       pending ? &*pending : nullptr, next ? &*next : nullptr, trees,
                       ple_pipeline[i] ? &*ple_pipeline[i] : nullptr, tap_plan.input_slot(taps, i, attention_input));
        ple_pipeline[i].reset();
        pending = std::move(next);
        tap_plan.capture(taps, i, attention_input, hidden);
        ops::schedule_layer(hidden, i);
        co_yield LayerEvent{LayerEvent::Phase::end};
    }
    auto raw = taps.finish((verify || want_raw) ? hidden : tensor::Tensor{});
    hidden = model_.final_mixer->pre(hidden, ops::ResidualRole::final).mixed;
    auto logits =
        verify ? ops::softcap(model_.logits(hidden, false), model_.metadata.final_logit_softcapping) : tensor::Tensor{};
    std::vector<Decoded> result;
    for (std::size_t row = 0; row < requests.size(); ++row) {
        Decoded decoded;
        decoded.hidden = verify ? ops::slice(hidden, 1, rows.offsets[row], rows.offsets[row + 1])
                                : ops::slice(hidden, 1, rows.offsets[row + 1] - 1, rows.offsets[row + 1]);
        if (raw && (verify || requests[row]->predictor))
            decoded.raw = taps.row(raw, row);
        if (verify)
            decoded.logits = ops::slice(logits, 1, rows.offsets[row], rows.offsets[row + 1]);
        result.push_back(std::move(decoded));
        if (trees.empty()) {
            requests[row]->finish_forward(rows.full[row], 1, ids[row].size(1));
            requests[row]->cache_pos += ids[row].size(1);
        }
    }
    guard.published = true;
    co_yield std::move(result);
}

tensor::Tensor Batch::decode(std::span<const BatchRow> rows, tensor::Tensor ids, const tensor::Tensor& host_ids) {
    auto requests = active(rows);
    if (!(!requests.empty() && ids.dim() == 2 && ids.size(0) == std::int64_t(requests.size()) && ids.size(1) == 1))
        throw std::runtime_error("invalid Qwen4 batch input");
    auto host_all = host_ids ? host_ids : ops::copy(ids, tensor::Device(tensor::kCPU));
    std::vector<tensor::Tensor> chunks, host;
    for (std::size_t row = 0; row < requests.size(); ++row) {
        chunks.push_back(ops::slice(ids, 0, row, row + 1));
        host.push_back(ops::slice(host_all, 0, row, row + 1));
    }
    auto positions = prepare(model_, requests, chunks);
    if (model_.device.is_metal())
        for (std::size_t i = 0; i < model_.layers.size(); ++i)
            if (model_.layers[i]->ple)
                for (std::size_t row = 0; row < requests.size(); ++row)
                    model_.layers[i]->ple->prefetch_tokens(requests[row]->layers[i]->ple, host[row]);
    auto hidden = model_.repeat_hidden(model_.embed_tokens(ids), model_.metadata.hc_mult);
    const auto* draft = model_.predictor();
    const bool want_raw = std::ranges::any_of(rows, [](const auto& row) { return row.eligible && row.raw_output; });
    const auto tap_plan = target_tap_plan(model_.config.variant);
    TargetTaps taps(want_raw && draft ? draft->target_layers() : std::span<const std::int64_t>{},
                    tap_plan.streams(model_.metadata.hc_mult), model_.device);
    std::optional<ops::Residual::Result> pending;
    for (std::size_t i = 0; i < model_.layers.size(); ++i) {
        const auto& weights = *model_.layers[i];
        const bool project = batch_attention_projections_ && (weights.gdn || !model_.device.is_cuda());
        tensor::Tensor attention_input;
        std::optional<ops::Residual::Result> next;
        if (model_.device.is_metal() && !profiling::active() && i + 1 < model_.layers.size() &&
            !tap_plan.needs_output(taps, i) && !model_.layers[i + 1]->ple &&
            model_.layers[i + 1]->attention_gr.can_chain(pending ? pending->residual : hidden))
            next.emplace();
        hidden = layer(weights, requests, i, chunks, host, positions, std::move(hidden), true, project, nullptr,
                       pending ? &*pending : nullptr, next ? &*next : nullptr, {}, nullptr,
                       tap_plan.input_slot(taps, i, attention_input));
        pending = std::move(next);
        tap_plan.capture(taps, i, attention_input, hidden);
        ops::schedule_layer(hidden, i);
    }
    const auto raw = taps.finish(hidden);
    std::int64_t index = 0;
    for (const auto& row : rows)
        if (row.eligible) {
            if (row.raw_output)
                *row.raw_output = ops::slice(raw, 0, index, index + 1);
            ++index;
        }
    auto final = model_.final_mixer->pre(hidden, ops::ResidualRole::final).mixed;
    auto logits = ops::reshape(ops::softcap(model_.logits(final, false), model_.metadata.final_logit_softcapping),
                               {std::int64_t(requests.size()), -1});
    for (std::size_t row = 0; row < requests.size(); ++row) {
        requests[row]->finish_forward(positions.full[row], 1, 1);
        ++requests[row]->cache_pos;
    }
    return logits;
}
} // namespace tyloi::models::qwen4
