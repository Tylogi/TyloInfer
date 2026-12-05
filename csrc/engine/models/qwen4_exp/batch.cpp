#include "engine/models/qwen4_exp/batch.h"
#include "engine/models/common/mtp.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/qwen4_exp/ops.h"
#include "engine/weights/cache/workspace.h"

#include <algorithm>
#include <array>
#include <stdexcept>
#include <utility>

namespace tyloi::models::qwen4_exp {
namespace {

class Request final : public BatchState {
public:
    explicit Request(const Model& model) : state(model), model_(model) {}
    models::State* target() noexcept override { return &state; }
    std::int64_t position() const override { return state.position(); }
    std::size_t resident_bytes() const override {
        for (const auto& [name, value] : state.metrics())
            if (name == "kv_cache_bytes") return static_cast<std::size_t>(value);
        return 0;
    }
    BatchGrowth initial_growth_bytes() const override {
        BatchGrowth growth;
        for (std::size_t i = 0; i < model_.layers.size(); ++i) {
            const auto& layer = *model_.layers[i];
            if (layer.gdn) add_session_growth(growth, layer.device,
                layer.gdn->request_cache_growth_bytes(state.layers[i]->gdn));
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
    BatchGrowth prefill_growth_bytes(std::int64_t tokens) const override {
        return state.batch_growth(tokens);
    }
    engine::PrefillWorkspaceBytes prefill_workspace_bytes(std::int64_t tokens) const override {
        return state.prefill_workspace_bytes(tokens);
    }
    std::vector<Tensor> storage() const override { return state.storage(); }
    State state;
private:
    const Model& model_;
};

struct Rows {
    std::vector<Tensor> current, full;
    std::vector<std::int64_t> offsets{0};
};

Rows prepare(const Model& model, const std::vector<State*>& states, const std::vector<Tensor>& ids) {
    if (!(!states.empty() && states.size() == ids.size()))
        throw std::runtime_error("invalid Qwen4 batch rows");
    Rows result;
    for (std::size_t row = 0; row < states.size(); ++row) {
        auto& state = *states[row];
        const auto& chunk = ids[row];
        if (!(state.belongs_to(model) && chunk.dim() == 2 && chunk.size(0) == 1 &&
            chunk.size(1) > 0 && state.cache_pos >= 0 &&
            chunk.size(1) <= model.max_position_embeddings() - state.cache_pos))
            throw std::runtime_error("invalid Qwen4 batch input");
        state.begin_forward();
        // The full position history survives the numerical workspace.
        const weights::Resident resident;
        auto current = ops::arange(state.cache_pos, state.cache_pos + chunk.size(1), model.device);
        if (state.decode_position_delta) current = ops::add(current, state.decode_position_delta);
        result.current.push_back(current);
        result.full.push_back(state.positions
            ? ops::cat(std::array<Tensor, 2>{state.positions, current}, -1) : current);
        result.offsets.push_back(result.offsets.back() + chunk.size(1));
    }
    return result;
}

// Process each request's mutable attention and PLE state independently while
// projecting and applying the FFN across the combined rows.
Tensor layer(const Layer& weights, const std::vector<State*>& requests, std::size_t index,
        const std::vector<Tensor>& ids, const std::vector<Tensor>& host, const Rows& rows,
        Tensor hidden, bool decode, bool batch_projection,
        const std::vector<std::int64_t>* confirmed_rows = nullptr, Tensor* attention_input = nullptr) {
    const auto axis = decode ? 0 : 1;
    for (std::size_t row = 0; row < requests.size(); ++row) {
        const auto confirmed = confirmed_rows ? (*confirmed_rows)[row] : std::int64_t{0};
        requests[row]->layers[index]->retained_prefix =
            confirmed > 0 && ids[row].size(1) <= 8;
    }
    if (weights.ple) {
        std::vector<Tensor> values;
        for (std::size_t row = 0; row < requests.size(); ++row) {
            const auto first = decode ? std::int64_t(row) : rows.offsets[row];
            const auto last = decode ? first + 1 : rows.offsets[row + 1];
            auto input = ops::slice(hidden, axis, first, last);
            const auto confirmed = confirmed_rows ? (*confirmed_rows)[row] : std::int64_t{0};
            auto ple = weights.ple->forward(requests[row]->layers[index]->ple, input,
                ids[row], true, confirmed, host[row],
                rows.full[row].size(-1) - ids[row].size(1));
            values.push_back(ops::add(input, ple));
        }
        hidden = values.size() == 1 ? ops::contiguous(values.front()) : ops::cat(values, axis);
    }
    auto mix = weights.attention_gr.pre(hidden);
    if (attention_input) *attention_input = mix.mixed;
    const bool any_speculative = confirmed_rows && std::any_of(
        confirmed_rows->begin(), confirmed_rows->end(), [](std::int64_t value) { return value > 0; });
    // A speculative GDN row must use its journal-aware request path.  This
    // disables only the grouped GDN projection; QSA keeps the shared path.
    const bool project = requests.size() > 1 && batch_projection &&
        !(weights.gdn && any_speculative);
    const auto projections = project ? (weights.gdn ? weights.gdn->project_inputs(mix.mixed)
        : weights.qsa->project_inputs(mix.mixed)) : std::vector<Tensor>{};
    std::vector<Tensor> attended;
    for (std::size_t row = 0; row < requests.size(); ++row) {
        const auto first = decode ? std::int64_t(row) : rows.offsets[row];
        const auto last = decode ? first + 1 : rows.offsets[row + 1];
        auto input = ops::slice(mix.mixed, axis, first, last);
        std::vector<Tensor> row_projections;
        for (const auto& value : projections) row_projections.push_back(ops::slice(value, axis, first, last));
        auto& state = *requests[row]->layers[index];
        const auto confirmed = confirmed_rows ? (*confirmed_rows)[row] : std::int64_t{0};
        if (weights.gdn && (confirmed > 0 || !project)) {
            attended.push_back(weights.gdn->forward(state.gdn, input, true, confirmed,
                rows.full[row].size(-1) - ids[row].size(1)));
        } else {
            attended.push_back(weights.gdn
                ? weights.gdn->forward_chunk(state.gdn, input, true,
                    std::move(row_projections), !project)
                : weights.qsa->forward(*state.qsa, input, rows.current[row], rows.full[row], true,
                    nullptr, std::move(row_projections), !project));
        }
    }
    auto attention = attended.size() == 1 ? ops::contiguous(attended.front()) : ops::cat(attended, axis);
    if (project) attention = weights.gdn ? weights.gdn->project_output(attention)
                                        : weights.qsa->project_output(attention);
    auto ffn = weights.ffn_gr.pre_after(attention, mix.residual, mix.gate);
    auto output = tyloi::models::qwen4_exp::feed_forward(weights, ffn.mixed);
    const auto destination = !decode && !confirmed_rows ? ffn.residual : Tensor{};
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

std::unique_ptr<BatchState> Batch::make_state(std::int64_t) { return std::make_unique<Request>(model_); }
bool Batch::supports_prefill_workspace_loan() const { return model_.device.is_cuda(); }
std::size_t Batch::prefill_row_bytes() const {
    return std::size_t(model_.metadata.hidden_size) * model_.metadata.hc_mult * sizeof(float) * 8;
}

std::vector<State*> Batch::active(std::span<const BatchRow> rows) const {
    std::vector<State*> result;
    for (const auto& row : rows) if (row.eligible) {
        auto* request = dynamic_cast<Request*>(row.state);
        if (!(request && request->state.belongs_to(model_) && request->position() == row.position))
            throw std::runtime_error("Qwen4 batch decode position mismatch");
        result.push_back(&request->state);
    }
    return result;
}

StepSequence<std::vector<Decoded>> Batch::prefill(std::vector<BatchState*> batch,
        std::vector<Tensor> ids) {
    return forward(std::move(batch), std::move(ids), false);
}

StepSequence<std::vector<Decoded>> Batch::verify(std::vector<BatchState*> batch,
        std::vector<Tensor> ids, std::span<const VerificationRow>) {
    return forward(std::move(batch), std::move(ids), true);
}

StepSequence<std::vector<Decoded>> Batch::forward(std::vector<BatchState*> batch,
        std::vector<Tensor> ids, bool verify) {
    std::vector<State*> requests;
    requests.reserve(batch.size());
    for (auto* value : batch) {
        auto* request = dynamic_cast<Request*>(value);
        if (!(request && request->state.belongs_to(model_)))
            throw std::runtime_error("Qwen4 batch state belongs to a different model");
        requests.push_back(&request->state);
    }
    if (!(!requests.empty() && requests.size() == ids.size()))
        throw std::runtime_error(verify ? "invalid Qwen4 verification rows" : "invalid Qwen4 batch rows");
    std::vector<std::int64_t> confirmed;
    if (verify) {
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
            if (ids[row].size(1) <= 1) continue;
            confirmed[row] = 1;
            requests[row]->speculative_start = requests[row]->cache_pos;
            requests[row]->speculative_confirmed = 1;
        }
    }
    auto packed = ids.size() == 1 ? ops::contiguous(ids.front()) : ops::cat(ids, 1);
    auto all_ids = verify ? ops::copy(packed, model_.device) : packed;
    auto all_host = verify ? std::move(packed) : ops::copy(all_ids, Device(kCPU));
    std::vector<Tensor> host;
    host.reserve(requests.size());
    std::int64_t offset = 0;
    for (auto& row : ids) {
        const auto end = offset + row.size(1);
        host.push_back(ops::slice(all_host, 1, offset, end));
        if (verify) row = ops::slice(all_ids, 1, offset, end);
        offset = end;
    }
    auto rows = prepare(model_, requests, ids);
    // Prefill already has host token IDs for the row reader.
    const bool single_ple_prefetch = requests.size() == 1 && (!verify || model_.host_tokens);
    const auto prefetch_ple = [&](std::size_t index) {
        if (index < model_.layers.size() && model_.layers[index]->ple)
            model_.layers[index]->ple->prefetch_tokens(requests.front()->layers[index]->ple, host.front());
    };
    if (single_ple_prefetch) {
        if (verify) {
            for (std::size_t i = 0; i < model_.layers.size(); ++i) prefetch_ple(i);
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
    if (tap_tail) for (const auto* state : requests) tap_rows.push_back(bool(state->predictor));
    PackedTargetTaps taps(targets, 1, model_.device, rows.offsets, tap_tail, tap_rows);
    const auto* confirmed_rows = verify ? &confirmed : nullptr;
    for (std::size_t i = 0; i < model_.layers.size(); ++i) {
        co_yield LayerEvent{LayerEvent::Phase::begin, requests.size() > 1 ? LayerEvent::Mode::packed : LayerEvent::Mode::single};
        if (single_ple_prefetch && !verify) prefetch_ple(i + 1);
        const auto target_layer = std::int64_t(i) - 1;
        Tensor attention_input;
        hidden = layer(*model_.layers[i], requests, i, ids, host, rows,
            std::move(hidden), false, true, confirmed_rows,
            taps.contains(target_layer) ? &attention_input : nullptr);
        taps.capture(target_layer, attention_input);
        co_yield LayerEvent{LayerEvent::Phase::end};
    }
    auto raw = taps.finish((verify || want_raw) ? hidden : Tensor{});
    hidden = model_.final_mixer->pre(hidden, ops::ResidualRole::final).mixed;
    auto logits = verify ? ops::softcap(model_.logits(hidden, false),
        model_.metadata.final_logit_softcapping) : Tensor{};
    std::vector<Decoded> result;
    for (std::size_t row = 0; row < requests.size(); ++row) {
        Decoded decoded;
        decoded.hidden = verify
            ? ops::slice(hidden, 1, rows.offsets[row], rows.offsets[row + 1])
            : ops::slice(hidden, 1, rows.offsets[row + 1] - 1, rows.offsets[row + 1]);
        if (raw && (verify || requests[row]->predictor))
            decoded.raw = taps.row(raw, row);
        if (verify)
            decoded.logits = ops::slice(logits, 1, rows.offsets[row], rows.offsets[row + 1]);
        result.push_back(std::move(decoded));
        requests[row]->finish_forward(rows.full[row], 1, ids[row].size(1));
        requests[row]->cache_pos += ids[row].size(1);
    }
    co_yield std::move(result);
}

Tensor Batch::decode(std::span<const BatchRow> rows, Tensor ids, const Tensor& host_ids) {
    auto requests = active(rows);
    if (!(!requests.empty() && ids.dim() == 2 && ids.size(0) == std::int64_t(requests.size()) &&
        ids.size(1) == 1))
        throw std::runtime_error("invalid Qwen4 batch input");
    auto host_all = host_ids ? host_ids : ops::copy(ids, Device(kCPU));
    std::vector<Tensor> chunks, host;
    for (std::size_t row = 0; row < requests.size(); ++row) {
        chunks.push_back(ops::slice(ids, 0, row, row + 1));
        host.push_back(ops::slice(host_all, 0, row, row + 1));
    }
    auto positions = prepare(model_, requests, chunks);
    auto hidden = model_.repeat_hidden(model_.embed_tokens(ids), model_.metadata.hc_mult);
    const auto* draft = model_.predictor();
    const bool want_raw = std::ranges::any_of(rows, [](const auto& row) { return row.eligible && row.raw_output; });
    TargetTaps taps(want_raw && draft ? draft->target_layers() : std::span<const std::int64_t>{},
        1, model_.device);
    for (std::size_t i = 0; i < model_.layers.size(); ++i) {
        const auto& weights = *model_.layers[i];
        const bool project = batch_attention_projections_ && (weights.gdn || !model_.device.is_cuda());
        const auto target_layer = std::int64_t(i) - 1;
        Tensor attention_input;
        hidden = layer(weights, requests, i, chunks, host, positions, std::move(hidden), true, project,
            nullptr, taps.contains(target_layer) ? &attention_input : nullptr);
        taps.capture(target_layer, attention_input);
    }
    const auto raw = taps.finish(hidden);
    std::int64_t index = 0;
    for (const auto& row : rows) if (row.eligible) {
        if (row.raw_output) *row.raw_output = ops::slice(raw, 0, index, index + 1);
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
} // namespace tyloi::models::qwen4_exp
