#include "engine/models/qwen4/predictor.h"
#include "engine/models/qwen4/state.h"
#include "engine/models/session/state.h"
#include "engine/models/qwen4/layer.h"
#include "engine/config.h"
#include "engine/ops/ops.h"
#include "engine/ops/residual.h"
#include "engine/ops/ffn.h"
#include "engine/ops/qsa.h"
#include "engine/weights/layout/prefetch.h"
#include <algorithm>
#include <array>
#include <limits>
#include <stdexcept>

namespace tyloi::models::qwen4 {

static void reset_layer_predictor(PredictorState& request, const std::vector<std::unique_ptr<Layer>>& layers,
                                  std::int64_t batch, bool reuse) {
    if (batch <= 0 || request.layer_states.size() != layers.size())
        throw std::invalid_argument("invalid predictor reset geometry");
    const bool retain = reuse && request.batch == batch;
    if (!retain)
        request.release_graphs();
    for (std::size_t i = 0; i < layers.size(); ++i) {
        request.layer_states[i]->retain_graph_storage = retain;
        request.layer_states[i]->reset(*layers[i]);
    }
    for (auto& position : request.positions)
        position = {};
    std::fill(request.lengths.begin(), request.lengths.end(), 0);
    request.batch = batch;
}

PredictorState::PredictorState(const Predictor& owner, bool initialize_layers)
    : MtpState(owner), owner(owner), positions(owner.layers.size()), lengths(owner.layers.size(), 0) {
    if (initialize_layers)
        for (const auto& layer : owner.layers)
            layer_states.push_back(std::make_unique<LayerState>(*layer));
}
PredictorState::~PredictorState() = default;
int64_t PredictorState::position() const noexcept { return lengths.empty() ? 0 : lengths.front(); }
std::vector<tensor::Tensor> PredictorState::storage() const {
    std::vector<tensor::Tensor> result;
    const auto add = [&](const tensor::Tensor& value) {
        if (value.defined())
            result.push_back(value);
    };
    for (const auto& value : positions)
        add(value);
    for (std::size_t i = 0; i < layer_states.size(); ++i) {
        const auto& layer = *owner.layers[i];
        const auto& state = *layer_states[i];
        if (layer.qsa)
            for (const auto& value : layer.qsa->storage(*state.qsa))
                add(value);
        if (layer.gdn)
            for (const auto& value : layer.gdn->storage(state.gdn))
                add(value);
        if (layer.ple) {
            add(state.ple.conv);
            add(state.ple.saved_conv);
            for (const auto& value : state.ple.saved_prefix_conv)
                add(value);
        }
    }
    return result;
}
std::unique_ptr<tyloi::models::MtpState> Predictor::make_state() const {
    if (!weights_ready())
        throw std::logic_error("Qwen4 predictor weights are not loaded");
    return std::make_unique<PredictorState>(*this);
}
Predictor::Predictor() = default;
Predictor::~Predictor() = default;
Predictor::Predictor(Predictor&&) noexcept = default;
Predictor& Predictor::operator=(Predictor&&) noexcept = default;

tensor::Tensor Predictor::embed(tensor::Tensor ids) const {
    auto normalized = ::tyloi::ops::contiguous(::tyloi::ops::copy(::tyloi::ops::cast(ids, tensor::kInt64), device));
    ::tyloi::ops::ProfileRange range("model.embed", normalized.device());
    auto output = ::tyloi::ops::embedding(normalized, embedding);
    range.finish();
    return output;
}

tensor::Tensor Predictor::logits(tensor::Tensor hidden) const {
    ::tyloi::ops::ProfileRange range("model.lm_head", hidden.device());
    if (draft_output) {
        auto subset = ops::project(hidden, draft_output);
        std::vector<std::int64_t> shape;
        for (std::int64_t i = 0; i < subset.dim(); ++i)
            shape.push_back(subset.size(i));
        shape.back() = config.vocab;
        auto logits = ops::empty(shape, subset.options());
        ops::fill(logits, -std::numeric_limits<float>::infinity());
        ops::index_copy(logits, -1, draft_token_ids, subset);
        range.finish();
        return logits;
    }
    auto projected = ::tyloi::ops::project(hidden, output);
    range.finish();
    return ::tyloi::ops::softcap(projected, softcap);
}

tensor::Tensor Predictor::fuse(const tensor::Tensor& hidden, tensor::Tensor embeddings) const {
    const auto b = hidden.size(0), t = hidden.size(1);
    auto e = ops::project(ops::rms_norm(embeddings, embedding_norm, config.eps, 1.0, embeddings.scalar_type()),
                          embedding_fusion);
    // Release prior-stage tensors before later projections allocate.
    embeddings = {};
    auto normalized = ops::rms_norm(hidden, hidden_norm, config.eps, 1.0, hidden.scalar_type());
    auto streams = ops::project(ops::reshape(normalized, {b, t, config.streams, config.hidden}), hidden_fusion);
    return ops::reshape(ops::add(streams, ops::unsqueeze(e, -2)), {b, t, config.streams * config.hidden});
}

void Predictor::validate_positions(const tensor::Tensor& positions, int64_t batch, int64_t tokens) {
    if (!positions.defined())
        return;
    const auto dims = positions.dim();
    if (!((dims == 1 && positions.size(0) == tokens) ||
          (dims == 2 && (positions.size(0) == 3 || positions.size(0) == 4) && positions.size(1) == tokens) ||
          (dims == 3 && (positions.size(0) == 3 || positions.size(0) == 4) &&
           (positions.size(1) == 1 || positions.size(1) == batch) && positions.size(2) == tokens)))
        throw std::runtime_error("Qwen4 MTP positions require [T]/[3,T]/[4,T]/[3,B,T]/[4,B,T]");
}

tensor::Tensor Predictor::normalize_positions(const tensor::Tensor& positions, int64_t batch, int64_t tokens) const {
    validate_positions(positions, batch, tokens);
    auto current = ops::cast(ops::copy(positions, device), tensor::kInt32);
    if (current.dim() == 1)
        current = ops::expand(ops::reshape(current, {1, 1, tokens}), {3, 1, tokens});
    else if (current.dim() == 2)
        current = ops::unsqueeze(current, 1);
    if (current.size(0) == 4)
        current = ops::slice(current, 0, 1, 4);
    return ops::contiguous(ops::expand(current, {3, batch, tokens}));
}

std::size_t Predictor::position_growth(const tensor::Tensor& positions, int64_t batch, int64_t tokens) const {
    const auto multiply = [](std::size_t a, std::size_t b) {
        if (b && a > std::numeric_limits<std::size_t>::max() / b)
            throw std::overflow_error("predictor position growth overflow");
        return a * b;
    };
    std::size_t result = 0;
    const auto add = [&](std::size_t bytes) {
        if (bytes > std::numeric_limits<std::size_t>::max() - result)
            throw std::overflow_error("predictor position growth overflow");
        result += bytes;
    };
    if (positions.defined()) {
        if (positions.device() != device)
            add(positions.nbytes());
        if (positions.scalar_type() != tensor::kInt32)
            add(multiply(std::size_t(positions.numel()), sizeof(std::int32_t)));
    } else {
        add(multiply(std::size_t(tokens), sizeof(std::int64_t)));
        add(multiply(std::size_t(tokens), sizeof(std::int32_t)));
    }
    add(multiply(multiply(multiply(std::size_t(3), std::size_t(batch)), std::size_t(tokens)), sizeof(std::int32_t)));
    return result;
}

void Predictor::reset(tyloi::models::MtpState& value, int64_t next_batch) const {
    reset_layer_predictor(state<PredictorState>(value), layers, next_batch, false);
}

void Predictor::reset_for_request(tyloi::models::MtpState& value, int64_t next_batch) const {
    reset_layer_predictor(state<PredictorState>(value), layers, next_batch, true);
}

std::vector<std::pair<tensor::Device, std::size_t>>
Predictor::growth(const tyloi::models::MtpState& value, const tensor::Tensor& hidden, const tensor::Tensor& ids,
                  const tensor::Tensor& positions, const tyloi::models::ForwardOptions&) const {
    const auto& request = state<PredictorState>(value);
    if (!(!layers.empty() && request.layer_states.size() == layers.size() && ids.dim() == 2 && ids.size(0) > 0 &&
          ids.size(1) > 0 && hidden.dim() == 3 && hidden.size(0) == ids.size(0) && hidden.size(1) == ids.size(1) &&
          hidden.size(2) == hidden_norm.numel()))
        throw std::runtime_error("invalid Qwen4 predictor growth geometry");
    const auto b = ids.size(0), t = ids.size(1);
    const bool reset = request.batch && request.batch != b;
    const auto start = reset ? 0 : request.lengths.front();
    if (!(start >= 0 && start <= config.maximum && t <= config.maximum - start))
        throw std::runtime_error("predictor history exceeds context capacity");
    std::vector<std::pair<tensor::Device, std::size_t>> result;
    const auto add = [&](tensor::Device target, std::size_t bytes) {
        if (!bytes)
            return;
        add_session_growth(result, target, bytes);
    };
    const auto multiply = [](std::size_t a, std::size_t b) {
        if (b && a > std::numeric_limits<std::size_t>::max() / b)
            throw std::overflow_error("predictor position growth overflow");
        return a * b;
    };
    if (hidden.device() != device)
        add(device, hidden.nbytes());
    add(device, position_growth(positions, b, t));
    if (!reset && request.positions.front().defined())
        add(device,
            multiply(multiply(multiply(std::size_t(3), std::size_t(b)), std::size_t(start + t)), sizeof(std::int32_t)));
    const auto& block = *layers.front();
    const auto& layer_state = *request.layer_states.front();
    if (block.qsa) {
        const auto& qsa = *layer_state.qsa;
        const bool exit_graph = !reset && block.device.is_cuda() && block.qsa->graph_exit_growth_bytes(qsa);
        add(block.device, exit_graph ? block.qsa->exit_growth(qsa, t) : block.qsa->allocation_bytes(qsa, b, t, reset));
    }
    return result;
}

std::pair<tensor::Tensor, tensor::Tensor>
Predictor::evaluate(tyloi::models::MtpState& value, const tensor::Tensor& hidden, const tensor::Tensor& ids,
                    int64_t depth, bool cache, const tensor::Tensor& supplied_positions,
                    const tensor::Tensor& supplied_embeddings, bool history_only) const {
    auto& request = state<PredictorState>(value);
    if (!(!history_only || (cache && layers.size() == 1)))
        throw std::runtime_error("cache-only MTP priming requires a single predictor layer");
    if (!(ids.dim() == 2 && ids.size(0) > 0 && ids.size(1) > 0 && hidden.dim() == 3 && hidden.size(0) == ids.size(0) &&
          hidden.size(1) == ids.size(1) && hidden.size(2) == hidden_norm.numel()))
        throw std::runtime_error("Qwen4-Exp MTP input geometry mismatch");
    const auto b = ids.size(0), t = ids.size(1);
    validate_positions(supplied_positions, b, t);
    const auto capacity = config.maximum;
    const auto count = int64_t(request.lengths.size());
    if (!(count > 0 && b > 0 && t > 0))
        throw std::runtime_error("invalid predictor geometry");
    const auto layer = (depth % count + count) % count;
    if (cache && request.batch && request.batch != b)
        reset(value, b);
    const auto start = cache ? request.lengths[layer] : 0;
    if (!(start >= 0 && t <= capacity - start))
        throw std::runtime_error("predictor history exceeds context capacity");
    auto embeds = supplied_embeddings.defined() ? supplied_embeddings : embed(ids);
    if (!(embeds.dim() == 3 && embeds.size(0) == b && embeds.size(1) == t && embeds.size(2) == config.hidden))
        throw std::runtime_error("Qwen4-Exp MTP embedding shape mismatch");
    std::array<tensor::Tensor, 2> pos;
    {
        // Full positions persist across predictor priming tiles and must
        // not occupy expert storage borrowed by this prefill phase.
        weights::Resident resident;
        auto current = normalize_positions(
            supplied_positions.defined() ? supplied_positions : ::tyloi::ops::arange(start, start + t, device), b, t);
        const std::array<tensor::Tensor, 2> segments{request.positions[layer], current};
        auto full = cache && request.positions[layer].defined() ? ops::cat(segments, -1) : current;
        pos = {current, full};
    }
    auto x = fuse(hidden, std::move(embeds));
    tensor::Tensor multi;
    {
        auto& block = *layers[layer];
        auto& qsa = *request.layer_states[layer]->qsa;
        if (block.device.is_cuda() && block.qsa->graph_exit_growth_bytes(qsa)) {
            request.release_graphs();
            block.qsa->leave_graph(qsa);
        }
        // Teacher-forced rows each receive the target hidden state. Only
        // the attention input contributes persistent predictor history;
        // attention readout, FFN and final mixer have no consumer here.
        if (history_only) {
            auto mix = block.attention_gr.pre(x);
            block.qsa->forward(*request.layer_states[layer]->qsa, mix.mixed, pos[0], pos[1], true, nullptr, {}, true,
                               true);
            multi = tensor::Tensor{};
        } else {
            auto [attention_input, attention_residual, attention_gate] = block.attention_gr.pre(x);
            auto attention_output =
                block.qsa->forward(*request.layer_states[layer]->qsa, attention_input, pos[0], pos[1], cache);
            x = block.attention_gr.post(attention_output, attention_residual, attention_gate);
            attention_output = {};
            auto [ffn_input, ffn_residual, ffn_gate] = block.ffn_gr.pre(x);
            auto ffn_output = feed_forward(block, ffn_input);
            multi = block.ffn_gr.post(ffn_output, ffn_residual, ffn_gate);
        }
    }
    x = {};
    auto result = history_only ? tensor::Tensor{} : final_mixer->pre(multi).mixed;
    if (cache) {
        request.positions[layer] = pos[1];
        request.batch = b;
        request.lengths[layer] = start + t;
    }
    return {std::move(result), std::move(multi)};
}

tyloi::models::MtpStep Predictor::step(tyloi::models::MtpState& value, const tensor::Tensor& input_hidden,
                                       const tensor::Tensor& input_ids, const tensor::Tensor& input_positions,
                                       const tyloi::models::ForwardOptions&) const {
    auto result = evaluate(value, input_hidden, input_ids, 0, true, input_positions);
    auto projected =
        draft_output
            ? logits(ops::contiguous(ops::slice(result.first, 1, result.first.size(1) - 1, result.first.size(1))))
            : tensor::Tensor{};
    return {std::move(result.first), std::move(result.second), std::move(projected)};
}

std::vector<tyloi::models::MtpStep> Predictor::batch_step(std::span<const tyloi::models::MtpRow> rows,
                                                          const tyloi::models::ForwardOptions&) const {
    if (!(!rows.empty() && !layers.empty()))
        throw std::runtime_error("invalid Qwen4 predictor batch");

    const auto& block = *layers.front();
    if (!(block.qsa && rows.size() <= static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max())))
        throw std::runtime_error("Qwen4 predictor batch requires QSA layers");

    std::vector<PredictorState*> requests;
    std::vector<tensor::Tensor> hidden_rows, id_rows, current_positions, full_positions;
    requests.reserve(rows.size());
    hidden_rows.reserve(rows.size());
    id_rows.reserve(rows.size());
    current_positions.reserve(rows.size());
    full_positions.reserve(rows.size());

    for (const auto& row : rows) {
        auto& request = checked_state<PredictorState>(row.state, *this);
        if (!(request.layer_states.size() == layers.size() && request.positions.size() == layers.size() &&
              request.lengths.size() == layers.size() && request.batch <= 1 && row.hidden.dim() == 3 &&
              row.hidden.size(0) == 1 && row.hidden.size(1) == 1 && row.hidden.size(2) == hidden_norm.numel() &&
              row.ids.dim() == 2 && row.ids.size(0) == 1 && row.ids.size(1) == 1))
            throw std::runtime_error("invalid Qwen4 predictor batch row geometry");
        if (!(request.layer_states.front() && request.layer_states.front()->qsa))
            throw std::runtime_error("Qwen4 predictor batch state has no QSA cache");
        if (!(request.lengths.front() >= 0 && request.lengths.front() <= config.maximum - 1))
            throw std::runtime_error("Qwen4 predictor batch history exceeds context capacity");

        requests.push_back(&request);
        hidden_rows.push_back(ops::copy(row.hidden, device));
        id_rows.push_back(ops::contiguous(ops::copy(ops::cast(row.ids, tensor::kInt64), device)));

        auto current =
            normalize_positions(row.positions.defined() ? row.positions
                                                        : ::tyloi::ops::arange(request.lengths.front(),
                                                                               request.lengths.front() + 1, device),
                                1, 1);
        current_positions.push_back(current);
        full_positions.push_back(request.positions.front().defined()
                                     ? ops::cat(std::array<tensor::Tensor, 2>{request.positions.front(), current}, -1)
                                     : current);
    }

    auto ids = ops::cat(id_rows, 0);
    auto hidden = ops::cat(hidden_rows, 0);
    auto x = fuse(hidden, embed(ids));
    auto [attention_input, attention_residual, attention_gate] = block.attention_gr.pre(x);
    auto projections = block.qsa->project_inputs(attention_input);
    std::vector<tensor::Tensor> attended;
    attended.reserve(rows.size());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        std::vector<tensor::Tensor> row_projections;
        row_projections.reserve(projections.size());
        for (const auto& projection : projections)
            row_projections.push_back(
                ops::slice(projection, 0, static_cast<std::int64_t>(index), static_cast<std::int64_t>(index + 1)));
        auto& qsa = *requests[index]->layer_states.front()->qsa;
        if (block.device.is_cuda() && block.qsa->graph_exit_growth_bytes(qsa)) {
            requests[index]->release_graphs();
            block.qsa->leave_graph(qsa);
        }
        attended.push_back(block.qsa->forward(
            *requests[index]->layer_states.front()->qsa,
            ops::slice(attention_input, 0, static_cast<std::int64_t>(index), static_cast<std::int64_t>(index + 1)),
            current_positions[index], full_positions[index], true, nullptr, std::move(row_projections), false));
    }
    auto attention = block.qsa->project_output(ops::cat(attended, 0));
    x = block.attention_gr.post(attention, attention_residual, attention_gate);
    auto [ffn_input, ffn_residual, ffn_gate] = block.ffn_gr.pre(x);
    auto ffn_output = feed_forward(block, ffn_input);
    auto multi = block.ffn_gr.post(ffn_output, ffn_residual, ffn_gate);
    auto sample = final_mixer->pre(multi).mixed;
    auto projected = draft_output ? logits(sample) : tensor::Tensor{};

    std::vector<tyloi::models::MtpStep> result;
    result.reserve(rows.size());
    for (std::size_t index = 0; index < rows.size(); ++index) {
        requests[index]->positions.front() = std::move(full_positions[index]);
        requests[index]->lengths.front() += 1;
        requests[index]->batch = 1;
        result.push_back({ops::slice(sample, 0, static_cast<std::int64_t>(index), static_cast<std::int64_t>(index + 1)),
                          ops::slice(multi, 0, static_cast<std::int64_t>(index), static_cast<std::int64_t>(index + 1)),
                          projected ? ops::slice(projected, 0, static_cast<std::int64_t>(index),
                                                 static_cast<std::int64_t>(index + 1))
                                    : tensor::Tensor{}});
    }
    return result;
}

void Predictor::trim_cache_to(tyloi::models::MtpState& value, int64_t position) const {
    auto& request = state<PredictorState>(value);
    if (!(position >= 0 && position <= request.position()))
        throw std::runtime_error("Qwen4-Exp MTP cache trim position is invalid");
    constexpr size_t index = 0;
    if (index < layers.size() && layers[index]->qsa)
        layers[index]->qsa->truncate(*request.layer_states[index]->qsa, position);
    if (request.positions[index].defined())
        request.positions[index] = ops::slice(request.positions[index], -1, 0, position);
    request.lengths[index] = position;
}

bool Predictor::teacher_forced_prompt_prime() const noexcept { return true; }

bool Predictor::target_bootstrap_decode() const noexcept { return true; }

bool Predictor::preserve_output_dtype() const noexcept { return true; }
bool Predictor::stream_prompt_history(std::int64_t tokens) const { return tokens > 16384; }
bool Predictor::host_prompt_history(std::int64_t tokens, std::size_t available, std::size_t raw_row_bytes) const {
    return tyloi::models::Mtp::host_prompt_history(tokens, available, raw_row_bytes);
}
bool Predictor::bootstrap_before_publication() const { return true; }
std::size_t Predictor::predictor_history_flush_threshold() const { return 4; }
std::size_t Predictor::predictor_parked_history_flush_threshold() const { return 16; }
std::size_t Predictor::prefill_workspace_bytes(std::int64_t tokens) const {
    if (config.predictor_layers != 1 || tokens <= 128)
        return 0;
    return (std::size_t(64) << 20) + std::size_t(tokens) * config.hidden * config.streams * sizeof(float) * 12;
}
tyloi::models::MtpStep Predictor::prefill(tyloi::models::MtpState& value, const tensor::Tensor& hidden,
                                          const tensor::Tensor& ids, const tensor::Tensor& positions,
                                          const tyloi::models::ForwardOptions& options) const {
    if (layers.size() != 1)
        return step(value, hidden, ids, positions, options);
    (void)evaluate(value, hidden, ids, 0, true, positions, {}, true);
    return {};
}

std::unique_ptr<tyloi::engine::mtp::DepthPolicy> Predictor::depth_policy(int maximum_depth,
                                                                         tyloi::engine::mtp::PolicyState& state,
                                                                         tyloi::engine::mtp::DepthCost cost) const {
    return std::make_unique<tyloi::engine::mtp::AdaptivePolicy>(maximum_depth, &state, true, true, 0,
                                                                blockwise_drafting(), cost.periodic_transfers);
}

bool Predictor::supports_session_state(const tyloi::models::MtpState& value) const noexcept {
    const auto* state = state_if<const PredictorState>(&value, *this);
    if (!state || layers.empty())
        return false;
    const auto& request = *state;
    if (request.layer_states.size() != layers.size())
        return false;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        if (!request.layer_states[i] ||
            (layers[i]->qsa &&
             (!request.layer_states[i]->qsa || !layers[i]->qsa->supports_session(*request.layer_states[i]->qsa))))
            return false;
    }
    return true;
}

MtpSessionState Predictor::capture_session_state(const tyloi::models::MtpState& value, int64_t target_position,
                                                 const tensor::Tensor& input_hidden) const {
    return capture_session(value, target_position, input_hidden, false);
}

std::optional<MtpSessionState> Predictor::capture_host_session_state(const tyloi::models::MtpState& value,
                                                                     std::int64_t target_position,
                                                                     const tensor::Tensor& input_hidden) const {
    return capture_session(value, target_position, input_hidden, true);
}

MtpSessionState Predictor::capture_session(const tyloi::models::MtpState& value, int64_t target_position,
                                           const tensor::Tensor& input_hidden, bool host) const {
    const auto& request = this->state<PredictorState>(value);
    const auto& hidden = input_hidden;
    const auto position = target_position - 1;
    if (!(supports_session_state(value) && position > 0 && position <= request.position() && hidden.defined() &&
          hidden.dim() == 3 && hidden.size(0) == 1 && hidden.size(1) == 1 && hidden.size(2) == hidden_norm.numel()))
        throw std::runtime_error("Qwen4 MTP session boundary is unavailable");
    MtpSessionState state;
    state.cache_pos = position;
    auto& snapshot = state.payload.emplace<MtpSnapshot>();
    snapshot.variant = config.variant;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto count = std::min(position, request.lengths[i]);
        snapshot.lengths.push_back(count);
        snapshot.layers.push_back(
            count ? capture_layer_session(*layers[i], *request.layer_states[i], count, state.bytes, host)
                  : LayerSnapshot{});
        tensor::Tensor pos;
        std::optional<tensor::Device> position_device;
        if (count) {
            pos = capture_session_tensor(ops::slice(request.positions[i], -1, 0, count), host, &position_device);
            state.bytes += session_tensor_bytes(pos);
        }
        snapshot.positions.push_back(std::move(pos));
        snapshot.positions_devices.push_back(position_device);
    }
    auto saved_hidden = capture_session_tensor(hidden, host, &snapshot.hidden_device);
    state.bytes += session_tensor_bytes(saved_hidden);
    state.last_target_hidden = std::move(saved_hidden);
    return state;
}

namespace {
class PredictorRestore final : public tyloi::models::Restore {
  public:
    PredictorRestore(PredictorState& state, const MtpSessionState& snapshot)
        : state_(state), model_(state.owner), snapshot_(snapshot) {
        const auto* saved = std::get_if<MtpSnapshot>(&snapshot_.payload);
        const auto& hidden = snapshot_.last_target_hidden;
        if (!model_.supports_session_state(state_) || snapshot_.cache_pos <= 0 ||
            snapshot_.cache_pos > model_.config.maximum || !saved || saved->variant != model_.config.variant ||
            saved->layers.size() != model_.layers.size() || saved->positions.size() != model_.layers.size() ||
            saved->lengths.size() != model_.layers.size() || saved->lengths.front() != snapshot_.cache_pos ||
            (!saved->positions_devices.empty() && saved->positions_devices.size() != saved->positions.size()) ||
            !hidden.defined() || hidden.dim() != 3 ||
            !session_device_matches(hidden, saved->hidden_device, model_.device) || hidden.size(0) != 1 ||
            hidden.size(1) != 1 || hidden.size(2) != model_.hidden_norm.numel() ||
            (hidden.scalar_type() != tensor::kFloat16 && hidden.scalar_type() != tensor::kBFloat16 &&
             hidden.scalar_type() != tensor::kFloat32))
            throw CudaSessionStateError("incompatible Qwen4 predictor session state");
        for (std::size_t i = 0; i < saved->layers.size(); ++i) {
            const auto length = saved->lengths[i];
            const auto& position = saved->positions[i];
            if (length < 0 || length > snapshot_.cache_pos || (length == 0 && position.defined()) ||
                (length > 0 &&
                 (!position.defined() ||
                  !session_device_matches(position,
                                          saved->positions_devices.empty() ? std::nullopt : saved->positions_devices[i],
                                          model_.device) ||
                  position.scalar_type() != tensor::kInt32 || position.dim() != 3 || position.size(0) != 3 ||
                  position.size(1) != 1 || position.size(2) != length)))
                throw CudaSessionStateError("incompatible Qwen4 predictor position history");
            if (length)
                validate_layer_session(*model_.layers[i], *state_.layer_states[i], saved->layers[i], length);
            else {
                const auto& layer = saved->layers[i];
                if (layer.keys || layer.values || layer.index || layer.ram || layer.convolution || layer.recurrent ||
                    layer.ple_convolution || layer.ple_batch || !layer.ple_tokens.empty())
                    throw CudaSessionStateError("unexpected empty Qwen4 predictor layer state");
            }
        }
    }

    std::vector<std::pair<tensor::Device, std::size_t>> growth() const override {
        std::vector<std::pair<tensor::Device, std::size_t>> result;
        const auto& saved = std::get<MtpSnapshot>(snapshot_.payload);
        if (saved.hidden_device)
            add_session_growth(result, model_.device, session_tensor_bytes(snapshot_.last_target_hidden));
        for (std::size_t i = 0; i < saved.layers.size(); ++i) {
            if (!saved.lengths[i])
                continue;
            const auto& layer = *model_.layers[i];
            const auto device = layer.device;
            add_session_growth(result, device,
                               layer_session_growth(layer, *state_.layer_states[i], saved.layers[i], saved.lengths[i]));
            add_session_growth(result, model_.device, session_tensor_bytes(saved.positions[i]));
            add_session_growth(result, tensor::Device(tensor::kCPU),
                               saved.layers[i].ple_tokens.size() * sizeof(int64_t));
        }
        return result;
    }

    void stage() override {
        candidate_ = std::make_unique<PredictorState>(model_, false);
        candidate_->layer_states.reserve(model_.layers.size());
        for (const auto& layer : model_.layers)
            candidate_->layer_states.push_back(std::make_unique<LayerState>(*layer));
        const auto& saved = std::get<MtpSnapshot>(snapshot_.payload);
        const auto reservations = reserve_ram_sessions(model_.layers, candidate_->layer_states, saved.layers);
        if (saved.hidden_device)
            stage_session_tensor(hidden_, snapshot_.last_target_hidden, model_.device);
        else
            hidden_ = snapshot_.last_target_hidden;
        for (std::size_t i = 0; i < saved.layers.size(); ++i) {
            if (!saved.lengths[i])
                continue;
            stage_layer_session(*model_.layers[i], *candidate_->layer_states[i], saved.layers[i], saved.lengths[i]);
            stage_session_tensor(candidate_->positions[i], saved.positions[i], model_.device);
            candidate_->lengths[i] = saved.lengths[i];
        }
        candidate_->batch = 1;
    }

    std::vector<tensor::Tensor> storage() const override {
        std::vector<tensor::Tensor> result;
        const auto add = [&](const tensor::Tensor& value) {
            if (value)
                result.push_back(value);
        };
        add(hidden_);
        if (!candidate_)
            return result;
        for (const auto& value : candidate_->positions)
            add(value);
        for (std::size_t i = 0; i < candidate_->layer_states.size(); ++i) {
            const auto& block = *model_.layers[i];
            const auto& layer = *candidate_->layer_states[i];
            if (block.gdn)
                for (const auto& value : block.gdn->storage(layer.gdn))
                    add(value);
            if (block.ple) {
                add(layer.ple.conv);
                add(layer.ple.saved_conv);
                for (const auto& value : layer.ple.saved_prefix_conv)
                    add(value);
            }
            if (block.qsa)
                for (const auto& value : block.qsa->storage(*layer.qsa))
                    add(value);
        }
        return result;
    }

    void publish() noexcept override {
        state_.release_graphs();
        state_.layer_states.swap(candidate_->layer_states);
        state_.positions.swap(candidate_->positions);
        state_.lengths.swap(candidate_->lengths);
        state_.batch = candidate_->batch;
    }
    tensor::Tensor target_hidden() const override { return hidden_; }

  private:
    PredictorState& state_;
    const Predictor& model_;
    MtpSessionState snapshot_;
    tensor::Tensor hidden_;
    std::unique_ptr<PredictorState> candidate_;
};
} // namespace

std::unique_ptr<tyloi::models::Restore> PredictorState::prepare_restore(const MtpSessionState& snapshot) {
    return std::make_unique<PredictorRestore>(*this, snapshot);
}

} // namespace tyloi::models::qwen4
