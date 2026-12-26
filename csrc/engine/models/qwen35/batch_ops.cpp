#include "engine/models/qwen35/batch.h"
#include "engine/models/qwen35/forward.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/graph/decode.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#include "engine/backends/cuda/ops/attention/scratch.h"

#include <stdexcept>
#include <algorithm>
#include <exception>
#include <limits>
#include <map>
#include <utility>

namespace tyloi::models::qwen35 {
namespace {

void add(BatchGrowth& result, Device device, std::size_t bytes) { cuda::add_graph_growth(result, device, bytes); }

class CudaBatch final : public Batch {
    enum class Readout { logits, greedy, verification };
    struct GraphPlan final : Plan {
        std::int64_t length = 0;
        std::int64_t remaining = 0;
        bool greedy = false;
    };
    struct Row {
        State* state;
        std::span<const std::int64_t> ids;
        Tensor* raw_output = nullptr;
    };
    struct Checkpoint {
        std::size_t row, layer;
        tyloi::state::Recurrent::State initial;
        models::LinearInputs projected;
    };
    struct Output {
        Tensor readout;
        std::vector<Decoded> lanes;
    };
    struct Cell {
        std::unique_ptr<cuda::DecodeWindow> window;
        cuda::BatchDecodeInputs inputs;
        std::vector<Tensor> linear_addresses;
        std::vector<Tensor> raw;
        Output output;
        std::vector<Checkpoint> checkpoints;
    };
    using Layout = std::vector<std::int64_t>;

  public:
    using Batch::Batch;
    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow>, bool) override;
    StepSequence<std::optional<Tensor>> capture(std::span<const BatchRow>, const Tensor&, bool, const Plan&) override;
    StepSequence<std::vector<Decoded>> verify(std::vector<models::BatchState*>, std::vector<Tensor>,
                                              std::span<const VerificationRow>) override;
    bool pause_decode(models::BatchState& request) override {
        return states_.size() == 1 && states_.front() == request.target() && !cells_.empty();
    }
    void clear() override {
        cells_.clear();
        states_.clear();
        extents_.clear();
    }
    engine::Metrics metrics() const override {
        auto result = Batch::metrics();
        result.emplace_back("continuous_batching_cuda_graph_captures", double(captures_));
        result.emplace_back("continuous_batching_cuda_graph_capture_ms", capture_ms_);
        result.emplace_back("continuous_batching_cuda_graph_replays", double(replays_));
        result.emplace_back("continuous_batching_mtp_target_graph_replays", double(verification_replays_));
        result.emplace_back("continuous_batching_mtp_target_graph_tokens", double(verification_tokens_));
        return result;
    }

  private:
    static Layout key(const std::vector<std::int64_t>& extents, std::span<const Row> rows, Readout readout) {
        Layout result{static_cast<std::int64_t>(readout)};
        for (std::size_t i = 0; i < rows.size(); ++i) {
            result.push_back(static_cast<std::int64_t>(rows[i].ids.size()));
            result.push_back(extents[i]);
            result.push_back(rows[i].state->decode_position_delta);
        }
        return result;
    }
    const Cell* recorded_cell(const std::vector<State*>& states, const Layout& layout) const {
        if (states_ != states)
            return nullptr;
        const auto found = cells_.find(layout);
        return found != cells_.end() && found->second->window->valid() ? found->second.get() : nullptr;
    }
    BatchGrowth growth(const std::vector<State*>&, std::size_t, BatchGrowth* pinned = nullptr) const;
    StepSequence<Output> execute(std::vector<State*> states, std::vector<Row> rows, std::vector<std::int64_t> extents,
                                 Readout readout, bool rebuild, std::int64_t remaining);
    void record(Cell&, const std::vector<Row>&, const std::vector<std::int64_t>&, Readout);
    std::unique_ptr<cuda::DecodeStream> stream_;
    std::map<Layout, std::unique_ptr<Cell>> cells_;
    std::vector<State*> states_;
    std::vector<std::int64_t> extents_;
    std::int64_t captures_ = 0, replays_ = 0, verification_replays_ = 0, verification_tokens_ = 0;
    double capture_ms_ = 0;
};

BatchGrowth CudaBatch::growth(const std::vector<State*>& states, std::size_t tokens, BatchGrowth* pinned) const {
    auto result = cuda::batch_graph_fixed_growth(model_.device, cuda::options::layer_timings(), tokens, {}, pinned);
    for (auto* state : states)
        for (const auto* tensor : state->graph_state())
            add(result, tensor->device(), tensor->nbytes());
    if (states.size() > 1 && cuda::options::batch_attention_projections() && cuda::options::gdn_independent_batch()) {
        const auto addresses = states.size() * 3 * sizeof(std::int64_t);
        for (const auto& layer : model_.layers)
            if (const auto* linear = std::get_if<Linear>(&layer.weights);
                linear && layer.device.is_cuda() && linear->attention.decode_window()) {
                add(result, layer.device, addresses);
                add(result, Device{kCPU}, addresses);
            }
    }
    // Speculative journal storage inside capture is admitted by the graph allocator.
    return result;
}

StepSequence<std::unique_ptr<models::Batch::Plan>> CudaBatch::plan(std::span<const BatchRow> rows, bool greedy) {
    auto states = active(rows);
    if (!config_.graph || config_.slots < 2 || states.empty() || !mfq_cuda_graph_capture_supported())
        co_return;
    std::int64_t requested = 0, remaining = std::numeric_limits<std::int64_t>::max();
    std::vector<Row> inputs;
    for (const auto& row : rows)
        if (row.eligible) {
            requested = std::max(requested, row.position + row.remaining);
            remaining = std::min(remaining, row.remaining);
            inputs.push_back({states[inputs.size()], {&row.token, 1}});
        }
    const auto length = ::decode_graph_bucket(requested, model_.metadata.max_position_embeddings);
    const auto readout = greedy ? Readout::greedy : Readout::logits;
    const auto rebuild = !recorded_cell(states, key(std::vector<std::int64_t>(states.size(), length), inputs, readout));
    if (rebuild && remaining < config_.minimum)
        co_return;
    if (rebuild)
        co_yield GraphPhase::ready;
    auto result = std::make_unique<GraphPlan>();
    result->length = length;
    result->remaining = remaining;
    result->greedy = greedy;
    result->rebuild = rebuild;
    if (rebuild)
        result->growth = growth(states, states.size(), &result->pinned_growth);
    co_yield std::unique_ptr<models::Batch::Plan>(std::move(result));
}

StepSequence<std::optional<Tensor>> CudaBatch::capture(std::span<const BatchRow> rows, const Tensor&, bool greedy,
                                                       const models::Batch::Plan& value) {
    const auto& plan = static_cast<const GraphPlan&>(value);
    if (greedy != plan.greedy)
        throw std::logic_error("batch graph readout changed before capture");
    auto states = active(rows);
    std::vector<Row> inputs;
    for (const auto& row : rows)
        if (row.eligible)
            inputs.push_back({states[inputs.size()], {&row.token, 1}, row.raw_output});
    auto extent = std::vector<std::int64_t>(states.size(), plan.length);
    auto job = execute(std::move(states), std::move(inputs), std::move(extent),
                       greedy ? Readout::greedy : Readout::logits, plan.rebuild, plan.remaining);
    while (auto step = job.next()) {
        if (step.graph)
            co_yield *step.graph;
        else if (step.value) {
            co_yield std::optional<Tensor>{std::move(step.value->readout)};
            co_return;
        }
    }
    co_yield std::optional<Tensor>{};
}

StepSequence<std::vector<Decoded>> CudaBatch::verify(std::vector<models::BatchState*> requests, std::vector<Tensor> ids,
                                                     std::span<const VerificationRow> verification) {
    std::vector<Row> rows;
    std::vector<State*> states;
    std::vector<std::int64_t> extents;
    std::int64_t remaining = std::numeric_limits<std::int64_t>::max();
    auto tokens = std::size_t{0};
    const auto maximum = model_.metadata.max_position_embeddings;
    const auto eligible = [&] {
        if (!verification.size() || verification.size() != requests.size() || !config_.graph ||
            !mfq_cuda_graph_capture_supported() ||
            std::any_of(model_.layers.begin(), model_.layers.end(),
                        [&](const auto& layer) { return layer.device != model_.device; }))
            return false;
        for (std::size_t i = 0; i < requests.size(); ++i) {
            auto* state = dynamic_cast<State*>(requests[i]->target());
            const auto width = static_cast<std::int64_t>(verification[i].tokens.size());
            if (!state || !state->belongs_to(model_) || state->cache_pos <= 0 || state->speculating() || width <= 0 ||
                width > maximum - state->cache_pos)
                return false;
            const auto end = state->cache_pos + width;
            auto extent = ::decode_graph_bucket(state->cache_pos + verification[i].remaining, maximum);
            for (const auto& layer : state->layers)
                if (const auto* kv = std::get_if<tyloi::state::KvView>(&layer)) {
                    if (!kv->defined() || kv->ring)
                        return false;
                    if (!kv->paged())
                        extent = std::min(extent, kv->physical_key.size(2));
                }
            if (extent < end)
                return false;
            remaining = std::min(remaining, verification[i].remaining);
            states.push_back(state);
            rows.push_back({state, verification[i].tokens});
            extents.push_back(extent);
            tokens += width;
        }
        return true;
    }();
    const auto rebuild = eligible && !recorded_cell(states, key(extents, rows, Readout::verification));
    if (eligible && (!rebuild || remaining >= config_.minimum)) {
        if (rebuild) {
            co_yield GraphPhase::ready;
            BatchGrowth pinned;
            auto required = growth(states, tokens, &pinned);
            co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(required), false, std::move(pinned)};
        }
        auto job =
            execute(std::move(states), std::move(rows), std::move(extents), Readout::verification, rebuild, remaining);
        while (auto step = job.next()) {
            if (step.graph)
                co_yield *step.graph;
            else if (step.value) {
                co_yield std::move(step.value->lanes);
                co_return;
            }
        }
    }
    auto job = Batch::verify(std::move(requests), std::move(ids), verification);
    while (auto step = job.next()) {
        if (step.value)
            co_yield std::move(*step.value);
        else if (step.layer)
            co_yield *step.layer;
        else if (step.workspace)
            co_yield *step.workspace;
        else if (step.graph)
            co_yield *step.graph;
        else if (step.state == StepState::waiting)
            co_yield StepState::waiting;
    }
}

void CudaBatch::record(Cell& cell, const std::vector<Row>& rows, const std::vector<std::int64_t>& extents,
                       Readout readout) {
    cell.window->mark(-1, "window_begin");
    std::vector<ForwardRow> inputs;
    const auto& metadata = cell.inputs.tensor();
    const bool verify = readout == Readout::verification;
    std::int64_t offset = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        const auto width = static_cast<std::int64_t>(row.ids.size());
        models::Input input;
        input.ids = ops::slice(ops::slice(metadata, 0, 0, 1), 1, offset, offset + width);
        input.positions = ops::slice(ops::slice(metadata, 0, 1, 2), 1, offset, offset + width);
        input.cache_positions = row.state->decode_position_delta
                                    ? ops::add(input.positions, -row.state->decode_position_delta)
                                    : input.positions;
        input.lengths = ops::reshape(ops::slice(ops::slice(metadata, 0, 2, 3), 1, offset, offset + 1), {1});
        input.confirmed = verify && width > 1 ? 1 : 0;
        input.kv_length = extents[i];
        input.attention_parts = ::decode_graph_attention_parts(extents[i], cuda::AttentionScratch::kMaxParts);
        inputs.push_back({row.state, std::move(input)});
        offset += width;
    }
    auto policy = cuda::Executor::current_ffn();
    policy.serial = true;
    policy.projection_major = true;
    auto execution = cuda::Executor::current().enter(policy);
    std::vector<state::Recurrent::State> checkpoints;
    if (verify && std::ranges::any_of(rows, [](const auto& row) { return row.ids.size() > 1; })) {
        std::vector<const state::Recurrent*> mixers(model_.layers.size() * rows.size());
        for (std::size_t layer = 0; layer < model_.layers.size(); ++layer)
            for (std::size_t row = 0; row < rows.size(); ++row) {
                if (rows[row].ids.size() <= 1)
                    continue;
                if (const auto* linear = std::get_if<LinearState>(&rows[row].state->layers[layer]))
                    mixers[layer * rows.size() + row] = &linear->mixer;
            }
        checkpoints = cuda::snapshot_recurrent_states(mixers);
    }
    Tensor normalized_batch;
    auto job = forward_batch(model_, std::move(inputs), config_.forward, false, verify, cell.linear_addresses,
                             &normalized_batch, checkpoints);
    std::vector<Decoded> output;
    std::size_t layer = 0;
    while (auto step = job.next()) {
        if (step.value)
            output = std::move(*step.value);
        else if (step.layer && step.layer->phase == LayerEvent::Phase::begin) {
            if (cuda::options::layer_timings())
                cell.window->set_profile_layer_kind(
                    static_cast<int>(layer),
                    std::holds_alternative<Linear>(model_.layers[layer].weights) ? "gdn" : "gqa");
            cell.window->mark(static_cast<int>(layer), "block_begin");
        } else if (step.layer && step.layer->phase == LayerEvent::Phase::end) {
            cell.window->mark(static_cast<int>(layer++), "block_end");
        } else if (!step.layer)
            throw std::logic_error("unexpected Qwen batch graph event");
    }
    if (output.size() != rows.size())
        throw std::runtime_error("Qwen batch graph returned no hidden rows");

    cell.window->mark(-1, "head_begin");
    if (!verify) {
        const auto packed =
            ops::reshape(normalized_batch, {static_cast<std::int64_t>(rows.size()), 1, normalized_batch.size(-1)});
        cell.output.readout = cuda::batch_graph_readout(model_.logits(packed), readout == Readout::greedy);
        cell.raw.reserve(output.size());
        for (auto& lane : output)
            cell.raw.push_back(std::move(lane.raw));
        cell.window->mark(-1, "window_end");
        return;
    }
    auto logits = model_.logits(normalized_batch);
    offset = 0;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto width = static_cast<std::int64_t>(rows[i].ids.size());
        output[i].logits = ops::slice(logits, 1, offset, offset + width);
        offset += width;
        if (width == 1)
            continue;
        const auto& layers = rows[i].state->layers;
        for (std::size_t layer = 0; layer < layers.size(); ++layer)
            if (const auto* linear = std::get_if<LinearState>(&layers[layer]))
                cell.checkpoints.push_back({i, layer, linear->mixer.checkpoint().state, linear->projected});
    }
    cell.output.lanes = std::move(output);
    cell.window->mark(-1, "window_end");
}

StepSequence<CudaBatch::Output> CudaBatch::execute(std::vector<State*> states, std::vector<Row> rows,
                                                   std::vector<std::int64_t> extents, Readout readout, bool rebuild,
                                                   std::int64_t remaining) {
    bool replaying = false;
    try {
        if (readout == Readout::verification)
            for (const auto& row : rows)
                row.state->prepare_pages(row.state->cache_pos + row.ids.size());
        const auto layout = key(extents, rows, readout);
        if (!rebuild) {
            // Admission and page growth can change backing after the layout check.
            const auto* cell = recorded_cell(states, layout);
            if (!cell || !cell->window->matches(cuda::batch_graph_storage(states))) {
                if (remaining < config_.minimum)
                    co_return;
                rebuild = true;
                co_yield GraphPhase::ready;
                std::size_t tokens = 0;
                for (const auto& row : rows)
                    tokens += row.ids.size();
                BatchGrowth pinned;
                auto required = growth(states, tokens, &pinned);
                co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(required), false, std::move(pinned)};
            }
        }
        bool prepared = false;
        if (rebuild)
            co_yield GraphRequest{GraphPhase::prepare, &prepared};
        if (!stream_)
            stream_ = std::make_unique<cuda::DecodeStream>();
        const auto consumer = cuda::current_stream(model_.device.index);
        auto scope = stream_->enter();
        if (rebuild) {
            if (states_ != states || extents_ != extents)
                clear();
            states_ = states;
            extents_ = extents;
            cells_.erase(layout);
            auto value = std::make_unique<Cell>();
            value->window = std::make_unique<cuda::DecodeWindow>(cuda::options::layer_timings(), true);
            if (!cells_.empty())
                value->window->share_pool(*cells_.begin()->second->window);
            if (!prepared)
                value->window->prepare_pool();
            std::size_t tokens = 0;
            for (const auto& row : rows)
                tokens += row.ids.size();
            value->window->set_profile_geometry(readout == Readout::verification ? "batch_verify" : "batch_decode",
                                                static_cast<int>(tokens));
            value->inputs.allocate(*value->window, model_.device, tokens);
            if (std::ranges::all_of(rows, [&](const auto& row) { return row.ids.size() == rows.front().ids.size(); }))
                value->linear_addresses = prepare_linear_decode_rows(model_, states);
            cells_.emplace(layout, std::move(value));
        }
        auto& cell = *cells_.at(layout);
        std::int64_t index = 0;
        for (const auto& row : rows) {
            const auto end = row.state->cache_pos + static_cast<std::int64_t>(row.ids.size());
            auto position = row.state->cache_pos + row.state->decode_position_delta;
            for (const auto token : row.ids)
                cell.inputs.set(index++, token, position++, end);
        }
        cell.inputs.upload();

        if (!cell.window->valid()) {
            struct Saved {
                Tensor* target;
                Tensor copy;
            };
            std::vector<Saved> saved;
            for (auto* state : states)
                for (auto* tensor : state->graph_state())
                    saved.push_back({tensor, ops::clone(*tensor)});
            const auto restore = [&] {
                for (auto* state : states)
                    if (state->speculating())
                        state->finish_speculative(false);
                for (const auto& item : saved)
                    ops::copy_into(*item.target, item.copy);
            };
            try {
                auto recording = cuda::record_batch_forward(
                    *cell.window, *stream_, scope, cell.output, [&] { record(cell, rows, extents, readout); }, restore,
                    layout,
                    [&] {
                        cell.raw.clear();
                        cell.checkpoints.clear();
                    },
                    [&] { saved.clear(); });
                while (auto step = recording.next())
                    if (step.graph)
                        co_yield *step.graph;
                for (const auto& addresses : cell.linear_addresses)
                    cell.window->retain_result(addresses);
                cell.window->retain_result(cell.output.readout);
                for (const auto& raw : cell.raw)
                    cell.window->retain_result(raw);
                for (const auto& output : cell.output.lanes) {
                    cell.window->retain_result(output.raw);
                    cell.window->retain_result(output.logits);
                }
                cell.window->retain(cuda::batch_graph_storage(states));
                ++captures_;
                capture_ms_ += cell.window->capture_ms();
            } catch (...) {
                cells_.erase(layout);
                throw;
            }
        }
        // Keep graph scratch in the cell. A peer can replay it while consuming these rows.
        auto output = cell.output;
        const bool verify = readout == Readout::verification;
        BatchGrowth retained;
        for (std::size_t i = 0; i < rows.size(); ++i) {
            const auto& raw = verify ? cell.output.lanes[i].raw : cell.raw[i];
            if (rows[i].raw_output || (verify && raw))
                add(retained, raw.device(), raw.nbytes());
        }
        std::vector<Tensor> owned;
        if (!retained.empty()) {
            scope.reset();
            co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(retained)};
            owned.resize(rows.size());
            for (std::size_t i = 0; i < rows.size(); ++i) {
                const auto& raw = verify ? cell.output.lanes[i].raw : cell.raw[i];
                if (rows[i].raw_output || (verify && raw))
                    owned[i] = cuda::allocate_graph_output(raw);
            }
            scope = stream_->enter();
        }
        replaying = true;
        cell.window->replay_to(*stream_, consumer);
        ++replays_;
        if (readout == Readout::verification) {
            ++verification_replays_;
            verification_tokens_ += index;
            for (auto& lane : output.lanes)
                lane.initialized = rebuild;
            for (const auto& row : rows)
                if (row.ids.size() > 1) {
                    row.state->speculative_start = row.state->cache_pos;
                    row.state->speculative_confirmed = 1;
                }
            for (const auto& checkpoint : cell.checkpoints) {
                const auto& row = rows[checkpoint.row];
                auto& linear = std::get<LinearState>(row.state->layers[checkpoint.layer]);
                linear.mixer.begin(row.state->cache_pos, 1, row.ids.size(), checkpoint.initial);
                linear.projected = checkpoint.projected;
                ++linear.speculative_projection_batches;
                ++linear.speculative_ffn_batches;
            }
        }
        for (const auto& row : rows)
            row.state->advance(row.ids.size());
        scope.reset();
        for (std::size_t i = 0; i < owned.size(); ++i)
            if (owned[i]) {
                ops::copy_into(owned[i], verify ? cell.output.lanes[i].raw : cell.raw[i]);
                if (verify)
                    output.lanes[i].raw = std::move(owned[i]);
                else
                    *rows[i].raw_output = std::move(owned[i]);
            }
        co_yield std::move(output);
    } catch (const ResourceExhausted& error) {
        if (replaying)
            throw;
        throw GraphMemoryBudgetExceeded(error.what());
    }
}

} // namespace

std::unique_ptr<models::Batch> Model::make_batch(const BatchConfig& config) const {
    if (layer_stream)
        return {};
    return std::make_unique<CudaBatch>(*this, config);
}
} // namespace tyloi::models::qwen35
