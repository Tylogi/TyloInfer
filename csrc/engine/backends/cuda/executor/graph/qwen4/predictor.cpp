#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/stream.h"
#include "support.h"
#include "engine/models/common/mtp.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/shared.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/ops/profile.h"
#include <stdexcept>
#include "engine/ops/ops.h"
#include "engine/ops/residual.h"
#include "engine/ops/qsa.h"
#include "engine/generation/sequence.h"
#include <algorithm>
#include <array>
#include <map>
#include <tuple>

namespace tyloi::models::qwen4 {
using namespace ::tyloi::cuda;

struct PredictorGraphs {
    struct Cell {
        explicit Cell(cudaStream_t stream) : window(stream) {}
        tensor::Tensor ids, hidden, positions, cache_positions, pool_positions, greedy_host, compact_host, greedy;
        MtpStep output;
        DecodeWindow window;
    };
    struct BatchCell {
        struct Row {
            tensor::Tensor ids, hidden, positions, cache_positions;
        };
        explicit BatchCell(cudaStream_t stream) : window(stream) {}
        std::vector<PredictorState*> requests;
        std::vector<int> pending;
        tensor::Tensor ids, hidden;
        std::vector<Row> rows;
        MtpStep output;
        DecodeWindow window;
    };
    using BatchOwner = SharedGraphOwner<BatchCell>;

    explicit PredictorGraphs(StreamHandle stream) : stream(std::move(stream)) {}

    StreamHandle stream;
    std::shared_ptr<GraphPoolLease> pool;
    std::map<std::tuple<int64_t, tensor::ScalarType, MtpStepMode, int>, std::unique_ptr<Cell>> cells;
    tensor::DenseTensor history;
    int64_t capacity = 0;
    std::map<std::vector<int64_t>, std::shared_ptr<BatchOwner::Binding>> batches;
    BatchOwner participation;

    template <class Buffers> static void prepare(Buffers& cell, const MtpRow& row, int64_t start) {
        ::tyloi::ops::copy_into(cell.ids, row.ids);
        ::tyloi::ops::copy_into(cell.hidden, row.hidden);
        mfq_qwen4_exp::fill_decode_positions(cell.cache_positions.dense(), cell.positions.dense(), start);
    }

    static void prepare_pool(Cell& cell, const PredictorState& state) {
        if (!cell.pool_positions)
            return;
        const auto pool = state.owner.config.pool, start = state.position();
        const auto& current = cell.positions.dense();
        const auto& history = state.positions[0].dense();
        auto& destination = cell.pool_positions.dense();
        for (int64_t row = 0; row < current.size(-1);) {
            const auto prior = (start + row) % pool;
            const auto first = start + row - prior;
            const auto count = std::min(pool - prior, current.size(-1) - row);
            auto position = first < start ? history.narrow(-1, first, 1) : current.narrow(-1, first - start, 1);
            destination.narrow(-1, row, count).copy_(position.expand({3, 1, count}));
            row += count;
        }
    }

    std::size_t history_growth(const PredictorState& state, int64_t tokens) const {
        const auto required = state.position() + tokens, maximum = state.owner.config.maximum;

        if (history.defined() && history.data_ptr() == state.positions[0].dense().data_ptr() &&
            required <= history.size(-1))
            return 0;
        const auto doubled = required > maximum / 2 ? maximum : required * 2;
        return std::size_t(std::min(maximum, std::max<int64_t>(256, doubled))) * 3 * sizeof(int32_t);
    }

    template <class Buffers> tensor::Tensor positions(const PredictorState& state, const Buffers& cell) {
        return append_decode_positions(state.positions[0].dense(), cell.positions.dense(), history,
                                       state.owner.config.maximum);
    }

    static void advance(PredictorState& state, tensor::Tensor positions, int64_t tokens, int64_t attention_rows = -1) {
        state.owner.layers.front()->qsa->advance_graph(*state.layer_states.front()->qsa, tokens, attention_rows);
        state.positions[0] = std::move(positions);
        state.lengths[0] += tokens;
    }
};

namespace {

bool predictor_graph_enabled() { return mfq_cuda_graph_capture_supported(); }

std::vector<tensor::Tensor> predictor_graph_storage(const Predictor& model, PredictorState& state) {
    std::vector<tensor::Tensor> owners;
    const auto& attention = *model.layers.front()->qsa;
    for (auto* tensor : attention.graph_state(*state.layer_states.front()->qsa))
        owners.push_back(*tensor);
    return owners;
}

} // namespace

StepSequence<MtpStep> Predictor::graph_step(const CausalModel& target, MtpRow row, MtpStepMode mode,
                                            const ForwardOptions& options) const {
    auto* request = state_if<PredictorState>(row.state, *this);
    if (!request || target.predictor() != this || !config.experts || !device.is_cuda() || options.trace ||
        options.primary != device.index || !predictor_graph_enabled() || request->batch != 1 ||
        request->position() <= 0 || layers.size() != 1 || !row.ids || row.ids.device() != device ||
        row.ids.scalar_type() != tensor::kInt64 || row.ids.dim() != 2 || row.ids.size(0) != 1 || row.ids.size(1) < 1 ||
        row.ids.size(1) > 8 || !row.hidden || row.hidden.device() != device || row.hidden.is_encoded() ||
        row.hidden.dim() != 3 || row.hidden.size(0) != 1 || row.hidden.size(1) != row.ids.size(1) ||
        row.hidden.size(2) != hidden_norm.numel())
        co_return;
    const auto& block = *layers.front();
    const auto tokens = row.ids.size(1), start = request->position();
    if (!request->positions[0] || block.device != device || !block.qsa || block.gdn || block.ple ||
        tokens > config.maximum - start ||
        (mode != MtpStepMode::history &&
         !expert_graph_requirements(block.ffn, device, mode == MtpStepMode::tail ? 1 : tokens)))
        co_return;
    if (mode == MtpStepMode::tail && tokens == 1)
        mode = MtpStepMode::full;
    if (mode == MtpStepMode::tail && cuda::Executor::current().kv_offload())
        co_return;
    if (row.positions && (!row.positions.representation<tensor::DenseTensor>() || row.positions.is_encoded() ||
                          (!row.positions.device().is_cpu() && !row.positions.device().is_cuda())))
        co_return;
    validate_positions(row.positions, 1, tokens);

    auto& qsa = *block.qsa;
    auto& cache = *request->layer_states.front()->qsa;
    const auto planned_attention_rows = mode == MtpStepMode::history ? 0 : mode == MtpStepMode::tail ? 1 : -1;
    ::tyloi::ops::Qsa::Graph graph({{.layers = {{&qsa, &cache}},
                                     .position = start,
                                     .maximum = config.maximum,
                                     .attention_rows = planned_attention_rows}},
                                   false);
    if (!graph.eligible(true))
        co_return;
    const auto stream = cuda::current_stream(device.index);
    auto& graphs = request->graphs;
    if (graphs && graphs->stream.stream() != stream.stream())
        request->release_graphs();
    if (!graphs)
        graphs = std::make_shared<PredictorGraphs>(stream);
    graph.admit(tokens, graphs->capacity, true);
    std::vector<std::pair<tensor::Device, std::size_t>> pinned_growth;
    auto growth = graph.growth(&pinned_growth);
    cuda::add_graph_growth(growth, device, graphs->history_growth(*request, tokens));
    if (row.positions)
        cuda::add_graph_growth(growth, device, position_growth(row.positions, 1, tokens));
    if (!growth.empty())
        co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth), false, std::move(pinned_growth)};
    graph.materialize();
    if (graph.clear_required()) {
        co_yield GraphPhase::ready;
        graphs->participation.clear();
        graphs->batches.clear();
        graphs->cells.clear();
        if (const auto bytes = qsa.graph_exit_growth_bytes(cache)) {
            std::vector<std::pair<tensor::Device, std::size_t>> growth{{device, bytes}};
            co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
            qsa.leave_graph(cache);
        }
        graph.layout();
    }
    graphs->capacity = graph.rows().front().capacity;
    if (const auto bytes = qsa.managed_memory(cache) ? 0 : qsa.graph_growth_bytes(cache, graphs->capacity)) {
        std::vector<std::pair<tensor::Device, std::size_t>> growth{{device, bytes}};
        co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
    }
    graph.prepare(0, request->positions[0]);

    const auto pending = graph.pending_kind();
    const bool query_tail = mode == MtpStepMode::tail;
    const bool pool_positions = !pending && config.maximum > config.budget;
    const auto owners = predictor_graph_storage(*this, *request);
    auto& slot = graphs->cells[{tokens, row.hidden.scalar_type(), mode, pending}];
    if (slot && (!slot->window.valid() || !slot->window.matches(graph.storage(), owners)))
        slot.reset();
    const bool capture = !slot;
    const bool readout = mode != MtpStepMode::history;
    const bool compact = readout && row.compact_sampling && config.vocab >= 64;
    if (capture) {
        co_yield GraphPhase::ready;
        std::vector<std::pair<tensor::Device, std::size_t>> pinned;
        auto fixed = DecodeWindow::fixed_growth(device, false, readout, 0, &pinned);
        graph.add_indexer_capture_growth(fixed, pinned);
        const auto live = std::ranges::find_if(
            graphs->cells, [](const auto& entry) { return entry.second && entry.second->window.valid(); });
        auto* shared_window = live == graphs->cells.end() ? nullptr : &live->second->window;
        RoutedGraphRequirements experts;
        if (readout) {
            if (!expert_graph_requirements(block.ffn, device, mode == MtpStepMode::tail ? 1 : tokens, &experts))
                co_return;
            const auto upload_bytes =
                shared_window ? shared_window->routed_upload_growth(experts.peak_images) : experts.peak_images;
            add_routed_graph_growth(fixed, device, experts, upload_bytes, &pinned);
        }
        cuda::add_graph_growth(fixed, device, row.hidden.nbytes());
        cuda::add_graph_growth(
            fixed, device, std::size_t(tokens) * (2 * sizeof(int64_t) + (pool_positions ? 6 : 3) * sizeof(int32_t)));
        if (readout) {
            cuda::add_graph_growth(fixed, tensor::Device(tensor::kCPU), 65 * sizeof(int64_t));
            add_graph_pinned_growth(&pinned, device, 65 * sizeof(int64_t));
        }
        co_yield GraphRequest{GraphPhase::before_discovery, nullptr, std::move(fixed), false, std::move(pinned)};
        if (!graphs->pool)
            graphs->pool = GraphPoolLease::acquire(cuda::default_context(device.index), stream.stream());
        auto cell = std::make_unique<PredictorGraphs::Cell>(stream.stream());
        if (shared_window)
            cell->window.share_pool(*shared_window);
        cell->window.reserve_routed_upload(experts.peak_images, device);
        const auto integer = tensor::TensorOptions().device(device).dtype(tensor::kInt64);
        cell->ids = cell->window.buffer({1, tokens}, integer);
        cell->hidden = cell->window.buffer({1, tokens, row.hidden.size(2)}, row.hidden.options());
        cell->positions = cell->window.buffer({3, 1, tokens}, integer.dtype(tensor::kInt32));
        cell->cache_positions = cell->window.buffer({tokens}, integer);
        if (pool_positions)
            cell->pool_positions = cell->window.buffer({3, 1, tokens}, integer.dtype(tensor::kInt32));
        if (readout) {
            auto packet = cuda::empty({65}, integer.device(tensor::kCPU).pinned_memory(true));
            cell->compact_host = packet.narrow(0, 0, 64).reshape({1, 64});
            cell->greedy_host = packet.narrow(0, 64, 1);
        }
        slot = std::move(cell);
    }

    auto& cell = *slot;
    PredictorGraphs::prepare(cell, row, start);
    if (row.positions)
        ::tyloi::ops::copy_into(cell.positions, normalize_positions(row.positions, 1, tokens));
    PredictorGraphs::prepare_pool(cell, *request);
    if (readout)
        cell.window.set_compact_sampling(compact, "predictor", 1);
    if (capture) {
        if (readout)
            co_yield GraphPhase::prepare;
        const auto forward = [&] {
            auto input = fuse(cell.hidden, embed(cell.ids));
            auto mix = block.attention_gr.pre(input);
            const auto prefix = mode == MtpStepMode::tail ? tokens - 1 : 0;
            const auto pool_rows = [&](int64_t begin, int64_t end) {
                return cell.pool_positions ? ::tyloi::ops::slice(cell.pool_positions, 2, begin, end) : tensor::Tensor{};
            };
            auto attention = qsa.forward_graph(cache, mix.mixed, cell.positions, cell.cache_positions, {}, true,
                                               !readout, query_tail, pool_rows(0, tokens));
            if (readout) {
                auto residual = block.attention_gr.post(attention, ::tyloi::ops::slice(mix.residual, 1, prefix, tokens),
                                                        ::tyloi::ops::slice(mix.gate, 1, prefix, tokens));
                auto ffn = block.ffn_gr.pre(residual);
                auto chain = block.ffn_gr.post(feed_forward(block, ffn.mixed), ffn.residual, ffn.gate);
                auto sample = final_mixer->pre(chain).mixed;
                const auto end = sample.size(1);
                auto last = ::tyloi::ops::slice(sample, 1, end - 1, end);
                auto scores = draft_token_ids ? logits(std::move(last)) : target.logits(last);
                cell.output = {std::move(sample), std::move(chain), std::move(scores)};
                cell.greedy = cell.window.sample(cell.output.sample_logits, cell.greedy_host, cell.compact_host, 1);
            }
        };
        auto recording = record_forward(cell.window, cell.output, forward, [] {}, [&] { cell.greedy = {}; });
        while (auto step = recording.next())
            if (step.graph)
                co_yield *step.graph;
        cell.window.retain(graph.storage(), owners);
    }
    auto positions = graphs->positions(*request, cell);
    if (readout || graph.history_requires_completion() || !cell.window.enqueue_if_device_only())
        cell.window.run();
    const auto attention_rows = !readout ? 0 : query_tail ? 1 : -1;
    graphs->advance(*request, std::move(positions), tokens, attention_rows);
    if (readout) {
        auto result = cell.output;
        result.sample_hidden = ::tyloi::ops::clone(result.sample_hidden);
        result.chain_hidden = ::tyloi::ops::clone(result.chain_hidden);
        result.sample_logits = ::tyloi::ops::clone(result.sample_logits);
        result.greedy_token = int32_t(*cell.greedy_host.dense().data_ptr<int64_t>());
        if (compact)
            result.sample_compact = DecodeWindow::copy_completed_readout(cell.compact_host);
        co_yield std::move(result);
    } else
        co_yield MtpStep{};
}

StepSequence<std::vector<MtpStep>> Predictor::graph_batch_step(const CausalModel& target, std::span<const MtpRow> rows,
                                                               const ForwardOptions& options) const {
    if (rows.empty() || target.predictor() != this || !device.is_cuda() || options.trace ||
        options.primary != device.index || !predictor_graph_enabled() || layers.size() != 1)
        co_return;
    const auto& block = *layers.front();
    if (block.device != device || !block.qsa || block.gdn || block.ple)
        co_return;
    auto& qsa = *block.qsa;
    const auto count = static_cast<int64_t>(rows.size());
    std::vector<PredictorState*> requests;
    std::vector<int64_t> widths;
    std::vector<tyloi::ops::Qsa::Graph::Request> attention_rows;
    for (const auto& row : rows) {
        auto* state = state_if<PredictorState>(row.state, *this);
        if (!state || state->batch != 1 || state->position() <= 0 || state->position() >= config.maximum ||
            !state->positions.front() || row.positions || !row.hidden || row.hidden.is_encoded() ||
            row.hidden.device() != device || row.hidden.dim() != 3 || row.hidden.size(0) != 1 ||
            row.hidden.size(1) <= 0 || row.hidden.size(2) != hidden_norm.numel() ||
            row.hidden.scalar_type() != rows.front().hidden.scalar_type() || !row.ids || row.ids.is_encoded() ||
            row.ids.device() != device || row.ids.scalar_type() != tensor::kInt64 || row.ids.dim() != 2 ||
            row.ids.size(0) != 1 || row.ids.size(1) != row.hidden.size(1) ||
            row.ids.size(1) > config.maximum - state->position())
            co_return;
        if (std::ranges::find(requests, state) != requests.end())
            throw std::invalid_argument("predictor batch contains a repeated request");
        requests.push_back(state);
        widths.push_back(row.ids.size(1));
        attention_rows.push_back({.layers = {{&qsa, state->layer_states.front()->qsa.get()}},
                                  .position = state->position(),
                                  .maximum = config.maximum,
                                  .width = row.ids.size(1),
                                  .staging_width = row.ids.size(1)});
    }
    const BatchTokenLayout tokens(widths);
    RoutedGraphRequirements experts;
    // Attention consumes the history, but only one tail per request enters the FFN.
    if (!expert_graph_requirements(block.ffn, device, count, &experts))
        co_return;
    tyloi::ops::Qsa::Graph attention(std::move(attention_rows), true);
    if (!attention.eligible(true))
        co_return;
    const auto stream = cuda::current_stream(device.index);
    std::vector<std::shared_ptr<PredictorGraphs>> owners;
    for (auto* state : requests) {
        if (state->graphs && state->graphs->stream.stream() != stream.stream())
            state->release_graphs();
        if (!state->graphs)
            state->graphs = std::make_shared<PredictorGraphs>(stream);
        owners.push_back(state->graphs);
    }
    attention.admit(1);
    attention.layout();
    if (attention.staging_rebind_required()) {
        co_yield GraphPhase::ready;
        for (auto& owner : owners) {
            owner->participation.clear();
            owner->batches.clear();
            owner->cells.clear();
        }
    }
    std::vector<std::pair<tensor::Device, std::size_t>> pinned;
    auto growth = attention.growth(&pinned);
    for (std::size_t row = 0; row < rows.size(); ++row)
        cuda::add_graph_growth(growth, device, owners[row]->history_growth(*requests[row], widths[row]));
    if (!growth.empty())
        co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth), false, std::move(pinned)};
    attention.materialize();
    std::vector<tensor::Tensor> storage;
    std::vector<int> pending;
    for (std::size_t row = 0; row < rows.size(); ++row) {
        attention.prepare(row, requests[row]->positions.front());
        owners[row]->capacity = attention.rows()[row].capacity;
        auto owned = predictor_graph_storage(*this, *requests[row]);
        storage.insert(storage.end(), owned.begin(), owned.end());
        pending.push_back(attention.rows()[row].pending_kind);
    }
    auto& binding = owners.front()->batches[widths];
    if (binding && binding->resource) {
        auto& cell = *binding->resource;
        if (cell.requests != requests || cell.pending != pending ||
            cell.hidden.scalar_type() != rows.front().hidden.scalar_type() || !cell.window.valid() ||
            !cell.window.matches(attention.storage(), storage))
            binding.reset();
    }
    const bool capture = !binding || !binding->resource;
    if (capture) {
        co_yield GraphPhase::ready;
        auto& owner = *owners.front();
        auto fresh = owner.participation.make_serial_variant(stream.stream());
        auto& cell = *fresh->resource;
        std::vector<std::pair<tensor::Device, std::size_t>> fixed_pinned;
        auto fixed = DecodeWindow::fixed_growth(device, false, false, 0, &fixed_pinned);
        attention.add_indexer_capture_growth(fixed, fixed_pinned);
        add_routed_graph_growth(fixed, device, experts, cell.window.routed_upload_growth(experts.peak_images),
                                &fixed_pinned);
        cuda::add_graph_growth(fixed, device,
                               rows.front().hidden.nbytes() / std::size_t(widths.front()) + 2 * sizeof(int64_t) +
                                   3 * sizeof(int32_t),
                               std::size_t(tokens.tokens()));
        co_yield GraphRequest{GraphPhase::before_discovery, nullptr, std::move(fixed), false, std::move(fixed_pinned)};
        if (!owner.pool)
            owner.pool = GraphPoolLease::acquire(cuda::default_context(device.index), stream.stream());
        cell.requests = requests;
        cell.pending = pending;
        cell.window.set_profile_geometry("predictor_batch", static_cast<int>(count));
        cell.window.reserve_routed_upload(experts.peak_images, device);
        const auto integer = tensor::TensorOptions().device(device).dtype(tensor::kInt64);
        cell.ids = cell.window.buffer({tokens.batch(), tokens.width()}, integer);
        cell.hidden = cell.window.buffer({tokens.batch(), tokens.width(), rows.front().hidden.size(2)},
                                         rows.front().hidden.options());
        for (int64_t row = 0; row < count; ++row)
            cell.rows.push_back({tokens.row(cell.ids.dense(), row), tokens.row(cell.hidden.dense(), row),
                                 cell.window.buffer({3, 1, widths[row]}, integer.dtype(tensor::kInt32)),
                                 cell.window.buffer({widths[row]}, integer)});
        for (auto& participant : owners)
            participant->participation.bind(fresh);
        binding = std::move(fresh);
    }
    auto& cell = *binding->resource;
    for (std::size_t row = 0; row < rows.size(); ++row)
        PredictorGraphs::prepare(cell.rows[row], rows[row], requests[row]->position());
    if (capture) {
        co_yield GraphPhase::prepare;
        const auto forward = [&] {
            // Quantizing after a different GEMM row grouping can round the same
            // KV value to another code. Keep eager's per-request history and
            // batched tail geometry inside the capture for quantized caches.
            const bool split = qsa.kv_quantization().enabled() && tokens.tokens() != count;
            std::vector<tyloi::ops::Qsa::GraphRow> attention_rows;
            for (std::size_t row = 0; row < rows.size(); ++row) {
                auto* cache = requests[row]->layer_states.front()->qsa.get();
                const auto& lane = cell.rows[row];
                const auto prefix = split ? widths[row] - 1 : 0;
                if (prefix) {
                    auto history = fuse(::tyloi::ops::slice(lane.hidden, 1, 0, prefix),
                                        embed(::tyloi::ops::slice(lane.ids, 1, 0, prefix)));
                    auto mixed = block.attention_gr.pre(history).mixed;
                    qsa.forward_graph(*cache, mixed, ::tyloi::ops::slice(lane.positions, 2, 0, prefix),
                                      ::tyloi::ops::slice(lane.cache_positions, 0, 0, prefix),
                                      qsa.project_inputs(mixed), false, true);
                }
                auto positions = ::tyloi::ops::reshape(::tyloi::ops::slice(lane.positions, 0, 0, 1), {widths[row]});
                attention_rows.push_back({cache, ::tyloi::ops::slice(positions, 0, prefix, widths[row]),
                                          ::tyloi::ops::slice(lane.cache_positions, 0, prefix, widths[row])});
            }
            const auto tails = [&](const tensor::Tensor& value) -> tensor::Tensor {
                if (tokens.tokens() == count)
                    return value;
                std::vector<tensor::Tensor> selected;
                selected.reserve(rows.size());
                for (std::size_t row = 0; row < rows.size(); ++row)
                    selected.push_back(tokens.row(value.dense(), row).narrow(1, widths[row] - 1, 1));
                return ::tyloi::ops::cat(selected, 0);
            };
            auto input = fuse(split ? tails(cell.hidden) : cell.hidden, embed(split ? tails(cell.ids) : cell.ids));
            auto mix = block.attention_gr.pre(input);
            const auto output_rows = [&](const tensor::Tensor& value) { return split ? value : tails(value); };
            auto attended = qsa.project_output(output_rows(qsa.forward_independent_graph(mix.mixed, attention_rows)));
            auto residual = block.attention_gr.post(attended, output_rows(mix.residual), output_rows(mix.gate));
            auto ffn = block.ffn_gr.pre(residual);
            auto chain = block.ffn_gr.post(feed_forward(block, ffn.mixed), ffn.residual, ffn.gate);
            auto sample = final_mixer->pre(chain).mixed;
            auto scores = draft_token_ids ? logits(sample) : target.logits(sample);
            cell.output = {std::move(sample), std::move(chain), std::move(scores)};
        };
        auto recording = record_forward(cell.window, cell.output, forward, [] {});
        while (auto step = recording.next())
            if (step.graph)
                co_yield *step.graph;
        cell.window.retain(attention.storage(), storage);
    }
    std::vector<tensor::Tensor> positions;
    for (std::size_t row = 0; row < rows.size(); ++row)
        positions.push_back(owners[row]->positions(*requests[row], cell.rows[row]));
    cell.window.run();
    const auto sample = ::tyloi::ops::clone(cell.output.sample_hidden);
    const auto chain = ::tyloi::ops::clone(cell.output.chain_hidden);
    const auto scores = ::tyloi::ops::clone(cell.output.sample_logits);
    std::vector<MtpStep> output;
    for (int64_t row = 0; row < count; ++row) {
        PredictorGraphs::advance(*requests[row], std::move(positions[row]), widths[row]);
        output.push_back({::tyloi::ops::slice(sample, 0, row, row + 1), ::tyloi::ops::slice(chain, 0, row, row + 1),
                          ::tyloi::ops::slice(scores, 0, row, row + 1)});
    }
    co_yield std::move(output);
}

StepSequence<MtpDraft> Predictor::greedy_draft(const CausalModel& target, MtpRow row, int depth,
                                               const ForwardOptions& options) const {
    auto* request = state_if<PredictorState>(row.state, *this);
    if (!request || target.predictor() != this || options.trace || !device.is_cuda() || !predictor_graph_enabled() ||
        row.positions || request->batch != 1 || depth < 2 || depth > memory::kMaximumReportedDraftDepth ||
        !request->graphs || !row.ids || row.ids.device() != device || row.ids.scalar_type() != tensor::kInt64 ||
        row.ids.dim() != 2 || row.ids.size(0) != 1 || row.ids.size(1) < 1 || !row.hidden ||
        row.hidden.device() != device || row.hidden.dim() != 3 || row.hidden.size(0) != 1 ||
        row.hidden.size(1) != row.ids.size(1) || row.hidden.size(2) != hidden_norm.numel())
        co_return;

    auto& graphs = *request->graphs;
    const auto tokens = row.ids.size(1), start = request->position();
    const auto written = tokens + depth - 1;
    if (start <= 0 || !request->positions[0] || written > graphs.capacity - start ||
        graphs.stream.stream() != cuda::current_stream(device.index).stream())
        co_return;
    auto& qsa = *layers.front()->qsa;
    auto& cache = *request->layer_states.front()->qsa;
    ::tyloi::ops::Qsa::Graph graph({{{{&qsa, &cache}}, start, config.maximum, 0}}, false);
    const bool pending = !graph.eligible();
    if (pending && !graph.eligible(true))
        co_return;
    std::array<PredictorGraphs::Cell*, memory::kMaximumReportedDraftDepth> chain{};
    auto type = row.hidden.scalar_type();
    for (int index = 0; index < depth; ++index) {
        const auto width = index == 0 ? tokens : 1;
        const auto mode = width > 1 ? MtpStepMode::tail : MtpStepMode::full;
        auto [kind, storage] = graph.pending(width, index == 0 ? 0 : tokens + index - 1);
        if (pending && !kind)
            co_return;
        const auto found = graphs.cells.find({width, type, mode, kind});
        if (found == graphs.cells.end() || !found->second->window.valid() ||
            !found->second->window.matches(storage, predictor_graph_storage(*this, *request)))
            co_return;
        chain[index] = found->second.get();
        type = chain[index]->output.chain_hidden.scalar_type();
    }

    std::vector<std::pair<tensor::Device, std::size_t>> growth;
    std::vector<std::pair<tensor::Device, std::size_t>> pinned_growth;
    if (!pending) {
        graph.admit(written, graphs.capacity, true);
        growth = graph.growth(&pinned_growth);
    }
    cuda::add_graph_growth(growth, device, graphs.history_growth(*request, written));
    cuda::add_graph_growth(growth, device, std::size_t(depth + 1) * sizeof(int64_t));
    if (!growth.empty())
        co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth), false, std::move(pinned_growth)};
    if (!pending) {
        graph.materialize();
        graph.prepare(0, request->positions[0]);
    }

    auto packet = ::tyloi::ops::empty({1, depth + 1}, row.ids.options());
    ::tyloi::ops::copy_into(::tyloi::ops::slice(packet, 1, 0, 1), ::tyloi::ops::slice(row.ids, 1, tokens - 1, tokens));
    for (int index = 0; index < depth; ++index) {
        auto& cell = *chain[index];
        const auto width = cell.ids.size(1);
        if (pending) {
            ::tyloi::ops::Qsa::Graph step({{.layers = {{&qsa, &cache}},
                                            .position = request->position(),
                                            .maximum = config.maximum,
                                            .attention_rows = 1}},
                                          false);
            step.admit(width, graphs.capacity, true);
            std::vector<std::pair<tensor::Device, std::size_t>> pinned;
            if (auto bytes = step.growth(&pinned); !bytes.empty())
                co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(bytes), false, std::move(pinned)};
            step.materialize();
            step.prepare(0, request->positions[0]);
            if (!cell.window.matches(step.storage(), predictor_graph_storage(*this, *request)))
                throw std::logic_error("MTP pending graph storage changed during draft");
        }
        PredictorGraphs::prepare(cell, row, request->position());
        PredictorGraphs::prepare_pool(cell, *request);
        auto positions = graphs.positions(*request, cell);
        cell.window.set_compact_sampling(false, "predictor", 1);
        if (pending || !cell.window.enqueue_if_device_only())
            cell.window.run();
        graphs.advance(*request, std::move(positions), width, width > 1 ? 1 : -1);
        row.ids = ::tyloi::ops::reshape(cell.greedy, {1, 1});
        row.hidden = cell.output.chain_hidden;
        ::tyloi::ops::copy_into(::tyloi::ops::slice(packet, 1, index + 1, index + 2), row.ids);
    }
    // Avoid an owning aggregate temporary at the coroutine yield boundary.
    MtpDraft result{std::move(packet)};
    co_yield std::move(result);
}

} // namespace tyloi::models::qwen4
