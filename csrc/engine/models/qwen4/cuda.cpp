#include "engine/backends/cuda/executor/graph/batch_cache.h"
#include "engine/backends/cuda/executor/graph/row_stage.h"
#include "engine/models/replay_plan.h"
#include "engine/models/session/snapshot.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/scope.h"
#include "engine/backends/cuda/executor/graph/decode.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/experts/shared_gate.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/ops/sampling/launch.h"
#include "engine/backends/cuda/ops/qwen4_exp.h"
#include "components/error.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/stream.h"
#include "ops.h"
#include "engine/models/qwen4/cuda.h"
#include "model.h"
#include "engine/models/qwen4/snapshot.h"
#include "engine/models/qwen4/batch.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/common/mtp.h"
#include "predictor.h"
#include "engine/models/common/load.h"
#include "engine/weights/moe/prepare/projection.h"
#include "engine/weights/prefetch.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/shared.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/ops/profile.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include <stdexcept>
#include <string>
#include <iostream>
#include "engine/ops/ops.h"
#include "engine/ops/residual.h"
#include "engine/ops/ffn.h"
#include "engine/ops/gdn.h"
#include "engine/backends/cuda/executor/gdn_recorded_replay_batch.h"
#include "engine/ops/qsa.h"
#include "engine/generation/sequence.h"
#include "engine/generation/prefill/budget.h"
#include "engine/backends/cuda/native/matmul_rows.h"
#include "engine/backends/cuda/native/graph.h"
#include <algorithm>
#include <array>
#include <atomic>
#include <cstdlib>
#include <cstring>
#include <chrono>
#include <exception>
#include <limits>
#include <map>
#include <tuple>

namespace tyloi::models::qwen4 {
using namespace ::tyloi::cuda;
namespace {

struct GraphCheckpoint {
    std::vector<::tyloi::Tensor> gdn_conv, gdn_state;
    std::vector<::tyloi::Tensor> ple_conv;
    tyloi::ops::Gdn::VerificationRecord record;
    bool records_gdn = false;
};

void add_growth(std::vector<std::pair<Device, std::size_t>>& growth, Device device,
        std::size_t bytes, std::size_t count = 1) {
    tyloi::cuda::add_graph_growth(growth, device, bytes, count);
}

bool expert_graph_requirements(const Ffn& weights, Device device, std::int64_t rows,
        RoutedGraphRequirements* result = nullptr, bool tiled = false) {
    const auto* moe = std::get_if<Moe>(&weights);
    if (!moe) return true;
    if (rows <= 0) return false;
    const auto tile = tiled ? std::min(rows, routed_graph_tile_rows(moe->down)) : rows;
    const auto tiles = 1 + (rows - 1) / tile;
    return routed_graph_requirements(moe->gate_up, moe->down, moe->activation,
        device, tile, moe->top_k, tiles, result);
}

tyloi::ops::Residual::Result graph_attention(const qwen4::Layer& weights, qwen4::LayerState& state,
        ::tyloi::DenseTensor x, const ::tyloi::DenseTensor& ids, const ::tyloi::DenseTensor& positions,
        const ::tyloi::DenseTensor& cache_positions, const ::tyloi::DenseTensor& ple_rows, int layer,
        int64_t confirmed = 0, GraphCheckpoint* checkpoint = nullptr,
        const std::optional<tyloi::ops::Residual::Result>& pending_residual = {},
        Tensor* captured_attention_input = nullptr) {
    if(auto* window=DecodeWindow::recording())window->set_profile_layer_kind(layer,weights.gdn?"gdn":"qsa");
    const auto mark=[&](const char* phase){if(auto* window=DecodeWindow::recording())window->mark(layer,phase);};
    if(weights.ple)x=x+(confirmed
        ? weights.ple->forward_graph(state.ple, x,ids,ple_rows,confirmed,checkpoint->ple_conv)
        : weights.ple->forward_chunk(state.ple, x,ids,true,{},ple_rows)).dense();
    auto [attention_input,attention_residual,attention_gate]=pending_residual
        ? weights.attention_gr.pre_after(x,pending_residual->residual,pending_residual->gate,tyloi::ops::ResidualRole::attention)
        : weights.attention_gr.pre(x,tyloi::ops::ResidualRole::attention);
    if(captured_attention_input)*captured_attention_input=attention_input;
    mark("attention_core_begin");
    auto attention_output=weights.gdn
        ? (confirmed ? (checkpoint->records_gdn ? weights.gdn->verify_readonly(state.gdn, attention_input, checkpoint->record)
                            : weights.gdn->forward_graph(state.gdn, attention_input,confirmed,checkpoint->gdn_conv,checkpoint->gdn_state))
                     : weights.gdn->forward_chunk(state.gdn, attention_input,true))
        : weights.qsa->forward_graph(*state.qsa, attention_input,positions,cache_positions);
    mark("attention_core_end");
    auto ffn_result=weights.ffn_gr.pre_after(attention_output,attention_residual,attention_gate,tyloi::ops::ResidualRole::ffn);
    mark("ffn_pre_end");
    attention_output={};
    return ffn_result;
}

GraphCheckpoint retain_graph_checkpoint(GraphCheckpoint& shared, const Layer& layer, LayerState& state,
        std::size_t count, std::int64_t record_width = 0) {
    const auto retain = [count](std::vector<Tensor>& backing, const Tensor& shape) {
        while (backing.size() < count) backing.push_back(::tyloi::cuda::empty_like(shape.dense()));
        return std::vector<Tensor>(backing.begin(), backing.begin() + count);
    };
    GraphCheckpoint checkpoint;
    if (layer.gdn) {
        checkpoint.records_gdn = layer.gdn->records_verification(state.gdn, record_width);
        if (!checkpoint.records_gdn) {
            const auto tensors = layer.gdn->graph_state(state.gdn);
            checkpoint.gdn_conv = retain(shared.gdn_conv, *tensors[0]);
            checkpoint.gdn_state = retain(shared.gdn_state, *tensors[1]);
        }
    }
    if (layer.ple) checkpoint.ple_conv = retain(shared.ple_conv, layer.ple->conv_state(state.ple));
    return checkpoint;
}

void checkpoint_growth(std::vector<std::pair<Device, std::size_t>>& growth,
        const GraphCheckpoint& shared, const Layer& layer, LayerState& state, std::size_t count,
        std::int64_t record_width = 0, std::vector<std::pair<Device, std::size_t>>* pinned_growth = nullptr) {
    const auto add = [&](const Tensor& shape, std::size_t ready) {
        if (count <= ready) return;
        add_growth(growth, shape.device(), shape.nbytes(), count - ready);
        if (shape.device().is_cpu() && shape.dense().is_pinned())
            tyloi::cuda::add_graph_pinned_growth(pinned_growth, layer.device, shape.nbytes(), count - ready);
    };
    if (layer.gdn && !layer.gdn->records_verification(state.gdn, record_width)) {
        const auto tensors = layer.gdn->graph_state(state.gdn);
        add(*tensors[0], shared.gdn_conv.size());
        add(*tensors[1], shared.gdn_state.size());
    }
    if (layer.ple) add(layer.ple->conv_state(state.ple), shared.ple_conv.size());
}

} // namespace

static bool streamed_decode_graphs() {
    return tyloi::ops::Qsa::Graph({}, false).eligible(true);
}
static ::tyloi::DenseTensor join_request_outputs(
        const std::vector<::tyloi::DenseTensor>& outputs,int64_t axis) {
    const auto option=::tyloi::cuda::options::single_output_view();
    if(outputs.size()==1 && outputs.front().is_contiguous() && (!option || *option))
        return outputs.front();
    return ::tyloi::cuda::cat(outputs,axis);
}
static ::tyloi::DenseTensor append_decode_positions(
        const ::tyloi::DenseTensor& previous,const ::tyloi::DenseTensor& current,
        ::tyloi::DenseTensor& storage,int64_t maximum,
        const char* option_name="TYLOINFER_QWEN4_POSITION_BUFFER") {
    if(const auto option=::tyloi::cuda::options::position_buffer(option_name))if(!*option)
        return previous.defined()?::tyloi::cuda::cat({previous,current},-1):current.clone();
    auto result = ::tyloi::cuda::reserve_position_history(previous, current, storage, maximum);
    result.narrow(-1, result.size(-1) - current.size(-1), current.size(-1)).copy_(current);
    return result;
}
}

namespace tyloi::models::qwen4 {
using namespace ::tyloi::cuda;

struct PredictorGraphs {
    struct Cell {
        explicit Cell(cudaStream_t stream) : window(stream) {}
        Tensor ids, hidden, positions, cache_positions, pool_positions, greedy_host, compact_host, greedy;
        MtpStep output;
        DecodeWindow window;
    };
    struct BatchCell {
        struct Row { Tensor ids, hidden, positions, cache_positions; };
        explicit BatchCell(cudaStream_t stream) : window(stream) {}
        std::vector<PredictorState*> requests;
        std::vector<int> pending;
        Tensor ids, hidden;
        std::vector<Row> rows;
        MtpStep output;
        DecodeWindow window;
    };
    using BatchOwner = SharedGraphOwner<BatchCell>;

    explicit PredictorGraphs(StreamHandle stream) : stream(std::move(stream)) {}

    StreamHandle stream;
    std::shared_ptr<GraphPoolLease> pool;
    std::map<std::tuple<int64_t, ScalarType, MtpStepMode, int>, std::unique_ptr<Cell>> cells;
    DenseTensor history;
    int64_t capacity = 0;
    std::map<std::vector<int64_t>, std::shared_ptr<BatchOwner::Binding>> batches;
    BatchOwner participation;

    template<class Buffers>
    static void prepare(Buffers& cell, const MtpRow& row, int64_t start) {
        ::tyloi::ops::copy_into(cell.ids, row.ids);
        ::tyloi::ops::copy_into(cell.hidden, row.hidden);
        mfq_qwen4_exp::fill_decode_positions(cell.cache_positions.dense(), cell.positions.dense(), start);
    }

    static void prepare_pool(Cell& cell, const PredictorState& state) {
        if (!cell.pool_positions) return;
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
        if (!cuda::options::position_buffer("TYLOINFER_MTP_POSITION_BUFFER").value_or(true))
            return std::size_t(required) * 3 * sizeof(int32_t);
        if (history.defined() && history.data_ptr() == state.positions[0].dense().data_ptr() &&
            required <= history.size(-1)) return 0;
        const auto doubled = required > maximum / 2 ? maximum : required * 2;
        return std::size_t(std::min(maximum, std::max<int64_t>(256, doubled))) * 3 * sizeof(int32_t);
    }

    template<class Buffers>
    Tensor positions(const PredictorState& state, const Buffers& cell) {
        return append_decode_positions(state.positions[0].dense(), cell.positions.dense(),
            history, state.owner.config.maximum, "TYLOINFER_MTP_POSITION_BUFFER");
    }

    static void advance(PredictorState& state, Tensor positions, int64_t tokens, int64_t attention_rows = -1) {
        state.owner.layers.front()->qsa->advance_graph(*state.layer_states.front()->qsa, tokens, attention_rows);
        state.positions[0] = std::move(positions);
        state.lengths[0] += tokens;
    }
};

namespace {

bool predictor_graph_enabled() {
    return cuda::options::mtp_predictor_graph().value_or(true) && mfq_cuda_graph_capture_supported();
}

std::vector<Tensor> predictor_graph_storage(const Predictor& model, PredictorState& state) {
    std::vector<Tensor> owners;
    const auto& attention = *model.layers.front()->qsa;
    for (auto* tensor : attention.graph_state(*state.layer_states.front()->qsa)) owners.push_back(*tensor);
    return owners;
}

} // namespace

StepSequence<MtpStep> Predictor::graph_step(const CausalModel& target, MtpRow row, MtpStepMode mode,
        const ForwardOptions& options) const {
    auto* request = row.state ? dynamic_cast<PredictorState*>(row.state) : nullptr;
    if (!request || !request->belongs_to(*this) || target.predictor() != this ||
        !config.experts || !device.is_cuda() || options.trace || options.primary != device.index || !predictor_graph_enabled() ||
        request->batch != 1 || request->position() <= 0 || layers.size() != 1 ||
        !row.ids || row.ids.device() != device || row.ids.scalar_type() != kInt64 ||
        row.ids.dim() != 2 || row.ids.size(0) != 1 || row.ids.size(1) < 1 || row.ids.size(1) > 8 ||
        !row.hidden || row.hidden.device() != device || row.hidden.is_encoded() || row.hidden.dim() != 3 ||
        row.hidden.size(0) != 1 || row.hidden.size(1) != row.ids.size(1) || row.hidden.size(2) != hidden_norm.numel())
        co_return;
    const auto& block = *layers.front();
    const auto tokens = row.ids.size(1), start = request->position();
    if (!request->positions[0] || block.device != device || !block.qsa || block.gdn || block.ple ||
        tokens > config.maximum - start || (mode != MtpStepMode::history &&
            !expert_graph_requirements(block.ffn, device, mode == MtpStepMode::tail ? 1 : tokens)))
        co_return;
    if (mode == MtpStepMode::tail && tokens == 1) mode = MtpStepMode::full;
    const auto* history_chain = cuda::env_lookup("TYLOINFER_MTP_HISTORY_CHAIN");
    if (mode == MtpStepMode::tail && ((history_chain && history_chain[0] == '0') || cuda::Executor::current().kv_offload()))
        co_return;
    if (row.positions && (!row.positions.representation<DenseTensor>() || row.positions.is_encoded() ||
        (!row.positions.device().is_cpu() && !row.positions.device().is_cuda()))) co_return;
    validate_positions(row.positions, 1, tokens);

    auto& qsa = *block.qsa;
    auto& cache = *request->layer_states.front()->qsa;
    const auto planned_attention_rows = mode == MtpStepMode::history ? 0 : mode == MtpStepMode::tail ? 1 : -1;
    ::tyloi::ops::Qsa::Graph graph({{.layers={{&qsa, &cache}}, .position=start,
        .maximum=config.maximum, .attention_rows=planned_attention_rows}}, false);
    if (!graph.eligible(true)) co_return;
    const auto stream = cuda::current_stream(device.index);
    auto& graphs = request->graphs;
    if (graphs && graphs->stream.stream() != stream.stream()) request->release_graphs();
    if (!graphs) graphs = std::make_shared<PredictorGraphs>(stream);
    graph.admit(tokens, graphs->capacity, true);
    std::vector<std::pair<Device, std::size_t>> pinned_growth;
    auto growth = graph.growth(&pinned_growth);
    add_growth(growth, device, graphs->history_growth(*request, tokens));
    if (row.positions) add_growth(growth, device, position_growth(row.positions, 1, tokens));
    if (!growth.empty())
        co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth), false, std::move(pinned_growth)};
    graph.materialize();
    if (graph.clear_required()) {
        co_yield GraphPhase::ready;
        graphs->participation.clear();
        graphs->batches.clear();
        graphs->cells.clear();
        if (const auto bytes = qsa.graph_exit_growth_bytes(cache)) {
            std::vector<std::pair<Device, std::size_t>> growth{{device, bytes}};
            co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
            qsa.leave_graph(cache);
        }
        graph.layout();
    }
    graphs->capacity = graph.rows().front().capacity;
    if (const auto bytes = qsa.managed_memory(cache) ? 0 : qsa.graph_growth_bytes(cache, graphs->capacity)) {
        std::vector<std::pair<Device, std::size_t>> growth{{device, bytes}};
        co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
    }
    graph.prepare(0, request->positions[0]);

    const auto pending = graph.pending_kind();
    const bool query_tail = mode == MtpStepMode::tail;
    const bool pool_positions = !pending && config.maximum > config.budget;
    const auto owners = predictor_graph_storage(*this, *request);
    auto& slot = graphs->cells[{tokens, row.hidden.scalar_type(), mode, pending}];
    if (slot && (!slot->window.valid() || !slot->window.matches(graph.storage(), owners))) slot.reset();
    const bool capture = !slot;
    const bool readout = mode != MtpStepMode::history;
    const bool compact = readout && row.compact_sampling && config.vocab >= 64;
    if (capture) {
        co_yield GraphPhase::ready;
        std::vector<std::pair<Device, std::size_t>> pinned;
        auto fixed = DecodeWindow::fixed_growth(device, false, readout, 0, &pinned);
        graph.add_indexer_capture_growth(fixed, pinned);
        const auto live = std::ranges::find_if(graphs->cells, [](const auto& entry) {
            return entry.second && entry.second->window.valid();
        });
        auto* shared_window = live == graphs->cells.end() ? nullptr : &live->second->window;
        RoutedGraphRequirements experts;
        if (readout) {
            if (!expert_graph_requirements(block.ffn, device, mode == MtpStepMode::tail ? 1 : tokens, &experts))
                co_return;
            const auto upload_bytes = shared_window ? shared_window->routed_upload_growth(experts.peak_images)
                                                    : experts.peak_images;
            add_routed_graph_growth(fixed, device, experts, upload_bytes, &pinned);
        }
        add_growth(fixed, device, row.hidden.nbytes());
        add_growth(fixed, device, std::size_t(tokens) * (2 * sizeof(int64_t) + (pool_positions ? 6 : 3) * sizeof(int32_t)));
        if (readout) {
            add_growth(fixed, Device(kCPU), 65 * sizeof(int64_t));
            add_graph_pinned_growth(&pinned, device, 65 * sizeof(int64_t));
        }
        co_yield GraphRequest{GraphPhase::before_discovery, nullptr, std::move(fixed), false, std::move(pinned)};
        if (!graphs->pool) graphs->pool = GraphPoolLease::acquire(cuda::default_context(device.index), stream.stream());
        auto cell = std::make_unique<PredictorGraphs::Cell>(stream.stream());
        if (shared_window) cell->window.share_pool(*shared_window);
        cell->window.reserve_routed_upload(experts.peak_images, device);
        const auto integer = TensorOptions().device(device).dtype(kInt64);
        cell->ids = cell->window.buffer({1, tokens}, integer);
        cell->hidden = cell->window.buffer({1, tokens, row.hidden.size(2)}, row.hidden.options());
        cell->positions = cell->window.buffer({3, 1, tokens}, integer.dtype(kInt32));
        cell->cache_positions = cell->window.buffer({tokens}, integer);
        if (pool_positions) cell->pool_positions = cell->window.buffer({3, 1, tokens}, integer.dtype(kInt32));
        if (readout) {
            auto packet = cuda::empty({65}, integer.device(kCPU).pinned_memory(true));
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
    if (readout) cell.window.set_compact_sampling(compact, "predictor", 1);
    if (capture) {
        if (readout) co_yield GraphPhase::prepare;
        const auto forward = [&] {
            auto input = fuse(cell.hidden, embed(cell.ids));
            auto mix = block.attention_gr.pre(input);
            const auto prefix = mode == MtpStepMode::tail ? tokens - 1 : 0;
            const auto pool_rows = [&](int64_t begin, int64_t end) {
                return cell.pool_positions ? ::tyloi::ops::slice(cell.pool_positions, 2, begin, end) : Tensor{};
            };
            auto attention = qsa.forward_graph(cache, mix.mixed, cell.positions,
                cell.cache_positions, {}, true, !readout, query_tail, pool_rows(0, tokens));
            if (readout) {
                auto residual = block.attention_gr.post(attention,
                    ::tyloi::ops::slice(mix.residual, 1, prefix, tokens), ::tyloi::ops::slice(mix.gate, 1, prefix, tokens));
                auto ffn = block.ffn_gr.pre(residual);
                auto chain = block.ffn_gr.post(qwen4::feed_forward(block, ffn.mixed), ffn.residual, ffn.gate);
                auto sample = final_mixer->pre(chain).mixed;
                const auto end = sample.size(1);
                auto last = ::tyloi::ops::slice(sample, 1, end - 1, end);
                auto scores = draft_token_ids ? logits(std::move(last)) : target.logits(last);
                cell.output = {std::move(sample), std::move(chain), std::move(scores)};
                cell.greedy = cell.window.sample(cell.output.sample_logits, cell.greedy_host, cell.compact_host, 1);
            }
        };
        auto recording = record_forward(cell.window, cell.output, forward, [] {}, [&] { cell.greedy = {}; });
        while (auto step = recording.next()) if (step.graph) co_yield *step.graph;
        cell.window.retain(graph.storage(), owners);
    }
    auto positions = graphs->positions(*request, cell);
    if (readout || graph.history_requires_completion() || !cell.window.enqueue_if_device_only()) cell.window.run();
    const auto attention_rows = !readout ? 0 : query_tail ? 1 : -1;
    graphs->advance(*request, std::move(positions), tokens, attention_rows);
    if (readout) {
        auto result = cell.output;
        result.sample_hidden = ::tyloi::ops::clone(result.sample_hidden);
        result.chain_hidden = ::tyloi::ops::clone(result.chain_hidden);
        result.sample_logits = ::tyloi::ops::clone(result.sample_logits);
        result.greedy_token = int32_t(*cell.greedy_host.dense().data_ptr<int64_t>());
        if (compact) result.sample_compact = DecodeWindow::copy_completed_readout(cell.compact_host);
        co_yield std::move(result);
    } else co_yield MtpStep{};
}

StepSequence<std::vector<MtpStep>> Predictor::graph_batch_step(const CausalModel& target,
        std::span<const MtpRow> rows, const ForwardOptions& options) const {
    if (rows.empty() || target.predictor() != this || !device.is_cuda() || options.trace ||
        options.primary != device.index || !predictor_graph_enabled() || layers.size() != 1)
        co_return;
    const auto& block = *layers.front();
    if (block.device != device || !block.qsa || block.gdn || block.ple) co_return;
    auto& qsa = *block.qsa;
    const auto count = static_cast<int64_t>(rows.size());
    std::vector<PredictorState*> requests;
    std::vector<int64_t> widths;
    std::vector<tyloi::ops::Qsa::Graph::Request> attention_rows;
    for (const auto& row : rows) {
        auto* state = row.state ? dynamic_cast<PredictorState*>(row.state) : nullptr;
        if (!state || !state->belongs_to(*this) || state->batch != 1 || state->position() <= 0 ||
            state->position() >= config.maximum || !state->positions.front() || row.positions ||
            !row.hidden || row.hidden.is_encoded() || row.hidden.device() != device ||
            row.hidden.dim() != 3 || row.hidden.size(0) != 1 || row.hidden.size(1) <= 0 ||
            row.hidden.size(2) != hidden_norm.numel() || row.hidden.scalar_type() != rows.front().hidden.scalar_type() ||
            !row.ids || row.ids.is_encoded() || row.ids.device() != device || row.ids.scalar_type() != kInt64 ||
            row.ids.dim() != 2 || row.ids.size(0) != 1 || row.ids.size(1) != row.hidden.size(1) ||
            row.ids.size(1) > config.maximum - state->position())
            co_return;
        if (std::ranges::find(requests, state) != requests.end())
            throw std::invalid_argument("predictor batch contains a repeated request");
        requests.push_back(state);
        widths.push_back(row.ids.size(1));
        attention_rows.push_back({.layers={{&qsa, state->layer_states.front()->qsa.get()}},
            .position=state->position(), .maximum=config.maximum, .width=row.ids.size(1), .staging_width=row.ids.size(1)});
    }
    const BatchTokenLayout tokens(widths);
    RoutedGraphRequirements experts;
    // Attention consumes the history, but only one tail per request enters the FFN.
    if (!expert_graph_requirements(block.ffn, device, count, &experts)) co_return;
    tyloi::ops::Qsa::Graph attention(std::move(attention_rows), true);
    if (!attention.eligible(true)) co_return;
    const auto stream = cuda::current_stream(device.index);
    std::vector<std::shared_ptr<PredictorGraphs>> owners;
    for (auto* state : requests) {
        if (state->graphs && state->graphs->stream.stream() != stream.stream()) state->release_graphs();
        if (!state->graphs) state->graphs = std::make_shared<PredictorGraphs>(stream);
        owners.push_back(state->graphs);
    }
    attention.admit(1);
    attention.layout();
    if (attention.staging_rebind_required()) {
        co_yield GraphPhase::ready;
        for (auto& owner : owners) { owner->participation.clear(); owner->batches.clear(); owner->cells.clear(); }
    }
    std::vector<std::pair<Device, std::size_t>> pinned;
    auto growth = attention.growth(&pinned);
    for (std::size_t row = 0; row < rows.size(); ++row)
        add_growth(growth, device, owners[row]->history_growth(*requests[row], widths[row]));
    if (!growth.empty()) co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth), false, std::move(pinned)};
    attention.materialize();
    std::vector<Tensor> storage;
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
            !cell.window.matches(attention.storage(), storage)) binding.reset();
    }
    const bool capture = !binding || !binding->resource;
    if (capture) {
        co_yield GraphPhase::ready;
        auto& owner = *owners.front();
        auto fresh = owner.participation.make_serial_variant(stream.stream());
        auto& cell = *fresh->resource;
        std::vector<std::pair<Device, std::size_t>> fixed_pinned;
        auto fixed = DecodeWindow::fixed_growth(device, false, false, 0, &fixed_pinned);
        attention.add_indexer_capture_growth(fixed, fixed_pinned);
        add_routed_graph_growth(fixed, device, experts, cell.window.routed_upload_growth(experts.peak_images), &fixed_pinned);
        add_growth(fixed, device, rows.front().hidden.nbytes() / std::size_t(widths.front()) +
            2 * sizeof(int64_t) + 3 * sizeof(int32_t), std::size_t(tokens.tokens()));
        co_yield GraphRequest{GraphPhase::before_discovery, nullptr, std::move(fixed), false, std::move(fixed_pinned)};
        if (!owner.pool) owner.pool = GraphPoolLease::acquire(cuda::default_context(device.index), stream.stream());
        cell.requests = requests;
        cell.pending = pending;
        cell.window.set_profile_geometry("predictor_batch", static_cast<int>(count));
        cell.window.reserve_routed_upload(experts.peak_images, device);
        const auto integer = TensorOptions().device(device).dtype(kInt64);
        cell.ids = cell.window.buffer({tokens.batch(), tokens.width()}, integer);
        cell.hidden = cell.window.buffer({tokens.batch(), tokens.width(), rows.front().hidden.size(2)}, rows.front().hidden.options());
        for (int64_t row = 0; row < count; ++row)
            cell.rows.push_back({tokens.row(cell.ids.dense(), row), tokens.row(cell.hidden.dense(), row),
                cell.window.buffer({3, 1, widths[row]}, integer.dtype(kInt32)), cell.window.buffer({widths[row]}, integer)});
        for (auto& participant : owners) participant->participation.bind(fresh);
        binding = std::move(fresh);
    }
    auto& cell = *binding->resource;
    for (std::size_t row = 0; row < rows.size(); ++row)
        PredictorGraphs::prepare(cell.rows[row], rows[row], requests[row]->position());
    if (capture) {
        co_yield GraphPhase::prepare;
        const auto forward = [&] {
            auto input = fuse(cell.hidden, embed(cell.ids));
            auto mix = block.attention_gr.pre(input);
            std::vector<tyloi::ops::Qsa::GraphRow> attention_rows;
            for (std::size_t row = 0; row < rows.size(); ++row)
                attention_rows.push_back({requests[row]->layer_states.front()->qsa.get(),
                    ::tyloi::ops::reshape(::tyloi::ops::slice(cell.rows[row].positions, 0, 0, 1), {widths[row]}),
                    cell.rows[row].cache_positions});
            const auto tails = [&](const Tensor& value) -> Tensor {
                if (tokens.tokens() == count) return value;
                std::vector<Tensor> selected;
                selected.reserve(rows.size());
                for (std::size_t row = 0; row < rows.size(); ++row) {
                    auto input = tokens.row(value.dense(), row);
                    selected.push_back(input.narrow(1, widths[row] - 1, 1));
                }
                return ::tyloi::ops::cat(selected, 0);
            };
            auto attended = qsa.project_output(tails(qsa.forward_independent_graph(mix.mixed, attention_rows)));
            auto residual = block.attention_gr.post(attended, tails(mix.residual), tails(mix.gate));
            auto ffn = block.ffn_gr.pre(residual);
            auto chain = block.ffn_gr.post(qwen4::feed_forward(block, ffn.mixed), ffn.residual, ffn.gate);
            auto sample = final_mixer->pre(chain).mixed;
            auto scores = draft_token_ids ? logits(sample) : target.logits(sample);
            cell.output = {std::move(sample), std::move(chain), std::move(scores)};
        };
        auto recording = record_forward(cell.window, cell.output, forward, [] {});
        while (auto step = recording.next()) if (step.graph) co_yield *step.graph;
        cell.window.retain(attention.storage(), storage);
        if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false))
            std::fprintf(stderr, "native_mtp_predictor_batch_graph actual_match=1 rows=%lld\n", static_cast<long long>(count));
    }
    std::vector<Tensor> positions;
    for (std::size_t row = 0; row < rows.size(); ++row)
        positions.push_back(owners[row]->positions(*requests[row], cell.rows[row]));
    cell.window.run();
    const auto sample = ::tyloi::ops::clone(cell.output.sample_hidden);
    const auto chain = ::tyloi::ops::clone(cell.output.chain_hidden);
    const auto scores = ::tyloi::ops::clone(cell.output.sample_logits);
    std::vector<MtpStep> output;
    for (int64_t row = 0; row < count; ++row) {
        PredictorGraphs::advance(*requests[row], std::move(positions[row]), widths[row]);
        output.push_back({::tyloi::ops::slice(sample, 0, row, row + 1),
            ::tyloi::ops::slice(chain, 0, row, row + 1), ::tyloi::ops::slice(scores, 0, row, row + 1)});
    }
    co_yield std::move(output);
}

StepSequence<MtpDraft> Predictor::greedy_draft(const CausalModel& target, MtpRow row, int depth,
        const ForwardOptions& options) const {
    auto* request = row.state ? dynamic_cast<PredictorState*>(row.state) : nullptr;
    if (!request || !request->belongs_to(*this) || target.predictor() != this || options.trace ||
        !device.is_cuda() || !predictor_graph_enabled() || row.positions || request->batch != 1 ||
        depth < 2 || depth > engine::mtp::kMaximumReportedDraftDepth || !request->graphs ||
        !row.ids || row.ids.device() != device || row.ids.scalar_type() != kInt64 || row.ids.dim() != 2 ||
        row.ids.size(0) != 1 || row.ids.size(1) < 1 || !row.hidden || row.hidden.device() != device ||
        row.hidden.dim() != 3 || row.hidden.size(0) != 1 || row.hidden.size(1) != row.ids.size(1) ||
        row.hidden.size(2) != hidden_norm.numel()) co_return;

    auto& graphs = *request->graphs;
    const auto tokens = row.ids.size(1), start = request->position();
    const auto written = tokens + depth - 1;
    if (start <= 0 || !request->positions[0] || written > graphs.capacity - start ||
        graphs.stream.stream() != cuda::current_stream(device.index).stream()) co_return;
    auto& qsa = *layers.front()->qsa;
    auto& cache = *request->layer_states.front()->qsa;
    ::tyloi::ops::Qsa::Graph graph({{{{&qsa, &cache}}, start, config.maximum, 0}}, false);
    const bool pending = !graph.eligible();
    if (pending && !graph.eligible(true)) co_return;
    std::array<PredictorGraphs::Cell*, engine::mtp::kMaximumReportedDraftDepth> chain{};
    auto type = row.hidden.scalar_type();
    for (int index = 0; index < depth; ++index) {
        const auto width = index == 0 ? tokens : 1;
        const auto mode = width > 1 ? MtpStepMode::tail : MtpStepMode::full;
        auto [kind, storage] = graph.pending(width, index == 0 ? 0 : tokens + index - 1);
        if (pending && !kind) co_return;
        const auto found = graphs.cells.find({width, type, mode, kind});
        if (found == graphs.cells.end() || !found->second->window.valid() ||
            !found->second->window.matches(storage, predictor_graph_storage(*this, *request))) co_return;
        chain[index] = found->second.get();
        type = chain[index]->output.chain_hidden.scalar_type();
    }

    std::vector<std::pair<Device, std::size_t>> growth;
    std::vector<std::pair<Device, std::size_t>> pinned_growth;
    if (!pending) {
        graph.admit(written, graphs.capacity, true);
        growth = graph.growth(&pinned_growth);
    }
    add_growth(growth, device, graphs.history_growth(*request, written));
    add_growth(growth, device, std::size_t(depth + 1) * sizeof(int64_t));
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
            ::tyloi::ops::Qsa::Graph step({{.layers={{&qsa, &cache}}, .position=request->position(),
                .maximum=config.maximum, .attention_rows=1}}, false);
            step.admit(width, graphs.capacity, true);
            std::vector<std::pair<Device, std::size_t>> pinned;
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
        if (pending || !cell.window.enqueue_if_device_only()) cell.window.run();
        graphs.advance(*request, std::move(positions), width, width > 1 ? 1 : -1);
        row.ids = ::tyloi::ops::reshape(cell.greedy, {1, 1});
        row.hidden = cell.output.chain_hidden;
        ::tyloi::ops::copy_into(::tyloi::ops::slice(packet, 1, index + 1, index + 2), row.ids);
    }
    // Avoid an owning aggregate temporary at the coroutine yield boundary.
    MtpDraft result{std::move(packet)};
    co_yield std::move(result);
}

namespace {

::tyloi::DenseTensor qwen4_last_hidden(::tyloi::DenseTensor hidden) {
    return hidden.index({::tyloi::indexing::Slice(), -1, ::tyloi::indexing::Slice()});
}
::tyloi::DenseTensor qwen4_logits_from_hidden(const qwen4::Model& model, ::tyloi::DenseTensor hidden) {
    const auto cap = model.metadata.final_logit_softcapping;
    auto logits = model.logits(hidden).dense();
    return cap > 0.0 ? ::tyloi::cuda::tanh(logits / cap) * cap : logits;
}
::tyloi::DenseTensor qwen4_finalize_hidden(const qwen4::Model& model, ::tyloi::DenseTensor hidden,
                                           std::int64_t, std::int64_t) {
    return model.final_mixer->pre(hidden, tyloi::ops::ResidualRole::final).mixed.dense();
}

::tyloi::DenseTensor qwen4_next_token(const qwen4::Model& model, ::tyloi::DenseTensor hidden) {
    auto* window=DecodeWindow::recording();
    if(window)window->mark(-1,"lm_head_begin");
    auto projected=model.logits(hidden).dense();
    if(window)window->mark(-1,"lm_head_projection_end");
    auto output=::tyloi::cuda::argmax(projected,-1).to(::tyloi::kInt64);
    if(window)window->mark(-1,"lm_head_sample_end");
    return output;
}


} // namespace
std::size_t Model::prefetch_token_rows(State& state,const ::tyloi::Tensor& host_ids,bool early_prefix) const {
    weights::RowPrefetchGroup group;
    for(std::size_t i=0;i<layers.size();++i) {
        const auto& block=layers[i];
        if(block->ple && block->ple->graph_supported()) {
            block->ple->prefetch_tokens(state.layers[i]->ple,host_ids,early_prefix,&group);
        }
    }
    return group.submit();
}

struct Qwen4DecodeGraph final : DecodeGraph {
    bool startup_warmup=false;
    struct PleStage {
        qwen4::Ple* ple;
        qwen4::Ple::State* state;
        ::tyloi::DenseTensor rows;
        std::shared_ptr<RowStage> transfer;
        std::vector<qwen4::NgramEmbedding::Context> prefix_context;
        std::unique_ptr<DecodeWindow::Signal> signal;
        PleStage(qwen4::Ple* p,qwen4::Ple::State& request,int tokens,int64_t hidden,
                Device device, DecodeWindow& window)
            :ple(p),state(&request),signal(window.signal()) {
            transfer=ple->graph_stage(*state,tokens,device);
            signal->set_mapped_rows(transfer->mapped_rows());
            rows=transfer->output().dense().reshape({1,tokens,hidden});
        }
    };
    struct Cell {
        ::tyloi::DenseTensor ids,positions,cache_positions,host_ids,output,raw_hidden,logits,greedy_host,compact_host;
        Tensor verification;
        unsigned used_kinds=0;
        std::vector<std::unique_ptr<PleStage>> ple;
        std::vector<GraphCheckpoint> checkpoints;
        std::unique_ptr<RecordedGdnReplayBatch> replay;
        DecodeWindow window;
        Cell(int tokens,int64_t hidden,Device device,const std::vector<std::unique_ptr<qwen4::Layer>>& weights,
                const std::vector<std::unique_ptr<qwen4::LayerState>>& layers,int confirmed,
                std::vector<GraphCheckpoint>& shared_checkpoints)
            :window(::tyloi::cuda::options::layer_timings()) {
            const auto options=::tyloi::TensorOptions().device(device).dtype(::tyloi::kInt64);
            ids=window.buffer({1,tokens},options,true).dense();
            positions=window.buffer({tokens},options,true).dense();
            cache_positions=window.buffer({tokens},options,true).dense();
            host_ids=window.buffer({1,tokens},options.device(::tyloi::kCPU),true).dense();
            greedy_host=window.buffer({tokens},options.device(::tyloi::kCPU).pinned_memory(true)).dense();
            compact_host=window.buffer({tokens,64},options.device(::tyloi::kCPU).pinned_memory(true)).dense();
            if(confirmed && shared_checkpoints.empty())shared_checkpoints.resize(weights.size());
            std::size_t layer=0;
            for(const auto& block:weights) {
                auto& b=*block;
                if(b.ple)ple.push_back(std::make_unique<PleStage>(b.ple.get(),layers[layer]->ple,tokens,hidden,device,window));
                if (confirmed) checkpoints.push_back(retain_graph_checkpoint(shared_checkpoints[layer],
                    b, *layers[layer], tokens - confirmed, tokens));
                ++layer;
            }
        }
    };
    DecodeStream stream;
    std::map<std::tuple<int,int,int,bool,bool,int>,std::unique_ptr<Cell>> cells;
    // Verification widths execute serially and commit/rollback before the next
    // window. Their snapshots can share stable allocations across graph shapes.
    std::vector<GraphCheckpoint> shared_checkpoints;
    std::vector<DenseTensor> replay_workspace;
    RecordedGdnReplayBatch* pending_replay = nullptr;
    qwen4::State& request;
    std::vector<std::pair<const tyloi::ops::Qsa*,tyloi::ops::Qsa::State*>> qsa;
    ::tyloi::DenseTensor position_storage;
    int64_t kv_capacity=0;
    bool failed=false;
    explicit Qwen4DecodeGraph(const qwen4::Model& model,qwen4::State& state)
        :request(state) {
        for(std::size_t i=0;i<model.layers.size();++i)
            if(auto* attention=model.layers[i]->qsa.get())qsa.emplace_back(attention,request.layers[i]->qsa.get());
    }
    void restore_legacy() {
        pending_replay = nullptr;
        cells.clear();shared_checkpoints.clear();replay_workspace.clear();
        for(auto [attention,state]:qsa)attention->leave_graph(*state);
        for(auto& layer:request.layers)layer->retain_graph_storage=false;
    }
    bool reusable() const {
        return !failed && tyloi::ops::Qsa::Graph({{qsa}}, false).reusable();
    }

    bool reset(std::int64_t batch, bool reuse) override {
        pending_replay = nullptr;
        const bool retain = reuse && batch == 1 && reusable();
        if (retain) for (auto& [key, cell] : cells) cell->used_kinds = 0;
        return retain;
    }
    bool begin_forward(bool reuse) override {
        if (reuse && reusable()) {
            for (auto [attention, state] : qsa) attention->leave_graph(*state);
            return true;
        }
        restore_legacy();
        return false;
    }
    void release() override { restore_legacy(); }
    bool commit_recorded(std::int64_t tokens) override {
        if (!pending_replay) return false;
        pending_replay->run(tokens);
        pending_replay = nullptr;
        return true;
    }
    tyloi::engine::Metrics metrics() const override {
        tyloi::engine::Metrics result;
        for (const auto& [key, cell] : cells) {
            const auto prefix = std::string("cuda_graph_profile_target_rows_") +
                std::to_string(std::get<0>(key)) + "_kind_" + std::to_string(std::get<1>(key)) +
                "_confirmed_" + std::to_string(std::get<2>(key)) +
                (std::get<3>(key) ? "_raw" : "") + (std::get<4>(key) ? "_verify" : "") +
                (std::get<5>(key) ? "_pending_" + std::to_string(std::get<5>(key)) : "") + "_";
            append_graph_profile_metrics(cell->window, prefix, result);
        }
        result.emplace_back("decode_graph_count", double(cells.size()));
        return result;
    }
    std::vector<Tensor> storage() const override {
        std::vector<Tensor> result;
        if (position_storage.defined()) result.emplace_back(position_storage);
        for (const auto& [key, cell] : cells)
            for (const auto& checkpoint : cell->checkpoints) {
                result.insert(result.end(), checkpoint.gdn_conv.begin(), checkpoint.gdn_conv.end());
                result.insert(result.end(), checkpoint.gdn_state.begin(), checkpoint.gdn_state.end());
                result.insert(result.end(), checkpoint.ple_conv.begin(), checkpoint.ple_conv.end());
            }
        return result;
    }

    tyloi::StepSequence<tyloi::models::Decoded> run(const qwen4::Model& model,
            tyloi::models::Input input, tyloi::models::DecodeOptions options, tyloi::ops::Qsa::Graph graph) {
        auto ids=model.device_ids(input.ids).dense();
        const auto tokens=static_cast<int>(ids.size(1));
        const auto confirmed=static_cast<int>(input.confirmed);
        const bool want_raw=input.raw_hidden!=nullptr;
        const auto tap_layers=want_raw && model.predictor() ? model.predictor()->target_layers() : std::span<const int64_t>{};
        const auto projection=options.projection;
        int kind=projection==tyloi::models::DecodeOptions::Projection::greedy ? 2 :
            projection==tyloi::models::DecodeOptions::Projection::logits ? 1 :
            projection==tyloi::models::DecodeOptions::Projection::hidden ? 4 : 3;
        const bool want_logits=kind==4;
        const bool verify=want_logits && tokens>1 && options.readout==tyloi::models::DecodeOptions::Readout::verification;
        tyloi::models::Decoded result;
        if(failed)throw std::runtime_error("MFQ model session requires recovery after its previous error");
        stream.require_current();
        // These consumers use the same single-row backbone. Keep its hidden
        // state, logits and selected token in one graph instead of reserving
        // a complete set of layer buffers for each output representation.
        const int result_kind=kind;
        if(tokens==1 && kind>=1 && kind<=4)kind=4;
        co_yield tyloi::GraphPhase::ready;
        const auto growth=[&](std::int64_t capacity) {
            std::vector<std::pair<tyloi::Device,std::size_t>> result;
            for(std::size_t i=0;i<model.layers.size();++i) {
                const auto& block=*model.layers[i];
                if(!block.qsa)continue;
                const auto bytes=block.qsa->graph_growth_bytes(*request.layers[i]->qsa,capacity);
                if(!bytes)continue;
                const auto device = block.device;
                auto it=std::find_if(result.begin(),result.end(),[&](const auto& item){return item.first==device;});
                if(it==result.end())result.emplace_back(device,bytes);
                else {
                    if(it->second>std::numeric_limits<std::size_t>::max()-bytes)
                        throw std::overflow_error("Qwen4 graph growth overflow");
                    it->second+=bytes;
                }
            }
            return result;
        };
        graph.admit(tokens, kv_capacity, want_raw);
        bool preferred_staging = false;
        auto staging_reservation = graph.preferred_staging_reservation(preferred_staging);
        if (staging_reservation) co_yield std::move(*staging_reservation);
        graph.select_reserved_staging(preferred_staging);
        if (!staging_reservation || !preferred_staging) {
            std::vector<std::pair<Device, std::size_t>> pinned;
            auto growth = graph.growth(&pinned);
            co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, std::move(growth), false, std::move(pinned)};
        }
        graph.materialize();
        if (graph.clear_required()) {
            co_yield tyloi::GraphPhase::ready;
            co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit,nullptr,request.graph_exit_growth()};
            restore_legacy();
            graph.layout();
        }
        kv_capacity = graph.rows().front().capacity;
        co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, growth(kv_capacity)};
        const auto observed=[&] {
            std::vector<Tensor> result;
            for(std::size_t i=0;i<model.layers.size();++i) {
                auto& layer=*request.layers[i];const auto& weights=*model.layers[i];
                for(auto* tensor:layer.graph_state(weights))result.push_back(*tensor);
                if(weights.qsa)for(auto* tensor:weights.qsa->graph_state(*layer.qsa))result.push_back(*tensor);
            }
            return result;
        };
        auto& owner=cells[{tokens,kind,confirmed,!tap_layers.empty() || (want_raw && kind<3),verify,graph.pending_kind()}];
        if(owner && (!owner->window.valid() || !owner->window.matches(graph.storage(), observed())))owner.reset();
        if(!owner) {
            const Device device = model.device;
            const auto ple_count = std::count_if(model.layers.begin(), model.layers.end(),
                [](const auto& layer) { return bool(layer->ple); });
            std::vector<std::pair<Device, std::size_t>> pinned;
            auto fixed = DecodeWindow::fixed_growth(device, ::tyloi::cuda::options::layer_timings(), kind == 4 && tokens > 1, ple_count, &pinned);
            const bool allow_mapped_indexer = !model.config.experts;
            graph.add_indexer_capture_growth(fixed, pinned, allow_mapped_indexer);
            RoutedGraphRequirements experts;
            for (const auto& block : model.layers)
                if (!expert_graph_requirements(block->ffn, device, tokens, &experts)) co_return;
            const auto live = std::ranges::find_if(cells, [](const auto& entry) {
                return entry.second && entry.second->window.valid();
            });
            auto* shared_window = live == cells.end() ? nullptr : &live->second->window;
            const auto upload_bytes = shared_window ? shared_window->routed_upload_growth(experts.peak_images)
                                                    : experts.peak_images;
            add_routed_graph_growth(fixed, device, experts, upload_bytes, &pinned);
            add_growth(fixed, device, std::size_t(tokens) * sizeof(int64_t), 3);
            add_growth(fixed, Device(kCPU), std::size_t(tokens) * sizeof(int64_t), 66);
            add_graph_pinned_growth(&pinned, device, std::size_t(tokens) * sizeof(int64_t), 65);
            for (std::size_t i = 0; i < model.layers.size(); ++i) {
                const auto& layer = *model.layers[i];
                if (layer.ple) {
                    std::size_t pinned_bytes = 0;
                    for (const auto& [target, bytes] : layer.ple->graph_stage_growth(tokens, device, &pinned_bytes))
                        add_growth(fixed, target, bytes);
                    add_graph_pinned_growth(&pinned, device, pinned_bytes);
                }
                if (!confirmed) continue;
                const GraphCheckpoint empty;
                const auto& shared = i < shared_checkpoints.size() ? shared_checkpoints[i] : empty;
                checkpoint_growth(fixed, shared, layer, *request.layers[i], tokens - confirmed, tokens, &pinned);
            }
            co_yield tyloi::GraphRequest{tyloi::GraphPhase::before_discovery, nullptr, std::move(fixed), false, std::move(pinned)};
            auto fresh = std::make_unique<Cell>(tokens,model.config.hidden,device,model.layers,request.layers,confirmed,shared_checkpoints);
            if (shared_window) fresh->window.share_pool(*shared_window);
            fresh->window.reserve_routed_upload(experts.peak_images, device);
            if(allow_mapped_indexer)fresh->window.allow_mapped_qsa_indexer();
            owner = std::move(fresh);
        }
        owner->window.set_profile_geometry(want_raw?"mtp_target":"target_decode",tokens);
        auto& cell=*owner;
        if(kind==4 && tokens>1 && !verify)cell.window.set_compact_sampling(options.compact_sampling,"target",tokens);
        // A retained graph's first replay can still pay cold transfer/cache
        // costs after prefill. Exclude that replay from steady MTP policy data.
        const bool install = !cell.window.valid();
        result.initialized=install || !(cell.used_kinds&(1u<<result_kind));
        if(!cell.ple.empty()) {
            if(input.host_ids) {
                if (!(!input.host_ids.dense().is_cuda() && input.host_ids.dense().scalar_type()==::tyloi::kInt64 &&
                    input.host_ids.dense().sizes()==ids.sizes()))
                    throw std::runtime_error("Qwen4 graph host token geometry changed");
                cell.host_ids.copy_(input.host_ids.dense());
            } else cell.host_ids.copy_(ids.to(::tyloi::kCPU,::tyloi::kInt64));
        }
        cell.ids.copy_(ids);
        mfq_qwen4_exp::fill_decode_positions(cell.cache_positions,cell.positions,request.cache_pos,request.decode_position_delta);
        try {
            // PLE depends only on token IDs and the committed ngram context.
            // Start its read before waiting for adaptive expert exchanges,
            // rather than leaving that CPU interval outside the I/O overlap.
            // Task reset repeats issue() idempotently; it never advances the
            // context, which is still committed by upload_graph().
            const auto* early_ple=tyloi::cuda::env_lookup("TYLOINFER_PLE_EARLY_ISSUE");
            if(!early_ple || early_ple[0]!='0')
                for(const auto& stage:cell.ple)stage->ple->prefetch_tokens(*stage->state,cell.host_ids);
            if (!cell.window.valid()) co_yield tyloi::GraphPhase::ready;
            // Prefix restoration and eager prefill update the same KV/index
            // storage; refresh pooled keys even when this graph is already valid.
            graph.prepare(0, request.positions);
            if(!cell.window.valid()) {
                co_yield tyloi::GraphPhase::prepare;
                GraphStateSnapshots states;
                if (!startup_warmup) for (std::size_t i = 0; i < model.layers.size(); ++i) {
                    auto& layer = *request.layers[i];
                    const bool recorded = confirmed && cell.checkpoints[i].records_gdn;
                    for (auto* value : layer.graph_state(*model.layers[i])) {
                        if (recorded && (value == &layer.gdn.conv || value == &layer.gdn.recurrent)) continue;
                        states.add(*value);
                    }
                }
                if (!states.empty()) co_yield states.request();
                states.save();
                const auto restore = [&] { states.restore(); };
                const auto forward = [&] {
                    cell.window.mark(-1,"window_begin");
                    auto hidden=model.repeat_hidden(model.embed_tokens(cell.ids),model.metadata.hc_mult).dense();
                    models::TargetTaps taps(tap_layers,1,model.device);
                    std::size_t ple_index=0;int layer=0;
                    std::optional<tyloi::ops::Residual::Result> pending_residual;
                    const auto chain_setting=::tyloi::cuda::options::gr_chain_ffn_post();
                    const bool chain_post=(!chain_setting || *chain_setting) && tokens<=8;
                    for(const auto& block:model.layers) {
                        cell.window.mark(layer,"block_begin");
                        auto& b=*block;::tyloi::DenseTensor rows;
                        if(b.ple) {
                            cell.window.mark(layer,"ple_begin");
                            auto* stage=cell.ple[ple_index++].get();rows=stage->rows;
                            cell.window.enroll({stage,
                                [&cell,stage] {stage->signal->reset();stage->ple->prefetch_tokens(*stage->state,cell.host_ids);},
                                [this,&cell,stage,confirmed] {
                                    stage->signal->wait_route();
                                    auto guard=cell.window.transfer_scope();
                                    if(confirmed) {
                                        stage->prefix_context.clear();
                                        for(int i=confirmed;i<cell.ids.size(1);++i)
                                            stage->prefix_context.push_back(stage->ple->graph_prefix_context(*stage->state,cell.host_ids,i));
                                    }
                                    stage->ple->upload_graph(*stage->state,cell.host_ids,*stage->transfer);
                                    stage->signal->publish(stage->transfer->mapped_rows());
                                },{},[stage]{stage->signal->cancel();}});
                            stage->signal->wait_device();
                            stage->transfer->decode();
                            cell.window.mark(layer,"ple_end");
                        }
                        cell.window.mark(layer,"attention_begin");
                        std::optional<tyloi::ops::Residual::Result> next_residual;
                        bool defer=false;
                        if(chain_post && size_t(layer+1)<model.layers.size()) {
                            auto& next=*model.layers[layer+1];
                            defer=!taps.contains(layer) && !next.ple && next.attention_gr.can_chain(pending_residual?pending_residual->residual:hidden);
                        }
                        {
                            auto& layer_state=*request.layers[layer];
                            Tensor attention_input;
                            auto ffn_result=graph_attention(b,layer_state,std::move(hidden),cell.ids,cell.positions,
                                cell.cache_positions,rows,layer,confirmed,confirmed?&cell.checkpoints[layer]:nullptr,pending_residual,
                                taps.contains(layer-1)?&attention_input:nullptr);
                            taps.capture(layer-1,attention_input);
                            const auto& ffn_input=ffn_result.mixed;
                            auto ffn_output=tyloi::models::qwen4::feed_forward(b,ffn_input).dense();
                            if(defer) {
                                next_residual=std::move(ffn_result);
                                hidden=std::move(ffn_output);
                            } else hidden=b.ffn_gr.post(ffn_output,ffn_result.residual,ffn_result.gate).dense();
                        }
                        pending_residual=std::move(next_residual);
                        cell.window.mark(layer++,"block_end");
                    }
                    if(kind>=3 || want_raw)cell.raw_hidden=taps.finish(hidden).dense().clone();
                    hidden=qwen4_finalize_hidden(model,std::move(hidden),1,tokens);
                    if(kind>=3) {
                        cell.output=std::move(hidden);
                        if(kind==4) {
                            cell.logits=qwen4_logits_from_hidden(model, cell.output);
                            if(verify) {
                                auto rows=tyloi::ops::reshape(Tensor(cell.logits),{tokens,-1});
                                const std::array<Tensor,2> packet{
                                    cell.ids.narrow(1,1,tokens-1).reshape({tokens-1}),
                                    tyloi::ops::reshape(tyloi::ops::sample_greedy(tyloi::ops::contiguous(rows)),{tokens})};
                                cell.verification=tyloi::ops::cat(packet,0);
                            } else cell.window.sample(cell.logits,cell.greedy_host,cell.compact_host,tokens);
                        }
                    }
                    else if(kind==2)cell.output=qwen4_next_token(model,qwen4_last_hidden(std::move(hidden)));
                    else if(kind==1)cell.output=model.logits(qwen4_last_hidden(std::move(hidden))).dense();
                    else cell.output=qwen4_logits_from_hidden(model, std::move(hidden));
                    cell.window.mark(-1,"window_end");
                };
                auto recording = record_forward(cell.window, cell.output, forward, restore, [&] {
                    cell.raw_hidden = {};
                    cell.logits = {};
                    cell.verification = {};
                    for (auto& checkpoint : cell.checkpoints) checkpoint.record = {};
                }, [&] { states.clear(); });
                while (auto step = recording.next()) if (step.graph) co_yield *step.graph;
                cell.window.retain_result(cell.output);
                cell.window.retain_result(cell.raw_hidden);
                cell.window.retain_result(cell.logits);
                cell.window.retain_result(cell.verification);
                cell.window.retain(graph.storage(), observed());
                if (confirmed) {
                    std::vector<RecordedGdnReplayBatch::Layer> records;
                    for (std::size_t i = 0; i < cell.checkpoints.size(); ++i) {
                        const auto& checkpoint = cell.checkpoints[i];
                        if (!checkpoint.records_gdn) continue;
                        auto& gdn = request.layers[i]->gdn;
                        const auto& record = checkpoint.record;
                        records.push_back({record.qkv.dense(), record.updates.dense(), gdn.conv.dense(),
                            gdn.conv.dense(), gdn.recurrent.dense(), record.key_heads, record.transposed, record.tiled_heads});
                    }
                    if (!records.empty()) {
                        auto plan = RecordedGdnReplayBatch::plan(std::move(records), replay_workspace);
                        if (!plan) throw std::logic_error("GDN verification records do not match recurrent state");
                        states.clear();
                        co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, plan->growth(), true};
                        cell.replay = RecordedGdnReplayBatch::materialize(std::move(*plan), replay_workspace);
                    }
                }
                ++request.decode_graph_captures;
                std::cerr<<"runtime_qwen4_graph_capture role=target rows="<<tokens<<" kind="<<kind
                    <<" confirmed="<<confirmed<<" qsa_pending_device="<<graph.pending_kind()
                    <<" segments="<<cell.window.segments()<<" count="<<request.decode_graph_captures
                    <<" ms="<<cell.window.capture_ms()<<'\n';
            }
            if (!startup_warmup) graph.activate_ram_cache(options.replay_growth);
            if (install) {
                std::vector<std::pair<Device, std::size_t>> pending;
                if (!startup_warmup && tokens == 1 && result_kind != 2 &&
                        options.readout != tyloi::models::DecodeOptions::Readout::verification)
                    add_growth(pending, model.device, std::size_t(model.info().vocab_size), sizeof(float) * 8);
                co_yield tyloi::GraphRequest{tyloi::GraphPhase::installed, nullptr, std::move(pending)};
            }
            cell.window.run();cell.used_kinds|=1u<<result_kind;
            if(confirmed) {
                // Captured copies save the confirmed prefix. Bind their owned
                // storage only after replay, so generic commit/rollback keeps
                // exactly the same transaction lifecycle as eager execution.
                std::size_t ple_index=0,layer=0;
                for(const auto& block:model.layers) {
                    auto& b=*block;
                    const auto& checkpoint=cell.checkpoints[layer];
                    auto& layer_state=*request.layers[layer++];
                    const auto position=request.cache_pos+confirmed;
                    if(b.gdn && !checkpoint.records_gdn)b.gdn->bind_graph_checkpoint(layer_state.gdn,checkpoint.gdn_conv,checkpoint.gdn_state,position);
                    if(b.ple)b.ple->bind_graph_checkpoint(layer_state.ple,checkpoint.ple_conv,cell.ple[ple_index++]->prefix_context,position);
                }
                pending_replay = cell.replay.get();
                request.speculative_start=request.cache_pos;request.speculative_confirmed=confirmed;
                request.speculative_prefix_retention=true;
            }
            for(std::size_t i=0;i<model.layers.size();++i)
                if(model.layers[i]->qsa)model.layers[i]->qsa->advance_graph(*request.layers[i]->qsa,tokens);
            request.cache_pos+=tokens;
            request.positions=append_decode_positions(request.positions ? request.positions.dense() : DenseTensor{},cell.positions,position_storage,
                model.max_position_embeddings());request.batch=1;
            // MTP can retain history until a later probe. Each step must own its
            // raw residual rather than alias the next replay's capture buffer.
            if(want_raw)result.raw=cell.raw_hidden.clone();
            if(kind==4 && tokens>1 && !verify && options.compact_sampling && cell.logits.size(-1)>=64)
                result.compact=cell.compact_host;
            if(want_logits) {
                result.logits=cell.logits.clone();
                if(verify)result.ids=cell.verification;
                else {
                    const auto* first=cell.greedy_host.data_ptr<int64_t>();
                    tyloi::engine::mtp::assign_tokens(result.tokens, {first, std::size_t(tokens)}, model.config.vocab);
                }
            }
            if(tokens==1 && result_kind==1)result.logits=cell.logits.reshape({1,-1});
            else if(tokens==1 && result_kind==2)result.ids=cell.greedy_host;
            else result.hidden=cell.output;
            co_yield std::move(result);
        } catch(...) {failed=true;throw;}
    }
};
tyloi::StepSequence<tyloi::models::Decoded> qwen4::Model::decode(
        tyloi::models::Input input, tyloi::models::State& value,
        const tyloi::models::ForwardOptions&, const tyloi::models::DecodeOptions& options) const {
    auto& state=dynamic_cast<qwen4::State&>(value);
    if (!state.belongs_to(*this)) throw std::invalid_argument("Qwen4 state belongs to a different model");
    if (!options.enabled || !streamed_decode_graphs() || !input.ids || input.embeddings ||
        input.positions || input.lengths || input.cache_positions || input.image_mask || input.suffix ||
        state.speculative_start>=0) co_return;
    auto ids=input.ids.dense();
    if(ids.dim()==1) { ids=ids.unsqueeze(0); input.ids=ids; }
    const auto kind=options.projection;
    const bool hidden=kind==tyloi::models::DecodeOptions::Projection::hidden ||
                      kind==tyloi::models::DecodeOptions::Projection::hidden_only;
    auto* graph = dynamic_cast<Qwen4DecodeGraph*>(state.graph_registry.get());
    if(state.cache_pos==0 && (!hidden || !graph || !graph->reusable())) co_return;
    if(ids.dim()!=2 || ids.size(0)!=1 || ids.size(1)<1 || ids.size(1)>8 ||
        (state.cache_pos!=0 && state.positions.dim()!=1) || input.confirmed<0 ||
        (input.confirmed && input.confirmed>=ids.size(1))) co_return;
    for (const auto& block : layers) {
        if (block->device != device || (block->ple && !block->ple->graph_supported())) co_return;
        if (!expert_graph_requirements(block->ffn, device, ids.size(1))) co_return;
    }
    if (!(state.cache_pos+ids.size(1)<=max_position_embeddings()))
        throw std::runtime_error("MFQ window exceeds context");
    std::vector<std::pair<const tyloi::ops::Qsa*,tyloi::ops::Qsa::State*>> qsa;
    for(std::size_t i=0;i<layers.size();++i)
        if(auto* attention=layers[i]->qsa.get())qsa.emplace_back(attention,state.layers[i]->qsa.get());
    tyloi::ops::Qsa::Graph attention({{std::move(qsa),state.cache_pos,max_position_embeddings(),options.reserve_until,
        1,options.maximum_verification_width}},false);
    if(!attention.eligible(true))co_return;
    if(!state.graph_registry)state.graph_registry=std::make_unique<Qwen4DecodeGraph>(*this,state);
    graph = dynamic_cast<Qwen4DecodeGraph*>(state.graph_registry.get());
    if (!graph) throw std::logic_error("Qwen4 state has a different graph implementation");
    auto job=graph->run(*this,std::move(input),options,std::move(attention));
    while(auto step=job.next()) co_yield std::move(step);
}

tyloi::StepSequence<tyloi::models::Decoded> qwen4::Model::warmup(
        tyloi::models::State& value, const tyloi::models::DecodeOptions& options) const {
    auto& state=dynamic_cast<qwen4::State&>(value);
    if (!state.belongs_to(*this)) throw std::invalid_argument("Qwen4 state belongs to a different model");
    const auto* reuse=tyloi::cuda::env_lookup("TYLOINFER_QWEN4_REUSE_GRAPHS");
    state.reuse_decode_graphs=!reuse || reuse[0]!='0';
    const auto* setting=tyloi::cuda::env_lookup("TYLOINFER_QWEN4_WARMUP_GRAPHS");
    if(!state.reuse_decode_graphs || (setting && setting[0]=='0') || !options.enabled ||
        max_position_embeddings()<32 || !streamed_decode_graphs()) co_return;
    for (std::size_t i = 0; i < layers.size(); ++i) {
        const auto& block = *layers[i];
        if (block.device != device || (block.qsa && !block.qsa->graph_capacity(*state.layers[i]->qsa)) ||
            (block.ple && !block.ple->graph_supported()) ||
            !expert_graph_requirements(block.ffn, device, 1)) co_return;
    }
    struct Reset {
        qwen4::State& state;
        ~Reset() {
            if(auto* graph=dynamic_cast<Qwen4DecodeGraph*>(state.graph_registry.get())) graph->startup_warmup=false;
            try { state.reset(1); } catch (...) {}
        }
    } reset{state};
    const auto start=std::chrono::steady_clock::now();
    co_yield tyloi::GraphPhase::warmup;
    const auto tensor_options=::tyloi::TensorOptions().device(device).dtype(::tyloi::kInt64);
    auto ids = ::tyloi::cuda::tensor(std::vector<std::int64_t>{17 % metadata.vocab_size},
        tensor_options.device(::tyloi::kCPU)).to(device).reshape({1, 1});
    co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit,nullptr,state.reset_growth(1)};
    state.reset(1);
    tyloi::models::ForwardOptions forward_options;
    forward_options.primary=device.index;
    tyloi::models::Input seed;
    seed.ids = ids;
    co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, state.growth(seed, forward_options)};
    (void)forward(std::move(seed), state, forward_options);
    co_yield tyloi::StepState::advanced;
    co_yield tyloi::GraphPhase::target;
    if(!state.graph_registry)state.graph_registry=std::make_unique<Qwen4DecodeGraph>(*this,state);
    auto* graph=dynamic_cast<Qwen4DecodeGraph*>(state.graph_registry.get());
    if (!graph) throw std::logic_error("Qwen4 state has a different graph implementation");
    graph->startup_warmup=true;
    for(auto projection : {tyloi::models::DecodeOptions::Projection::greedy,
                           tyloi::models::DecodeOptions::Projection::logits}) {
        tyloi::models::Input input;
        input.ids=ids.narrow(1,0,1);
        auto policy=options;
        policy.projection=projection;
        auto job=decode(std::move(input),state,{},policy);
        while(auto step=job.next()) {
            if(step.graph || step.workspace || step.layer || !step.value) co_yield std::move(step);
        }
    }
    state.reset(1);
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_get_current_cuda_stream()));
    std::cerr<<"runtime_qwen4_graph_warmup target_captures="<<state.decode_graph_captures<<" ms="
        <<std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-start).count()<<'\n';
    co_yield tyloi::GraphPhase::settle;
}

} // namespace tyloi::models::qwen4

namespace tyloi::models::qwen4 {
using namespace ::tyloi::cuda;
struct BatchGraphBuffers {
    BatchDecodeInputs inputs;
    DenseTensor ids, logits, raw, greedy_host;
    std::vector<DenseTensor> positions, cache_positions;
    std::vector<std::vector<std::shared_ptr<RowStage>>> ple;
    std::vector<std::vector<GraphCheckpoint>> checkpoints;
    std::vector<Tensor> gdn_addresses, gdn_checkpoint_addresses;
    std::vector<std::shared_ptr<RecordedGdnReplayBatch>> gdn_replay;
    std::vector<std::vector<DenseTensor>> gdn_replay_workspace;
};

struct Qwen4BatchDecodeGraph::Impl : BatchGraphCache<BatchGraphBuffers, State, GraphCheckpoint> {
    using Cache = BatchGraphCache<BatchGraphBuffers, State, GraphCheckpoint>;
    qwen4::Model& model;
    DecodeStream stream;
    std::size_t observed_storage_count = 0;
    int64_t captures = 0, replays = 0;
    double capture_ms = 0;
    explicit Impl(qwen4::Model& owner)
        : Cache(cuda::options::layer_timings()), model(owner) {}
    std::vector<::tyloi::Tensor> storage(const std::vector<State*>& rows) const {
        std::vector<::tyloi::Tensor> owners;
        for (auto* request : rows) for (std::size_t i = 0; i < model.layers.size(); ++i) {
            auto& state = *request->layers[i];
            const auto& weights = *model.layers[i];
            for (auto* tensor : state.graph_state(weights)) owners.push_back(*tensor);
            if (weights.qsa) for (auto* tensor : weights.qsa->graph_state(*state.qsa)) owners.push_back(*tensor);
        }
        return owners;
    }
    bool matches(const DecodeWindow& target, const tyloi::ops::Qsa::Graph& attention,
            const std::vector<State*>& rows) {
        auto observed = attention.storage(observed_storage_count);
        const DenseTensor undefined;
        bool dense = true;
        const auto append = [&](const Tensor* tensor) {
            if (const auto* value = tensor->representation<DenseTensor>()) observed.push_back(value);
            else if (!tensor->defined()) observed.push_back(&undefined);
            else dense = false;
        };
        // Borrow current representations only for this synchronous check. The
        // retained snapshot still owns every Tensor; matches checks storage
        // ownership, addresses, shape and strides through its dense overload.
        // Do not keep slots across plans: request caches can be replaced in place.
        for (auto* request : rows) for (std::size_t i = 0; i < model.layers.size(); ++i) {
            auto& state = *request->layers[i];
            const auto& weights = *model.layers[i];
            if (weights.gdn) for (auto* tensor : weights.gdn->graph_state_view(state.gdn))
                if (tensor->defined()) append(tensor);
            if (weights.ple) for (auto* tensor : weights.ple->graph_state_view(state.ple))
                if (tensor->defined()) append(tensor);
            if (weights.qsa) for (auto* tensor : weights.qsa->graph_state_view(*state.qsa)) append(tensor);
        }
        if (!dense) return target.matches(attention.storage(), storage(rows));
        observed_storage_count = observed.size();
        return target.matches(observed, {});
    }
    void leave_attention_graph(State& request) {
        for (std::size_t i = 0; i < request.layers.size(); ++i) {
            const auto& weights = *model.layers[i];
            if (weights.qsa) weights.qsa->leave_graph(*request.layers[i]->qsa);
        }
    }
    void clear_current() {
        drop_windows();
        for (auto* request : requests) leave_attention_graph(*request);
        requests.clear();
    }
    void clear() {
        each_request([&](State& state) { leave_attention_graph(state); });
        drop_all();
    }
};
Qwen4BatchDecodeGraph::Qwen4BatchDecodeGraph(qwen4::Model& model)
    : graph_(std::make_unique<Impl>(model)) {}
Qwen4BatchDecodeGraph::~Qwen4BatchDecodeGraph() = default;
BatchGrowth Qwen4BatchDecodeGraph::exit_growth() const {
    BatchGrowth growth;
    const auto& model = graph_->model;
    graph_->each_request([&](State& request) {
        for (std::size_t i = 0; i < model.layers.size(); ++i)
            if (const auto& attention = model.layers[i]->qsa)
                add_growth(growth, model.layers[i]->device,
                    attention->graph_exit_growth_bytes(*request.layers[i]->qsa));
    });
    return growth;
}
bool Qwen4BatchDecodeGraph::pause(State& state) {
    if (!graph_->contains(&state) || !exit_growth().empty()) return false;
    graph_->leave_attention_graph(state);
    return true;
}
bool Qwen4BatchDecodeGraph::pause_all() {
    if (!exit_growth().empty()) return false;
    graph_->each_request([&](State& state) { graph_->leave_attention_graph(state); });
    return true;
}
bool Qwen4BatchDecodeGraph::evict_cached() { return graph_->evict_oldest(); }
void Qwen4BatchDecodeGraph::release(State& state) { graph_->forget(&state); }
bool Qwen4BatchDecodeGraph::release_verification_workspace() {
    if (graph_->shared_checkpoints.empty()) return false;
    // Ordinary and verification programs use the same stream allocation
    // pool. Retire it together so captured intermediate pages can be freed.
    graph_->drop_programs();
    return true;
}
void Qwen4BatchDecodeGraph::clear() { graph_->clear(); }
int64_t Qwen4BatchDecodeGraph::captures() const { return graph_->captures; }
double Qwen4BatchDecodeGraph::capture_ms() const { return graph_->capture_ms; }
int64_t Qwen4BatchDecodeGraph::replays() const { return graph_->replays; }
tyloi::StepSequence<Qwen4BatchDecodeGraph::Plan> Qwen4BatchDecodeGraph::plan(
        std::vector<State*> requests, bool greedy, std::vector<std::int64_t> widths, bool retain_raw,
        std::span<const std::int64_t> maximum_verification_widths) {
    const bool verification = !widths.empty();
    if (requests.empty() || (verification && widths.size() != requests.size())) co_return;
    if (!maximum_verification_widths.empty() && maximum_verification_widths.size() != requests.size())
        throw std::invalid_argument("batch graph verification bounds do not match its requests");
    if (!verification) widths.assign(requests.size(), 1);
    auto& graph = *graph_;
    graph.activate(requests);
    auto& model = graph.model;
    std::vector<tyloi::ops::Qsa::Graph::Request> rows;
    rows.reserve(requests.size());
    const auto attention_layers = std::count_if(model.layers.begin(), model.layers.end(),
        [](const auto& layer) { return bool(layer->qsa); });
    for (std::size_t index = 0; index < requests.size(); ++index) {
        auto* request = requests[index];
        tyloi::ops::Qsa::Graph::Request row;
        row.layers.reserve(attention_layers);
        row.position = request->position();
        row.maximum = model.max_position_embeddings();
        row.width = widths[index];
        if (!maximum_verification_widths.empty()) row.staging_width = maximum_verification_widths[index];
        if (row.width <= 0 || row.position < 0 || row.position > row.maximum ||
            row.width > row.maximum - row.position || (verification &&
                (request->speculative_start >= 0 || (row.width > 1 && row.position == 0))))
            co_return;
        for (std::size_t i = 0; i < model.layers.size(); ++i)
            if (model.layers[i]->qsa)
                row.layers.emplace_back(model.layers[i]->qsa.get(), request->layers[i]->qsa.get());
        rows.push_back(std::move(row));
    }
    auto attention = std::make_unique<tyloi::ops::Qsa::Graph>(std::move(rows), true);
    if (!attention->eligible(true)) co_return;
    for (auto* request : requests) {
        for (std::size_t i = 0; i < request->layers.size(); ++i) {
            const auto& weights = *model.layers[i];
            if (weights.ple && !weights.ple->graph_supported()) co_return;
        }
    }
    const auto batch = static_cast<int64_t>(requests.size());
    Plan plan;
    plan.signature.reserve(2 * requests.size() + 2);
    plan.verification = verification;
    const auto* predictor = model.predictor();
    plan.retain_raw = verification || retain_raw;
    plan.target_taps = plan.retain_raw && predictor && !predictor->target_layers().empty();
    auto stream_scope=graph.stream.enter();
    attention->admit();
    bool preferred_staging = false;
    if (auto reservation = attention->preferred_staging_reservation(preferred_staging)) {
        stream_scope.reset();
        co_yield std::move(*reservation);
        stream_scope = graph.stream.enter();
    }
    attention->select_reserved_staging(preferred_staging);
    for (const auto& row : attention->rows()) plan.signature.push_back(row.pending_kind);
    for (const auto width : widths) plan.signature.push_back(static_cast<int>(width));
    plan.tokens = BatchTokenLayout(std::move(widths));
    plan.signature.push_back(verification ? 2 : greedy ? 1 : 0);
    plan.signature.push_back(plan.target_taps);
    graph.protect(plan.signature);
    const auto* window = graph.find(plan.signature);
    bool reuse = graph.requests == requests && graph.capacities.size() == requests.size();
    if (reuse) for (int64_t row = 0; row < batch; ++row)
        reuse = reuse && requests[row]->position() + plan.tokens.width(row) <= graph.capacities[row];
    if (reuse && window)
        reuse = !attention->staging_rebind_required() && window->valid() &&
            graph.matches(*window, *attention, requests);
    if (!reuse || !window) {
        for (const auto& block : model.layers)
            if (!expert_graph_requirements(block->ffn, model.device, plan.tokens.tokens(), &plan.experts, true))
                co_return;
        stream_scope.reset();
        co_yield tyloi::GraphPhase::ready;
        stream_scope = graph.stream.enter();
    }
    if (!reuse) {
        auto growth = exit_growth();
        stream_scope.reset();
        if (!growth.empty())
            co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, std::move(growth)};
        stream_scope = graph.stream.enter();
        graph.clear_current();
        window = nullptr;
    }
    plan.rebuild = !window;
    attention->layout();
    if (plan.rebuild) {
        for (std::size_t row = 0; row < requests.size(); ++row) {
            if (!reuse) plan.capacities.push_back(attention->rows()[row].capacity);
            for (std::size_t i = 0; i < model.layers.size(); ++i)
                if (model.layers[i]->gdn)
                    add_growth(plan.growth, model.layers[i]->device,
                        model.layers[i]->gdn->request_cache_growth_bytes(requests[row]->layers[i]->gdn));
        }
    }
    for (const auto& [device, bytes] : attention->growth(&plan.pinned_growth)) add_growth(plan.growth, device, bytes);
    plan.attention = std::move(attention);
    co_yield std::move(plan);
}

void Qwen4BatchDecodeGraph::completed(Plan& plan) {
    const auto* window = graph_->find(plan.signature);
    plan.replay_generation = window && window->valid() ? window->binding_generation() : 0;
    plan.rebuild = false;
    plan.capacities.clear();
    plan.growth.clear();
    plan.pinned_growth.clear();
}
bool Qwen4BatchDecodeGraph::refresh(Plan& plan, const std::vector<State*>& requests,
        bool greedy, bool retain_raw) {
    auto& graph = *graph_;
    graph.protect(plan.signature);
    const auto* window = graph.find(plan.signature);
    if (!window || !window->valid() || !plan.replay_generation ||
        plan.replay_generation != window->binding_generation() || graph.requests != requests ||
        plan.signature.size() != requests.size() * 2 + 2 ||
        plan.signature[plan.signature.size() - 2] != (plan.verification ? 2 : greedy ? 1 : 0)) return false;
    const auto* predictor = graph.model.predictor();
    if (plan.retain_raw != (plan.verification || retain_raw)) return false;
    const bool taps = plan.retain_raw && predictor && !predictor->target_layers().empty();
    if (plan.target_taps != taps) return false;
    std::vector<std::int64_t> positions;
    positions.reserve(requests.size());
    for (std::size_t row = 0; row < requests.size(); ++row) {
        const auto* request = requests[row];
        if (request->layers.size() != graph.model.layers.size()) return false;
        if (plan.verification && (request->speculative_start >= 0 ||
                (plan.tokens.width(row) > 1 && request->position() == 0))) return false;
        positions.push_back(request->position());
        std::size_t qsa = 0;
        for (std::size_t layer = 0; layer < graph.model.layers.size(); ++layer)
            if (const auto& attention = graph.model.layers[layer]->qsa)
                if (!plan.attention->matches_layer(row, qsa++, attention.get(), request->layers[layer]->qsa.get()))
                    return false;
        if (qsa != plan.attention->layer_count(row)) return false;
    }
    auto scope = graph.stream.enter();
    if (!graph.matches(*window, *plan.attention, requests)) return false;
    return plan.attention->refresh(positions);
}

tyloi::StepSequence<Qwen4BatchDecodeGraph::Output> Qwen4BatchDecodeGraph::run(
        const std::vector<State*>& requests,
        const ::tyloi::Tensor& host_ids_handle, bool greedy, const Plan& plan, bool prepared) {
    const auto& host_ids = host_ids_handle.dense();
    auto& graph = *graph_;
    auto& model = graph.model;
    const auto batch = static_cast<int64_t>(requests.size());
    const auto& layout = plan.tokens;
    const auto confirmed_tokens = [&](std::size_t row) -> std::int64_t {
        return plan.verification && layout.width(row) > 1 ? 1 : 0;
    };
    const bool checkpoints = layout.tokens() > batch;
    const auto gdn_rows = [&](std::size_t layer) {
        std::vector<tyloi::ops::Gdn::GraphRow> rows;
        rows.reserve(requests.size());
        for (std::size_t row=0;row<requests.size();++row) {
            const auto& checkpoint=graph.checkpoints[row][layer];
            rows.push_back({&requests[row]->layers[layer]->gdn,checkpoint.gdn_conv,checkpoint.gdn_state,confirmed_tokens(row)});
        }
        return rows;
    };
    const bool requested_position_history = cuda::options::position_buffer("TYLOINFER_QWEN4_POSITION_BUFFER").value_or(true);
    if (!plan.rebuild && !plan.growth.empty())
        co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, plan.growth, false, plan.pinned_growth};
    if (!host_ids.is_cpu() || !host_ids.is_contiguous() || host_ids.scalar_type() != kInt64 ||
        host_ids.dim() != 2 || host_ids.size(0) != layout.batch() || host_ids.size(1) != layout.width())
        throw std::invalid_argument("invalid batch graph input tokens");
    const auto device = model.device;
    const auto consumer = ::tyloi::cuda::current_stream(device.index);
    auto stream_scope = graph.stream.enter();
    plan.attention->materialize();
    const bool fresh = !plan.capacities.empty();
    if (plan.rebuild) {
        std::vector<std::pair<Device, std::size_t>> pinned;
        auto fixed = batch_graph_fixed_growth(device, ::tyloi::cuda::options::layer_timings(),
            std::size_t(host_ids.numel()), plan.experts, &pinned, requested_position_history,
            requests.size() * std::ranges::count_if(model.layers, [](const auto& layer) { return bool(layer->ple); }));
        plan.attention->add_indexer_capture_growth(fixed, pinned);
        if (!plan.verification && greedy) {
            const auto bytes = std::size_t(batch) * sizeof(int64_t);
            add_growth(fixed, Device(kCPU), bytes);
            add_graph_pinned_growth(&pinned, device, bytes);
        }
        for (std::size_t i = 0; i < model.layers.size(); ++i) {
            const auto& layer = *model.layers[i];
            for (std::size_t row = 0; row < requests.size(); ++row) {
                if (layer.ple) {
                    std::size_t pinned_bytes = 0;
                    for (const auto& [target, bytes] : layer.ple->graph_stage_growth(layout.width(row), device, &pinned_bytes))
                        add_growth(fixed, target, bytes);
                    add_graph_pinned_growth(&pinned, device, pinned_bytes);
                }
                if (const auto confirmed = confirmed_tokens(row)) {
                    const GraphCheckpoint empty;
                    const auto& shared = graph.shared_checkpoints.empty() ? empty : graph.shared_checkpoints[row][i];
                    checkpoint_growth(fixed, shared, layer, *requests[row]->layers[i], layout.width(row) - confirmed,
                        layout.width(row), &pinned);
                }
            }
            if (layer.gdn && batch > 1 && ::tyloi::cuda::options::batch_attention_projections() &&
                    ::tyloi::cuda::options::gdn_independent_batch()) {
                add_growth(fixed, device, std::size_t(batch) * sizeof(int64_t), 3);
                add_growth(fixed, Device(kCPU), std::size_t(batch) * sizeof(int64_t), 3);
            }
            if (checkpoints && layer.gdn && batch>1 && layout.axis()==0 &&
                    ::tyloi::cuda::options::batch_attention_projections()) {
                const auto bytes=std::size_t(batch)*std::size_t(2+2*(layout.width(0)-1))*sizeof(int64_t);
                add_growth(fixed,device,bytes);
                add_growth(fixed,Device(kCPU),bytes);
            }
        }
        stream_scope.reset();
        co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, std::move(fixed), false, std::move(pinned)};
        stream_scope = graph.stream.enter();
    }
    graph.select(plan.signature, plan.rebuild);
    if (plan.rebuild)
        graph.window->set_profile_geometry(plan.verification ? "batch_verify" : "batch_decode",
            static_cast<int>(layout.tokens()));
    if (fresh) {
        graph.requests = requests;
        graph.capacities = plan.capacities;
        graph.position_storage.resize(batch);
    }
    if (plan.rebuild) {
        // A session restore can replace layer storage without changing the request slot.
        for (auto* state : requests)
            for (std::size_t i = 0; i < state->layers.size(); ++i)
                if (const auto& gdn = model.layers[i]->gdn)
                    gdn->initialize_request_cache(state->layers[i]->gdn);
        std::vector<::tyloi::ops::Gdn::IndependentRows> layers(model.layers.size());
        if (batch > 1 && ::tyloi::cuda::options::batch_attention_projections() && ::tyloi::cuda::options::gdn_independent_batch()) {
            for (std::size_t i = 0; i < model.layers.size(); ++i)
                if (const auto& gdn = model.layers[i]->gdn)
                    for (auto* request : requests) layers[i].emplace_back(gdn.get(), &request->layers[i]->gdn);
        }
        graph.gdn_addresses = ::tyloi::ops::Gdn::prepare_independent_layers(layers);
        graph.inputs.allocate(*graph.window, device, layout.tokens(), requested_position_history);
        if (!plan.verification && greedy)
            graph.greedy_host = graph.window->buffer({batch, 1},
                TensorOptions().device(kCPU).dtype(kInt64).pinned_memory(true)).dense();
        const auto& packet = graph.inputs.tensor().dense();
        graph.ids = packet.select(0, 0).reshape(host_ids.sizes());
        graph.ple.resize(batch);
        if (checkpoints) {
            graph.checkpoints.resize(batch);
            graph.gdn_replay.resize(batch);
            graph.gdn_replay_workspace.resize(batch);
            graph.gdn_checkpoint_addresses.resize(model.layers.size());
            if (graph.shared_checkpoints.empty())
                graph.shared_checkpoints.resize(batch, std::vector<GraphCheckpoint>(model.layers.size()));
        }
        std::int64_t offset = 0;
        for (int64_t row = 0; row < batch; ++row) {
            auto& state = *requests[row];
            const auto width = layout.width(row);
            const auto confirmed = confirmed_tokens(row);
            graph.positions.push_back(packet.select(0, 1).narrow(0, offset, width));
            graph.cache_positions.push_back(packet.select(0, 2).narrow(0, offset, width));
            offset += width;
            graph.ple[row].resize(state.layers.size());
            if (confirmed) graph.checkpoints[row].resize(state.layers.size());
            for (std::size_t i = 0; i < state.layers.size(); ++i) {
                const auto& weights = *model.layers[i];
                auto& layer = *state.layers[i];
                if (weights.ple) graph.ple[row][i] = graph_row_stage(*graph.window,
                    weights.ple->graph_stage(layer.ple, width, device));
                if (confirmed) graph.checkpoints[row][i] = retain_graph_checkpoint(
                    graph.shared_checkpoints[row][i], weights, layer, width - confirmed, width);
            }
        }
        if (checkpoints && batch>1 && layout.axis()==0 && ::tyloi::cuda::options::batch_attention_projections())
            for (std::size_t layer=0;layer<model.layers.size();++layer)
                if (const auto& gdn=model.layers[layer]->gdn; gdn &&
                        !std::ranges::all_of(graph.checkpoints,[&](const auto& row){return row[layer].records_gdn;}))
                    graph.gdn_checkpoint_addresses[layer]=gdn->prepare_graph_addresses(gdn_rows(layer),layout.width(0));
        if (!prepared) graph.window->prepare_pool();
    }
    std::vector<::tyloi::DenseTensor> host_rows;
    host_rows.reserve(requests.size());
    for (int64_t row = 0; row < batch; ++row) {
        host_rows.push_back(layout.row(host_ids, row));
        model.prefetch_token_rows(*requests[row], host_rows.back());
    }
    struct PleReplay {
        qwen4::Ple* weights;
        qwen4::Ple::State* state;
        qwen4::NgramEmbedding::Context next;
        std::vector<qwen4::NgramEmbedding::Context> prefix;
        const GraphCheckpoint* checkpoint;
        std::int64_t position;
    };
    std::vector<PleReplay> next_ple_contexts;
    std::vector<DenseTensor> next_positions;
    const bool position_history = graph.inputs.writes_position_history();
    if (position_history) next_positions.reserve(requests.size());
    std::int64_t packet_index = 0;
    for (int64_t row = 0; row < batch; ++row) {
        auto& state = *requests[row];
        const auto width = layout.width(row);
        const auto confirmed = confirmed_tokens(row);
        const auto* ids = host_rows[row].data_ptr<std::int64_t>();
        const auto first = packet_index;
        for (std::int64_t i = 0; i < width; ++i) {
            const auto cache_position = state.cache_pos + i;
            graph.inputs.set(packet_index++, ids[i], cache_position + state.decode_position_delta, cache_position);
        }
        plan.attention->prepare(row, state.positions);
        if (position_history)
            next_positions.push_back(graph.inputs.append_positions(first,
                state.positions ? state.positions.dense() : DenseTensor{}, graph.positions[row],
                graph.position_storage[row], model.max_position_embeddings()));
        for (std::size_t i = 0; i < state.layers.size(); ++i) {
            const auto& weights = *model.layers[i];
            auto& layer = *state.layers[i];
            if (weights.ple) {
                auto context = weights.ple->stage_graph(layer.ple, host_rows[row], *graph.ple[row][i]);
                PleReplay update{weights.ple.get(), &layer.ple, std::move(context), {},
                    confirmed ? &graph.checkpoints[row][i] : nullptr, state.cache_pos + confirmed};
                if (confirmed) for (int64_t prefix = confirmed; prefix < width; ++prefix)
                    update.prefix.push_back(weights.ple->graph_prefix_context(layer.ple, host_rows[row], prefix));
                next_ple_contexts.push_back(std::move(update));
            }
        }
    }
    graph.inputs.upload();
    if (!graph.window->valid()) {
        GraphStateSnapshots recurrent;
        for (std::size_t row=0;row<requests.size();++row) for (std::size_t i = 0; i < model.layers.size(); ++i) {
            auto& layer=*requests[row]->layers[i];
            for (auto* tensor : layer.graph_state(*model.layers[i])) {
                if (confirmed_tokens(row) && graph.checkpoints[row][i].records_gdn &&
                        (tensor==&layer.gdn.conv || tensor==&layer.gdn.recurrent)) continue;
                recurrent.add(*tensor);
            }
        }
        if (!recurrent.empty()) {
            stream_scope.reset();
            co_yield recurrent.request();
            stream_scope = graph.stream.enter();
        }
        recurrent.save();
        const auto* draft = model.predictor();
        std::vector<std::int64_t> sizes_key(plan.signature.begin(), plan.signature.end());
        sizes_key.insert(sizes_key.end(), graph.capacities.begin(), graph.capacities.end());
        const auto restore = [&] { recurrent.restore(); };
        const auto forward = [&] {
            graph.window->mark(-1,"window_begin");
            auto hidden = model.repeat_hidden(model.embed_tokens(graph.ids),model.metadata.hc_mult).dense();
            models::TargetTaps taps(plan.target_taps ? draft->target_layers() : std::span<const std::int64_t>{},
                1, model.device);
            std::optional<tyloi::ops::Residual::Result> pending_residual;
            const auto chain_setting=::tyloi::cuda::options::gr_chain_ffn_post();
            const bool chain_post=(!chain_setting || *chain_setting) && batch<=8;
            for (std::size_t i = 0; i < model.layers.size(); ++i) {
                graph.window->mark(static_cast<int>(i),"block_begin");
                const auto& block = *model.layers[i];
                graph.window->set_profile_layer_kind(static_cast<int>(i),block.gdn?"gdn":"qsa");
                if (block.ple) {
                    graph.window->mark(static_cast<int>(i),"ple_begin");
                    std::vector<common::Ple::GraphRow> lanes;
                    for (int64_t row = 0; row < batch; ++row) {
                        const auto width = layout.width(row);
                        const auto confirmed = confirmed_tokens(row);
                        auto x = layout.row(hidden, row);
                        auto& layer = *requests[row]->layers[i];
                        graph.ple[row][i]->decode();
                        auto rows = graph.ple[row][i]->output().dense().reshape({1, width, model.hidden_size()});
                        auto ids = layout.row(graph.ids, row);
                        lanes.push_back({&layer.ple, x, ids, rows, confirmed,
                            confirmed ? &graph.checkpoints[row][i].ple_conv : nullptr});
                    }
                    hidden = hidden + block.ple->forward_graph_rows(hidden, lanes, layout.axis()).dense();
                    graph.window->mark(static_cast<int>(i),"ple_end");
                }
                auto mix = pending_residual
                    ? block.attention_gr.pre_after(hidden,pending_residual->residual,pending_residual->gate,tyloi::ops::ResidualRole::attention)
                    : block.attention_gr.pre(hidden,tyloi::ops::ResidualRole::attention);
                taps.capture(std::int64_t(i)-1,mix.mixed);
                graph.window->mark(static_cast<int>(i),"attention_core_begin");
                const bool project_batch = batch > 1 && ::tyloi::cuda::options::batch_attention_projections();
                const bool project_gdn = project_batch && block.gdn &&
                    (!checkpoints || ::tyloi::cuda::options::gdn_batch_projection().value_or(true));
                const auto projections = project_gdn ? block.gdn->project_inputs(mix.mixed) : std::vector<Tensor>{};
                std::vector<::tyloi::DenseTensor> attended;
                DenseTensor attention;
                if(project_batch && block.qsa) {
                    std::vector<tyloi::ops::Qsa::GraphRow> rows;
                    rows.reserve(requests.size());
                    for (std::size_t row = 0; row < requests.size(); ++row)
                        rows.push_back({requests[row]->layers[i]->qsa.get(),graph.positions[row],graph.cache_positions[row]});
                    attention=block.qsa->forward_independent_graph(mix.mixed,rows).dense();
                } else if (project_gdn && !checkpoints && graph.gdn_addresses[i].defined())
                    attention=block.gdn->forward_independent_batch(requests[0]->layers[i]->gdn,mix.mixed,projections,graph.gdn_addresses[i]).dense();
                else if (project_gdn && checkpoints && layout.axis()==0 && graph.gdn_addresses[i].defined() &&
                        std::ranges::all_of(graph.checkpoints,[&](const auto& row){return row[i].records_gdn;})) {
                    std::vector<::tyloi::ops::Gdn::State*> states;
                    std::vector<::tyloi::ops::Gdn::VerificationRecord> records(requests.size());
                    for (auto* request : requests) states.push_back(&request->layers[i]->gdn);
                    attention=block.gdn->verify_readonly_batch(states,mix.mixed,records,projections,graph.gdn_addresses[i],true).dense();
                    for (std::size_t row=0;row<requests.size();++row) graph.checkpoints[row][i].record=std::move(records[row]);
                }
                else if (project_gdn && checkpoints && graph.gdn_checkpoint_addresses[i].defined())
                    attention=block.gdn->forward_graph_batch(gdn_rows(i),mix.mixed,projections,graph.gdn_checkpoint_addresses[i],true).dense();
                const bool gdn_projected = project_batch && block.gdn && attention.defined();
                if(!attention.defined())for (int64_t row = 0; row < batch; ++row) {
                    const auto confirmed = confirmed_tokens(row);
                    auto& layer = *requests[row]->layers[i];
                    auto attention_input = layout.row(mix.mixed.dense(), row);
                    std::vector<::tyloi::Tensor> projected;
                    for (const auto& value : projections) projected.push_back(layout.row(value.dense(), row));
                    if (block.gdn && confirmed) {
                        auto& checkpoint = graph.checkpoints[row][i];
                        attended.push_back(checkpoint.records_gdn
                            ? block.gdn->verify_readonly(layer.gdn,attention_input,checkpoint.record,projected,!project_batch).dense()
                            : block.gdn->forward_graph(layer.gdn, attention_input, confirmed,
                                checkpoint.gdn_conv, checkpoint.gdn_state, projected, !project_batch).dense());
                    } else {
                        auto output = block.gdn
                            ? block.gdn->forward_chunk(layer.gdn, attention_input, true, std::move(projected), !project_batch)
                            : block.qsa->forward_graph(*layer.qsa, attention_input, graph.positions[row],
                                graph.cache_positions[row], std::move(projected), !project_batch);
                        attended.push_back(output.dense());
                    }
                }
                if(!attention.defined())attention=join_request_outputs(attended, layout.axis());
                if (project_batch && !gdn_projected)
                    attention=(block.gdn ? block.gdn->project_output(attention)
                    : block.qsa->project_output(attention)).dense();
                graph.window->mark(static_cast<int>(i),"attention_core_end");
                auto ffn_mix = block.ffn_gr.pre_after(std::move(attention),mix.residual,mix.gate,tyloi::ops::ResidualRole::ffn);
                graph.window->mark(static_cast<int>(i),"ffn_pre_end");
                auto ffn_output=tyloi::models::qwen4::feed_forward(block,ffn_mix.mixed).dense();
                bool defer=false;
                if(chain_post && i+1<model.layers.size() && !taps.contains(i)) {
                    const auto& next=*model.layers[i+1];
                    defer=!next.ple && next.attention_gr.can_chain(ffn_mix.residual);
                }
                if(defer){hidden=std::move(ffn_output);pending_residual=std::move(ffn_mix);}
                else {hidden=block.ffn_gr.post(ffn_output,ffn_mix.residual,ffn_mix.gate).dense();pending_residual.reset();}
                graph.window->mark(static_cast<int>(i),"block_end");
            }
            if (plan.verification || draft) graph.raw = taps.finish(hidden).dense();
            auto finalized = qwen4_finalize_hidden(model, std::move(hidden), layout.batch(), layout.width());
            if (plan.verification)
                graph.logits = qwen4_logits_from_hidden(model, std::move(finalized)).reshape({layout.batch(), layout.width(), -1});
            else
                graph.logits = greedy ? qwen4_next_token(model, qwen4_last_hidden(std::move(finalized))).reshape({batch, 1})
                    : qwen4_logits_from_hidden(model, std::move(finalized)).reshape({batch, -1});
            if (graph.greedy_host.defined())
                graph.window->publish_readout(graph.logits, graph.greedy_host);
            graph.window->mark(-1,"window_end");
        };
        try {
            auto recording = record_batch_forward(*graph.window, graph.stream, stream_scope, graph.logits,
                forward, restore, sizes_key, [&] {
                    graph.raw = {};
                    for (auto& row : graph.checkpoints) for (auto& checkpoint : row) checkpoint.record={};
                }, [&] { recurrent.clear(); }, plan.experts.peak_images);
            while (auto step = recording.next()) if (step.graph) co_yield *step.graph;
            for (const auto& addresses : graph.gdn_addresses) graph.window->retain_result(addresses);
            graph.window->retain_result(graph.logits);
            if (graph.raw.defined()) graph.window->retain_result(graph.raw);
            graph.window->retain(plan.attention->storage(), graph.storage(requests));
            if (checkpoints) for (std::size_t row=0;row<requests.size();++row) {
                std::vector<RecordedGdnReplayBatch::Layer> records;
                for (std::size_t i=0;i<graph.checkpoints[row].size();++i) {
                    const auto& checkpoint=graph.checkpoints[row][i];
                    if (!checkpoint.records_gdn) continue;
                    auto& state=requests[row]->layers[i]->gdn;
                    const auto& record=checkpoint.record;
                    records.push_back({record.qkv.dense(),record.updates.dense(),state.conv.dense(),
                        state.conv.dense(),state.recurrent.dense(),record.key_heads,record.transposed,record.tiled_heads});
                }
                if (!records.empty()) {
                    auto replay=RecordedGdnReplayBatch::plan(std::move(records),graph.gdn_replay_workspace[row]);
                    if (!replay) throw std::logic_error("batch GDN verification records do not match recurrent state");
                    stream_scope.reset();
                    co_yield GraphRequest{GraphPhase::admit,nullptr,replay->growth(),true};
                    stream_scope=graph.stream.enter();
                    graph.gdn_replay[row]=RecordedGdnReplayBatch::materialize(std::move(*replay),graph.gdn_replay_workspace[row]);
                }
            }
        }
        catch(const std::exception& error) {
            const std::string message=error.what();
            if(!dynamic_cast<const ResourceExhausted*>(&error) &&
               !message.starts_with("CUDA process VRAM limit exceeded:") &&
               !message.starts_with("CUDA VRAM limit exceeded:") &&
               !message.starts_with("CUDA allocation failed:") &&
               !message.starts_with("CUDA pinned allocation failed:"))throw;
            // Capture has not accepted a token. Retire its consumers before
            // restoring state, then let admission reject only the newest row.
            graph.clear();
            (void)cudaGetLastError();
            restore();
            throw;
        }
        ++graph.captures;
        graph.capture_ms += graph.window->capture_ms();
        if (cuda::options::layer_timings())
            std::cerr << "runtime_batch_graph_capture rows=" << requests.size()
                << " count=" << graph.captures << " ms=" << graph.window->capture_ms() << '\n';
    }
    if (plan.rebuild) {
        std::vector<std::pair<Device, std::size_t>> pending;
        if (!plan.verification && !greedy) add_growth(pending, device, graph.logits.nbytes(), 8);
        plan.attention->activate_ram_cache(pending.empty() ? 0 : pending.front().second);
        stream_scope.reset();
        co_yield tyloi::GraphRequest{tyloi::GraphPhase::installed, nullptr, std::move(pending)};
        stream_scope = graph.stream.enter();
    }
    graph.window->run();
    for (auto& update : next_ple_contexts) {
        update.weights->restore_graph_context(*update.state, std::move(update.next));
        if (update.checkpoint) update.weights->bind_graph_checkpoint(*update.state,
            update.checkpoint->ple_conv, std::move(update.prefix), update.position);
    }
    ++graph.replays;
    bool pending_device_work = plan.attention->advance() || !position_history;
    for (std::size_t row=0;row<requests.size();++row) {
        auto& state = *requests[row];
        const auto width = layout.width(row);
        const auto confirmed = confirmed_tokens(row);
        std::shared_ptr<::tyloi::ops::Gdn::VerificationCommit> recurrent_commit;
        if (confirmed && graph.gdn_replay[row])
            recurrent_commit=std::make_shared<RecordedGdnCommit>(graph.gdn_replay[row]);
        if (confirmed) {
            state.speculative_start = state.cache_pos;
            state.speculative_confirmed = confirmed;
            state.speculative_prefix_retention = true;
        }
        for (std::size_t i = 0; i < state.layers.size(); ++i) {
            const auto& weights = *model.layers[i];
            auto& layer = *state.layers[i];
            if (confirmed && weights.gdn) {
                const auto& checkpoint = graph.checkpoints[row][i];
                if (checkpoint.records_gdn)
                    weights.gdn->bind_verification_commit(layer.gdn,recurrent_commit,state.cache_pos,width);
                else weights.gdn->bind_graph_checkpoint(layer.gdn, checkpoint.gdn_conv,
                    checkpoint.gdn_state, state.cache_pos + confirmed);
            }
        }
        state.positions = position_history ? std::move(next_positions[row]) :
            append_decode_positions(state.positions ? state.positions.dense() : DenseTensor{},
                graph.positions[row], graph.position_storage[row], model.max_position_embeddings());
        state.cache_pos += width;
    }
    if (pending_device_work) graph.stream.publish_to(consumer);
    else if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
        static std::atomic_flag reported{};
        if (!reported.test_and_set(std::memory_order_relaxed))
            std::fprintf(stderr, "runtime_batch_graph_handoff reuse_completed=1\n");
    }
    stream_scope.reset();
    // Keep the owning tensors in a named object across coroutine suspension.
    // GCC can mismanage aggregate temporaries passed directly to co_yield.
    Output output{graph.greedy_host.defined() ? graph.greedy_host : graph.logits, graph.raw, plan.retain_raw};
    co_yield std::move(output);
}

namespace {
using VerificationBatch = models::PlannedVerificationBatch<Batch>;
class CudaBatch final : public VerificationBatch {
    using GraphPlan = models::ReplayPlan<Qwen4BatchDecodeGraph::Plan>;
public:
    CudaBatch(Model& model, const BatchConfig& config)
        : VerificationBatch(model, config, cuda::options::batch_attention_projections()) {
        if (config.graph) graph_ = std::make_unique<Qwen4BatchDecodeGraph>(model);
    }
    void release(BatchState& request) override {
        verification_plan_.reset();
        if (auto* state = dynamic_cast<State*>(request.target()); state && graph_) graph_->release(*state);
    }
    bool pause_decode(BatchState& request) override {
        auto* state = dynamic_cast<State*>(request.target());
        return state && graph_ && graph_->pause(*state);
    }
    Tensor decode(std::span<const BatchRow> rows, Tensor ids, const Tensor& host_ids) override {
        auto policy = cuda::Executor::current_ffn();
        policy.batch_serial = active(rows).size() > 8;
        auto scope = cuda::Executor::current().enter(policy);
        return Batch::decode(rows, std::move(ids), host_ids);
    }
    void prefetch_decode_rows(std::span<const BatchRow> rows) override {
        if (!graph_ || model_.config.ple_layers.empty()) return;
        for (const auto& row : rows) if (row.eligible) {
            auto* state = dynamic_cast<State*>(row.state->target());
            if (!state || !state->belongs_to(model_)) continue;
            const std::array<std::int64_t, 1> token{row.token};
            const auto ids = ::tyloi::ops::reshape(::tyloi::ops::tensor(token, Device(kCPU)), {1, 1});
            const auto count = model_.prefetch_token_rows(*state, ids, true);
            if (count && cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
                static std::atomic<bool> reported{};
                if (!reported.exchange(true))
                    std::fprintf(stderr, "runtime_row_prefetch grouped_reads=%zu before_routed_admission=1\n", count);
            }
        }
    }
    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow> rows, bool greedy) override {
        if (!graph_) co_return;
        const bool retain_raw = std::ranges::any_of(rows,
            [](const auto& row) { return row.eligible && row.raw_output; });
        std::vector<std::int64_t> maximum_verification_widths;
        if (std::ranges::any_of(rows, [](const auto& row) { return row.eligible && row.maximum_verification_width > 1; })) {
            maximum_verification_widths.reserve(rows.size());
            for (const auto& row : rows) if (row.eligible)
                maximum_verification_widths.push_back(row.maximum_verification_width);
        }
        auto job = graph_->plan(active(rows), greedy, {}, retain_raw, maximum_verification_widths);
        std::optional<Qwen4BatchDecodeGraph::Plan> layout;
        while (auto step = job.next()) {
            if (step.graph) co_yield *step.graph;
            else if (step.value) layout = std::move(*step.value);
            else co_yield step.state;
        }
        if (!layout) co_return;
        auto plan = std::make_unique<GraphPlan>();
        plan->growth = layout->growth;
        plan->pinned_growth = layout->pinned_growth;
        plan->rebuild = layout->rebuild;
        plan->restores_routed_on_install = layout->rebuild && !layout->verification;
        plan->layout = std::move(*layout);
        plan->refresh_layout = [this](auto& layout, std::span<const BatchRow> rows, bool greedy) {
            const bool retain_raw = std::ranges::any_of(rows,
                [](const auto& row) { return row.eligible && row.raw_output; });
            return graph_ && graph_->refresh(layout, active(rows), greedy, retain_raw);
        };
        plan->complete_layout = [this](auto& layout) { if (graph_) graph_->completed(layout); };
        co_yield std::unique_ptr<Plan>(std::move(plan));
    }
    StepSequence<std::optional<Tensor>> capture(std::span<const BatchRow> rows,
            const Tensor& host_ids, bool greedy, const Plan& plan) override {
        const auto& layout = static_cast<const GraphPlan&>(plan).layout;
        bool prepared = false;
        if (layout.rebuild) co_yield GraphRequest{GraphPhase::prepare, &prepared};
        auto requests = active(rows);
        std::optional<Tensor> result;
        auto job = graph_->run(requests, host_ids, greedy, layout, prepared);
        for (;;) {
            StepResult<Qwen4BatchDecodeGraph::Output> step;
            {
                auto policy = cuda::Executor::current_ffn();
                policy.batch_serial = requests.size() > 8;
                auto scope = cuda::Executor::current().enter(policy);
                step = job.next();
            }
            if (!step) break;
            if (step.graph) co_yield *step.graph;
            else if (step.value) {
                std::int64_t index = 0;
                for (const auto& row : rows) if (row.eligible) {
                    if (row.raw_output) *row.raw_output = layout.tokens.row(step.value->raw.dense(), index);
                    ++index;
                }
                result = std::move(step.value->logits);
            }
            else co_yield step.state;
        }
        co_yield std::move(result);
    }
    StepSequence<std::vector<Decoded>> verify(std::vector<BatchState*> batch, std::vector<Tensor> ids,
            std::span<const VerificationRow> verification) override {
        std::vector<State*> requests;
        Qwen4BatchDecodeGraph::Plan* layout = nullptr;
        if (graph_ && !ids.empty() && batch.size() == ids.size() && verification.size() == ids.size() &&
                std::ranges::all_of(ids, [](const auto& row) { return row.dim() == 2 && row.size(0) == 1 && row.size(1) > 0; })) {
            for (auto* row : batch) {
                auto* request = dynamic_cast<State*>(row->target());
                if (!request || !request->belongs_to(model_))
                    throw std::logic_error("Qwen4 verification state belongs to a different model");
                requests.push_back(request);
            }
            std::vector<std::int64_t> widths, maximum_verification_widths;
            widths.reserve(ids.size());
            maximum_verification_widths.reserve(ids.size());
            for (const auto& row : ids) widths.push_back(row.size(1));
            for (const auto& row : verification) maximum_verification_widths.push_back(row.maximum_verification_width);
            layout = verification_plan_.reuse(requests, widths, maximum_verification_widths,
                [&](auto& value) { return graph_->refresh(value, requests, false, true); });
            if (layout) ++verification_plan_reuses_;
            else {
                auto planner = graph_->plan(requests, false, widths, false, maximum_verification_widths);
                while (auto step = planner.next()) {
                    if (step.graph) co_yield *step.graph;
                    else if (step.value) layout = verification_plan_.replace(std::move(*step.value),
                        requests, widths, maximum_verification_widths);
                    else co_yield step.state;
                }
            }
        }
        if (!layout) {
            auto growth = graph_exit_growth();
            if (!growth.empty()) co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
            clear();
            auto fallback = verify_fallback(std::move(batch), std::move(ids), verification);
            while (auto step = fallback.next()) co_yield std::move(step);
            co_return;
        }
        bool prepared = false;
        if (layout->rebuild) {
            co_yield GraphRequest{GraphPhase::admit, nullptr, layout->growth, false, layout->pinned_growth};
            co_yield GraphRequest{GraphPhase::prepare, &prepared};
        }
        auto host = ::tyloi::ops::cat(ids, layout->tokens.axis());
        auto job = graph_->run(requests, host, false, *layout, prepared);
        for (;;) {
            StepResult<Qwen4BatchDecodeGraph::Output> step;
            {
                auto policy = cuda::Executor::current_ffn();
                policy.batch_serial = layout->tokens.tokens() > cuda::options::continuous_ffn_tile();
                auto scope = cuda::Executor::current().enter(policy);
                step = job.next();
            }
            if (!step) break;
            if (step.graph) co_yield *step.graph;
            else if (step.value) {
                std::vector<Decoded> outputs(requests.size());
                for (std::size_t i = 0; i < outputs.size(); ++i) {
                    outputs[i].logits = layout->tokens.row(step.value->logits.dense(), i);
                    outputs[i].raw = layout->tokens.row(step.value->raw.dense(), i);
                    outputs[i].initialized = layout->rebuild;
                }
                ++verification_replays_;
                verification_tokens_ += layout->tokens.tokens();
                ragged_verification_replays_ += layout->tokens.packed();
                verification_plan_.completed([&](auto& value) { graph_->completed(value); });
                co_yield std::move(outputs);
            } else co_yield step.state;
        }
    }
    BatchGrowth graph_exit_growth() const override {
        return graph_ ? graph_->exit_growth() : BatchGrowth{};
    }
    bool release_verification_workspace() override {
        return graph_ && graph_->release_verification_workspace();
    }
    bool pause_graphs() override { return graph_ && graph_->pause_all(); }
    bool release_cached_graph() override { return graph_ && graph_->evict_cached(); }
    void clear() override { verification_plan_.reset(); if (graph_) graph_->clear(); }
    engine::Metrics metrics() const override {
        return {{"continuous_batching_cuda_graph_captures", double(graph_ ? graph_->captures() : 0)},
                {"continuous_batching_cuda_graph_capture_ms", graph_ ? graph_->capture_ms() : 0},
                {"continuous_batching_cuda_graph_replays", double(graph_ ? graph_->replays() : 0)},
                {"continuous_batching_mtp_target_graph_replays", double(verification_replays_)},
                {"continuous_batching_mtp_target_graph_plan_reuses", double(verification_plan_reuses_)},
                {"continuous_batching_mtp_target_graph_tokens", double(verification_tokens_)},
                {"continuous_batching_mtp_ragged_target_graph_replays", double(ragged_verification_replays_)}};
    }
private:
    std::unique_ptr<Qwen4BatchDecodeGraph> graph_;
    models::VerificationPlanCache<Qwen4BatchDecodeGraph::Plan, State> verification_plan_;
    std::uint64_t verification_plan_reuses_ = 0;
    std::uint64_t verification_replays_ = 0, verification_tokens_ = 0, ragged_verification_replays_ = 0;
};
} // namespace

std::unique_ptr<tyloi::models::Batch> Model::make_batch(const BatchConfig& config) const {
    return std::make_unique<CudaBatch>(const_cast<Model&>(*this), config);
}

// Keep a layer's weights and attention staging available across compute tiles.
// Attention and PLE still advance in causal token order.
tyloi::models::PrefillPlan qwen4::Model::prefill_plan(
        const tyloi::models::State& value, const tyloi::models::PrefillOptions& policy) const {
    const auto& state = dynamic_cast<const qwen4::State&>(value);
    if (!state.belongs_to(*this)) throw std::invalid_argument("Qwen4 state belongs to a different model");
    const auto enabled=::tyloi::cuda::options::moe_prefill_layer_major();
    const auto whole=::tyloi::cuda::options::moe_prefill_layer();
    if ((enabled && *enabled==0) || (whole && *whole==0) ||
        policy.tokens<=128 || policy.tokens>16384 || state.speculative_start>=0 || policy.transformed ||
        policy.compute<=8 || policy.first!=0 || (policy.last!=0 && policy.last!=policy.tokens)) return {false,8192};
    // Layer-major only amortizes layer staging across multiple compute tiles.
    if (!whole && policy.tokens <= policy.compute) return {false, 8192};
    for (const auto& block:layers)
        if (block->device.is_cpu() || block->device.index!=device.index) return {false,8192};
    return {true,policy.tokens};
}

tyloi::StepSequence<tyloi::models::Prefill> qwen4::Model::prefill(
        tyloi::models::Input input, tyloi::models::State& value,
        const tyloi::models::ForwardOptions& options, const tyloi::models::PrefillOptions& policy) const {
    if (!prefill_plan(value, policy).layered) co_return;
    auto& state=dynamic_cast<qwen4::State&>(value);
    const auto& model=*this;
    auto ids_handle=input.ids;
    auto compute_chunk=policy.compute;
    const bool raw_hidden=input.raw_hidden!=nullptr;
    const bool raw_hidden_host=policy.raw_host;
    const auto tap_layers=raw_hidden && model.predictor() ? model.predictor()->target_layers() : std::span<const int64_t>{};
    using DenseTensor=::tyloi::DenseTensor;
    auto ids = ids_handle.dense();
    if (!(ids.dim()==2 && ids.size(0)==1 &&
        prefill_plan(state,policy).layered))
        throw std::runtime_error("layer-major prefill requires a bounded single-device Qwen4 chunk and whole-layer cache");
    if (!(compute_chunk>8))
        throw std::runtime_error("layer-major compute chunk must exceed decode width");
    const auto tokens=ids.size(1);
    compute_chunk=std::min(compute_chunk,tokens);
    const auto cache_start=state.cache_pos;
    const auto maximum=model.metadata.max_position_embeddings;
    if (!(tokens > 0 && cache_start >= 0 && cache_start <= maximum &&
        tokens <= maximum - cache_start))
        throw std::runtime_error("Qwen4 requires unpadded causal cache positions");
    const Device cpu(kCPU);
    std::size_t ple_host = 0, previous = 0;
    for (const auto& block : model.layers) {
        std::size_t current = 0;
        if (block->ple && block->ple->graph_supported()) {
            for (const auto& [target, bytes] : block->ple->graph_stage_growth(compute_chunk, model.device))
                if (target.is_cpu()) current = ::tyloi::engine::prefill_budget_add(current, bytes);
        }
        ple_host = std::max(ple_host, ::tyloi::engine::prefill_budget_add(previous, current));
        previous = current;
    }
    const auto raw_rows = tap_layers.empty() ? model.config.streams : int64_t(tap_layers.size());
    const auto raw_host = raw_hidden && raw_hidden_host
        ? make_contiguous_view(nullptr, std::array<int64_t, 3>{tokens, model.config.hidden, raw_rows}, kFloat32, cpu).nbytes() : 0;
    std::vector<tyloi::ops::Qsa::State*> qsa_states;
    for (const auto& layer : state.layers)
        if (layer->qsa) qsa_states.push_back(layer->qsa.get());
    std::optional<tyloi::ops::Qsa::HostLoan> host_workspace(std::in_place, qsa_states,
        std::max(ple_host, raw_host), cache_start + tokens, compute_chunk);
    auto growth = state.growth(input, options);
    add_growth(growth, cpu, std::size_t(tokens) * sizeof(int64_t));
    add_growth(growth, cpu, host_workspace->bytes());
    co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, std::move(growth)};

    ids=model.device_ids(ids).dense();
    auto capture = tyloi::ops::ProfileCapture::prefill_once(tokens);
    const auto reserve=std::size_t(1)<<30;
    const auto row_bytes=std::size_t(model.config.hidden)*model.config.streams*sizeof(float)*8;
    const auto sequence_reserve=std::size_t(tokens)*model.config.hidden*sizeof(float)*
        (model.config.streams*3+tap_layers.size()*2);
    capture.suspend();
    co_yield tyloi::Workspace{reserve+sequence_reserve, nullptr,
        tyloi::Workspace::Tile{tokens,row_bytes,&compute_chunk}};
    capture.resume();
    tyloi::cuda::ResidentAllocationScope persistent_preamble;
    if(cache_start==0)state.reset(1);
    state.begin_forward();
    auto current=::tyloi::cuda::arange(cache_start,cache_start+tokens,ids.options());
    if(state.decode_position_delta)current=current+state.decode_position_delta;
    auto prepared=std::move(current);
    if ((prepared.dim() == 2 || prepared.dim() == 3) && prepared.size(0) == 4)
        prepared = prepared.narrow(0,1,3);
    auto prepared_full=state.positions.defined()?
        ::tyloi::cuda::cat({state.positions.dense(),prepared},-1):prepared;
    if (!((prepared.dim() == 1 || (prepared.dim() == 2 && prepared.size(0) == 3) ||
        (prepared.dim() == 3 && prepared.size(0) == 3 && prepared.size(1) == 1)) && prepared.size(-1) == tokens))
        throw std::runtime_error("Qwen4 positions require [T], [3,T], [4,T], [3,B,T] or [4,B,T]");
    auto cpu_ids=ids.to(::tyloi::kCPU,::tyloi::kInt64).contiguous();
    host_workspace->prepare();
    const auto first_ids = cpu_ids.narrow(1, 0, compute_chunk);
    const auto prefetch = [&](std::size_t layer) {
        if (layer < model.layers.size() && model.layers[layer]->ple)
            model.layers[layer]->ple->prefetch_tokens(state.layers[layer]->ple, first_ids);
    };
    prefetch(0);
    persistent_preamble.finish();
    DenseTensor hidden=::tyloi::cuda::empty({1,tokens,model.metadata.hidden_size*model.metadata.hc_mult},
                           ids.options().dtype(::tyloi::kFloat16));
    for(int64_t begin=0;begin<tokens;begin+=compute_chunk) {
        capture.suspend(); co_yield tyloi::StepState::advanced; capture.resume();
        const auto count=std::min(compute_chunk,tokens-begin);
        auto input=model.repeat_hidden(model.embed_tokens(ids.narrow(1,begin,count)),model.metadata.hc_mult).dense();
        if (!(input.scalar_type()==hidden.scalar_type() &&
            input.size(-1)==hidden.size(-1)))
            throw std::runtime_error("layer-major embedding geometry changed");
        hidden.narrow(1,begin,count).copy_(input);
    }
    const auto trace_option=::tyloi::cuda::options::prefill_layer_major_trace();
    const bool trace=trace_option && *trace_option!=0;
    const auto batch_option=::tyloi::cuda::options::moe_prefill_expert_batch();
    const bool batch_experts=model.config.experts && (!batch_option || *batch_option!=0);
    const auto bulk_gr_option=::tyloi::cuda::options::gr_prefill_layer_batch();
    // Long prompts retain the established memory footprint unless explicitly
    // requested; the combined residual tensors have been verified to 16k.
    const bool bulk_gr=batch_experts && (bulk_gr_option?*bulk_gr_option:tokens<=16384);
    const auto bulk_gdn_option=::tyloi::cuda::options::gdn_prefill_layer_batch();
    // Allow 8k chat framing while keeping the extra whole-sequence QKV and
    // gate tensors out of the 16k service path, which also retains MTP weights.
    const bool bulk_gdn=bulk_gr && (bulk_gdn_option?*bulk_gdn_option:tokens<=9216);
    const auto projection_rows=batch_experts?std::min<int64_t>(1024,compute_chunk):0;
    const auto batch_tokens_option=::tyloi::cuda::options::moe_prefill_expert_batch_tokens();
    const int64_t batch_tokens=batch_tokens_option?*batch_tokens_option:8192;
    const auto append_tail_option=::tyloi::cuda::options::moe_prefill_append_tail();
    const bool append_tail=append_tail_option && *append_tail_option;
    const auto expert_batch_count=[&](int64_t remaining) {
        // Chat framing can leave a few tokens beyond the batch boundary.
        // Absorb at most one reference chunk instead of running a second
        // almost-empty routed GEMM for every layer.
        return append_tail && remaining<=batch_tokens+1024?remaining:std::min(batch_tokens,remaining);
    };
    if (batch_experts && batch_tokens < 1024)
        throw std::runtime_error("expert prefill batch must cover at least 1024 tokens");
    const auto started=std::chrono::steady_clock::now();
    std::optional<models::TargetTaps> taps(std::in_place,tap_layers,1,model.device);
    DenseTensor pending_branch, pending_gate;
    int layer=0;
    for(auto& block:model.layers) {
        auto& layer_state=*state.layers[layer];
        std::optional<tyloi::ops::Qsa::LayerPrefill> attention_workspace;
        if(layer_state.qsa && tokens>compute_chunk)
            attention_workspace.emplace(*layer_state.qsa,cache_start+tokens);
        capture.suspend(); co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::begin, tyloi::LayerEvent::Mode::tiled}; capture.resume();
        prefetch(std::size_t(layer) + 1);
        DenseTensor next_hidden=hidden;
        DenseTensor ffn_inputs,ffn_gate;
        tyloi::ops::Residual::Result attention_result;
        DenseTensor attention_output,tap_input;
        if(bulk_gr) {
            auto& qwen_block=*block;
            DenseTensor source=hidden;
            if(qwen_block.ple) {
                for(int64_t begin=0;begin<tokens;begin+=compute_chunk) {
                    capture.suspend(); co_yield tyloi::StepState::advanced; capture.resume();
                    const auto count=std::min(compute_chunk,tokens-begin);
                    auto chunk_ids=ids.narrow(1,begin,count);
                    auto host_ids=cpu_ids.narrow(1,begin,count);
                    if (begin) qwen_block.ple->prefetch_tokens(layer_state.ple, host_ids);
                    auto input=qwen4::prefill_ple(qwen_block,layer_state,
                        hidden.narrow(1,begin,count),chunk_ids,host_ids).dense();
                    if(begin==0)source=::tyloi::cuda::empty(hidden.sizes(),input.options());
                    source.narrow(1,begin,count).copy_(input);
                }
            }
            {
                tyloi::ops::ProfileRange range("prefill.gr_attention");
                if(pending_branch.defined()) {
                    try {
                        attention_result=qwen_block.attention_gr.pre_after(pending_branch,source,pending_gate);
                    } catch(const ResourceExhausted&) {
                        // Optional fusion must not exclude the original in-place
                        // post path when its extra live output cannot be admitted.
                        source=model.layers[layer-1]->ffn_gr.post(
                            pending_branch,source,pending_gate,source).dense();
                        attention_result=qwen_block.attention_gr.pre(source);
                    }
                } else attention_result=qwen_block.attention_gr.pre(source);
                pending_branch={};pending_gate={};
                range.finish();
            }
            taps->capture(layer-1,attention_result.mixed);
            if(bulk_gdn && qwen_block.gdn) {
                capture.suspend(); co_yield tyloi::StepState::advanced; capture.resume();
                const tyloi::ops::Gdn::ProjectionScope projection_rows(compute_chunk);
                tyloi::ops::ProfileRange range("prefill.gdn");
                attention_output = qwen_block.gdn->forward(layer_state.gdn,attention_result.mixed,true,0).dense();
                range.finish();
            }
        }
        for(int64_t begin=0;begin<tokens;begin+=compute_chunk) {
            capture.suspend(); co_yield tyloi::StepState::advanced; capture.resume();
            if(bulk_gdn && block->gdn)continue;
            const auto count=std::min(compute_chunk,tokens-begin);
            capture.resume();
            auto chunk_ids=ids.narrow(1,begin,count);
            auto host_ids=cpu_ids.narrow(1,begin,count);
            auto positions=prepared.narrow(-1,begin,count);
            auto full_positions=prepared_full.narrow(-1,0,cache_start+begin+count);
            if (!bulk_gr && begin && block->ple)
                block->ple->prefetch_tokens(layer_state.ple, host_ids);
            auto input=hidden.narrow(1,begin,count);
            DenseTensor output;
            Tensor attention_input;
            auto* capture_input=!bulk_gr && taps->contains(layer-1)?&attention_input:nullptr;
            if(bulk_gr) {
                auto& qwen_block=*block;
                auto attention_chunk=qwen4::prefill_attention_core(qwen_block,layer_state,
                    attention_result.mixed.dense().narrow(1,begin,count),positions,full_positions).dense();
                if(!attention_output.defined()) {
                    auto shape=attention_chunk.sizes().vec();shape[1]=tokens;
                    attention_output=::tyloi::cuda::empty(shape,attention_chunk.options());
                }
                attention_output.narrow(1,begin,count).copy_(attention_chunk);
                continue;
            } else if(batch_experts) {
                auto& qwen_block=*block;
                auto mix=qwen4::prefill_attention(qwen_block,layer_state,
                    input,chunk_ids,host_ids,positions,full_positions,capture_input);
                if(!ffn_inputs.defined()) {
                    ffn_inputs=::tyloi::cuda::empty({1,tokens,model.hidden_size()},mix.mixed.dense().options().dtype(::tyloi::kFloat16));
                    ffn_gate=::tyloi::cuda::empty({1,tokens,mix.gate.size(-1)},mix.gate.dense().options());
                }
                // The MoE casts the router/FFN source to half at this boundary.
                ffn_inputs.narrow(1,begin,count).copy_(mix.mixed.dense().to(::tyloi::kFloat16));
                ffn_gate.narrow(1,begin,count).copy_(mix.gate.dense());
                output=mix.residual.dense();
            } else output=qwen4::forward(*block,layer_state,
                input,chunk_ids,positions,full_positions,0,host_ids,begin,tokens,capture_input).dense();
            if(capture_input) {
                if(!tap_input.defined()) {
                    auto shape=attention_input.dense().sizes().vec();shape[1]=tokens;
                    tap_input=::tyloi::cuda::empty(shape,attention_input.dense().options());
                }
                tap_input.narrow(1,begin,count).copy_(attention_input.dense());
            }
            // Retain the original rounding at every layer boundary. The next
            // chunk is independent of this input once its cache writes retire.
            if (!(output.sizes()==input.sizes()))
                throw std::runtime_error("layer-major decoder changed hidden shape");
            if(begin==0 && output.scalar_type()!=hidden.scalar_type()) {
                next_hidden=::tyloi::cuda::empty(hidden.sizes(),output.options());
                if(trace)std::cout<<"prefill_layer_major_hidden layer="<<layer
                    <<" input_bytes="<<hidden.nbytes()<<" output_bytes="<<next_hidden.nbytes()<<std::endl;
            }
            if (!(output.scalar_type()==next_hidden.scalar_type()))
                throw std::runtime_error("layer-major decoder output dtype changed within a layer");
            next_hidden.narrow(1,begin,count).copy_(output);
        }
        if(!bulk_gr)taps->capture(layer-1,tap_input);
        tap_input={};
        attention_workspace.reset();
        // Attention's decoded matrices are no longer needed by FFN. Keep
        // reuse within each phase, without retaining both sets at peak memory.
        if(tokens>9216) { capture.suspend(); co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::clear}; capture.resume(); }
        if(bulk_gr) {
            auto& qwen_block=*block;
            tyloi::ops::Residual::Result mix;
            {
                tyloi::ops::ProfileRange range("prefill.gr_ffn_pre");
                mix = qwen_block.ffn_gr.pre_after(attention_output,attention_result.residual,attention_result.gate);
                range.finish();
            }
            ffn_inputs=mix.mixed.dense().to(::tyloi::kFloat16);ffn_gate=mix.gate.dense();
            next_hidden=mix.residual.dense();
            attention_result={};attention_output={};
        }
        if(tokens>9216) { capture.suspend(); co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::clear}; capture.resume(); }
        // The new residual owns the next layer's values. Prior hidden readers
        // have already been submitted before this stream-ordered release.
        if(tokens>9216)hidden={};
        if(batch_experts) {
            auto& qwen_block=*block;
            DenseTensor ffn_output;
            for(int64_t begin=0;begin<tokens;) {
                capture.suspend(); co_yield tyloi::StepState::advanced; capture.resume();
                auto count=expert_batch_count(tokens-begin);
                const auto tail=tokens-begin-count;
                // Keep tiny tails in the prefill path to retain shared prefill images.
                if(tail>0 && tail<=8)count-=16-tail;
                tyloi::ops::ProfileRange range("prefill.ffn");
                auto part=tyloi::models::qwen4::feed_forward(qwen_block,
                    ffn_inputs.narrow(1,begin,count),projection_rows,begin,tokens).dense();
                range.finish();
                if(count==tokens) {
                    ffn_output=std::move(part);
                    break;
                }
                if(!ffn_output.defined()) {
                    auto shape=part.sizes().vec();shape[1]=tokens;
                    ffn_output=::tyloi::cuda::empty(shape,part.options());
                }
                ffn_output.narrow(1,begin,count).copy_(part);
                begin+=count;
            }
            if (!ffn_output.defined())
                throw std::runtime_error("expert prefill produced no output");
            // Keep the branch and gate until the following HC preparation can
            // perform the same FP32 post before normalizing. PLE boundaries and
            // the last layer still materialize the ordinary hidden tensor.
            const bool defer_post=bulk_gr && layer+1<int(model.layers.size()) &&
                !model.layers[layer+1]->ple &&
                ffn_output.scalar_type()==kFloat32 && ffn_output.is_contiguous() &&
                ffn_gate.scalar_type()==kFloat32 && ffn_gate.is_contiguous() &&
                model.layers[layer+1]->attention_gr.can_chain(next_hidden);
            if(defer_post) {
                pending_branch=std::move(ffn_output);pending_gate=ffn_gate;
            } else {
                DenseTensor post_hidden=next_hidden;
                for(int64_t begin=0;begin<tokens;begin+=compute_chunk) {
                    capture.suspend(); co_yield tyloi::StepState::advanced; capture.resume();
                    const auto count=std::min(compute_chunk,tokens-begin);
                    const auto destination=post_hidden.narrow(1,begin,count);
                    auto output=qwen_block.ffn_gr.post(ffn_output.narrow(1,begin,count),
                        next_hidden.narrow(1,begin,count),ffn_gate.narrow(1,begin,count),destination).dense();
                    if(output.data_ptr()==destination.data_ptr())continue;
                    if(begin==0 && output.scalar_type()!=next_hidden.scalar_type())
                        post_hidden=::tyloi::cuda::empty(next_hidden.sizes(),output.options());
                    if (!(output.scalar_type()==post_hidden.scalar_type()))
                        throw std::runtime_error("expert-batched residual dtype changed");
                    post_hidden.narrow(1,begin,count).copy_(output);
                }
                next_hidden=std::move(post_hidden);
            }
        }
        hidden=std::move(next_hidden);
        capture.suspend(); co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::end}; capture.resume();
        ++layer;
        if(trace && (layer%4==0 || layer==int(model.layers.size()))) {
            tyloi::models::Prefill report;
            report.phase=tyloi::models::Prefill::Phase::progress;
            report.progress=tyloi::models::Prefill::Progress{
                model.device,tokens,compute_chunk,
                layer,static_cast<std::int64_t>(model.layers.size()),started};
            capture.suspend(); co_yield std::move(report); capture.resume();
        }
    }
    capture.resume();
    const auto begin=((tokens-1)/compute_chunk)*compute_chunk;
    auto finalized=qwen4_finalize_hidden(model, hidden.narrow(1,begin,tokens-begin),1,tokens-begin);
    finalized=qwen4_last_hidden(std::move(finalized)).unsqueeze(1);
    Tensor raw;
    if(raw_hidden) {
        raw=taps->finish(hidden);
        if(raw_hidden_host)raw=raw.dense().to(::tyloi::kCPU);
    }
    taps.reset();
    hidden={};
    tyloi::models::Prefill result;
    result.mode=tyloi::models::Prefill::Mode::layered;
    result.phase=tyloi::models::Prefill::Phase::computed;
    capture.suspend(); co_yield result; capture.resume();
    result.hidden=std::move(finalized);
    result.raw=std::move(raw);
    capture.suspend();
    host_workspace->collect();
    co_yield tyloi::Workspace{0,&result.hidden,std::nullopt,raw_hidden && !raw_hidden_host ? &result.raw : nullptr};
    capture.resume();
    state.finish_forward(prepared_full,1,tokens);
    state.cache_pos=cache_start+tokens;
    host_workspace.reset();
    result.phase=tyloi::models::Prefill::Phase::complete;
    capture.suspend(); co_yield std::move(result); capture.resume();
}

} // namespace tyloi::models::qwen4
