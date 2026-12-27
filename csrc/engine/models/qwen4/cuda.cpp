#include "engine/backends/cuda/executor/graph/batch_cache.h"
#include "engine/tensor/indexing.h"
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
#include "engine/error.h"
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
#include "engine/models/qwen4/runtime_family.h"

namespace tyloi::models::qwen4 {
#include "engine/models/common/qwen4/decode_graph.inc"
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
    explicit Impl(qwen4::Model& owner) : Cache(cuda::options::layer_timings()), model(owner) {}
    std::vector<::tyloi::Tensor> storage(const std::vector<State*>& rows) const {
        std::vector<::tyloi::Tensor> owners;
        for (auto* request : rows)
            for (std::size_t i = 0; i < model.layers.size(); ++i) {
                auto& state = *request->layers[i];
                const auto& weights = *model.layers[i];
                for (auto* tensor : state.graph_state(weights))
                    owners.push_back(*tensor);
                if (weights.qsa)
                    for (auto* tensor : weights.qsa->graph_state(*state.qsa))
                        owners.push_back(*tensor);
            }
        return owners;
    }
    bool matches(const DecodeWindow& target, const tyloi::ops::Qsa::Graph& attention, const std::vector<State*>& rows) {
        auto observed = attention.storage(observed_storage_count);
        const DenseTensor undefined;
        bool dense = true;
        const auto append = [&](const Tensor* tensor) {
            if (const auto* value = tensor->representation<DenseTensor>())
                observed.push_back(value);
            else if (!tensor->defined())
                observed.push_back(&undefined);
            else
                dense = false;
        };
        // Borrow current representations only for this synchronous check. The
        // retained snapshot still owns every Tensor; matches checks storage
        // ownership, addresses, shape and strides through its dense overload.
        // Do not keep slots across plans: request caches can be replaced in place.
        for (auto* request : rows)
            for (std::size_t i = 0; i < model.layers.size(); ++i) {
                auto& state = *request->layers[i];
                const auto& weights = *model.layers[i];
                if (weights.gdn)
                    for (auto* tensor : weights.gdn->graph_state_view(state.gdn))
                        if (tensor->defined())
                            append(tensor);
                if (weights.ple)
                    for (auto* tensor : weights.ple->graph_state_view(state.ple))
                        if (tensor->defined())
                            append(tensor);
                if (weights.qsa)
                    for (auto* tensor : weights.qsa->graph_state_view(*state.qsa))
                        append(tensor);
            }
        if (!dense)
            return target.matches(attention.storage(), storage(rows));
        observed_storage_count = observed.size();
        return target.matches(observed, {});
    }
    void leave_attention_graph(State& request) {
        for (std::size_t i = 0; i < request.layers.size(); ++i) {
            const auto& weights = *model.layers[i];
            if (weights.qsa)
                weights.qsa->leave_graph(*request.layers[i]->qsa);
        }
    }
    void clear_current() {
        drop_windows();
        for (auto* request : requests)
            leave_attention_graph(*request);
        requests.clear();
    }
    void clear() {
        each_request([&](State& state) { leave_attention_graph(state); });
        drop_all();
    }
};
Qwen4BatchDecodeGraph::Qwen4BatchDecodeGraph(qwen4::Model& model) : graph_(std::make_unique<Impl>(model)) {}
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
    if (!graph_->contains(&state) || !exit_growth().empty())
        return false;
    graph_->leave_attention_graph(state);
    return true;
}
bool Qwen4BatchDecodeGraph::pause_all() {
    if (!exit_growth().empty())
        return false;
    graph_->each_request([&](State& state) { graph_->leave_attention_graph(state); });
    return true;
}
bool Qwen4BatchDecodeGraph::evict_cached() { return graph_->evict_oldest(); }
void Qwen4BatchDecodeGraph::release(State& state) { graph_->forget(&state); }
bool Qwen4BatchDecodeGraph::release_verification_workspace() {
    if (graph_->shared_checkpoints.empty())
        return false;
    // Ordinary and verification programs use the same stream allocation
    // pool. Retire it together so captured intermediate pages can be freed.
    graph_->drop_programs();
    return true;
}
void Qwen4BatchDecodeGraph::clear() { graph_->clear(); }
int64_t Qwen4BatchDecodeGraph::captures() const { return graph_->captures; }
double Qwen4BatchDecodeGraph::capture_ms() const { return graph_->capture_ms; }
int64_t Qwen4BatchDecodeGraph::replays() const { return graph_->replays; }
tyloi::StepSequence<Qwen4BatchDecodeGraph::Plan>
Qwen4BatchDecodeGraph::plan(std::vector<State*> requests, bool greedy, std::vector<std::int64_t> widths,
                            bool retain_raw, std::span<const std::int64_t> maximum_verification_widths) {
    const bool verification = !widths.empty();
    if (requests.empty() || (verification && widths.size() != requests.size()))
        co_return;
    if (!maximum_verification_widths.empty() && maximum_verification_widths.size() != requests.size())
        throw std::invalid_argument("batch graph verification bounds do not match its requests");
    if (!verification)
        widths.assign(requests.size(), 1);
    auto& graph = *graph_;
    graph.activate(requests);
    auto& model = graph.model;
    std::vector<tyloi::ops::Qsa::Graph::Request> rows;
    rows.reserve(requests.size());
    const auto attention_layers =
        std::count_if(model.layers.begin(), model.layers.end(), [](const auto& layer) { return bool(layer->qsa); });
    for (std::size_t index = 0; index < requests.size(); ++index) {
        auto* request = requests[index];
        tyloi::ops::Qsa::Graph::Request row;
        row.layers.reserve(attention_layers);
        row.position = request->position();
        row.maximum = model.max_position_embeddings();
        row.width = widths[index];
        if (!maximum_verification_widths.empty())
            row.staging_width = maximum_verification_widths[index];
        if (row.width <= 0 || row.position < 0 || row.position > row.maximum ||
            row.width > row.maximum - row.position ||
            (verification && (request->speculative_start >= 0 || (row.width > 1 && row.position == 0))))
            co_return;
        for (std::size_t i = 0; i < model.layers.size(); ++i)
            if (model.layers[i]->qsa)
                row.layers.emplace_back(model.layers[i]->qsa.get(), request->layers[i]->qsa.get());
        rows.push_back(std::move(row));
    }
    auto attention = std::make_unique<tyloi::ops::Qsa::Graph>(std::move(rows), true);
    if (!attention->eligible(true))
        co_return;
    for (auto* request : requests) {
        for (std::size_t i = 0; i < request->layers.size(); ++i) {
            const auto& weights = *model.layers[i];
            if (weights.ple && !weights.ple->graph_supported())
                co_return;
        }
    }
    const auto batch = static_cast<int64_t>(requests.size());
    Plan plan;
    plan.signature.reserve(2 * requests.size() + 2);
    plan.verification = verification;
    const auto* predictor = model.predictor();
    plan.retain_raw = verification || retain_raw;
    plan.target_taps = plan.retain_raw && predictor && !predictor->target_layers().empty();
    auto stream_scope = graph.stream.enter();
    attention->admit();
    bool preferred_staging = false;
    if (auto reservation = attention->preferred_staging_reservation(preferred_staging)) {
        stream_scope.reset();
        co_yield std::move(*reservation);
        stream_scope = graph.stream.enter();
    }
    attention->select_reserved_staging(preferred_staging);
    for (const auto& row : attention->rows())
        plan.signature.push_back(row.pending_kind);
    for (const auto width : widths)
        plan.signature.push_back(static_cast<int>(width));
    plan.tokens = BatchTokenLayout(std::move(widths));
    plan.signature.push_back(verification ? 2 : greedy ? 1 : 0);
    plan.signature.push_back(plan.target_taps);
    graph.protect(plan.signature);
    const auto* window = graph.find(plan.signature);
    bool reuse = graph.requests == requests && graph.capacities.size() == requests.size();
    if (reuse)
        for (int64_t row = 0; row < batch; ++row)
            reuse = reuse && requests[row]->position() + plan.tokens.width(row) <= graph.capacities[row];
    if (reuse && window)
        reuse =
            !attention->staging_rebind_required() && window->valid() && graph.matches(*window, *attention, requests);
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
            if (!reuse)
                plan.capacities.push_back(attention->rows()[row].capacity);
            for (std::size_t i = 0; i < model.layers.size(); ++i)
                if (model.layers[i]->gdn)
                    add_growth(plan.growth, model.layers[i]->device,
                               model.layers[i]->gdn->request_cache_growth_bytes(requests[row]->layers[i]->gdn));
        }
    }
    for (const auto& [device, bytes] : attention->growth(&plan.pinned_growth))
        add_growth(plan.growth, device, bytes);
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
bool Qwen4BatchDecodeGraph::refresh(Plan& plan, const std::vector<State*>& requests, bool greedy, bool retain_raw) {
    auto& graph = *graph_;
    graph.protect(plan.signature);
    const auto* window = graph.find(plan.signature);
    if (!window || !window->valid() || !plan.replay_generation ||
        plan.replay_generation != window->binding_generation() || graph.requests != requests ||
        plan.signature.size() != requests.size() * 2 + 2 ||
        plan.signature[plan.signature.size() - 2] != (plan.verification ? 2
                                                      : greedy          ? 1
                                                                        : 0))
        return false;
    const auto* predictor = graph.model.predictor();
    if (plan.retain_raw != (plan.verification || retain_raw))
        return false;
    const bool taps = plan.retain_raw && predictor && !predictor->target_layers().empty();
    if (plan.target_taps != taps)
        return false;
    std::vector<std::int64_t> positions;
    positions.reserve(requests.size());
    for (std::size_t row = 0; row < requests.size(); ++row) {
        const auto* request = requests[row];
        if (request->layers.size() != graph.model.layers.size())
            return false;
        if (plan.verification &&
            (request->speculative_start >= 0 || (plan.tokens.width(row) > 1 && request->position() == 0)))
            return false;
        positions.push_back(request->position());
        std::size_t qsa = 0;
        for (std::size_t layer = 0; layer < graph.model.layers.size(); ++layer)
            if (const auto& attention = graph.model.layers[layer]->qsa)
                if (!plan.attention->matches_layer(row, qsa++, attention.get(), request->layers[layer]->qsa.get()))
                    return false;
        if (qsa != plan.attention->layer_count(row))
            return false;
    }
    auto scope = graph.stream.enter();
    if (!graph.matches(*window, *plan.attention, requests))
        return false;
    return plan.attention->refresh(positions);
}

tyloi::StepSequence<Qwen4BatchDecodeGraph::Output> Qwen4BatchDecodeGraph::run(const std::vector<State*>& requests,
                                                                              const ::tyloi::Tensor& host_ids_handle,
                                                                              bool greedy, const Plan& plan,
                                                                              bool prepared) {
    bool replaying = false;
    try {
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
            for (std::size_t row = 0; row < requests.size(); ++row) {
                const auto& checkpoint = graph.checkpoints[row][layer];
                rows.push_back({&requests[row]->layers[layer]->gdn, checkpoint.gdn_conv, checkpoint.gdn_state,
                                confirmed_tokens(row)});
            }
            return rows;
        };
        const bool requested_position_history =
            cuda::options::position_buffer("TYLOINFER_QWEN4_POSITION_BUFFER").value_or(true);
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
            auto fixed =
                batch_graph_fixed_growth(device, ::tyloi::cuda::options::layer_timings(), std::size_t(host_ids.numel()),
                                         plan.experts, &pinned, requested_position_history,
                                         requests.size() * std::ranges::count_if(model.layers, [](const auto& layer) {
                                             return bool(layer->ple);
                                         }));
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
                        for (const auto& [target, bytes] :
                             layer.ple->graph_stage_growth(layout.width(row), device, &pinned_bytes))
                            add_growth(fixed, target, bytes);
                        add_graph_pinned_growth(&pinned, device, pinned_bytes);
                    }
                    if (const auto confirmed = confirmed_tokens(row)) {
                        const GraphCheckpoint empty;
                        const auto& shared =
                            graph.shared_checkpoints.empty() ? empty : graph.shared_checkpoints[row][i];
                        checkpoint_growth(fixed, shared, layer, *requests[row]->layers[i],
                                          layout.width(row) - confirmed, layout.width(row), &pinned);
                    }
                }
                if (layer.gdn && batch > 1 && ::tyloi::cuda::options::batch_attention_projections() &&
                    ::tyloi::cuda::options::gdn_independent_batch()) {
                    add_growth(fixed, layer.device, std::size_t(batch) * sizeof(int64_t), 3);
                    add_growth(fixed, Device(kCPU), std::size_t(batch) * sizeof(int64_t), 3);
                }
                if (checkpoints && layer.gdn && batch > 1 && layout.axis() == 0 &&
                    ::tyloi::cuda::options::batch_attention_projections()) {
                    add_gdn_checkpoint_growth(fixed, layer.device, batch, layout.width(0));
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
            if (batch > 1 && ::tyloi::cuda::options::batch_attention_projections() &&
                ::tyloi::cuda::options::gdn_independent_batch()) {
                for (std::size_t i = 0; i < model.layers.size(); ++i)
                    if (const auto& gdn = model.layers[i]->gdn)
                        for (auto* request : requests)
                            layers[i].emplace_back(gdn.get(), &request->layers[i]->gdn);
            }
            graph.gdn_addresses = ::tyloi::ops::Gdn::prepare_independent_layers(layers);
            graph.inputs.allocate(*graph.window, device, layout.tokens(), requested_position_history);
            if (!plan.verification && greedy)
                graph.greedy_host =
                    graph.window->buffer({batch, 1}, TensorOptions().device(kCPU).dtype(kInt64).pinned_memory(true))
                        .dense();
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
                if (confirmed)
                    graph.checkpoints[row].resize(state.layers.size());
                for (std::size_t i = 0; i < state.layers.size(); ++i) {
                    const auto& weights = *model.layers[i];
                    auto& layer = *state.layers[i];
                    if (weights.ple)
                        graph.ple[row][i] =
                            graph_row_stage(*graph.window, weights.ple->graph_stage(layer.ple, width, device));
                    if (confirmed)
                        graph.checkpoints[row][i] = retain_graph_checkpoint(graph.shared_checkpoints[row][i], weights,
                                                                            layer, width - confirmed, width);
                }
            }
            if (checkpoints && batch > 1 && layout.axis() == 0 && ::tyloi::cuda::options::batch_attention_projections())
                for (std::size_t layer = 0; layer < model.layers.size(); ++layer)
                    if (const auto& gdn = model.layers[layer]->gdn;
                        gdn && !std::ranges::all_of(graph.checkpoints,
                                                    [&](const auto& row) { return row[layer].records_gdn; }))
                        graph.gdn_checkpoint_addresses[layer] =
                            gdn->prepare_graph_addresses(gdn_rows(layer), layout.width(0));
            if (!prepared)
                graph.window->prepare_pool();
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
        next_positions.reserve(requests.size());
        auto positions_growth = batch_position_growth(graph, requests, position_history);
        if (!positions_growth.empty()) {
            stream_scope.reset();
            co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(positions_growth)};
            stream_scope = graph.stream.enter();
        }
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
                next_positions.push_back(graph.inputs.append_positions(
                    first, state.positions ? state.positions.dense() : DenseTensor{}, graph.positions[row],
                    graph.position_storage[row], model.max_position_embeddings()));
            else {
                const auto& positions = graph.positions[row];
                const auto count = state.positions ? state.positions.numel() : 0;
                auto next = cuda::empty({count + width}, positions.options());
                if (count)
                    next.narrow(0, 0, count).copy_(state.positions.dense());
                next_positions.push_back(std::move(next));
            }
            for (std::size_t i = 0; i < state.layers.size(); ++i) {
                const auto& weights = *model.layers[i];
                auto& layer = *state.layers[i];
                if (weights.ple) {
                    auto context = weights.ple->stage_graph(layer.ple, host_rows[row], *graph.ple[row][i]);
                    PleReplay update{weights.ple.get(),
                                     &layer.ple,
                                     std::move(context),
                                     {},
                                     confirmed ? &graph.checkpoints[row][i] : nullptr,
                                     state.cache_pos + confirmed};
                    if (confirmed)
                        for (int64_t prefix = confirmed; prefix < width; ++prefix)
                            update.prefix.push_back(
                                weights.ple->graph_prefix_context(layer.ple, host_rows[row], prefix));
                    next_ple_contexts.push_back(std::move(update));
                }
            }
        }
        graph.inputs.upload();
        if (!graph.window->valid()) {
            GraphStateSnapshots recurrent;
            for (std::size_t row = 0; row < requests.size(); ++row)
                for (std::size_t i = 0; i < model.layers.size(); ++i) {
                    auto& layer = *requests[row]->layers[i];
                    for (auto* tensor : layer.graph_state(*model.layers[i])) {
                        if (confirmed_tokens(row) && graph.checkpoints[row][i].records_gdn &&
                            (tensor == &layer.gdn.conv || tensor == &layer.gdn.recurrent))
                            continue;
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
                graph.window->mark(-1, "window_begin");
                auto hidden = model.repeat_hidden(model.embed_tokens(graph.ids), model.metadata.hc_mult).dense();
                models::TargetTaps taps(plan.target_taps ? draft->target_layers() : std::span<const std::int64_t>{},
                                        target_tap_plan.streams(model.metadata.hc_mult), model.device);
                std::optional<tyloi::ops::Residual::Result> pending_residual;
                const auto chain_setting = ::tyloi::cuda::options::gr_chain_ffn_post();
                const bool chain_post = (!chain_setting || *chain_setting) && batch <= 8;
                for (std::size_t i = 0; i < model.layers.size(); ++i) {
                    graph.window->mark(static_cast<int>(i), "block_begin");
                    const auto& block = *model.layers[i];
                    graph.window->set_profile_layer_kind(static_cast<int>(i), block.gdn ? "gdn" : "qsa");
                    if (block.ple) {
                        graph.window->mark(static_cast<int>(i), "ple_begin");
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
                        graph.window->mark(static_cast<int>(i), "ple_end");
                    }
                    auto mix = pending_residual ? block.attention_gr.pre_after(hidden, pending_residual->residual,
                                                                               pending_residual->gate,
                                                                               tyloi::ops::ResidualRole::attention)
                                                : block.attention_gr.pre(hidden, tyloi::ops::ResidualRole::attention);
                    target_tap_plan.capture_input(taps, i, mix.mixed);
                    graph.window->mark(static_cast<int>(i), "attention_core_begin");
                    const bool project_batch = batch > 1 && ::tyloi::cuda::options::batch_attention_projections();
                    const bool project_gdn =
                        project_batch && block.gdn &&
                        (!checkpoints || ::tyloi::cuda::options::gdn_batch_projection().value_or(true));
                    const auto projections = project_gdn ? block.gdn->project_inputs(mix.mixed) : std::vector<Tensor>{};
                    std::vector<::tyloi::DenseTensor> attended;
                    DenseTensor attention;
                    if (project_batch && block.qsa) {
                        std::vector<tyloi::ops::Qsa::GraphRow> rows;
                        rows.reserve(requests.size());
                        for (std::size_t row = 0; row < requests.size(); ++row)
                            rows.push_back({requests[row]->layers[i]->qsa.get(), graph.positions[row],
                                            graph.cache_positions[row]});
                        attention = block.qsa->forward_independent_graph(mix.mixed, rows).dense();
                    } else if (project_gdn && !checkpoints && graph.gdn_addresses[i].defined())
                        attention = block.gdn
                                        ->forward_independent_batch(requests[0]->layers[i]->gdn, mix.mixed, projections,
                                                                    graph.gdn_addresses[i])
                                        .dense();
                    else if (project_gdn && checkpoints && layout.axis() == 0 && graph.gdn_addresses[i].defined() &&
                             std::ranges::all_of(graph.checkpoints,
                                                 [&](const auto& row) { return row[i].records_gdn; })) {
                        std::vector<::tyloi::ops::Gdn::State*> states;
                        std::vector<::tyloi::ops::Gdn::VerificationRecord> records(requests.size());
                        for (auto* request : requests)
                            states.push_back(&request->layers[i]->gdn);
                        attention = block.gdn
                                        ->verify_readonly_batch(states, mix.mixed, records, projections,
                                                                graph.gdn_addresses[i], true)
                                        .dense();
                        for (std::size_t row = 0; row < requests.size(); ++row)
                            graph.checkpoints[row][i].record = std::move(records[row]);
                    } else if (project_gdn && checkpoints && graph.gdn_checkpoint_addresses[i].defined())
                        attention = block.gdn
                                        ->forward_graph_batch(gdn_rows(i), mix.mixed, projections,
                                                              graph.gdn_checkpoint_addresses[i], true)
                                        .dense();
                    const bool gdn_projected = project_batch && block.gdn && attention.defined();
                    if (!attention.defined())
                        for (int64_t row = 0; row < batch; ++row) {
                            const auto confirmed = confirmed_tokens(row);
                            auto& layer = *requests[row]->layers[i];
                            auto attention_input = layout.row(mix.mixed.dense(), row);
                            std::vector<::tyloi::Tensor> projected;
                            for (const auto& value : projections)
                                projected.push_back(layout.row(value.dense(), row));
                            if (block.gdn && confirmed) {
                                auto& checkpoint = graph.checkpoints[row][i];
                                attended.push_back(checkpoint.records_gdn
                                                       ? block.gdn
                                                             ->verify_readonly(layer.gdn, attention_input,
                                                                               checkpoint.record, projected,
                                                                               !project_batch)
                                                             .dense()
                                                       : block.gdn
                                                             ->forward_graph(layer.gdn, attention_input, confirmed,
                                                                             checkpoint.gdn_conv, checkpoint.gdn_state,
                                                                             projected, !project_batch)
                                                             .dense());
                            } else {
                                auto output =
                                    block.gdn
                                        ? block.gdn->forward_chunk(layer.gdn, attention_input, true,
                                                                   std::move(projected), !project_batch)
                                        : block.qsa->forward_graph(*layer.qsa, attention_input, graph.positions[row],
                                                                   graph.cache_positions[row], std::move(projected),
                                                                   !project_batch);
                                attended.push_back(output.dense());
                            }
                        }
                    if (!attention.defined())
                        attention = join_request_outputs(attended, layout.axis());
                    if (project_batch && !gdn_projected)
                        attention =
                            (block.gdn ? block.gdn->project_output(attention) : block.qsa->project_output(attention))
                                .dense();
                    graph.window->mark(static_cast<int>(i), "attention_core_end");
                    auto ffn_mix = block.ffn_gr.pre_after(std::move(attention), mix.residual, mix.gate,
                                                          tyloi::ops::ResidualRole::ffn);
                    graph.window->mark(static_cast<int>(i), "ffn_pre_end");
                    auto ffn_output = tyloi::models::qwen4::feed_forward(block, ffn_mix.mixed).dense();
                    bool defer = false;
                    if (chain_post && i + 1 < model.layers.size() && !target_tap_plan.needs_output(taps, i)) {
                        const auto& next = *model.layers[i + 1];
                        defer = !next.ple && next.attention_gr.can_chain(ffn_mix.residual);
                    }
                    if (defer) {
                        hidden = std::move(ffn_output);
                        pending_residual = std::move(ffn_mix);
                    } else {
                        hidden = block.ffn_gr.post(ffn_output, ffn_mix.residual, ffn_mix.gate).dense();
                        pending_residual.reset();
                    }
                    graph.window->mark(static_cast<int>(i), "block_end");
                }
                if (plan.verification || draft)
                    graph.raw = taps.finish(hidden).dense();
                auto finalized = qwen4_finalize_hidden(model, std::move(hidden), layout.batch(), layout.width());
                if (plan.verification)
                    graph.logits = qwen4_logits_from_hidden(model, std::move(finalized))
                                       .reshape({layout.batch(), layout.width(), -1});
                else
                    graph.logits =
                        greedy ? qwen4_next_token(model, qwen4_last_hidden(std::move(finalized))).reshape({batch, 1})
                               : qwen4_logits_from_hidden(model, std::move(finalized)).reshape({batch, -1});
                if (graph.greedy_host.defined())
                    graph.window->publish_readout(graph.logits, graph.greedy_host);
                graph.window->mark(-1, "window_end");
            };
            try {
                auto recording = record_batch_forward(
                    *graph.window, graph.stream, stream_scope, graph.logits, forward, restore, sizes_key,
                    [&] {
                        graph.raw = {};
                        for (auto& row : graph.checkpoints)
                            for (auto& checkpoint : row)
                                checkpoint.record = {};
                    },
                    [&] { recurrent.clear(); }, plan.experts.peak_images);
                while (auto step = recording.next())
                    if (step.graph)
                        co_yield *step.graph;
                for (const auto& addresses : graph.gdn_addresses)
                    graph.window->retain_result(addresses);
                graph.window->retain_result(graph.logits);
                if (graph.raw.defined())
                    graph.window->retain_result(graph.raw);
                graph.window->retain(plan.attention->storage(), graph.storage(requests));
                if (checkpoints)
                    for (std::size_t row = 0; row < requests.size(); ++row) {
                        std::vector<RecordedGdnReplayBatch::Layer> records;
                        for (std::size_t i = 0; i < graph.checkpoints[row].size(); ++i) {
                            const auto& checkpoint = graph.checkpoints[row][i];
                            if (!checkpoint.records_gdn)
                                continue;
                            auto& state = requests[row]->layers[i]->gdn;
                            const auto& record = checkpoint.record;
                            records.push_back({record.qkv.dense(), record.updates.dense(), state.conv.dense(),
                                               state.conv.dense(), state.recurrent.dense(), record.key_heads,
                                               record.transposed, record.tiled_heads});
                        }
                        if (!records.empty()) {
                            auto replay =
                                RecordedGdnReplayBatch::plan(std::move(records), graph.gdn_replay_workspace[row]);
                            if (!replay)
                                throw std::logic_error("batch GDN verification records do not match recurrent state");
                            stream_scope.reset();
                            co_yield GraphRequest{GraphPhase::admit, nullptr, replay->growth(), true};
                            stream_scope = graph.stream.enter();
                            graph.gdn_replay[row] = RecordedGdnReplayBatch::materialize(
                                std::move(*replay), graph.gdn_replay_workspace[row]);
                        }
                    }
            } catch (const ResourceExhausted&) {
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
                std::cerr << "runtime_batch_graph_capture rows=" << requests.size() << " count=" << graph.captures
                          << " ms=" << graph.window->capture_ms() << '\n';
        }
        Tensor raw_output;
        if (plan.retain_raw && graph.raw.defined()) {
            stream_scope.reset();
            BatchGrowth growth{{device, graph.raw.nbytes()}};
            co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
            raw_output = allocate_graph_output(graph.raw);
            stream_scope = graph.stream.enter();
        }
        if (plan.rebuild) {
            std::vector<std::pair<Device, std::size_t>> pending;
            if (!plan.verification && !greedy)
                add_growth(pending, device, graph.logits.nbytes(), 8);
            plan.attention->activate_ram_cache(pending.empty() ? 0 : pending.front().second);
            stream_scope.reset();
            co_yield tyloi::GraphRequest{tyloi::GraphPhase::installed, nullptr, std::move(pending)};
            stream_scope = graph.stream.enter();
        }
        replaying = true;
        graph.window->run();
        for (auto& update : next_ple_contexts) {
            update.weights->restore_graph_context(*update.state, std::move(update.next));
            if (update.checkpoint)
                update.weights->bind_graph_checkpoint(*update.state, update.checkpoint->ple_conv,
                                                      std::move(update.prefix), update.position);
        }
        ++graph.replays;
        bool pending_device_work = plan.attention->advance() || !position_history;
        for (std::size_t row = 0; row < requests.size(); ++row) {
            auto& state = *requests[row];
            const auto width = layout.width(row);
            const auto confirmed = confirmed_tokens(row);
            std::shared_ptr<::tyloi::ops::Gdn::VerificationCommit> recurrent_commit;
            if (confirmed && graph.gdn_replay[row])
                recurrent_commit = std::make_shared<RecordedGdnCommit>(graph.gdn_replay[row]);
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
                        weights.gdn->bind_verification_commit(layer.gdn, recurrent_commit, state.cache_pos, width);
                    else
                        weights.gdn->bind_graph_checkpoint(layer.gdn, checkpoint.gdn_conv, checkpoint.gdn_state,
                                                           state.cache_pos + confirmed);
                }
            }
            if (!position_history)
                next_positions[row].narrow(0, next_positions[row].numel() - width, width).copy_(graph.positions[row]);
            state.positions = std::move(next_positions[row]);
            state.cache_pos += width;
        }
        if (pending_device_work)
            graph.stream.publish_to(consumer);
        else if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
            static std::atomic_flag reported{};
            if (!reported.test_and_set(std::memory_order_relaxed))
                std::fprintf(stderr, "runtime_batch_graph_handoff reuse_completed=1\n");
        }
        stream_scope.reset();
        // Keep the owning tensors in a named object across coroutine suspension.
        // GCC can mismanage aggregate temporaries passed directly to co_yield.
        if (raw_output)
            ::tyloi::ops::copy_into(raw_output, graph.raw);
        Output output{graph.greedy_host.defined() ? graph.greedy_host : graph.logits, std::move(raw_output)};
        co_yield std::move(output);
    } catch (const ResourceExhausted& error) {
        if (replaying)
            throw;
        throw GraphMemoryBudgetExceeded(error.what());
    }
}

#include "engine/models/common/qwen4/cuda_batch.inc"

tyloi::StepSequence<tyloi::models::Prefill> qwen4::Model::prefill(tyloi::models::Input input,
                                                                  tyloi::models::State& value,
                                                                  const tyloi::models::ForwardOptions& options,
                                                                  const tyloi::models::PrefillOptions& policy) const {
    if (!prefill_plan(value, policy).layered)
        co_return;
    auto& state = dynamic_cast<qwen4::State&>(value);
    const auto& model = *this;
    auto ids_handle = input.ids;
    auto compute_chunk = policy.compute;
    const bool raw_hidden = input.raw_hidden != nullptr;
    const bool raw_hidden_host = policy.raw_host;
    const auto tap_layers =
        raw_hidden && model.predictor() ? model.predictor()->target_layers() : std::span<const int64_t>{};
    using DenseTensor = ::tyloi::DenseTensor;
    auto ids = ids_handle.dense();
    if (!(ids.dim() == 2 && ids.size(0) == 1 && prefill_plan(state, policy).layered))
        throw std::runtime_error(
            "layer-major prefill requires a bounded single-device Qwen4 chunk and whole-layer cache");
    if (!(compute_chunk > 8))
        throw std::runtime_error("layer-major compute chunk must exceed decode width");
    const auto tokens = ids.size(1);
    compute_chunk = std::min(compute_chunk, tokens);
    const auto cache_start = state.cache_pos;
    const auto maximum = model.metadata.max_position_embeddings;
    if (!(tokens > 0 && cache_start >= 0 && cache_start <= maximum && tokens <= maximum - cache_start))
        throw std::runtime_error("Qwen4 requires unpadded causal cache positions");
    const Device cpu(kCPU);
    std::size_t ple_host = 0, previous = 0;
    for (const auto& block : model.layers) {
        std::size_t current = 0;
        if (block->ple && block->ple->graph_supported()) {
            for (const auto& [target, bytes] : block->ple->graph_stage_growth(compute_chunk, model.device))
                if (target.is_cpu())
                    current = ::tyloi::engine::prefill_budget_add(current, bytes);
        }
        ple_host = std::max(ple_host, ::tyloi::engine::prefill_budget_add(previous, current));
        previous = current;
    }
    const auto raw_rows = tap_layers.empty() ? model.config.streams : int64_t(tap_layers.size());
    const auto raw_host =
        raw_hidden && raw_hidden_host
            ? make_contiguous_view(nullptr, std::array<int64_t, 3>{tokens, model.config.hidden, raw_rows}, kFloat32,
                                   cpu)
                  .nbytes()
            : 0;
    std::vector<tyloi::ops::Qsa::State*> qsa_states;
    for (const auto& layer : state.layers)
        if (layer->qsa)
            qsa_states.push_back(layer->qsa.get());
    std::optional<tyloi::ops::Qsa::HostLoan> host_workspace(std::in_place, qsa_states, std::max(ple_host, raw_host),
                                                            cache_start + tokens, compute_chunk);
    auto growth = state.growth(input, options);
    add_growth(growth, cpu, std::size_t(tokens) * sizeof(int64_t));
    add_growth(growth, cpu, host_workspace->bytes());
    co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, std::move(growth)};

    ids = model.device_ids(ids).dense();
    auto capture = tyloi::ops::ProfileCapture::prefill_once(tokens);
    const auto reserve = std::size_t(1) << 30;
    const auto row_bytes = std::size_t(model.config.hidden) * model.config.streams * sizeof(float) * 8;
    const auto sequence_reserve =
        std::size_t(tokens) * model.config.hidden * sizeof(float) * (model.config.streams * 3 + tap_layers.size() * 2);
    capture.suspend();
    co_yield tyloi::Workspace{reserve + sequence_reserve, nullptr,
                              tyloi::Workspace::Tile{tokens, row_bytes, &compute_chunk}};
    capture.resume();
    tyloi::cuda::ResidentAllocationScope persistent_preamble;
    if (cache_start == 0)
        state.reset(1);
    state.begin_forward();
    auto current = ::tyloi::cuda::arange(cache_start, cache_start + tokens, ids.options());
    if (state.decode_position_delta)
        current = current + state.decode_position_delta;
    auto prepared = std::move(current);
    if ((prepared.dim() == 2 || prepared.dim() == 3) && prepared.size(0) == 4)
        prepared = prepared.narrow(0, 1, 3);
    auto prepared_full =
        state.positions.defined() ? ::tyloi::cuda::cat({state.positions.dense(), prepared}, -1) : prepared;
    if (!((prepared.dim() == 1 || (prepared.dim() == 2 && prepared.size(0) == 3) ||
           (prepared.dim() == 3 && prepared.size(0) == 3 && prepared.size(1) == 1)) &&
          prepared.size(-1) == tokens))
        throw std::runtime_error("Qwen4 positions require [T], [3,T], [4,T], [3,B,T] or [4,B,T]");
    auto cpu_ids = ids.to(::tyloi::kCPU, ::tyloi::kInt64).contiguous();
    host_workspace->prepare();
    const auto first_ids = cpu_ids.narrow(1, 0, compute_chunk);
    const auto prefetch = [&](std::size_t layer) {
        if (layer < model.layers.size() && model.layers[layer]->ple)
            model.layers[layer]->ple->prefetch_tokens(state.layers[layer]->ple, first_ids);
    };
    prefetch(0);
    persistent_preamble.finish();
    DenseTensor hidden = ::tyloi::cuda::empty({1, tokens, model.metadata.hidden_size * model.metadata.hc_mult},
                                              ids.options().dtype(::tyloi::kFloat16));
    for (int64_t begin = 0; begin < tokens; begin += compute_chunk) {
        capture.suspend();
        co_yield tyloi::StepState::advanced;
        capture.resume();
        const auto count = std::min(compute_chunk, tokens - begin);
        auto input =
            model.repeat_hidden(model.embed_tokens(ids.narrow(1, begin, count)), model.metadata.hc_mult).dense();
        if (!(input.scalar_type() == hidden.scalar_type() && input.size(-1) == hidden.size(-1)))
            throw std::runtime_error("layer-major embedding geometry changed");
        hidden.narrow(1, begin, count).copy_(input);
    }
    const auto trace_option = ::tyloi::cuda::options::prefill_layer_major_trace();
    const bool trace = trace_option && *trace_option != 0;
    const auto batch_option = ::tyloi::cuda::options::moe_prefill_expert_batch();
    const bool batch_experts = model.config.experts && (!batch_option || *batch_option != 0);
    const auto bulk_gr_option = ::tyloi::cuda::options::gr_prefill_layer_batch();
    // Long prompts retain the established memory footprint unless explicitly
    // requested; the combined residual tensors have been verified to 16k.
    const bool bulk_gr = batch_experts && (bulk_gr_option ? *bulk_gr_option : tokens <= 16384);
    const auto bulk_gdn_option = ::tyloi::cuda::options::gdn_prefill_layer_batch();
    // Allow 8k chat framing while keeping the extra whole-sequence QKV and
    // gate tensors out of the 16k service path, which also retains MTP weights.
    const bool bulk_gdn = bulk_gr && (bulk_gdn_option ? *bulk_gdn_option : tokens <= 9216);
    const auto projection_rows = batch_experts ? std::min<int64_t>(1024, compute_chunk) : 0;
    const auto batch_tokens_option = ::tyloi::cuda::options::moe_prefill_expert_batch_tokens();
    const int64_t batch_tokens = batch_tokens_option ? *batch_tokens_option : 8192;
    const auto append_tail_option = ::tyloi::cuda::options::moe_prefill_append_tail();
    const bool append_tail = append_tail_option && *append_tail_option;
    const auto expert_batch_count = [&](int64_t remaining) {
        // Chat framing can leave a few tokens beyond the batch boundary.
        // Absorb at most one reference chunk instead of running a second
        // almost-empty routed GEMM for every layer.
        return append_tail && remaining <= batch_tokens + 1024 ? remaining : std::min(batch_tokens, remaining);
    };
    if (batch_experts && batch_tokens < 1024)
        throw std::runtime_error("expert prefill batch must cover at least 1024 tokens");
    const auto started = std::chrono::steady_clock::now();
    std::optional<models::TargetTaps> taps(std::in_place, tap_layers, target_tap_plan.streams(model.metadata.hc_mult),
                                           model.device);
    DenseTensor pending_branch, pending_gate;
    int layer = 0;
    for (auto& block : model.layers) {
        auto& layer_state = *state.layers[layer];
        std::optional<tyloi::ops::Qsa::LayerPrefill> attention_workspace;
        if (layer_state.qsa && tokens > compute_chunk)
            attention_workspace.emplace(*layer_state.qsa, cache_start + tokens);
        capture.suspend();
        co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::begin, tyloi::LayerEvent::Mode::tiled};
        capture.resume();
        prefetch(std::size_t(layer) + 1);
        DenseTensor next_hidden = hidden;
        DenseTensor ffn_inputs, ffn_gate;
        tyloi::ops::Residual::Result attention_result;
        DenseTensor attention_output, tap_input;
        if (bulk_gr) {
            auto& qwen_block = *block;
            DenseTensor source = hidden;
            if (qwen_block.ple) {
                for (int64_t begin = 0; begin < tokens; begin += compute_chunk) {
                    capture.suspend();
                    co_yield tyloi::StepState::advanced;
                    capture.resume();
                    const auto count = std::min(compute_chunk, tokens - begin);
                    auto chunk_ids = ids.narrow(1, begin, count);
                    auto host_ids = cpu_ids.narrow(1, begin, count);
                    if (begin)
                        qwen_block.ple->prefetch_tokens(layer_state.ple, host_ids);
                    auto input =
                        qwen4::prefill_ple(qwen_block, layer_state, hidden.narrow(1, begin, count), chunk_ids, host_ids)
                            .dense();
                    if (begin == 0)
                        source = ::tyloi::cuda::empty(hidden.sizes(), input.options());
                    source.narrow(1, begin, count).copy_(input);
                }
            }
            {
                tyloi::ops::ProfileRange range("prefill.gr_attention");
                if (pending_branch.defined()) {
                    try {
                        attention_result = qwen_block.attention_gr.pre_after(pending_branch, source, pending_gate);
                    } catch (const ResourceExhausted&) {
                        // Optional fusion must not exclude the original in-place
                        // post path when its extra live output cannot be admitted.
                        source =
                            model.layers[layer - 1]->ffn_gr.post(pending_branch, source, pending_gate, source).dense();
                        attention_result = qwen_block.attention_gr.pre(source);
                    }
                } else
                    attention_result = qwen_block.attention_gr.pre(source);
                pending_branch = {};
                pending_gate = {};
                range.finish();
            }
            target_tap_plan.capture_input(*taps, layer, attention_result.mixed);
            if (bulk_gdn && qwen_block.gdn) {
                capture.suspend();
                co_yield tyloi::StepState::advanced;
                capture.resume();
                const tyloi::ops::Gdn::ProjectionScope projection_rows(compute_chunk);
                tyloi::ops::ProfileRange range("prefill.gdn");
                attention_output = qwen_block.gdn->forward(layer_state.gdn, attention_result.mixed, true, 0).dense();
                range.finish();
            }
        }
        for (int64_t begin = 0; begin < tokens; begin += compute_chunk) {
            capture.suspend();
            co_yield tyloi::StepState::advanced;
            capture.resume();
            if (bulk_gdn && block->gdn)
                continue;
            const auto count = std::min(compute_chunk, tokens - begin);
            capture.resume();
            auto chunk_ids = ids.narrow(1, begin, count);
            auto host_ids = cpu_ids.narrow(1, begin, count);
            auto positions = prepared.narrow(-1, begin, count);
            auto full_positions = prepared_full.narrow(-1, 0, cache_start + begin + count);
            if (!bulk_gr && begin && block->ple)
                block->ple->prefetch_tokens(layer_state.ple, host_ids);
            auto input = hidden.narrow(1, begin, count);
            DenseTensor output;
            Tensor attention_input;
            auto* capture_input = bulk_gr ? nullptr : target_tap_plan.input_slot(*taps, layer, attention_input);
            if (bulk_gr) {
                auto& qwen_block = *block;
                auto attention_chunk =
                    qwen4::prefill_attention_core(qwen_block, layer_state,
                                                  attention_result.mixed.dense().narrow(1, begin, count), positions,
                                                  full_positions)
                        .dense();
                if (!attention_output.defined()) {
                    auto shape = attention_chunk.sizes().vec();
                    shape[1] = tokens;
                    attention_output = ::tyloi::cuda::empty(shape, attention_chunk.options());
                }
                attention_output.narrow(1, begin, count).copy_(attention_chunk);
                continue;
            } else if (batch_experts) {
                auto& qwen_block = *block;
                auto mix = qwen4::prefill_attention(qwen_block, layer_state, input, chunk_ids, host_ids, positions,
                                                    full_positions, capture_input);
                if (!ffn_inputs.defined()) {
                    ffn_inputs = ::tyloi::cuda::empty({1, tokens, model.hidden_size()},
                                                      mix.mixed.dense().options().dtype(::tyloi::kFloat16));
                    ffn_gate = ::tyloi::cuda::empty({1, tokens, mix.gate.size(-1)}, mix.gate.dense().options());
                }
                // The MoE casts the router/FFN source to half at this boundary.
                ffn_inputs.narrow(1, begin, count).copy_(mix.mixed.dense().to(::tyloi::kFloat16));
                ffn_gate.narrow(1, begin, count).copy_(mix.gate.dense());
                output = mix.residual.dense();
            } else
                output = qwen4::forward(*block, layer_state, input, chunk_ids, positions, full_positions, 0, host_ids,
                                        begin, tokens, capture_input)
                             .dense();
            if (capture_input) {
                if (!tap_input.defined()) {
                    auto shape = attention_input.dense().sizes().vec();
                    shape[1] = tokens;
                    tap_input = ::tyloi::cuda::empty(shape, attention_input.dense().options());
                }
                tap_input.narrow(1, begin, count).copy_(attention_input.dense());
            }
            // Retain the original rounding at every layer boundary. The next
            // chunk is independent of this input once its cache writes retire.
            if (!(output.sizes() == input.sizes()))
                throw std::runtime_error("layer-major decoder changed hidden shape");
            if (begin == 0 && output.scalar_type() != hidden.scalar_type()) {
                next_hidden = ::tyloi::cuda::empty(hidden.sizes(), output.options());
                if (trace)
                    std::cout << "prefill_layer_major_hidden layer=" << layer << " input_bytes=" << hidden.nbytes()
                              << " output_bytes=" << next_hidden.nbytes() << std::endl;
            }
            if (!(output.scalar_type() == next_hidden.scalar_type()))
                throw std::runtime_error("layer-major decoder output dtype changed within a layer");
            next_hidden.narrow(1, begin, count).copy_(output);
        }
        if (!bulk_gr)
            target_tap_plan.capture_input(*taps, layer, tap_input);
        tap_input = {};
        attention_workspace.reset();
        // Attention's decoded matrices are no longer needed by FFN. Keep
        // reuse within each phase, without retaining both sets at peak memory.
        if (tokens > 9216) {
            capture.suspend();
            co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::clear};
            capture.resume();
        }
        if (bulk_gr) {
            auto& qwen_block = *block;
            tyloi::ops::Residual::Result mix;
            {
                tyloi::ops::ProfileRange range("prefill.gr_ffn_pre");
                mix = qwen_block.ffn_gr.pre_after(attention_output, attention_result.residual, attention_result.gate);
                range.finish();
            }
            ffn_inputs = mix.mixed.dense().to(::tyloi::kFloat16);
            ffn_gate = mix.gate.dense();
            next_hidden = mix.residual.dense();
            attention_result = {};
            attention_output = {};
        }
        if (tokens > 9216) {
            capture.suspend();
            co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::clear};
            capture.resume();
        }
        // The new residual owns the next layer's values. Prior hidden readers
        // have already been submitted before this stream-ordered release.
        if (tokens > 9216)
            hidden = {};
        if (batch_experts) {
            auto& qwen_block = *block;
            DenseTensor ffn_output;
            for (int64_t begin = 0; begin < tokens;) {
                capture.suspend();
                co_yield tyloi::StepState::advanced;
                capture.resume();
                auto count = expert_batch_count(tokens - begin);
                const auto tail = tokens - begin - count;
                // Keep tiny tails in the prefill path to retain shared prefill images.
                if (tail > 0 && tail <= 8)
                    count -= 16 - tail;
                tyloi::ops::ProfileRange range("prefill.ffn");
                auto part = tyloi::models::qwen4::feed_forward(qwen_block, ffn_inputs.narrow(1, begin, count),
                                                               projection_rows, begin, tokens)
                                .dense();
                range.finish();
                if (count == tokens) {
                    ffn_output = std::move(part);
                    break;
                }
                if (!ffn_output.defined()) {
                    auto shape = part.sizes().vec();
                    shape[1] = tokens;
                    ffn_output = ::tyloi::cuda::empty(shape, part.options());
                }
                ffn_output.narrow(1, begin, count).copy_(part);
                begin += count;
            }
            if (!ffn_output.defined())
                throw std::runtime_error("expert prefill produced no output");
            // Keep the branch and gate until the following HC preparation can
            // perform the same FP32 post before normalizing. PLE boundaries and
            // the last layer still materialize the ordinary hidden tensor.
            const bool defer_post = bulk_gr && layer + 1 < int(model.layers.size()) && !model.layers[layer + 1]->ple &&
                                    ffn_output.scalar_type() == kFloat32 && ffn_output.is_contiguous() &&
                                    ffn_gate.scalar_type() == kFloat32 && ffn_gate.is_contiguous() &&
                                    model.layers[layer + 1]->attention_gr.can_chain(next_hidden);
            if (defer_post) {
                pending_branch = std::move(ffn_output);
                pending_gate = ffn_gate;
            } else {
                DenseTensor post_hidden = next_hidden;
                for (int64_t begin = 0; begin < tokens; begin += compute_chunk) {
                    capture.suspend();
                    co_yield tyloi::StepState::advanced;
                    capture.resume();
                    const auto count = std::min(compute_chunk, tokens - begin);
                    const auto destination = post_hidden.narrow(1, begin, count);
                    auto output = qwen_block.ffn_gr
                                      .post(ffn_output.narrow(1, begin, count), next_hidden.narrow(1, begin, count),
                                            ffn_gate.narrow(1, begin, count), destination)
                                      .dense();
                    if (output.data_ptr() == destination.data_ptr())
                        continue;
                    if (begin == 0 && output.scalar_type() != next_hidden.scalar_type())
                        post_hidden = ::tyloi::cuda::empty(next_hidden.sizes(), output.options());
                    if (!(output.scalar_type() == post_hidden.scalar_type()))
                        throw std::runtime_error("expert-batched residual dtype changed");
                    post_hidden.narrow(1, begin, count).copy_(output);
                }
                next_hidden = std::move(post_hidden);
            }
        }
        hidden = std::move(next_hidden);
        capture.suspend();
        co_yield tyloi::LayerEvent{tyloi::LayerEvent::Phase::end};
        capture.resume();
        ++layer;
        if (trace && (layer % 4 == 0 || layer == int(model.layers.size()))) {
            tyloi::models::Prefill report;
            report.phase = tyloi::models::Prefill::Phase::progress;
            report.progress = tyloi::models::Prefill::Progress{
                model.device, tokens, compute_chunk, layer, static_cast<std::int64_t>(model.layers.size()), started};
            capture.suspend();
            co_yield std::move(report);
            capture.resume();
        }
    }
    capture.resume();
    const auto begin = ((tokens - 1) / compute_chunk) * compute_chunk;
    auto finalized = qwen4_finalize_hidden(model, hidden.narrow(1, begin, tokens - begin), 1, tokens - begin);
    finalized = qwen4_last_hidden(std::move(finalized)).unsqueeze(1);
    Tensor raw;
    if (raw_hidden) {
        raw = taps->finish(hidden);
        if (raw_hidden_host)
            raw = raw.dense().to(::tyloi::kCPU);
    }
    taps.reset();
    hidden = {};
    tyloi::models::Prefill result;
    result.mode = tyloi::models::Prefill::Mode::layered;
    result.phase = tyloi::models::Prefill::Phase::computed;
    capture.suspend();
    co_yield result;
    capture.resume();
    result.hidden = std::move(finalized);
    result.raw = std::move(raw);
    capture.suspend();
    host_workspace->collect();
    co_yield tyloi::Workspace{0, &result.hidden, std::nullopt, raw_hidden && !raw_hidden_host ? &result.raw : nullptr};
    capture.resume();
    state.finish_forward(prepared_full, 1, tokens);
    state.cache_pos = cache_start + tokens;
    host_workspace.reset();
    result.phase = tyloi::models::Prefill::Phase::complete;
    capture.suspend();
    co_yield std::move(result);
    capture.resume();
}

} // namespace tyloi::models::qwen4
