#include "engine/backends/cuda/executor/graph/batch_cache.h"
#include "engine/backends/cuda/executor/graph/row_stage.h"
#include "engine/models/replay_plan.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/error.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "batch.h"
#include "support.h"
#include "engine/models/qwen4/batch.h"
#include "engine/models/common/target_taps.h"
#include "engine/models/common/mtp.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/ops/profile.h"
#include <stdexcept>
#include "engine/ops/ops.h"
#include "engine/ops/residual.h"
#include "engine/ops/gdn.h"
#include "engine/backends/cuda/executor/gdn_recorded_replay_batch.h"
#include "engine/ops/qsa.h"
#include "engine/generation/sequence.h"
#include <algorithm>
#include <array>
#include "engine/models/qwen4/runtime_family.h"

namespace tyloi::models::qwen4 {
using namespace ::tyloi::cuda;

static tensor::DenseTensor join_request_outputs(const std::vector<tensor::DenseTensor>& outputs, int64_t axis) {
    if (outputs.size() == 1 && outputs.front().is_contiguous())
        return outputs.front();
    return ::tyloi::cuda::cat(outputs, axis);
}
static BatchGrowth batch_position_growth(const auto& graph, const auto& requests, bool buffered) {
    BatchGrowth growth;
    for (std::size_t row = 0; row < requests.size(); ++row) {
        const auto& current = graph.positions[row];
        const auto& history = requests[row]->positions;
        const auto count = buffered ? ::tyloi::cuda::position_history_growth(
                                          history ? history.dense() : tensor::DenseTensor{}, current,
                                          graph.position_storage[row], graph.model.max_position_embeddings())
                                    : current.numel() + (history ? history.numel() : 0);
        if (count)
            ::tyloi::cuda::add_graph_growth(growth, current.device(), count, sizeof(std::int64_t));
    }
    return growth;
}

struct BatchGraphBuffers {
    BatchDecodeInputs inputs;
    tensor::DenseTensor ids, logits, raw, greedy_host;
    std::vector<tensor::DenseTensor> positions, cache_positions;
    std::vector<std::vector<std::shared_ptr<weights::RowStage>>> ple;
    std::vector<std::vector<GraphCheckpoint>> checkpoints;
    std::vector<tensor::Tensor> gdn_addresses, gdn_checkpoint_addresses;
    std::vector<std::shared_ptr<RecordedGdnReplayBatch>> gdn_replay;
    std::vector<std::vector<tensor::DenseTensor>> gdn_replay_workspace;
};

struct Qwen4BatchDecodeGraph::Impl : BatchGraphCache<BatchGraphBuffers, State, GraphCheckpoint> {
    using Cache = BatchGraphCache<BatchGraphBuffers, State, GraphCheckpoint>;
    qwen4::Model& model;
    DecodeStream stream;
    std::size_t observed_storage_count = 0;
    int64_t captures = 0, replays = 0;
    double capture_ms = 0;
    explicit Impl(qwen4::Model& owner) : Cache(false), model(owner) {}
    std::vector<tensor::Tensor> storage(const std::vector<State*>& rows) const {
        std::vector<tensor::Tensor> owners;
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
        const tensor::DenseTensor undefined;
        bool dense = true;
        const auto append = [&](const tensor::Tensor* tensor) {
            if (const auto* value = tensor->representation<tensor::DenseTensor>())
                observed.push_back(value);
            else if (!tensor->defined())
                observed.push_back(&undefined);
            else
                dense = false;
        };
        // Borrow current representations only for this synchronous check. The
        // retained snapshot still owns every tensor::Tensor; matches checks storage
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
                cuda::add_graph_growth(growth, model.layers[i]->device,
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
    for (const auto* request : requests)
        if (!request || !request->belongs_to(graph.model))
            throw std::invalid_argument("Qwen4 graph state belongs to a different model");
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
                    cuda::add_graph_growth(
                        plan.growth, model.layers[i]->device,
                        model.layers[i]->gdn->request_cache_growth_bytes(requests[row]->layers[i]->gdn));
        }
    }
    for (const auto& [device, bytes] : attention->growth(&plan.pinned_growth))
        cuda::add_graph_growth(plan.growth, device, bytes);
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
                                                                              const tensor::Tensor& host_ids_handle,
                                                                              bool greedy, const Plan& plan,
                                                                              bool prepared) {
    for (const auto* request : requests)
        if (!request || !request->belongs_to(graph_->model))
            throw std::invalid_argument("Qwen4 graph state belongs to a different model");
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

        if (!plan.rebuild && !plan.growth.empty())
            co_yield tyloi::GraphRequest{tyloi::GraphPhase::admit, nullptr, plan.growth, false, plan.pinned_growth};
        if (!host_ids.is_cpu() || !host_ids.is_contiguous() || host_ids.scalar_type() != tensor::kInt64 ||
            host_ids.dim() != 2 || host_ids.size(0) != layout.batch() || host_ids.size(1) != layout.width())
            throw std::invalid_argument("invalid batch graph input tokens");
        const auto device = model.device;
        const auto consumer = ::tyloi::cuda::current_stream(device.index);
        auto stream_scope = graph.stream.enter();
        plan.attention->materialize();
        const bool fresh = !plan.capacities.empty();
        if (plan.rebuild) {
            std::vector<std::pair<tensor::Device, std::size_t>> pinned;
            auto fixed =
                batch_graph_fixed_growth(device, false, std::size_t(host_ids.numel()), plan.experts, &pinned, true,
                                         requests.size() * std::ranges::count_if(model.layers, [](const auto& layer) {
                                             return bool(layer->ple);
                                         }));
            plan.attention->add_indexer_capture_growth(fixed, pinned);
            if (!plan.verification && greedy) {
                const auto bytes = std::size_t(batch) * sizeof(int64_t);
                cuda::add_graph_growth(fixed, tensor::Device(tensor::kCPU), bytes);
                add_graph_pinned_growth(&pinned, device, bytes);
            }
            for (std::size_t i = 0; i < model.layers.size(); ++i) {
                const auto& layer = *model.layers[i];
                for (std::size_t row = 0; row < requests.size(); ++row) {
                    if (layer.ple) {
                        std::size_t pinned_bytes = 0;
                        for (const auto& [target, bytes] :
                             layer.ple->graph_stage_growth(layout.width(row), device, &pinned_bytes))
                            cuda::add_graph_growth(fixed, target, bytes);
                        add_graph_pinned_growth(&pinned, device, pinned_bytes);
                    }
                    if (const auto confirmed = confirmed_tokens(row)) {
                        const GraphCheckpoint empty;
                        const auto& shared =
                            graph.shared_checkpoints.empty() ? empty : graph.shared_checkpoints[row][i];
                        checkpoint_growth(fixed, shared, layer, *requests[row]->layers[i],
                                          layout.width(row) - confirmed,
                                          model.config.variant == Variant::preview ? 0 : layout.width(row), &pinned);
                    }
                }
                if (layer.gdn && batch > 1) {
                    cuda::add_graph_growth(fixed, layer.device, std::size_t(batch) * sizeof(int64_t), 3);
                    cuda::add_graph_growth(fixed, tensor::Device(tensor::kCPU), std::size_t(batch) * sizeof(int64_t),
                                           3);
                }
                if (checkpoints && layer.gdn && batch > 1 && layout.axis() == 0) {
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
            if (batch > 1) {
                for (std::size_t i = 0; i < model.layers.size(); ++i)
                    if (const auto& gdn = model.layers[i]->gdn)
                        for (auto* request : requests)
                            layers[i].emplace_back(gdn.get(), &request->layers[i]->gdn);
            }
            graph.gdn_addresses = ::tyloi::ops::Gdn::prepare_independent_layers(layers);
            graph.inputs.allocate(*graph.window, device, layout.tokens(), true);
            if (!plan.verification && greedy)
                graph.greedy_host =
                    graph.window
                        ->buffer({batch, 1},
                                 tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kInt64).pinned_memory(true))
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
                        graph.checkpoints[row][i] =
                            retain_graph_checkpoint(graph.shared_checkpoints[row][i], weights, layer, width - confirmed,
                                                    model.config.variant == Variant::preview ? 0 : width);
                }
            }
            if (checkpoints && batch > 1 && layout.axis() == 0)
                for (std::size_t layer = 0; layer < model.layers.size(); ++layer)
                    if (const auto& gdn = model.layers[layer]->gdn;
                        gdn && !std::ranges::all_of(graph.checkpoints,
                                                    [&](const auto& row) { return row[layer].records_gdn; }))
                        graph.gdn_checkpoint_addresses[layer] =
                            gdn->prepare_graph_addresses(gdn_rows(layer), layout.width(0));
            if (!prepared)
                graph.window->prepare_pool();
        }
        std::vector<tensor::DenseTensor> host_rows;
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
        std::vector<tensor::DenseTensor> next_positions;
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
                    first, state.positions ? state.positions.dense() : tensor::DenseTensor{}, graph.positions[row],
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
                const auto tap_plan = target_tap_plan(model.config.variant);
                models::TargetTaps taps(plan.target_taps ? draft->target_layers() : std::span<const std::int64_t>{},
                                        tap_plan.streams(model.metadata.hc_mult), model.device);
                std::optional<tyloi::ops::Residual::Result> pending_residual;
                const bool chain_post = batch <= 8;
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
                    tap_plan.capture_input(taps, i, mix.mixed);
                    graph.window->mark(static_cast<int>(i), "attention_core_begin");
                    const bool project_batch = batch > 1;
                    const bool project_gdn = project_batch && block.gdn;
                    const auto projections =
                        project_gdn ? block.gdn->project_inputs(mix.mixed) : std::vector<tensor::Tensor>{};
                    std::vector<tensor::DenseTensor> attended;
                    tensor::DenseTensor attention;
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
                            std::vector<tensor::Tensor> projected;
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
                    if (chain_post && i + 1 < model.layers.size() && !tap_plan.needs_output(taps, i)) {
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
                    tap_plan.capture_output(taps, i, hidden);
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
            } catch (const engine::ResourceExhausted&) {
                // Capture has not accepted a token. Retire its consumers before
                // restoring state, then let admission reject only the newest row.
                graph.clear();
                (void)cudaGetLastError();
                restore();
                throw;
            }
            ++graph.captures;
            graph.capture_ms += graph.window->capture_ms();
        }
        tensor::Tensor raw_output;
        if (plan.retain_raw && graph.raw.defined()) {
            stream_scope.reset();
            BatchGrowth growth{{device, graph.raw.nbytes()}};
            co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
            raw_output = allocate_graph_output(graph.raw);
            stream_scope = graph.stream.enter();
        }
        if (plan.rebuild) {
            std::vector<std::pair<tensor::Device, std::size_t>> pending;
            if (!plan.verification && !greedy)
                cuda::add_graph_growth(pending, device, graph.logits.nbytes(), 8);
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

        stream_scope.reset();
        // Keep the owning tensors in a named object across coroutine suspension.
        // GCC can mismanage aggregate temporaries passed directly to co_yield.
        if (raw_output)
            ::tyloi::ops::copy_into(raw_output, graph.raw);
        Output output{graph.greedy_host.defined() ? graph.greedy_host : graph.logits, std::move(raw_output)};
        co_yield std::move(output);
    } catch (const engine::ResourceExhausted& error) {
        if (replaying)
            throw;
        throw engine::GraphMemoryBudgetExceeded(error.what());
    }
}

namespace {
using VerificationBatch = models::PlannedVerificationBatch<Batch>;
class CudaBatch final : public VerificationBatch {
    using GraphPlan = models::ReplayPlan<Qwen4BatchDecodeGraph::Plan>;

  public:
    CudaBatch(Model& model, const BatchConfig& config) : VerificationBatch(model, config, true) {
        if (config.graph)
            graph_ = std::make_unique<Qwen4BatchDecodeGraph>(model);
    }
    void release(BatchState& request) override {
        verification_plan_.reset();
        if (auto* state = state_if<State>(request.target(), model_); state && graph_)
            graph_->release(*state);
    }
    bool pause_decode(BatchState& request) override {
        auto* state = state_if<State>(request.target(), model_);
        return state && graph_ && graph_->pause(*state);
    }
    tensor::Tensor decode(std::span<const BatchRow> rows, tensor::Tensor ids, const tensor::Tensor& host_ids) override {
        const auto count = active(rows).size();
        auto policy = cuda::Executor::current_ffn();
        policy.batch_serial = count > 8;
        auto scope = cuda::Executor::current().enter(policy);
        return Batch::decode(rows, std::move(ids), host_ids);
    }
    void prefetch_decode_rows(std::span<const BatchRow> rows) override {
        if (!graph_ || model_.config.ple_layers.empty())
            return;
        for (const auto& row : rows)
            if (row.eligible) {
                auto* state = state_if<State>(row.state ? row.state->target() : nullptr, model_);
                if (!state)
                    continue;
                const std::array<std::int64_t, 1> token{row.token};
                const auto ids =
                    ::tyloi::ops::reshape(::tyloi::ops::tensor(token, tensor::Device(tensor::kCPU)), {1, 1});
                model_.prefetch_token_rows(*state, ids, true);
            }
    }
    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow> rows, bool greedy) override {
        if (!graph_)
            co_return;
        const bool retain_raw =
            std::ranges::any_of(rows, [](const auto& row) { return row.eligible && row.raw_output; });
        std::vector<std::int64_t> maximum_verification_widths;
        if (std::ranges::any_of(rows,
                                [](const auto& row) { return row.eligible && row.maximum_verification_width > 1; })) {
            maximum_verification_widths.reserve(rows.size());
            for (const auto& row : rows)
                if (row.eligible)
                    maximum_verification_widths.push_back(row.maximum_verification_width);
        }
        auto job = graph_->plan(active(rows), greedy, {}, retain_raw, maximum_verification_widths);
        std::optional<Qwen4BatchDecodeGraph::Plan> layout;
        while (auto step = job.next()) {
            if (step.graph)
                co_yield *step.graph;
            else if (step.value)
                layout = std::move(*step.value);
            else
                co_yield step.state;
        }
        if (!layout)
            co_return;
        auto plan = std::make_unique<GraphPlan>();
        plan->growth = layout->growth;
        plan->pinned_growth = layout->pinned_growth;
        plan->rebuild = layout->rebuild;
        plan->restores_routed_on_install = layout->rebuild && !layout->verification;
        plan->layout = std::move(*layout);
        plan->refresh_layout = [this](auto& layout, std::span<const BatchRow> rows, bool greedy) {
            const bool retain_raw =
                std::ranges::any_of(rows, [](const auto& row) { return row.eligible && row.raw_output; });
            return graph_ && graph_->refresh(layout, active(rows), greedy, retain_raw);
        };
        plan->complete_layout = [this](auto& layout) {
            if (graph_)
                graph_->completed(layout);
        };
        co_yield std::unique_ptr<Plan>(std::move(plan));
    }
    StepSequence<std::optional<tensor::Tensor>> capture(std::span<const BatchRow> rows, const tensor::Tensor& host_ids,
                                                        bool greedy, const Plan& plan) override {
        const auto& layout = static_cast<const GraphPlan&>(plan).layout;
        bool prepared = false;
        if (layout.rebuild)
            co_yield GraphRequest{GraphPhase::prepare, &prepared};
        auto requests = active(rows);
        std::optional<tensor::Tensor> result;
        auto job = graph_->run(requests, host_ids, greedy, layout, prepared);
        for (;;) {
            StepResult<Qwen4BatchDecodeGraph::Output> step;
            {
                auto policy = cuda::Executor::current_ffn();
                policy.batch_serial = requests.size() > 8;
                auto scope = cuda::Executor::current().enter(policy);
                step = job.next();
            }
            if (!step)
                break;
            if (step.graph)
                co_yield *step.graph;
            else if (step.value) {
                std::int64_t index = 0;
                for (const auto& row : rows)
                    if (row.eligible) {
                        if (row.raw_output)
                            *row.raw_output = layout.tokens.row(step.value->raw.dense(), index);
                        ++index;
                    }
                result = std::move(step.value->logits);
            } else
                co_yield step.state;
        }
        co_yield std::move(result);
    }
    StepSequence<std::vector<Decoded>> verify(std::vector<BatchState*> batch, std::vector<tensor::Tensor> ids,
                                              std::span<const VerificationRow> verification) override {
        std::vector<State*> requests;
        Qwen4BatchDecodeGraph::Plan* layout = nullptr;
        if (graph_ && !ids.empty() && batch.size() == ids.size() && verification.size() == ids.size() &&
            std::ranges::all_of(
                ids, [](const auto& row) { return row.dim() == 2 && row.size(0) == 1 && row.size(1) > 0; })) {
            for (auto* row : batch)
                requests.push_back(&checked_state<State>(row ? row->target() : nullptr, model_));
            std::vector<std::int64_t> widths, maximum_verification_widths;
            widths.reserve(ids.size());
            maximum_verification_widths.reserve(ids.size());
            for (const auto& row : ids)
                widths.push_back(row.size(1));
            for (const auto& row : verification)
                maximum_verification_widths.push_back(row.maximum_verification_width);
            layout = verification_plan_.reuse(requests, widths, maximum_verification_widths, [&](auto& value) {
                return graph_->refresh(value, requests, false, true);
            });
            if (layout)
                ++verification_plan_reuses_;
            else {
                auto planner = graph_->plan(requests, false, widths, false, maximum_verification_widths);
                while (auto step = planner.next()) {
                    if (step.graph)
                        co_yield *step.graph;
                    else if (step.value)
                        layout = verification_plan_.replace(std::move(*step.value), requests, widths,
                                                            maximum_verification_widths);
                    else
                        co_yield step.state;
                }
            }
        }
        if (!layout) {
            auto growth = graph_exit_growth();
            if (!growth.empty())
                co_yield GraphRequest{GraphPhase::admit, nullptr, std::move(growth)};
            clear();
            auto fallback = verify_fallback(std::move(batch), std::move(ids), verification);
            while (auto step = fallback.next())
                co_yield std::move(step);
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
            if (!step)
                break;
            if (step.graph)
                co_yield *step.graph;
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
            } else
                co_yield step.state;
        }
    }
    BatchGrowth graph_exit_growth() const override { return graph_ ? graph_->exit_growth() : BatchGrowth{}; }
    bool release_verification_workspace() override { return graph_ && graph_->release_verification_workspace(); }
    bool pause_graphs() override { return graph_ && graph_->pause_all(); }
    bool release_cached_graph() override { return graph_ && graph_->evict_cached(); }
    void clear() override {
        verification_plan_.reset();
        if (graph_)
            graph_->clear();
    }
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

} // namespace tyloi::models::qwen4
