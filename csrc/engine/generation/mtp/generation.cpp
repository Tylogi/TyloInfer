#include "engine/generation/mtp/generation.h"
#include "engine/ops/tree.h"
#include "engine/generation/mtp/history_lookup.h"
#include "engine/generation/mtp/policy.h"
#include "engine/generation/mtp/sampling.h"
#include "engine/generation/mtp/state.h"
#include "engine/generation/decode.h"
#include "engine/generation/prefill/prefill.h"
#include "engine/generation/prefill/activity.h"
#include "engine/generation/prefill/budget.h"
#include "engine/generation/sampling.h"
#include "engine/models/causal_model.h"
#include "engine/models/common/mtp.h"
#include "engine/models/source/model.h"
#include "engine/requests/policy.h"
#include "engine/weights/cache/cache.h"
#include "engine/weights/cache/workspace.h"
#include "engine/memory/budget.h"
#include "engine/executor.h"
#include "engine/ops/ops.h"
#if TYLOINFER_HAS_CUDA
#include "engine/backends/cuda/native/determinism.h"
#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#endif

#include <algorithm>
#include <array>
#include <chrono>
#include <cstdint>
#include <exception>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <vector>

namespace tyloi::engine {
bool mtp::rollback_target(models::State& state, std::int64_t accepted, bool graph_enabled, Executor& executor,
                          weights::Cache& weights, Budget& budget, Device device) {
    auto scope = executor.enter();
    if (!graph_enabled) {
#if TYLOINFER_HAS_CUDA
        cuda::RecurrentCopyBatch copies(device.is_cuda());
#endif
        state.rollback_speculative(accepted);
#if TYLOINFER_HAS_CUDA
        copies.flush();
#endif
        return false;
    }
    Capture capture(executor, weights, budget, device);
    auto job = state.rollback_steps(accepted);
    std::optional<bool> result;
    bool observed = false;
    try {
        for (;;) {
            StepResult<bool> step;
            {
#if TYLOINFER_HAS_CUDA
                cuda::RecurrentCopyBatch copies(device.is_cuda());
#endif
                step = job.next();
#if TYLOINFER_HAS_CUDA
                copies.flush();
#endif
            }
            if (!step)
                break;
            if (result || step.layer || step.workspace || bool(step.graph) == bool(step.value))
                throw std::logic_error("invalid MTP rollback graph event");
            observed = true;
            if (step.graph)
                capture.step(std::move(*step.graph));
            else
                result = *step.value;
        }
        if (!result)
            throw std::logic_error("MTP rollback graph ended without a result");
        if (executor.requires_state_on_submit())
            executor.submit(state.storage());
        capture.finish();
        job = {};
        return *result;
    } catch (...) {
        auto failure = std::current_exception();
        try {
            capture.drain();
        } catch (...) {
        }
        job = {};
        if (observed)
            try {
                budget.reserve(state.graph_exit_growth());
                state.release_graphs();
            } catch (...) {
            }
        std::rethrow_exception(failure);
    }
}

mtp::PrimedHistory mtp::prime_history(const models::Mtp& model, models::MtpState& state, Executor& target_execution,
                                      Executor& predictor_execution, weights::Cache& weights, Budget& budget,
                                      Device device, Tensor hidden, Tensor ids, Tensor positions,
                                      models::ForwardOptions options, bool measure) {
    options.serial_experts = false;
    const auto wanted = std::min(ids.size(1), max_prefill_compute_chunk);
    auto rows = std::min(wanted, model.prefill_chunk_size(wanted));
    if (rows <= 0)
        throw std::logic_error("invalid predictor prefill chunk");
    if (wanted > rows && model.prefill_workspace_bytes(wanted)) {
        const auto memory = target_execution.memory({&device, 1}).front();
        const auto admits = [&](std::int64_t candidate) {
            if (candidate <= rows)
                return true;
            auto bytes = model.prefill_workspace_bytes(candidate);
            if (!bytes || bytes > memory.allocatable)
                return false;
            const auto hidden_rows = ops::slice(hidden, 1, 0, candidate);
            const auto id_rows = ops::slice(ids, 1, 0, candidate);
            const auto pos_rows = positions ? ops::slice(positions, -1, 0, candidate) : Tensor{};
            for (const auto& [placement, growth] : model.growth(state, hidden_rows, id_rows, pos_rows, options)) {
                if (!growth)
                    continue;
                if (placement != device && !(memory.pool && placement.is_cpu()))
                    return false;
                bytes = prefill_budget_add(bytes, growth);
            }
            return bytes <= memory.allocatable;
        };
        rows = std::max(rows, select_prefill_chunk(wanted, admits));
    }
    if (rows != ids.size(1)) {
        hidden = ops::slice(hidden, 1, 0, rows);
        ids = ops::slice(ids, 1, 0, rows);
        if (positions)
            positions = ops::slice(positions, -1, 0, rows);
    }
    ids = ops::contiguous(ids);
    budget.reserve(model.growth(state, hidden, ids, positions, options));
    auto scope = ops::dense_scope(&predictor_execution, device);
    auto timer = measure ? predictor_execution.timer() : nullptr;
    std::optional<weights::Loan> workspace;
    if (const auto bytes = model.prefill_workspace_bytes(ids.size(1)))
        workspace.emplace(weights, bytes);
    double elapsed = 0;
    {
        auto result = model.prefill(state, ops::copy(hidden, device), ids, positions, options);
        if (predictor_execution.requires_state_on_submit())
            predictor_execution.submit(state.storage());
        if (timer) {
            timer->stop({result.sample_hidden, result.chain_hidden, result.sample_logits, result.sample_compact});
            elapsed = timer->elapsed_ms();
        } else {
            const std::array<Tensor, 4> roots{result.sample_hidden, result.chain_hidden, result.sample_logits,
                                              result.sample_compact};
            predictor_execution.submit(roots);
        }
    }
    if (workspace)
        workspace->finish();
    return {rows, elapsed};
}

namespace {
template <class T>
std::optional<T> drive_draft(StepSequence<T> job, int64_t depth, bool& initialized,
                             std::span<models::MtpState* const> predictors, Executor& predictor_execution,
                             weights::Cache& weights, Budget& budget, Device device,
                             models::MtpStepMode mode = models::MtpStepMode::full, std::span<const int> depths = {}) {
    auto scope = ops::dense_scope(&predictor_execution, device);
    Capture capture(predictor_execution, weights, budget, device);
    std::optional<T> result;
    std::vector<Tensor> outputs(4);
    bool admitted = false;
    try {
        while (auto step = job.next()) {
            if (result || step.layer || step.workspace || bool(step.graph) == bool(step.value))
                throw std::logic_error("invalid MTP draft graph event");
            if (step.graph) {
                admitted = true;
                initialized = initialized || step.graph->phase == GraphPhase::ready;
                capture.step(std::move(*step.graph));
            } else {
                if constexpr (std::is_same_v<T, models::MtpDraft>) {
                    auto& output = outputs[0] = step.value->ids;
                    if (!output || output.device() != device || output.scalar_type() != kInt64 || output.dim() != 2 ||
                        output.size(0) != 1 || output.size(1) != depth + 1)
                        throw std::logic_error("incomplete MTP verification window");
                } else if constexpr (std::is_same_v<T, std::vector<models::MtpDraft>>) {
                    if (step.value->size() != predictors.size() || depths.size() != predictors.size())
                        throw std::logic_error("greedy draft batch returned the wrong row count");
                    outputs.clear();
                    for (std::size_t i = 0; i < step.value->size(); ++i) {
                        const auto& output = step.value->at(i).ids;
                        if (!output || output.device() != device || output.scalar_type() != kInt64 ||
                            output.dim() != 2 || output.size(0) != 1 || output.size(1) != depths[i] + 1)
                            throw std::logic_error("incomplete batched MTP verification window");
                        outputs.push_back(output);
                    }
                } else if constexpr (std::is_same_v<T, std::vector<models::MtpTree>>) {
                    if (step.value->size() != predictors.size() || depths.size() != predictors.size())
                        throw std::logic_error("tree draft batch returned the wrong row count");
                    outputs.clear();
                    for (std::size_t i = 0; i < step.value->size(); ++i) {
                        const auto& tree = step.value->at(i);
                        (void)ops::tree_depths(tree.parents, 16, depths[i] + 1);
                        if (tree.tokens.size() != tree.parents.size() || tree.reach.size() != tree.parents.size())
                            throw std::logic_error("incomplete MTP tree proposal");
                    }
                } else if constexpr (std::is_same_v<T, models::MtpStep>) {
                    outputs = {step.value->sample_hidden, step.value->chain_hidden, step.value->sample_logits,
                               step.value->sample_compact};
                    if (mode == models::MtpStepMode::history) {
                        if (outputs[0] || outputs[1] || outputs[2] || outputs[3])
                            throw std::logic_error("MTP history graph returned output tensors");
                    } else {
                        const auto rows = mode == models::MtpStepMode::tail ? 1 : depth;
                        for (int i = 0; i < 2; ++i)
                            if (!outputs[i] || outputs[i].device() != device || outputs[i].dim() != 3 ||
                                outputs[i].size(0) != 1 || outputs[i].size(1) != rows)
                                throw std::logic_error("incomplete MTP predictor step");
                        if (outputs[2] && outputs[2].device() != device)
                            throw std::logic_error("MTP predictor logits are on the wrong device");
                        if (outputs[3] && (!outputs[2] || !outputs[3].device().is_cpu() || outputs[3].is_encoded() ||
                                           outputs[3].scalar_type() != kInt64 || outputs[3].dim() != 2 ||
                                           outputs[3].size(0) != 1 || outputs[3].size(1) != 64))
                            throw std::logic_error("invalid MTP predictor compact output");
                    }
                } else if constexpr (std::is_same_v<T, std::vector<Tensor>>) {
                    if (step.value->size() != predictors.size() || depths.size() != predictors.size())
                        throw std::logic_error("block predictor batch returned the wrong row count");
                    outputs = *step.value;
                    for (std::size_t i = 0; i < outputs.size(); ++i) {
                        const auto& output = outputs[i];
                        if (!output || output.device() != device || output.dim() != 3 || output.size(0) != 1 ||
                            output.size(1) != depths[i])
                            throw std::logic_error("block predictor batch returned an incomplete draft");
                    }
                } else if constexpr (std::is_same_v<T, std::vector<models::MtpStep>>) {
                    if (step.value->size() != predictors.size())
                        throw std::logic_error("MTP graph batch returned the wrong row count");
                    outputs.clear();
                    for (const auto& row : *step.value) {
                        for (const auto& hidden : {row.sample_hidden, row.chain_hidden})
                            if (!hidden || hidden.device() != device || hidden.dim() != 3 || hidden.size(0) != 1 ||
                                hidden.size(1) != depth)
                                throw std::logic_error("incomplete MTP predictor batch row");
                        if (row.sample_logits && row.sample_logits.device() != device)
                            throw std::logic_error("MTP batch logits are on the wrong device");
                        outputs.insert(outputs.end(),
                                       {row.sample_hidden, row.chain_hidden, row.sample_logits, row.sample_compact});
                    }
                } else {
                    auto& output = outputs[0] = *step.value;
                    if (!output || output.dim() != 3 || output.size(0) != 1 || output.size(1) != depth)
                        throw std::runtime_error("block predictor returned an incomplete draft");
                }
                result = std::move(*step.value);
            }
        }
        if (admitted && !result)
            throw std::logic_error("MTP draft graph ended without a result");
        if (result) {
            if (predictor_execution.requires_state_on_submit())
                for (auto* predictor : predictors) {
                    auto storage = predictor->storage();
                    if (device.is_metal())
                        outputs.insert(outputs.end(), storage.begin(), storage.end());
                    else
                        predictor_execution.submit(storage);
                }
            predictor_execution.submit(outputs);
        }
        capture.finish();
    } catch (...) {
        try {
            capture.drain();
        } catch (...) {
        }
        job = {};
        for (auto* predictor : predictors)
            predictor->release_graphs();
        throw;
    }
    return result;
}
} // namespace

Tensor mtp::run_block_draft(const models::Mtp& model, models::MtpState& predictor, Executor& execution,
                            weights::Cache& weights, Budget& budget, Device device, const Tensor& ids, int depth,
                            bool graph, const Tensor& context, bool& initialized) {
    if (context)
        budget.reserve(model.target_context_growth(predictor, predictor.position(), context.size(1)));
    const std::array predictors{&predictor};
    auto result = drive_draft(model.draft_block(predictor, ids, depth, graph, context), depth, initialized, predictors,
                              execution, weights, budget, device);
    if (!result)
        throw std::logic_error("MTP block draft ended without a result");
    return std::move(*result);
}

std::vector<Tensor> mtp::run_block_draft_batch(const models::Mtp& model, std::span<const models::MtpBlockRow> rows,
                                               bool graph, Executor& execution, weights::Cache& weights, Budget& budget,
                                               Device device, bool& initialized) {
    if (rows.size() < 2)
        return {};
    std::vector<models::MtpState*> predictors;
    std::vector<int> depths;
    for (const auto& row : rows) {
        if (!row.state || !row.state->belongs_to(model) || row.depth < 1 ||
            std::ranges::find(predictors, row.state) != predictors.end())
            throw std::invalid_argument("invalid block predictor batch row");
        predictors.push_back(row.state);
        depths.push_back(row.depth);
        if (row.context)
            budget.reserve(model.target_context_growth(*row.state, row.state->position(), row.context.size(1)));
    }
    auto result = drive_draft(model.draft_blocks(rows, graph), 0, initialized, predictors, execution, weights, budget,
                              device, models::MtpStepMode::full, depths);
    return result ? std::move(*result) : std::vector<Tensor>{};
}

std::unique_ptr<mtp::DepthPolicy> mtp::make_depth_policy(const models::Mtp& predictor, int maximum, PolicyState& state,
                                                         DepthCost cost) {
#if TYLOINFER_HAS_CUDA
    if (cuda::deterministic()) {
        // Use the request's effective limit, including model and sampling constraints.
        const int fixed = fixed_draft_depth(maximum);
        return std::make_unique<AdaptivePolicy>(maximum, &state, false, false, fixed ? fixed : maximum,
                                                predictor.blockwise_drafting(), false);
    }
#endif
    return predictor.depth_policy(maximum, state, cost);
}

mtp::DepthCost mtp::depth_cost(const models::Info& info, const weights::Cache& weights, bool graph_enabled) {
    const auto routing = weights.routing();
    return {graph_enabled && info.decode_graph, routing.shared_slots || routing.needs_expert_staging ||
                                                    routing.storage_misses || info.streamed_weights ||
                                                    info.streamed_kv};
}

models::MtpDraft mtp::run_greedy_draft(const models::CausalModel& target, const models::Mtp& model, models::MtpRow row,
                                       int depth, const models::ForwardOptions& options, Executor& execution,
                                       weights::Cache& weights, Budget& budget, Device device) {
    auto& predictor = *row.state;
    bool initialized = false;
    const std::array predictors{&predictor};
    auto result = drive_draft(model.greedy_draft(target, std::move(row), depth, options), depth, initialized,
                              predictors, execution, weights, budget, device);
    if (!result)
        return {};
    result->initialized |= initialized;
    return std::move(*result);
}

std::vector<models::MtpDraft> mtp::run_greedy_draft_batch(const models::CausalModel& target, const models::Mtp& model,
                                                          std::span<const models::MtpGreedyRow> rows,
                                                          const models::ForwardOptions& options, Executor& execution,
                                                          weights::Cache& weights, Budget& budget, Device device) {
    if (rows.empty())
        return {};
    std::vector<models::MtpState*> predictors;
    std::vector<int> depths;
    for (const auto& row : rows) {
        if (!row.state || !row.state->belongs_to(model) || row.depth < 1 || row.depth > model.maximum_draft_depth() ||
            row.anchor < 0 || std::find(predictors.begin(), predictors.end(), row.state) != predictors.end())
            throw std::invalid_argument("invalid greedy predictor batch row");
        predictors.push_back(row.state);
        depths.push_back(row.depth);
    }
    std::vector<std::pair<Device, std::size_t>> growth;
    for (const auto& row : rows)
        if (row.context)
            for (const auto& [placement, bytes] :
                 model.target_context_growth(*row.state, row.state->position(), row.context.size(1))) {
                auto found = std::find_if(growth.begin(), growth.end(),
                                          [&](const auto& value) { return value.first == placement; });
                if (found == growth.end())
                    growth.emplace_back(placement, bytes);
                else
                    found->second = prefill_budget_add(found->second, bytes);
            }
    if (!growth.empty())
        budget.reserve(growth);
    bool initialized = false;
    auto result = drive_draft(model.greedy_draft_batch(target, rows, options), 0, initialized, predictors, execution,
                              weights, budget, device, models::MtpStepMode::full, depths);
    if (!result)
        return {};
    for (auto& row : *result)
        row.initialized |= initialized;
    return std::move(*result);
}

std::vector<models::MtpTree> mtp::run_greedy_tree_batch(const models::CausalModel& target, const models::Mtp& model,
                                                        std::span<const models::MtpGreedyRow> rows,
                                                        std::span<const models::MtpTreeInput> inputs,
                                                        const models::ForwardOptions& options, Executor& execution,
                                                        weights::Cache& weights, Budget& budget, Device device) {
    if (rows.size() != inputs.size())
        throw std::invalid_argument("tree proposal input count differs");
    if (rows.empty())
        return {};
    std::vector<models::MtpState*> predictors;
    std::vector<int> depths;
    for (std::size_t i = 0; i < rows.size(); ++i) {
        const auto& row = rows[i];
        if (!row.state || !row.state->belongs_to(model) || row.context || row.depth < 1 ||
            row.depth > model.maximum_draft_depth() || row.depth != inputs[i].depth || inputs[i].rows < 1 ||
            inputs[i].rows > 16 || std::find(predictors.begin(), predictors.end(), row.state) != predictors.end())
            throw std::invalid_argument("invalid greedy tree draft row");
        predictors.push_back(row.state);
        depths.push_back(row.depth);
    }
    bool initialized = false;
    auto result = drive_draft(model.greedy_tree_batch(target, rows, inputs, options), 0, initialized, predictors,
                              execution, weights, budget, device, models::MtpStepMode::full, depths);
    if (!result)
        return {};
    for (auto& tree : *result)
        tree.initialized |= initialized;
    return std::move(*result);
}

std::optional<models::MtpStep> mtp::run_predictor_graph(const models::CausalModel& target, const models::Mtp& model,
                                                        models::MtpRow row, models::MtpStepMode mode,
                                                        const models::ForwardOptions& options, Executor& execution,
                                                        weights::Cache& weights, Budget& budget, Device device,
                                                        bool& initialized) {
    if (!row.state || !row.hidden || row.hidden.device() != device)
        return std::nullopt;
    auto& predictor = *row.state;
    const auto tokens = row.ids.size(1);
    const std::array predictors{&predictor};
    return drive_draft(model.graph_step(target, std::move(row), mode, options), tokens, initialized, predictors,
                       execution, weights, budget, device, mode);
}

std::optional<std::vector<models::MtpStep>>
mtp::run_predictor_batch_graph(const models::CausalModel& target, const models::Mtp& model,
                               std::span<const models::MtpRow> rows, const models::ForwardOptions& options,
                               Executor& execution, weights::Cache& weights, Budget& budget, Device device,
                               bool& initialized) {
    if (rows.empty())
        return std::nullopt;
    if (rows.size() == 1) {
        auto result =
            run_predictor_graph(target, model, rows.front(),
                                rows.front().ids.size(1) > 1 ? models::MtpStepMode::tail : models::MtpStepMode::full,
                                options, execution, weights, budget, device, initialized);
        if (!result)
            return std::nullopt;
        return std::vector<models::MtpStep>{std::move(*result)};
    }
    std::vector<models::MtpState*> predictors;
    for (const auto& row : rows) {
        if (!row.state || !row.hidden || row.hidden.device() != device)
            return std::nullopt;
        predictors.push_back(row.state);
    }
    return drive_draft(model.graph_batch_step(target, rows, options), 1, initialized, predictors, execution, weights,
                       budget, device);
}

namespace {
struct MtpOps {
    using Tensor = ::tyloi::Tensor;
    const models::CausalModel& model;
    models::State& state;
    Executor& executor;
    Executor& predictor_execution;
    weights::Cache& weights;
    Budget& budget;
    const ModelSource* source;
    models::Info info;
    models::Mtp& mtp;
    models::MtpState& predictor;
    mtp::State& mtp_state;
    const models::Prepared* prepared;
    Device device;
    models::ForwardOptions options;
    bool profile;
    InferenceOutput& output;
    std::int64_t prefill_chunk_size;
    bool graph_enabled;
    Tensor input_ids, counts, known_ids_host, known_ids_device;
    Tensor projected_predictor_hidden, projected_predictor_logits, projected_predictor_compact;
    Tensor projected_target_hidden, projected_target_logits, projected_target_compact;
    Tensor projected_target_ids;
    std::vector<std::int32_t> projected_target_tokens;
    int32_t projected_predictor_greedy = -1;
    std::optional<Sampler> sampler_;
    bool penalties = false;
    bool dense_restore_pending = false;
    int maximum_depth = 0;
    bool target_maintenance = false;
    bool predictor_maintenance = false;
    std::uint64_t target_graph_captures = 0, target_transfer_bytes = 0;
    std::int64_t target_extent = 0, target_end = 0;
    std::optional<std::size_t> deferred_routed_restore;
    std::array<double, 6> target_profile{};
    weights::Cache::Routes target_routes;

    std::array<double, 6> target_costs() const {
        const auto timing = weights.routed_timings();
        std::array<double, 6> result{double(timing.packing_ns) / 1e6, double(timing.cpu_math_ns) / 1e6,
                                     double(timing.cpu_wait_ns) / 1e6, double(timing.evacuation_ns) / 1e6};
        if (source) {
            const auto io = source->file_read_stats();
            result[4] = double(io.read_nanoseconds) / 1e6;
            result[5] = double(io.physical_bytes) / 1048576.0;
        }
        return result;
    }
    void begin_target_routes(int rows) {
        // Residency can only change between speculative route transactions.
        weights.admit_routes(device);
        target_routes.begin(weights, rows);
    }
    void resolve_target_routes(int rows, bool cancelled) {
        target_routes.resolve(rows, cancelled);
        if (const auto remaining = std::exchange(deferred_routed_restore, std::nullopt); remaining && !cancelled)
            weights.restore_graph_residency(device, *remaining);
        else if (!cancelled)
            weights.schedule_route_admission(device);
    }
    bool take_target_maintenance() {
        const auto captures = weights.activity().graph_captures;
        const bool changed = target_maintenance || captures != target_graph_captures;
        target_graph_captures = captures;
        target_maintenance = false;
        return changed;
    }
    bool retains_partial_target_prefix(int accepted) const {
        return state.retains_partial_prefix(accepted) || mtp.retains_partial_target_prefix();
    }
    void rollback_target(std::int64_t accepted) {
        const bool initialized =
            mtp::rollback_target(state, accepted, graph_enabled, executor, weights, budget, device);
        target_maintenance = target_maintenance || initialized;
    }
    void initialize(const std::vector<int64_t>& prompt, const MfqSamplingParams& sampling) {
        input_ids = ids_for(prompt);
        const auto prefix = std::min<std::int64_t>(prompt.size(), info.max_context);
        const auto growth = std::clamp<std::int64_t>(sampling.max_tokens, 0, info.max_context - prefix);
        target_end = prefix + growth;
        target_extent = decode_bucket(target_end, info.max_context);
        sampler_.emplace(sampling, device);
        penalties = sampler().has_penalties();
        if (penalties) {
            counts = ops::zeros({info.vocab_size}, TensorOptions().device(device).dtype(kInt32));
            ops::add_token_counts(counts, input_ids);
        }
    }
    Sampler& sampler() { return *sampler_; }
    static void add_counts(Tensor counts, const Tensor& ids) { ops::add_token_counts(counts, ids); }
    static bool defined(const Tensor& value) { return value.defined(); }
    static int64_t size(const Tensor& value, int axis) { return value.size(axis); }
    static int rank(const Tensor& value) { return value.dim(); }
    Tensor clone(const Tensor& value) const { return value.is_cpu() ? ops::copy(value, device) : ops::clone(value); }
    static Tensor slice(const Tensor& value, int axis, int64_t offset, int64_t length) {
        return ops::contiguous(ops::slice(value, axis, offset, offset + length));
    }
    static Tensor reshape(Tensor value, std::initializer_list<int64_t> shape) { return ops::reshape(value, shape); }
    static Tensor concatenate(const std::vector<Tensor>& values, int axis) {
        if (std::any_of(values.begin(), values.end(), [](const auto& value) { return value.is_cpu(); })) {
            auto host = values;
            for (auto& value : host)
                value = ops::copy(value, Device(kCPU));
            return ops::contiguous(ops::cat(host, axis));
        }
        return ops::contiguous(ops::cat(values, axis));
    }
    Tensor forward(models::Input input) {
        exit_unmanaged_graph(state, weights, budget);
        budget.reserve(state.growth(input, options));
        auto scope = executor.enter();
        auto* raw = input.raw_hidden;
        auto hidden = model.forward(std::move(input), state, options);
        if (!hidden.defined())
            throw std::runtime_error("model forward returned no hidden tensor");
        if (executor.requires_state_on_submit())
            executor.submit(state.storage());
        const std::array<Tensor, 2> outputs{hidden, raw ? *raw : Tensor{}};
        executor.submit(outputs);
        return hidden;
    }
    std::int64_t verification_width_at(std::int64_t position) const {
        return mtp.split_target_verification()
                   ? 0
                   : std::clamp<std::int64_t>(target_end - position, 1, std::int64_t(maximum_depth) + 1);
    }
    Tensor target_forward(Tensor ids, Tensor* raw = nullptr, int64_t confirmed = 0, bool queued = false) {
        if (!confirmed)
            weights.admit_routes(device);
        target_transfer_bytes = 0;
        const auto before = weights.activity().streamed_bytes;
        const auto costs = profile ? target_costs() : std::array<double, 6>{};
        models::Input input;
        input.ids = std::move(ids);
        input.raw_hidden = raw;
        input.confirmed = confirmed;
        if (same_view(input.ids, known_ids_device))
            input.host_ids = known_ids_host;
        Tensor hidden;
        projected_target_hidden = {};
        projected_target_logits = {};
        projected_target_compact = {};
        projected_target_ids = {};
        projected_target_tokens.clear();
        const bool restore_dense = std::exchange(dense_restore_pending, false) && budget.retire_borrowed_dense_graphs();
        std::optional<std::size_t> replay_growth;
        if (restore_dense) {
            const auto width = std::min(std::int64_t(maximum_depth) + 1, info.max_context - state.position());
            replay_growth = std::size_t(info.vocab_size) * sizeof(float);
            if (width > input.shape().second) {
                if (const auto workspace = state.verification_workspace_bytes(device, width)) {
                    *replay_growth = prefill_budget_add(*replay_growth, *workspace);
                    for (std::int64_t rows = 2; rows <= width; ++rows)
                        *replay_growth = prefill_budget_add(*replay_growth, std::size_t(info.vocab_size) *
                                                                                sizeof(float) * std::size_t(rows));
                } else {
                    models::Input verification;
                    verification.ids = ops::empty({1, width}, TensorOptions().device(kCPU).dtype(kInt64));
                    verification.confirmed = 1;
                    verification.advance = true;
                    for (const auto& [placement, bytes] : state.growth(verification, options))
                        if (placement == device)
                            *replay_growth = prefill_budget_add(*replay_growth, bytes);
                }
            }
        }
        if (graph_enabled && info.decode_graph && (!prepared || !prepared->transformed())) {
            budget.reserve(state.graph_exit_growth());
            // The decode graph admits its own growth. Eager forward reserves
            // model state and scratch only when the graph declines the step.
            auto policy = model_graph_policy(info, graph_enabled);
            policy.projection = models::DecodeOptions::Projection::hidden;
            policy.reserve_until = target_extent;
            policy.maximum_verification_width = verification_width_at(state.position());
            if (sampler_ && !penalties && sampler().greedy()) {
                policy.readout =
                    queued ? models::DecodeOptions::Readout::verification : models::DecodeOptions::Readout::greedy;
            }
            policy.compact_sampling = sampler_ && !penalties && !sampler().greedy() && sampler().params().top_k > 0 &&
                                      sampler().params().top_k <= 64;
            if (auto result = engine::decode(model, state, executor, weights, budget, options, input, policy,
                                             replay_growth, confirmed ? &deferred_routed_restore : nullptr)) {
                hidden = result->hidden;
                projected_target_hidden = hidden;
                projected_target_logits = result->logits;
                projected_target_compact = result->compact;
                projected_target_tokens = std::move(result->tokens);
                projected_target_ids = std::move(result->ids);
                target_maintenance = target_maintenance || result->initialized;
            }
        }
        if (!hidden) {
            if (replay_growth)
                budget.restore_dense(device, *replay_growth);
            hidden = forward(std::move(input));
        }
        target_transfer_bytes = weights.activity().streamed_bytes - before;
        if (profile) {
            const auto after = target_costs();
            for (std::size_t i = 0; i < after.size(); ++i)
                target_profile[i] = after[i] - costs[i];
        }
        return hidden;
    }
    Tensor target_suffix(Tensor ids, Tensor* raw) {
        if (!model.supports_suffix_speculation())
            throw std::runtime_error("model does not support speculative suffix forwarding");
        const auto before = weights.activity().streamed_bytes;
        const auto costs = profile ? target_costs() : std::array<double, 6>{};
        models::Input input;
        input.ids = std::move(ids);
        input.raw_hidden = raw;
        input.suffix = true;
        exit_unmanaged_graph(state, weights, budget);
        budget.reserve(state.growth(input, options));
        state.begin_speculative_suffix(input.shape().second);
        auto scope = executor.enter();
        auto hidden = model.forward(std::move(input), state, options);
        if (!hidden.defined())
            throw std::runtime_error("model forward returned no hidden tensor");
        if (executor.requires_state_on_submit())
            executor.submit(state.storage());
        const std::array<Tensor, 2> outputs{hidden, raw ? *raw : Tensor{}};
        executor.submit(outputs);
        target_transfer_bytes += weights.activity().streamed_bytes - before;
        if (profile) {
            const auto after = target_costs();
            for (std::size_t i = 0; i < after.size(); ++i)
                target_profile[i] += after[i] - costs[i];
        }
        return hidden;
    }
    struct PrefillResult {
        Tensor hidden, raw;
        double elapsed;
    };
    PrefillResult prefill(PrefillChunk chunk, bool capture_raw) {
        Tensor raw;
        auto ids = slice(input_ids, 1, chunk.offset, chunk.count);
        models::Input input;
        input.ids = std::move(ids);
        input.raw_hidden = capture_raw ? &raw : nullptr;
        input.advance = true;
        if (prepared && prepared->transformed())
            slice_prepared_prefill(input, *prepared, chunk.offset, chunk.count);
        const std::array<Device, 1> devices{device};
        const auto available = executor.memory(devices).front().allocatable;
        const bool host = capture_raw && mtp.host_prompt_history(chunk.count, available, info.raw_row_bytes);
        // The final prompt window shares its staging addresses with generation.
        const auto verification_width = graph_enabled && chunk.last && info.graph == models::GraphOwner::model
                                            ? verification_width_at(input_ids.size(1))
                                            : 0;
        auto result =
            engine::prefill(model, state, executor, weights, budget, options, std::move(input), prefill_chunk_size,
                            output, {.raw_host = host, .maximum_verification_width = verification_width});
        if (prepared && prepared->transformed())
            state.set_position_delta(prepared->decode_position_delta);
        return {std::move(result.hidden), std::move(result.raw), result.elapsed_ms};
    }
    Tensor ids_for(std::vector<int64_t> tokens) {
        known_ids_host = ops::reshape(ops::tensor(tokens, Device(kCPU)), {1, -1});
        known_ids_device = ops::copy(known_ids_host, device);
        return known_ids_device;
    }
    Tensor decode_positions(int64_t cache_start, int64_t tokens) {
        if (tokens <= 0)
            throw std::runtime_error("MTP position span must be positive");
        const bool transformed = prepared && prepared->transformed();
        const int64_t start = cache_start + (transformed ? prepared->decode_position_delta : 0);
        if (start < 0 || start + tokens > info.max_context)
            throw std::runtime_error("MTP position span exceeds context capacity");
        auto result = ops::arange(start, start + tokens, device);
        if (transformed && prepared->positions && prepared->positions.dim() == 2 && prepared->positions.size(0) == 3)
            return ops::contiguous(ops::expand(ops::reshape(result, {1, tokens}), {3, tokens}));
        return result;
    }
    models::MtpStep predictor_step(Tensor hidden, Tensor ids, Tensor positions,
                                   models::MtpStepMode mode = models::MtpStepMode::full,
                                   bool compact_sampling = false) {
        auto predictor_options = options;
        predictor_options.serial_experts = false;
        std::optional<models::MtpStep> graph;
        if (graph_enabled && hidden && hidden.device() == device &&
            (positions || !prepared || !prepared->transformed()))
            graph = mtp::run_predictor_graph(model, mtp, {&predictor, hidden, ids, positions, {}, compact_sampling},
                                             mode, predictor_options, predictor_execution, weights, budget, device,
                                             predictor_maintenance);
        models::MtpStep result;
        if (graph)
            result = std::move(*graph);
        else {
            budget.reserve(mtp.growth(predictor, hidden, ids, positions, predictor_options));
            auto scope = ops::dense_scope(&predictor_execution, device);
            hidden = ops::copy(hidden, device);
            result = mtp.step(predictor, hidden, ids, positions, predictor_options);
            if (predictor_execution.requires_state_on_submit())
                predictor_execution.submit(predictor.storage());
            const std::array<Tensor, 4> outputs{result.sample_hidden, result.chain_hidden, result.sample_logits,
                                                result.sample_compact};
            predictor_execution.submit(outputs);
        }
        projected_predictor_logits = result.sample_logits;
        projected_predictor_compact = result.sample_compact;
        projected_predictor_greedy = result.greedy_token;
        if (projected_predictor_logits.defined())
            projected_predictor_hidden = slice(result.sample_hidden, 1, result.sample_hidden.size(1) - 1, 1);
        else
            projected_predictor_hidden = {};
        return result;
    }
    models::MtpDraft greedy_draft(const Tensor& hidden, const Tensor& ids, int depth, Tensor context = {}) {
        if (!graph_enabled || (prepared && prepared->transformed()))
            return {};
        if (context && mtp.blockwise_drafting())
            reserve_target_context(predictor.position(), context.size(1), false);
        auto predictor_options = options;
        predictor_options.serial_experts = false;
        auto result = mtp::run_greedy_draft(model, mtp, {&predictor, hidden, ids, {}, std::move(context)}, depth,
                                            predictor_options, predictor_execution, weights, budget, device);
        if (!result.ids)
            return {};
        projected_predictor_hidden = {};
        projected_predictor_logits = {};
        projected_predictor_compact = {};
        projected_predictor_greedy = -1;
        return result;
    }
    Tensor draft_block(const Tensor& ids, int depth, bool& initialized, const Tensor& context) {
        auto result =
            mtp::run_block_draft(mtp, predictor, predictor_execution, weights, budget, device, ids, depth,
                                 graph_enabled && (!prepared || !prepared->transformed()), context, initialized);
        projected_predictor_hidden = {};
        projected_predictor_logits = {};
        projected_predictor_compact = {};
        projected_predictor_greedy = -1;
        return result;
    }
    void reserve_target_context(std::int64_t start, std::int64_t rows, bool prefill) {
        budget.reserve(mtp.target_context_growth(predictor, start, rows), prefill);
    }
    int64_t predictor_prefill_limit(int64_t requested) const { return std::min(requested, prefill_chunk_size); }
    bool stream_prompt_history(int64_t tokens) const { return mtp.stream_prompt_history(tokens); }
    bool bootstrap_before_publication() const { return mtp.bootstrap_before_publication(); }
    std::size_t predictor_history_merge_limit() const { return mtp.predictor_history_merge_limit(); }
    std::size_t predictor_history_flush_threshold() const { return mtp.predictor_history_flush_threshold(); }
    std::size_t predictor_parked_history_flush_threshold() const {
        return mtp.predictor_parked_history_flush_threshold();
    }
    ::tyloi::engine::mtp::PrimedHistory predictor_prefill(Tensor hidden, Tensor ids, Tensor positions) {
        const auto primed =
            ::tyloi::engine::mtp::prime_history(mtp, predictor, executor, predictor_execution, weights, budget, device,
                                                std::move(hidden), std::move(ids), std::move(positions), options, true);
        projected_predictor_hidden = {};
        projected_predictor_logits = {};
        projected_predictor_compact = {};
        projected_predictor_greedy = -1;
        return primed;
    }
    void finish_prefill(double target_ms, double predictor_ms, bool streamed) {
        const auto restore_started = std::chrono::steady_clock::now();
        const bool needs_model_graph =
            graph_enabled && info.graph == models::GraphOwner::model && (!prepared || !prepared->transformed());
        dense_restore_pending = needs_model_graph && weights.has_borrowed_dense();
        if (!needs_model_graph && budget.retire_borrowed_dense_graphs()) {
            const auto width = std::min(
                {std::int64_t(mtp.maximum_draft_depth()) + 1, input_ids.size(1), info.max_context - state.position()});
            if (width > 0) {
                models::Input next;
                next.ids = ops::slice(input_ids, 1, 0, width);
                next.confirmed = width > 1 ? 1 : 0;
                next.advance = true;
                budget.restore_dense(device, state.growth(next, options));
            }
        }
        // All prompt chunks and checkpoint pairs share one generation boundary.
        // Priming a history slice must not refill experts needed by later prompt work.
        weights.prepare(weights::Cache::Stage::decode, device, source);
        const auto restore_ms =
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - restore_started).count();
        std::cerr << "runtime_mtp_prefill target_ms=" << target_ms << " predictor_ms=" << predictor_ms
                  << " predictor_workspace_ms=0 decode_restore_ms=" << restore_ms << " streamed=" << streamed
                  << std::endl;
    }
    void trace_cycle(uint64_t cycle, int depth, int accepted, double draft_ms, double verify_ms, double commit_ms) {
        if (profile || (cycle <= 32 && draft_ms + verify_ms + commit_ms >= 55.0)) {
            std::cerr << (profile ? "runtime_mtp_cycle_profile cycle=" : "runtime_mtp_slow_cycle cycle=") << cycle
                      << " depth=" << depth << " accepted=" << accepted << " draft_ms=" << draft_ms
                      << " verify_ms=" << verify_ms << " commit_ms=" << commit_ms
                      << " target_transfer_mb=" << target_transfer_bytes / 1048576.0;
            if (profile)
                std::cerr << " target_host_pack_ms=" << target_profile[0] << " target_cpu_math_ms=" << target_profile[1]
                          << " target_cpu_extra_wait_ms=" << target_profile[2]
                          << " target_host_evict_ms=" << target_profile[3]
                          << " target_parallel_read_ms=" << target_profile[4]
                          << " target_physical_read_mb=" << target_profile[5];
            std::cerr << '\n';
        }
    }
    static bool same_data(const Tensor& a, const Tensor& b) {
        if (!a || !b || a.numel() != b.numel())
            return false;
        const auto x = a.buffers(), y = b.buffers();
        return x.size() == 1 && y.size() == 1 && x[0] && y[0] && x[0]->data_ptr() == y[0]->data_ptr();
    }
    static bool same_view(const Tensor& a, const Tensor& b) {
        if (!same_data(a, b) || a.dim() != b.dim())
            return false;
        for (int i = 0; i < a.dim(); ++i)
            if (a.size(i) != b.size(i))
                return false;
        return true;
    }
    int32_t sample_normal(Tensor logits, Tensor token_counts) {
        if (sampler().greedy() && !penalties && projected_predictor_greedy >= 0 &&
            same_data(logits, projected_predictor_logits))
            return projected_predictor_greedy;
        if (sampler().greedy() && !penalties && projected_target_tokens.size() == 1 &&
            same_data(logits, projected_target_logits))
            return projected_target_tokens.front();
        if (sampler().greedy() && !penalties && projected_target_ids.numel() == 1 &&
            same_data(logits, projected_target_logits))
            return static_cast<int32_t>(ops::item(projected_target_ids));
        if (penalties)
            logits = ops::clone(logits);
        return static_cast<int32_t>(ops::item(sample_logits(sampler(), std::move(logits), token_counts)));
    }
    std::vector<int32_t> greedy_tokens(Tensor logits) {
        if (penalties || !sampler().greedy() || logits.dim() != 2)
            throw std::runtime_error("batched greedy MTP sampling geometry is invalid");
        if (same_data(logits, projected_target_logits) && !projected_target_tokens.empty())
            return projected_target_tokens;
        const auto tokens = ops::read_integers(projected_target_ids && same_data(logits, projected_target_logits)
                                                   ? projected_target_ids
                                                   : ops::sample_greedy(ops::contiguous(logits)));
        std::vector<std::int32_t> result;
        mtp::assign_tokens(result, tokens, info.vocab_size);
        return result;
    }
    std::vector<std::int64_t> verify_greedy(const Tensor& queued, const Tensor& logits) {
        const auto rows = logits.size(0);
        if (projected_target_ids.numel() == 2 * rows - 1 && same_data(logits, projected_target_logits))
            return ops::read_integers(projected_target_ids);
        auto proposals = ops::reshape(ops::slice(queued, 1, 1, rows), {rows - 1});
        auto targets = ops::reshape(ops::sample_greedy(ops::contiguous(logits)), {rows});
        const std::array<Tensor, 2> packet{proposals, targets};
        return ops::read_integers(ops::cat(packet, 0));
    }
    int32_t sample_constrained(Tensor logits, Tensor token_counts, const MfqTokenConstraintPtr& constraint) {
        if (!constraint && sampler().greedy() && !penalties)
            return sample_normal(logits, token_counts);
        if (penalties)
            logits = ops::clone(logits);
        auto cursor = constraint ? constraint->clone() : MfqTokenConstraintPtr{};
        return static_cast<int32_t>(ops::item(sample_logits(sampler(), std::move(logits), token_counts, cursor)));
    }
    Tensor probability_logits(Tensor logits, Tensor token_counts, const MfqSamplingParams& parameters) {
        logits = ops::reshape(ops::contiguous(logits), {1, -1});
        if (penalties) {
            logits = ops::clone(logits);
            ops::apply_penalties(logits, token_counts, parameters.presence_penalty, parameters.frequency_penalty,
                                 parameters.repetition_penalty);
        }
        return logits;
    }
    std::vector<float> probabilities(Tensor logits, Tensor token_counts, const MfqSamplingParams& parameters) {
        return mtp::probabilities(probability_logits(std::move(logits), std::move(token_counts), parameters),
                                  parameters);
    }
    mtp::CompactDistribution compact_probabilities(Tensor logits, Tensor token_counts,
                                                   const MfqSamplingParams& parameters) {
        if (!mtp::compact_sampling(parameters, device))
            throw std::runtime_error("unsupported compact MTP sampling parameters");
        if (!penalties && same_data(logits, projected_predictor_logits) && projected_predictor_compact &&
            logits.dim() == 2 && logits.size(0) == projected_predictor_compact.size(0) &&
            parameters.top_k <= projected_predictor_compact.size(1))
            return std::move(mtp::compact_rows_from_packed(projected_predictor_compact, parameters).front());
        return std::move(
            mtp::compact_rows(probability_logits(std::move(logits), std::move(token_counts), parameters), parameters)
                .front());
    }
    std::vector<mtp::CompactDistribution> compact_probability_rows(Tensor logits, const MfqSamplingParams& parameters) {
        if (penalties || logits.dim() != 2 || !mtp::compact_sampling(parameters, device))
            throw std::runtime_error("batched compact MTP sampling geometry is invalid");
        if (same_data(logits, projected_target_logits) && projected_target_compact &&
            parameters.top_k <= projected_target_compact.size(1))
            return mtp::compact_rows_from_packed(projected_target_compact, parameters);
        return mtp::compact_rows(ops::contiguous(logits), parameters);
    }
    Tensor logits_for(Tensor normalized) {
        if (same_view(projected_predictor_hidden, normalized))
            return projected_predictor_logits;
        if (same_view(projected_target_hidden, normalized) && projected_target_logits)
            return projected_target_logits;
        auto input = ops::contiguous(mtp.preserve_output_dtype() ? normalized : ops::cast(normalized, kFloat16));
        auto scope = ops::dense_scope(nullptr, device);
        auto result = model.logits(input, true, models::LogitPrecision::input);
        if (!result.defined())
            throw std::runtime_error("model logits returned no tensor");
        return result;
    }
};

void require_execution(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

// The complete speculative transaction lives here. Ops submits native target /
// predictor work and numerical sampling; acceptance and commit order are shared.
Generation speculative_sequence(MtpOps ops, InferenceRequest& request, InferenceOutput& output,
                                int64_t prefill_chunk_size, double prefill_prepare_ms, size_t reused_tokens,
                                ::tyloi::Tensor restored, ::tyloi::Tensor* session_last_hidden,
                                size_t stable_prefix_tokens) {
    const auto& prompt = request.prompt;
    const auto& sampling = request.sampling;
    const auto& token_constraint = request.token_constraint;
    using Tensor = ::tyloi::Tensor;
    Tensor restored_last_hidden = std::move(restored);
    auto& state = ops.state;
    const auto& metadata = ops.info;
    auto& mtp = ops.mtp;
    auto& predictor = ops.predictor;
    auto& mtp_state = ops.mtp_state;
    const auto append_blockwise_context = [&](Tensor context, int64_t start) {
        ops.reserve_target_context(start, context.size(1), false);
        auto scope = ops::dense_scope(&ops.predictor_execution, ops.device);
        mtp.append_target_context(predictor, std::move(context), start);
        if (ops.predictor_execution.requires_state_on_submit())
            ops.predictor_execution.submit(predictor.storage());
    };
    const auto* prepared = ops.prepared;
    using Clock = std::chrono::steady_clock;
    namespace policy = tyloi::engine::mtp;
    using policy::CompactDistribution;
    if (session_last_hidden != nullptr) {
        *session_last_hidden = {};
    }
    if (output.result.cancelled)
        co_return;
    require_execution(reused_tokens < prompt.size(), "restored MTP prefix must be shorter than the prompt");
    const bool transformed_prompt = prepared != nullptr && prepared->transformed();
    const Tensor prepared_positions = transformed_prompt && prepared->positions ? prepared->positions : Tensor{};
    const bool prepared_embeddings = transformed_prompt && prepared->embeddings.defined();
    const bool positioned_prompt = transformed_prompt && ops.defined(prepared_positions);
    require_execution(prepared == nullptr || prepared->token_ids == prompt,
                      "prepared MTP prompt disagrees with rendered token IDs");
    require_execution(!transformed_prompt ||
                          (prepared_embeddings && (positioned_prompt || prepared->decode_position_delta == 0)),
                      "prepared MTP prompt is missing embeddings or valid position metadata");
    require_execution(
        reused_tokens == 0 ||
            (mtp.supports_session_state(predictor) && ops.defined(restored_last_hidden) &&
             state.position() == static_cast<int64_t>(reused_tokens) &&
             predictor.position() == static_cast<int64_t>(reused_tokens) - (mtp.blockwise_drafting() ? 0 : 1)),
        "restored MTP session boundary is incompatible");
    mtp_state.stats = {};
    mtp_state.stats.available = true;
    mtp_state.stats.used = true;
    mtp_state.cycles = mtp_state.accepted = mtp_state.rejected = 0;
    const int64_t next_logical_position =
        static_cast<int64_t>(prompt.size()) + (transformed_prompt ? prepared->decode_position_delta : 0);
    require_execution(next_logical_position >= 0 && next_logical_position <= metadata.max_context,
                      "prepared MTP decode position is outside context capacity");
    const int64_t occupied_context = std::max<int64_t>(static_cast<int64_t>(prompt.size()), next_logical_position);
    const auto generation_plan = tyloi::engine::plan_generation(prompt, metadata.vocab_size, metadata.max_context,
                                                                sampling.max_tokens, 0, occupied_context);
    const int32_t limit = generation_plan.generation_tokens;
    if (limit <= 0)
        co_return;
    ops.initialize(prompt, sampling);
    auto& input_ids = ops.input_ids;
    auto& counts = ops.counts;
    auto& sampler = ops.sampler();
    const bool penalties = ops.penalties;
    const bool greedy = sampler.greedy();
    const bool allow_history = !mtp.split_target_verification() &&
                               (mtp.blockwise_drafting() || mtp.teacher_forced_prompt_prime()) &&
                               policy::HistoryLookup::eligible(greedy, penalties, bool(token_constraint));
    policy::HistoryLookup history_lookup;
    std::vector<std::int64_t> history;
    if (allow_history) {
        history.reserve(prompt.size() + std::min<std::size_t>(limit, 4096));
        history.assign(prompt.begin(), prompt.end());
    }
    int32_t generated = 0;
    auto accept = [&](const TokenOutput& delta) {
        if (allow_history)
            history.insert(history.end(), delta.token_ids.begin(), delta.token_ids.end());
        for (const auto token : delta.token_ids) {
            require_execution(token >= 0 && token < metadata.vocab_size, "MTP sampled token outside vocabulary");
            if (token_constraint)
                token_constraint->accept(token);
            ++generated;
            if (penalties)
                ops.add_counts(counts, ops.ids_for({token}));
        }
    };
    struct DraftChain {
        std::vector<int32_t> tokens;
        std::vector<std::vector<float>> probabilities;
        std::vector<CompactDistribution> compact_probabilities;
        Tensor queued;
    };
    const bool compact_stochastic = !greedy && mtp::compact_sampling(sampling, ops.device);
    auto draft_sampling = mtp.draft_sampling(sampling, compact_stochastic);
    const int maximum_depth = std::min(
        mtp.maximum_draft_depth(), (!greedy && !compact_stochastic)
                                       ? 1
                                       : std::clamp<int>(sampling.mtp_max_draft_tokens, 1,
                                                         mtp.blockwise_drafting() ? policy::kMaximumBlockwiseDraftDepth
                                                                                  : policy::kMaximumDraftDepth));
    ops.maximum_depth = maximum_depth;
    auto depth_controller =
        mtp::make_depth_policy(mtp, maximum_depth, mtp_state.policy,
                               mtp::depth_cost(metadata, ops.weights, ops.graph_enabled && !transformed_prompt));
    mtp_state.stats.park_count = depth_controller->parks();
    {
        Tensor raw, hidden;
        std::vector<Tensor> raw_chunks;
        double prefill_ms = prefill_prepare_ms;
        double target_prefill_ms = prefill_prepare_ms, predictor_prefill_ms = 0.0;
        const auto checkpoint = (mtp.blockwise_drafting() || mtp.teacher_forced_prompt_prime()) &&
                                        session_last_hidden && stable_prefix_tokens > reused_tokens &&
                                        stable_prefix_tokens < prompt.size()
                                    ? static_cast<int64_t>(stable_prefix_tokens)
                                    : int64_t(0);
        bool prompt_context_seeded = false;
        int64_t primed_prefix = static_cast<int64_t>(reused_tokens);
        bool stream_boundary_pair_pending = false;
        const auto prime_blockwise = [&](Tensor context, int64_t position, bool seed) {
            const auto start = position - context.size(1);
            ops.reserve_target_context(start, context.size(1), true);
            auto scope = ops::dense_scope(&ops.predictor_execution, ops.device);
            auto timer = ops.predictor_execution.timer();
            if (seed)
                mtp.seed_target_context(predictor, context, position);
            else
                mtp.append_target_context(predictor, context, start);
            if (ops.predictor_execution.requires_state_on_submit())
                ops.predictor_execution.submit(predictor.storage());
            timer->stop();
            const auto elapsed = timer->elapsed_ms();
            prefill_ms += elapsed;
            predictor_prefill_ms += elapsed;
            require_execution(predictor.position() == position, "block predictor prompt history did not advance");
        };
        const auto context_window = mtp.target_context_window();
        const bool stream_target_history = mtp.blockwise_drafting() && context_window == 0;
        const bool stream_prompt_history = mtp.teacher_forced_prompt_prime() && !mtp.blockwise_drafting() &&
                                           ops.stream_prompt_history(ops.size(input_ids, 1));
        const int64_t predictor_chunk = ops.predictor_prefill_limit(prefill_chunk_size);
        auto prime_rows = [&](Tensor prime_hidden, int64_t ids_offset, int64_t pairs) {
            if (pairs <= 0)
                return;

            for (int64_t offset = 0; offset < pairs;) {
                if (output.result.cancelled)
                    return;
                const auto chunk = next_prefill_chunk(pairs, offset, predictor_chunk);
                auto prime = ops.slice(prime_hidden, 1, chunk.offset, chunk.count);
                auto ids = ops.slice(input_ids, 1, ids_offset + chunk.offset, chunk.count);
                auto positions = positioned_prompt
                                     ? ops.slice(prepared_positions, -1, ids_offset + chunk.offset, chunk.count)
                                     : Tensor{};
                const auto history = ops.predictor_prefill(std::move(prime), std::move(ids), std::move(positions));
                prefill_ms += history.elapsed_ms;
                predictor_prefill_ms += history.elapsed_ms;
                offset += history.rows;
            }
        };
        for (int64_t offset = static_cast<int64_t>(reused_tokens); offset < ops.size(input_ids, 1);) {
            if (output.result.cancelled)
                co_return;
            auto chunk = next_prefill_chunk(ops.size(input_ids, 1), offset, prefill_chunk_size);
            if (checkpoint > offset)
                chunk.count = std::min(chunk.count, checkpoint - offset);
            chunk.last = chunk.offset + chunk.count == ops.size(input_ids, 1);
            const auto end = offset + chunk.count;
            const auto boundary = checkpoint > offset ? checkpoint : ops.size(input_ids, 1);
            const auto first = context_window > 0 ? std::max(offset, boundary - context_window) : offset;
            auto step = [&] {
                PrefillActivity activity;
                return ops.prefill(chunk, first < end);
            }();
            if (output.result.cancelled)
                co_return;
            hidden = std::move(step.hidden);
            if (stream_target_history) {
                prime_blockwise(step.raw, end, offset == 0);
                raw = ops.clone(ops.slice(step.raw, 1, chunk.count - 1, chunk.count));
            } else if (stream_prompt_history) {
                if (offset == static_cast<int64_t>(reused_tokens) && reused_tokens > 0)
                    prime_rows(restored_last_hidden, offset, 1);
                if (stream_boundary_pair_pending) {
                    prime_rows(raw, offset, 1);
                    stream_boundary_pair_pending = false;
                }
                // Each target row pairs with the next input ID, including
                // the boundary between target chunks. Retain just the final
                // row; a long prompt's multi-stream states can occupy GiBs.
                auto pairs = std::min<int64_t>(chunk.count, ops.size(input_ids, 1) - offset - 1);
                // A checkpoint at C owns predictor pairs only through ID C-1.
                // Keep hidden[C-1] until its ID C is consumed after the snapshot.
                if (offset + chunk.count == checkpoint) {
                    pairs = std::min(pairs, chunk.count - 1);
                    stream_boundary_pair_pending = true;
                }
                prime_rows(ops.slice(step.raw, 1, 0, pairs), offset + 1, pairs);
                raw = ops.clone(ops.slice(step.raw, 1, ops.size(step.raw, 1) - 1, 1));
            } else if (context_window > 0) {
                if (first < end) {
                    raw_chunks.push_back(first == offset
                                             ? std::move(step.raw)
                                             : tyloi::ops::clone(ops.slice(step.raw, 1, first - offset, end - first)));
                }
            } else {
                raw_chunks.push_back(std::move(step.raw));
            }
            offset += chunk.count;
            prefill_ms += step.elapsed;
            target_prefill_ms += step.elapsed;
            if (offset == checkpoint) {
                // Keep an exact checkpoint before the final prompt token so
                // an identical retry can reuse the prefix and recompute logits.
                if (stream_prompt_history || stream_target_history) {
                    *session_last_hidden = raw;
                } else {
                    auto context =
                        raw_chunks.size() == 1 ? std::move(raw_chunks.front()) : ops.concatenate(raw_chunks, 1);
                    *session_last_hidden = ops.clone(ops.slice(context, 1, ops.size(context, 1) - 1, 1));
                    raw_chunks.clear();
                    if (mtp.blockwise_drafting()) {
                        prime_blockwise(context, offset, reused_tokens == 0);
                        prompt_context_seeded = true;
                    } else {
                        auto prime = ops.slice(context, 1, 0, ops.size(context, 1) - 1);
                        if (reused_tokens > 0)
                            prime = ops.size(prime, 1) > 0 ? ops.concatenate({restored_last_hidden, prime}, 1)
                                                           : restored_last_hidden;
                        prime_rows(prime, reused_tokens > 0 ? static_cast<int64_t>(reused_tokens) : 1,
                                   ops.size(prime, 1));
                        primed_prefix = offset;
                        // Only the boundary row is needed to prime the suffix.
                        raw_chunks.push_back(*session_last_hidden);
                    }
                }
                if (output.stopped())
                    co_return;
                co_yield PrefillProgress{
                    {static_cast<std::size_t>(offset) - reused_tokens, prefill_ms, 0.0, prefill_ms}, true};
                if (output.stopped())
                    co_return;
                continue;
            }
            co_yield PrefillProgress{{static_cast<std::size_t>(offset) - reused_tokens, prefill_ms, 0.0, prefill_ms}};
        }
        if (output.result.cancelled)
            co_return;
        if (transformed_prompt)
            state.set_position_delta(prepared->decode_position_delta);
        if (!stream_prompt_history && !stream_target_history)
            raw = raw_chunks.size() == 1 ? std::move(raw_chunks.front()) : ops.concatenate(raw_chunks, 1);
        raw_chunks.clear();
        auto committed_last_hidden = ops.slice(raw, 1, ops.size(raw, 1) - 1, 1);
        int64_t predictor_history_position = 0;
        std::vector<Tensor> pending_hidden;
        std::vector<int64_t> pending_ids;
        auto flush_history = [&] {
            if (pending_ids.empty())
                return;
            auto rows = pending_hidden.size() == 1 ? pending_hidden.front() : ops.concatenate(pending_hidden, 1);
            if (mtp.blockwise_drafting())
                append_blockwise_context(std::move(rows), predictor_history_position);
            else {
                auto ids = ops.ids_for(pending_ids);
                auto positions = positioned_prompt ? ops.decode_positions(predictor_history_position + 1,
                                                                          static_cast<int64_t>(pending_ids.size()))
                                                   : Tensor{};
                (void)ops.predictor_step(std::move(rows), std::move(ids), std::move(positions),
                                         models::MtpStepMode::history);
                require_execution(predictor.position() ==
                                      predictor_history_position + static_cast<int64_t>(pending_ids.size()),
                                  "MTP predictor history did not advance");
            }
            predictor_history_position += static_cast<int64_t>(pending_ids.size());
            pending_hidden.clear();
            pending_ids.clear();
        };
        auto finish = [&]() {
            if (output.stopped())
                flush_history();
            output.metrics.mtp = mtp_state.stats;
            if (session_last_hidden != nullptr) {
                *session_last_hidden = committed_last_hidden;
            }
        };
        auto logits = ops.logits_for(ops.slice(hidden, 1, ops.size(hidden, 1) - 1, 1));
        auto initial_constraint = token_constraint ? token_constraint->clone() : MfqTokenConstraintPtr{};
        require_execution(!token_constraint || initial_constraint, "MTP token constraint clone is incomplete");
        int32_t pending = ops.sample_constrained(logits, counts, initial_constraint);

        if (mtp.blockwise_drafting() && !stream_target_history) {
            prime_blockwise(raw, ops.size(input_ids, 1), !reused_tokens && !prompt_context_seeded);
        }

        if (mtp.teacher_forced_prompt_prime() && !stream_prompt_history) {
            const int64_t chunk_size = ops.predictor_prefill_limit(prefill_chunk_size);
            Tensor prime_hidden;
            int64_t prime_ids_offset = 1;
            int64_t pairs = ops.size(raw, 1) - 1;
            if (primed_prefix > static_cast<int64_t>(reused_tokens)) {
                prime_hidden = ops.slice(raw, 1, 0, pairs);
                prime_ids_offset = primed_prefix;
            } else if (reused_tokens > 0) {
                prime_hidden =
                    ops.size(raw, 1) == 1
                        ? restored_last_hidden
                        : ops.concatenate({restored_last_hidden, ops.slice(raw, 1, 0, ops.size(raw, 1) - 1)}, 1);
                prime_ids_offset = static_cast<int64_t>(reused_tokens);
                pairs = ops.size(raw, 1);
            } else if (pairs > 0) {
                prime_hidden = ops.slice(raw, 1, 0, pairs);
            }

            for (int64_t offset = 0; offset < pairs;) {
                if (output.result.cancelled)
                    co_return;
                const auto chunk = tyloi::engine::next_prefill_chunk(pairs, offset, chunk_size);
                auto prime = ops.slice(prime_hidden, 1, chunk.offset, chunk.count);
                auto ids = ops.slice(input_ids, 1, prime_ids_offset + chunk.offset, chunk.count);
                auto positions = positioned_prompt
                                     ? ops.slice(prepared_positions, -1, prime_ids_offset + chunk.offset, chunk.count)
                                     : Tensor{};
                const auto history = ops.predictor_prefill(std::move(prime), std::move(ids), std::move(positions));
                prefill_ms += history.elapsed_ms;
                predictor_prefill_ms += history.elapsed_ms;
                if (output.result.cancelled)
                    co_return;
                offset += history.rows;
                co_yield PrefillProgress{{prompt.size() - reused_tokens, prefill_ms, 0.0, prefill_ms}};
            }
        }

        ops.finish_prefill(target_prefill_ms, predictor_prefill_ms, stream_prompt_history || stream_target_history);
        if (output.result.cancelled)
            co_return;
        // Only one boundary row is needed after prompt priming. A contiguous
        // slice can still own the entire prompt allocation; detach it before
        // the first decode replay and release the large prefill tensors.
        committed_last_hidden = ops.clone(committed_last_hidden);
        raw = Tensor{};
        hidden = Tensor{};
        logits = Tensor{};
        if (session_last_hidden != nullptr) {
            *session_last_hidden = committed_last_hidden;
            // Initial prompt caching precedes token-one publication. Charge it
            // to TTFT rather than the interval between generated tokens.
            co_yield PrefillProgress{{prompt.size() - reused_tokens, prefill_ms, 0.0, prefill_ms}, true};
            if (output.stopped())
                co_return;
        }
        auto initial_hidden = committed_last_hidden;
        auto bootstrap = [&](Tensor token_counts, const MfqTokenConstraintPtr& cursor) {
            if (mtp.teacher_forced_prompt_prime()) {
                (void)ops.predictor_step(initial_hidden, ops.ids_for({pending}),
                                         positioned_prompt ? ops.decode_positions(state.position(), 1) : Tensor{});
            }
            auto next_hidden = ops.target_forward(ops.ids_for({pending}), &raw);
            committed_last_hidden = ops.slice(raw, 1, ops.size(raw, 1) - 1, 1);
            pending = ops.sample_constrained(ops.logits_for(next_hidden), token_counts, cursor);
            if (cursor)
                cursor->accept(pending);
            initial_hidden = committed_last_hidden;
        };
        std::vector<int64_t> first_tokens{pending};
        bool bootstrapped = false;
        {
            if (ops.bootstrap_before_publication() && mtp.target_bootstrap_decode() && limit > 1) {
                // Inspect EOS, stop strings and parser boundaries on a copy.
                // The initial prompt snapshot above still belongs to the prompt
                // alone, and no output timestamp is recorded until publication.
                auto preview = output;
                (void)preview.append(first_tokens);
                if (!preview.stopped()) {
                    auto prospective_counts = penalties ? ops.clone(counts) : Tensor{};
                    if (penalties)
                        ops.add_counts(prospective_counts, ops.ids_for(first_tokens));
                    auto cursor = token_constraint ? token_constraint->clone() : MfqTokenConstraintPtr{};
                    require_execution(!token_constraint || cursor, "MTP bootstrap constraint cursor is incomplete");
                    if (cursor)
                        cursor->accept(pending);
                    bootstrap(std::move(prospective_counts), cursor);
                    first_tokens.push_back(pending);
                    bootstrapped = true;
                }
            }
        }
        if (output.result.cancelled)
            co_return;
        auto first = output.append(first_tokens);
        accept(first);

        finish();
        co_yield std::move(first);
        if (output.stopped())
            co_return;
        auto constraint_cursor = token_constraint ? token_constraint->clone() : MfqTokenConstraintPtr{};
        require_execution(!token_constraint || constraint_cursor, "MTP token constraint cursor is incomplete");

        if (mtp.target_bootstrap_decode() && !bootstrapped) {
            bootstrap(counts, constraint_cursor);
            auto delta = output.append(std::vector<int64_t>{pending});
            accept(delta);

            finish();
            co_yield std::move(delta);
            if (output.stopped())
                co_return;
        }

        predictor_history_position = predictor.position();
        bool maintenance = false;
        auto bounded_depth = [&](int desired) {
            const auto context_depth = std::max<int64_t>(0, metadata.max_context - state.position() - 1);
            const auto output_depth = std::max<int64_t>(0, static_cast<int64_t>(limit - generated - 1));
            return static_cast<int>(std::min<int64_t>(desired, std::min(context_depth, output_depth)));
        };
        auto prepare_draft = [&](Tensor hidden_rows, const std::vector<int32_t>& next_ids, int requested_depth,
                                 bool initial) {
            require_execution(ops.rank(hidden_rows) == 3 && ops.size(hidden_rows, 0) == 1 &&
                                  ops.size(hidden_rows, 1) == static_cast<int64_t>(next_ids.size()) &&
                                  !next_ids.empty() && requested_depth >= 0 && requested_depth <= maximum_depth,
                              "MTP committed history is incompatible");

            mtp.trim_cache_to(predictor, predictor_history_position);
            auto prospective_counts = penalties ? ops.clone(counts) : Tensor{};
            DraftChain result;
            if (allow_history && requested_depth > 0) {
                const auto proposal = history_lookup.propose(history, requested_depth, metadata.vocab_size);
                if (!proposal.empty()) {
                    policy::assign_tokens(result.tokens, proposal, metadata.vocab_size);
                    // Advance only committed predictor inputs, as for a zero-depth step.
                    requested_depth = 0;
                }
            }
            result.tokens.reserve(static_cast<size_t>(requested_depth));
            result.probabilities.reserve(static_cast<size_t>(requested_depth));
            result.compact_probabilities.reserve(static_cast<size_t>(requested_depth));
            auto select_draft = [&](Tensor draft_logits) {
                draft_logits = ops.reshape(draft_logits, {1, -1});
                int32_t token = -1;
                if (greedy) {
                    token = ops.sample_normal(draft_logits, prospective_counts);
                } else if (compact_stochastic) {
                    auto proposal = ops.compact_probabilities(draft_logits, prospective_counts, draft_sampling);
                    token = policy::sample_compact(proposal, sampler.next_uniform());
                    result.compact_probabilities.push_back(std::move(proposal));
                } else {
                    auto proposal = ops.probabilities(draft_logits, prospective_counts, draft_sampling);
                    token = policy::sample(proposal, sampler.next_uniform());
                    result.probabilities.push_back(std::move(proposal));
                }
                result.tokens.push_back(token);
                if (penalties) {
                    ops.add_counts(prospective_counts, ops.ids_for({token}));
                }
                return token;
            };
            if (mtp.blockwise_drafting()) {
                if (!initial) {
                    // Native target graph outputs are overwritten by replay.
                    // Own queued features until the block predictor consumes them.
                    pending_hidden.push_back(requested_depth > 0 && pending_ids.empty() ? hidden_rows
                                                                                        : ops.clone(hidden_rows));
                    pending_ids.insert(pending_ids.end(), next_ids.begin(), next_ids.end());
                }
                if (requested_depth == 0)
                    flush_history();
                require_execution(predictor.position() == predictor_history_position,
                                  "block predictor cache did not advance");
                if (requested_depth > 0) {
                    Tensor context;
                    if (!pending_ids.empty())
                        context =
                            pending_hidden.size() == 1 ? pending_hidden.front() : ops.concatenate(pending_hidden, 1);
                    auto commit_context = [&] {
                        const auto next = predictor_history_position + static_cast<int64_t>(pending_ids.size());
                        require_execution(predictor.position() == next, "block predictor cache did not advance");
                        predictor_history_position = next;
                        pending_hidden.clear();
                        pending_ids.clear();
                    };
                    auto anchor = ops.ids_for({next_ids.back()});
                    if (greedy && !penalties && !mtp.split_target_verification()) {
                        auto queued = ops.greedy_draft(hidden_rows, anchor, requested_depth, context);
                        if (queued.ids) {
                            commit_context();
                            maintenance = maintenance || queued.initialized;
                            result.queued = std::move(queued.ids);
                            return result;
                        }
                        require_execution(predictor.position() == predictor_history_position,
                                          "empty block draft changed committed context");
                    }
                    auto block_result = ops.draft_block(anchor, requested_depth, maintenance, context);
                    commit_context();
                    const auto& block = block_result;
                    auto scope = ops::dense_scope(&ops.predictor_execution, ops.device);
                    if (const auto* conditional = dynamic_cast<const models::ConditionalBlockDraft*>(&mtp);
                        conditional && compact_stochastic && !penalties) {
                        auto edges = conditional->conditional_scores(predictor, anchor, requested_depth);
                        ops.predictor_execution.submit(std::span<const Tensor>{&edges, 1});
                        mtp::draw_conditional_block(
                            edges, requested_depth, metadata.vocab_size, draft_sampling,
                            [&] { return sampler.next_uniform(); }, result.tokens, result.compact_probabilities);
                        return result;
                    }
                    auto previous = std::move(anchor);
                    for (int position = 0; position < requested_depth; ++position) {
                        auto logits = mtp.draft_next(predictor, ops.slice(block, 1, position, 1), previous);
                        const auto token = select_draft(logits);
                        previous = ops.ids_for({token});
                    }
                }
                return result;
            }
            if (requested_depth == 0) {
                // A history proposal can replay the same verification graph before
                // these rows are consumed. Keep its shifted inputs independent.
                pending_hidden.push_back(result.tokens.empty() ? hidden_rows : ops.clone(hidden_rows));
                pending_ids.insert(pending_ids.end(), next_ids.begin(), next_ids.end());
                std::size_t threshold = ops.predictor_history_flush_threshold();
                if (depth_controller->parked())
                    threshold = ops.predictor_parked_history_flush_threshold();
                if (pending_ids.size() >= threshold) {
                    maintenance = true;
                    flush_history();
                }
                return result;
            }
            std::vector<int64_t> shifted(next_ids.begin(), next_ids.end());
            if (!pending_ids.empty()) {
                maintenance = true;
                const auto merge_limit = ops.predictor_history_merge_limit();
                if (pending_ids.size() + shifted.size() <= merge_limit) {
                    pending_hidden.push_back(hidden_rows);
                    hidden_rows = ops.concatenate(pending_hidden, 1);
                    pending_ids.insert(pending_ids.end(), shifted.begin(), shifted.end());
                    shifted = std::move(pending_ids);
                    pending_ids.clear();
                    pending_hidden.clear();
                } else
                    flush_history();
            }
            const auto history_rows = static_cast<int64_t>(shifted.size());
            auto history_ids = ops.ids_for(std::move(shifted));
            auto history_positions =
                positioned_prompt ? ops.decode_positions(predictor_history_position + 1, history_rows) : Tensor{};
            if (greedy && !penalties && !history_positions && requested_depth > 1 && !mtp.split_target_verification()) {
                auto queued = ops.greedy_draft(hidden_rows, history_ids, requested_depth);
                if (queued.ids) {
                    predictor_history_position += history_rows;
                    require_execution(predictor.position() == predictor_history_position + requested_depth - 1,
                                      "queued MTP predictor cache did not advance");
                    maintenance = maintenance || queued.initialized;
                    result.queued = std::move(queued.ids);
                    return result;
                }
            }

            auto head = ops.predictor_step(std::move(hidden_rows), std::move(history_ids), std::move(history_positions),
                                           models::MtpStepMode::tail,
                                           compact_stochastic && draft_sampling.top_k <= 64 && !penalties);
            predictor_history_position += history_rows;
            require_execution(predictor.position() == predictor_history_position,
                              "MTP predictor cache did not advance");
            const auto& sample = head.sample_hidden;
            const auto& chain = head.chain_hidden;
            auto sample_hidden = ops.slice(sample, 1, ops.size(sample, 1) - 1, 1);
            auto chain_hidden = ops.slice(chain, 1, ops.size(chain, 1) - 1, 1);
            for (int position = 0; position < requested_depth; ++position) {
                auto draft_logits = ops.reshape(ops.logits_for(sample_hidden), {1, -1});
                const int32_t token = select_draft(draft_logits);
                if (position + 1 < requested_depth) {

                    auto next = ops.predictor_step(
                        chain_hidden, ops.ids_for({token}),
                        positioned_prompt ? ops.decode_positions(predictor_history_position + position + 1, 1)
                                          : Tensor{},
                        models::MtpStepMode::full, compact_stochastic && !penalties);
                    sample_hidden = next.sample_hidden;
                    chain_hidden = next.chain_hidden;
                }
            }
            return result;
        };

        auto cycle_started = Clock::now();
        auto draft = prepare_draft(initial_hidden, {pending}, bounded_depth(depth_controller->depth()), true);
        double draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - cycle_started).count();
        mtp_state.stats.head_ms += draft_ms;
        while (generated < limit) {
            if (output.stopped()) {
                finish();
                co_return;
            }
            if (depth_controller->parked()) {
                const auto plain_started = Clock::now();
                Tensor raw_step;
                auto hidden_step = ops.target_forward(ops.ids_for({pending}), &raw_step);
                const auto next = ops.sample_constrained(ops.logits_for(hidden_step), counts, constraint_cursor);
                mtp_state.stats.target_ms +=
                    std::chrono::duration<double, std::milli>(Clock::now() - plain_started).count();
                if (constraint_cursor)
                    constraint_cursor->accept(next);
                committed_last_hidden = ops.slice(raw_step, 1, ops.size(raw_step, 1) - 1, 1);
                auto delta = output.append(std::vector<int64_t>{next});
                accept(delta);

                ++mtp_state.stats.standard_tokens;
                bool time_sample = !maintenance;
                {
                    const bool initialized = ops.take_target_maintenance();
                    const bool predictor_initialized = std::exchange(ops.predictor_maintenance, false);
                    time_sample = time_sample && !initialized && !predictor_initialized;
                }
                depth_controller->observe_plain_window(cycle_started, Clock::now(), time_sample);
                if (const auto measured = depth_controller->measured_cycle_ms(0))
                    mtp_state.stats.measured_depth_ms[0] = *measured;
                mtp_state.stats.selected_depth = depth_controller->depth();
                mtp_state.stats.reentry_probes = depth_controller->reentries();
                pending = next;
                finish();
                co_yield std::move(delta);
                cycle_started = Clock::now();
                maintenance = false;
                draft = prepare_draft(committed_last_hidden, {pending},
                                      output.stopped() ? 0 : bounded_depth(depth_controller->depth()), false);
                draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - cycle_started).count();
                mtp_state.stats.head_ms += draft_ms;
                if (output.stopped()) {
                    finish();
                    co_return;
                }
                continue;
            }
            const int draft_count =
                draft.queued ? static_cast<int>(draft.queued.size(1) - 1) : static_cast<int>(draft.tokens.size());
            // Depth selection pays for the draft prepared before verification
            // as well. Keep that complete cycle when comparing with depth zero.
            const auto verify_started = Clock::now();
            Tensor verified_raw;
            Tensor verified;
            const bool split_target = mtp.split_target_verification();
            if (split_target) {
                Tensor pending_raw;
                auto pending_hidden = ops.target_forward(ops.ids_for({pending}), &pending_raw);
                if (draft_count > 0) {
                    // The pending token is already committed. Journal only
                    // the suffix, using the same hooks as joint verification.
                    ops.begin_target_routes(draft_count);
                    std::vector<int64_t> draft_ids(draft.tokens.begin(), draft.tokens.end());
                    Tensor draft_raw;
                    auto draft_hidden = ops.target_suffix(ops.ids_for(std::move(draft_ids)), &draft_raw);
                    verified = ops.concatenate({pending_hidden, draft_hidden}, 1);
                    verified_raw = ops.concatenate({pending_raw, draft_raw}, 1);
                } else {
                    verified = std::move(pending_hidden);
                    verified_raw = std::move(pending_raw);
                }
            } else {
                if (draft_count > 0)
                    ops.begin_target_routes(draft_count + 1);
                auto ids = draft.queued;
                if (!ids) {
                    std::vector<int64_t> verify_ids{pending};
                    verify_ids.insert(verify_ids.end(), draft.tokens.begin(), draft.tokens.end());
                    ids = ops.ids_for(std::move(verify_ids));
                }
                verified =
                    ops.target_forward(std::move(ids), &verified_raw, draft_count > 0 ? 1 : 0, bool(draft.queued));
            }
            auto targets = ops.reshape(ops.logits_for(verified), {std::int64_t(draft_count) + 1, metadata.vocab_size});

            if (constraint_cursor && !greedy)
                targets = constrain_verification(targets, draft.tokens, constraint_cursor);

            ++mtp_state.stats.cycles;
            mtp_state.stats.drafted_tokens += static_cast<uint64_t>(draft_count);
            ++mtp_state.stats.depth_cycles.at(static_cast<size_t>(draft_count));
            for (int position = 0; position < draft_count; ++position) {
                ++mtp_state.stats.position_drafted.at(static_cast<size_t>(position));
            }

            auto row_counts = penalties ? ops.clone(counts) : Tensor{};
            policy::ChainVerification result;
            if (draft_count == 0) {
                // No proposal distribution is needed: use the ordinary GPU
                // sampler rather than transferring a vocabulary row.
                result = {0, ops.sample_normal(ops.slice(targets, 0, 0, 1), row_counts), true};
            } else if (greedy) {
                std::vector<int32_t> target_tokens;
                if (draft.queued) {
                    auto packet = ops.verify_greedy(draft.queued, targets);
                    require_execution(packet.size() == static_cast<std::size_t>(2 * draft_count + 1),
                                      "queued MTP verification packet is incomplete");
                    policy::assign_tokens(draft.tokens, std::span(packet).first(draft_count), metadata.vocab_size);
                    policy::assign_tokens(target_tokens, std::span(packet).subspan(draft_count), metadata.vocab_size);
                } else if (!penalties)
                    target_tokens = ops.greedy_tokens(targets);
                if (target_tokens.empty()) {
                    target_tokens.reserve(static_cast<size_t>(draft_count + 1));
                    for (int row = 0; row <= draft_count; ++row) {
                        target_tokens.push_back(ops.sample_normal(ops.slice(targets, 0, row, 1), row_counts));
                        if (row < draft_count && penalties) {
                            ops.add_counts(row_counts,
                                           ops.ids_for({std::int64_t(draft.tokens[static_cast<size_t>(row)])}));
                        }
                    }
                }
                result = policy::verify_greedy(draft.tokens, target_tokens);
            } else if (compact_stochastic) {
                std::vector<CompactDistribution> target_probabilities;
                if (!penalties) {
                    // One device top-k and one compact host transfer for the
                    // complete verification window.
                    target_probabilities = ops.compact_probability_rows(targets, sampling);
                } else {
                    target_probabilities.reserve(static_cast<size_t>(draft_count + 1));
                    for (int row = 0; row <= draft_count; ++row) {
                        target_probabilities.push_back(
                            ops.compact_probabilities(ops.slice(targets, 0, row, 1), row_counts, sampling));
                        if (row < draft_count) {
                            ops.add_counts(row_counts,
                                           ops.ids_for({std::int64_t(draft.tokens[static_cast<size_t>(row)])}));
                        }
                    }
                }
                std::vector<double> acceptance_uniforms(static_cast<size_t>(draft_count));
                std::generate(acceptance_uniforms.begin(), acceptance_uniforms.end(),
                              [&] { return sampler.next_uniform(); });
                result = policy::verify_compact_chain(draft.tokens, draft.compact_probabilities, target_probabilities,
                                                      acceptance_uniforms, sampler.next_uniform());
            } else {
                std::vector<std::vector<float>> target_probabilities;
                target_probabilities.reserve(static_cast<size_t>(draft_count + 1));
                for (int row = 0; row <= draft_count; ++row) {
                    target_probabilities.push_back(
                        ops.probabilities(ops.slice(targets, 0, row, 1), row_counts, sampling));
                    if (row < draft_count && penalties) {
                        ops.add_counts(row_counts, ops.ids_for({std::int64_t(draft.tokens[static_cast<size_t>(row)])}));
                    }
                }
                std::vector<double> acceptance_uniforms(static_cast<size_t>(draft_count));
                std::generate(acceptance_uniforms.begin(), acceptance_uniforms.end(),
                              [&] { return sampler.next_uniform(); });
                result = policy::verify_stochastic_chain(draft.tokens, draft.probabilities, target_probabilities,
                                                         acceptance_uniforms, sampler.next_uniform());
            }

            int accepted = static_cast<int>(result.accepted_drafts);
            require_execution(accepted >= 0 && accepted <= draft_count && result.next_token >= 0 &&
                                  result.next_token < metadata.vocab_size,
                              "MTP verification returned invalid data");
            if (constraint_cursor) {
                auto constraint_counts = penalties ? ops.clone(counts) : Tensor{};
                bool corrected = false;
                for (int position = 0; position < accepted; ++position) {
                    const int32_t token = draft.tokens[static_cast<size_t>(position)];
                    if (!constraint_cursor->allows(token)) {
                        accepted = position;
                        result.next_token = ops.sample_constrained(ops.slice(targets, 0, position, 1),
                                                                   constraint_counts, constraint_cursor);
                        result.bonus = false;
                        corrected = true;
                        break;
                    }
                    constraint_cursor->accept(token);
                    if (penalties) {
                        ops.add_counts(constraint_counts, ops.ids_for({token}));
                    }
                }
                if (!corrected) {
                    if (!constraint_cursor->allows(result.next_token)) {
                        result.next_token = ops.sample_constrained(ops.slice(targets, 0, accepted, 1),
                                                                   constraint_counts, constraint_cursor);
                        result.bonus = false;
                    }
                }
                constraint_cursor->accept(result.next_token);
                result.accepted_drafts = static_cast<size_t>(accepted);
            }
            // Target submission may be asynchronous. Verification includes
            // sampling and acceptance, which finish before state resolution.
            const auto verify_finished = Clock::now();
            mtp_state.stats.target_ms +=
                std::chrono::duration<double, std::milli>(verify_finished - verify_started).count();
            mtp_state.stats.accepted_tokens += static_cast<uint64_t>(accepted);
            for (int position = 0; position < accepted; ++position) {
                ++mtp_state.stats.position_accepted.at(static_cast<size_t>(position));
            }

            std::vector<int64_t> candidates(draft.tokens.begin(), draft.tokens.begin() + accepted);
            candidates.push_back(result.next_token);
            auto delta = output.append(candidates);
            accept(delta);
            const int emitted_accepted = std::min<int>(accepted, delta.token_ids.size());
            const auto resolve_routes = [&](int rows) {
                ops.resolve_target_routes(rows - int(split_target), output.result.cancelled);
            };
            const auto resolve_started = Clock::now();
            if (draft_count > 0) {
                if (emitted_accepted == draft_count) {
                    state.commit_speculative();
                    resolve_routes(emitted_accepted + 1);
                } else {
                    const bool retained = ops.retains_partial_target_prefix(emitted_accepted);
                    ops.rollback_target(retained ? emitted_accepted : 0);
                    // A fallback replay observes the accepted rows itself.
                    // Publish only pending here so those rows count once.
                    resolve_routes(retained ? emitted_accepted + 1 : 1);
                    if (!retained && emitted_accepted > 0) {
                        std::vector<int64_t> replay(draft.tokens.begin(), draft.tokens.begin() + emitted_accepted);
                        (void)ops.target_forward(ops.ids_for(std::move(replay)));
                    }
                }
            } else
                resolve_routes(1);
            committed_last_hidden = ops.slice(verified_raw, 1, emitted_accepted, 1);
            mtp_state.stats.rollback_ms +=
                std::chrono::duration<double, std::milli>(Clock::now() - resolve_started).count();
            if (output.stopped()) {
                if (mtp.blockwise_drafting()) {
                    flush_history();
                    // Block predictors retain the committed target rows rather
                    // than shifted input/hidden pairs. EOS can truncate an
                    // accepted draft, so use the target's actual cache boundary.
                    const auto rows = state.position() - predictor_history_position;
                    require_execution(rows >= 0 && rows <= ops.size(verified_raw, 1),
                                      "block predictor final target boundary is incompatible");
                    if (rows > 0) {
                        append_blockwise_context(ops.slice(verified_raw, 1, 0, rows), predictor_history_position);
                        predictor_history_position += rows;
                    }
                } else if (mtp.teacher_forced_prompt_prime()) {
                    // The bonus token has not entered the target KV yet.
                    // Keep the shifted predictor history at target minus one.
                    mtp.trim_cache_to(predictor, predictor_history_position);
                    if (emitted_accepted) {
                        std::vector<int32_t> committed_ids;
                        policy::assign_tokens(committed_ids, std::span(delta.token_ids).first(emitted_accepted),
                                              metadata.vocab_size);
                        (void)prepare_draft(ops.slice(verified_raw, 1, 0, committed_ids.size()), committed_ids, 0,
                                            false);
                    }
                }
                finish();
                co_yield std::move(delta);
                co_return;
            }

            const auto cycle_finished = Clock::now();
            ops.trace_cycle(mtp_state.stats.cycles, draft_count, accepted, draft_ms,
                            std::chrono::duration<double, std::milli>(verify_finished - verify_started).count(),
                            std::chrono::duration<double, std::milli>(Clock::now() - verify_finished).count());
            bool time_sample = !maintenance;
            {
                const bool initialized = ops.take_target_maintenance();
                const bool predictor_initialized = std::exchange(ops.predictor_maintenance, false);
                time_sample = time_sample && !initialized && !predictor_initialized;
            }
            depth_controller->observe_window(draft_count, accepted, cycle_started, cycle_finished, time_sample);
            mtp_state.stats.park_count = depth_controller->parks();
            mtp_state.stats.selected_depth = depth_controller->depth();
            for (int depth = 0; depth <= depth_controller->maximum_depth(); ++depth) {
                if (const auto measured = depth_controller->measured_cycle_ms(depth)) {
                    mtp_state.stats.measured_depth_ms.at(static_cast<size_t>(depth)) = *measured;
                }
            }

            if (draft_count > 0) {
                if (accepted == draft_count) {
                    mtp_state.accepted += static_cast<uint64_t>(accepted);
                } else {
                    mtp_state.accepted += static_cast<uint64_t>(accepted);
                    ++mtp_state.rejected;
                }
            }
            ++mtp_state.cycles;
            pending = result.next_token;
            std::vector<int32_t> next_ids;
            next_ids.reserve(static_cast<size_t>(accepted + 1));
            next_ids.insert(next_ids.end(), draft.tokens.begin(), draft.tokens.begin() + accepted);
            next_ids.push_back(pending);
            // Publish committed tokens before computing the next draft. A
            // cold next-width replay must not hold this completed batch back.
            // Resume timing after the consumer returns, excluding its delay.
            finish();
            co_yield std::move(delta);
            cycle_started = Clock::now();
            maintenance = false;
            draft = prepare_draft(ops.slice(verified_raw, 1, 0, accepted + 1), next_ids,
                                  output.stopped() ? 0 : bounded_depth(depth_controller->depth()), false);
            draft_ms = std::chrono::duration<double, std::milli>(Clock::now() - cycle_started).count();
            mtp_state.stats.head_ms += draft_ms;
            // Cancellation between yields still commits predictor history for
            // prefix restoration, without running another speculative chain.
            if (output.stopped()) {
                finish();
                co_return;
            }
        }
        finish();
    }
}

} // namespace

Generation generate_mtp(const models::CausalModel& model, models::State& state, Executor& executor,
                        Executor& predictor_execution, weights::Cache& weights, Budget& budget,
                        const ModelSource* source, mtp::State& mtp_state, InferenceRequest& request,
                        InferenceOutput& output, std::int64_t prefill_chunk_size, std::int64_t prefill_compute_chunk,
                        double prefill_prepare_ms, const models::Prepared* prepared, std::size_t reused_tokens,
                        Tensor restored_last_hidden, Tensor* session_last_hidden, std::size_t stable_prefix_tokens,
                        Device device, models::ForwardOptions options, bool profile, bool graph_enabled) {
    auto* predictor = model.predictor();
    if (!model.supports_speculation() || !predictor)
        throw std::invalid_argument("this model has no speculative predictor");
    if (!state.predictor || !state.predictor->belongs_to(*predictor))
        throw std::invalid_argument("predictor state is unavailable or belongs to another model");
    MtpOps ops{model,
               state,
               executor,
               predictor_execution,
               weights,
               budget,
               source,
               model.info(),
               *predictor,
               *state.predictor,
               mtp_state,
               prepared,
               device,
               options,
               profile,
               output,
               prefill_compute_chunk,
               graph_enabled};
    ops.target_graph_captures = weights.activity().graph_captures;
    return speculative_sequence(std::move(ops), request, output, prefill_chunk_size, prefill_prepare_ms, reused_tokens,
                                std::move(restored_last_hidden), session_last_hidden, stable_prefix_tokens);
}
} // namespace tyloi::engine
