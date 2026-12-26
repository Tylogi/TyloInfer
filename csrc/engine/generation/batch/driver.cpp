#include "engine/generation/batch/driver.h"
#include "components/error.h"
#include "engine/memory/budget.h"
#include "engine/executor.h"
#include "engine/generation/decode.h"
#include "engine/generation/prefill/budget.h"
#include "engine/ops/ops.h"
#include "engine/weights/cache/cache.h"
#include "engine/weights/cache/workspace.h"
#include "engine/weights/moe/residency/retention.h"
#if TYLOINFER_HAS_CUDA
#include "engine/backends/cuda/executor/graph/verification_readout.h"
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <array>
#include <exception>
#include <optional>
#include <stdexcept>
#include <utility>

namespace tyloi::engine {

// Graph events are serviced while the batch coroutine is suspended before replay.
static void admit_graph_step(Capture& capture, const GraphRequest& request, bool restore = false,
                             std::optional<std::size_t>* workspace = nullptr) try {
    capture.step(request, restore, workspace);
} catch (const GraphMemoryBudgetExceeded&) {
    throw;
} catch (const ResourceExhausted& error) {
    throw GraphMemoryBudgetExceeded(error.what());
}

void reserve_batch(Budget& budget, Device primary_device, const models::BatchGrowth& values, std::size_t margin,
                   bool primary, bool graph_workspace, std::span<const std::pair<Device, std::size_t>> pinned_growth) {
    models::BatchGrowth growth;
    for (const auto& [device, bytes] : values) {
        auto found =
            std::find_if(growth.begin(), growth.end(), [&](const auto& value) { return value.first == device; });
        if (found == growth.end())
            growth.emplace_back(device, bytes);
        else
            found->second = prefill_budget_add(found->second, bytes);
    }
    if (primary &&
        std::none_of(growth.begin(), growth.end(), [&](const auto& value) { return value.first == primary_device; }))
        growth.emplace_back(primary_device, 0);
    models::BatchGrowth admission;
    constexpr auto budget_margin = std::size_t(64) << 20;
    for (const auto& [device, bytes] : growth) {
        if (!bytes && !(primary && device == primary_device))
            continue;
        if (device.is_cpu())
            admission.emplace_back(device, bytes);
        else {
            const auto extra = margin > budget_margin ? margin - budget_margin : 0;
            auto requested = prefill_budget_add(bytes, extra);
            if (!requested)
                requested = 1;
            admission.emplace_back(device, requested);
        }
    }
    if (graph_workspace)
        budget.reserve_graph(admission, false, pinned_growth);
    else
        budget.reserve(admission);
}

void submit_batch(Executor& executor, std::span<const Tensor> outputs, std::span<models::BatchState* const> states) {
    if (!executor.requires_state_on_submit()) {
        executor.submit(outputs);
        return;
    }
    std::vector<Tensor> retained(outputs.begin(), outputs.end());
    for (const auto* state : states) {
        auto storage = state->storage();
        retained.insert(retained.end(), storage.begin(), storage.end());
    }
    executor.submit(retained);
}

void submit_batch(Executor& executor, std::span<const models::Decoded> outputs,
                  std::span<models::BatchState* const> states) {
    std::vector<Tensor> retained;
    for (const auto& output : outputs) {
        for (const auto& value : {output.hidden, output.raw, output.logits, output.compact, output.ids})
            if (value)
                retained.push_back(value);
    }
    submit_batch(executor, std::span<const Tensor>{retained}, states);
}

std::vector<models::Decoded> prefill_batch(models::Batch& batch, Executor& executor, weights::Cache& weights,
                                           Budget& budget, Device device, std::vector<models::BatchState*> states,
                                           std::vector<Tensor> ids,
                                           std::span<const models::VerificationRow> verification,
                                           weights::Loan* prefill_loan, std::optional<std::size_t>* deferred_workspace,
                                           const std::function<bool()>& cancelled) {
    using Clock = std::chrono::steady_clock;
    const auto* profile_flag = std::getenv("TYLOINFER_PROFILE_MTP_ALL_STEPS");
    const bool profile_verification = !verification.empty() && profile_flag && profile_flag[0] == '1';
#if TYLOINFER_HAS_CUDA
    std::int64_t ranked_rows = 0;
    if (device.is_cuda() && !verification.empty() &&
        std::ranges::all_of(verification, [](const auto& row) { return row.compact_sampling; })) {
        for (const auto& row : verification)
            ranked_rows += static_cast<std::int64_t>(row.tokens.size());
        if (ranked_rows > 32)
            ranked_rows = 0;
    }
    cuda::VerificationReadout ranked(ranked_rows);
#endif
    const auto started = profile_verification ? Clock::now() : Clock::time_point{};
    double planning_ms = 0, graph_ms = 0;
    std::size_t graph_events = 0;
    const weights::Cache::PinnedRecovery required_pinned(weights, device);
    Capture capture(executor, weights, budget, device);
    auto work = executor.work();
    std::unique_ptr<weights::Loan> loan;
    StepSequence<std::vector<models::Decoded>> job;
    std::optional<std::vector<models::Decoded>> result;
    try {
        auto profile = [&] {
            if (!verification.empty())
                return ops::ProfileCapture(false);
            std::int64_t tokens = 0;
            for (const auto& input : ids)
                tokens += input.numel();
            return ops::ProfileCapture::prefill_once(tokens);
        }();
        job = verification.empty() ? batch.prefill(states, std::move(ids))
                                   : batch.verify(states, std::move(ids), verification);
        for (;;) {
            StepResult<std::vector<models::Decoded>> step;
            const auto tick = profile_verification ? Clock::now() : Clock::time_point{};
            {
                const weights::PrefillExpertResidency residency(verification.empty());
                auto scope = work->enter();
                step = job.next();
            }
            if (profile_verification)
                planning_ms += std::chrono::duration<double, std::milli>(Clock::now() - tick).count();
            const int events =
                int(bool(step.value)) + int(bool(step.layer)) + int(bool(step.workspace)) + int(bool(step.graph));
            if (events > 1 || (step.state == StepState::complete && events))
                throw std::logic_error("invalid batch prefill event");
            if (!step)
                break;
            if (step.state != StepState::advanced || result)
                throw std::logic_error("invalid batch prefill event");
            if (step.layer) {
                work->step(*step.layer);
                if (step.layer->phase == LayerEvent::Phase::end && cancelled && cancelled())
                    throw std::runtime_error("prefill cancelled");
            } else if (step.graph) {
                const auto tick = profile_verification ? Clock::now() : Clock::time_point{};
                admit_graph_step(capture, *step.graph, false, deferred_workspace);
                if (profile_verification) {
                    graph_ms += std::chrono::duration<double, std::milli>(Clock::now() - tick).count();
                    ++graph_events;
                }
            } else if (step.workspace) {
                const auto request = *step.workspace;
                if (request.bytes) {
                    if (loan || request.output || request.extra)
                        throw std::logic_error("invalid batch workspace acquisition");
                    loan = std::make_unique<weights::Loan>(weights);
                    if (request.tile) {
                        const auto admitted = budget.tiled_workspace(device, *loan, request, verification.empty());
                        *request.tile->compute = admitted;
                    } else
                        loan->begin(request.bytes);
                } else {
                    if (!loan || !request.output || request.tile)
                        throw std::logic_error("invalid batch workspace completion");
                    std::array<Tensor*, 2> outputs{request.output, request.extra};
                    loan->finish(std::span<Tensor* const>{outputs.data(), request.extra ? 2U : 1U});
                    loan.reset();
                }
            } else if (step.value)
                result = std::move(*step.value);
        }
        if (!result)
            throw std::runtime_error("batch prefill ended without a result");
        if (loan)
            throw std::logic_error("batch prefill ended while workspace is borrowed");
        submit_batch(executor, *result, states);
        capture.finish();
        work->finish();
        job = {};
#if TYLOINFER_HAS_CUDA
        std::int64_t captured_rows = 0;
        for (const auto& packet : ranked.packets())
            captured_rows += packet.size(0);
        if (ranked_rows && captured_rows == ranked_rows && result->size() == verification.size()) {
            auto packets = ops::cat(ranked.packets(), 0);
            std::int64_t offset = 0;
            for (std::size_t i = 0; i < result->size(); ++i) {
                const auto rows = static_cast<std::int64_t>(verification[i].tokens.size());
                (*result)[i].compact = ops::slice(packets, 0, offset, offset + rows);
                offset += rows;
            }
        }
#endif
        if (prefill_loan) {
            std::vector<Tensor*> outputs;
            for (auto& row : *result)
                for (auto* output : {&row.hidden, &row.raw, &row.logits, &row.compact, &row.ids})
                    if (*output)
                        outputs.push_back(output);
            prefill_loan->detach(outputs);
        }
        if (profile_verification)
            std::fprintf(
                stderr,
                "runtime_verification_driver requests=%zu total_ms=%.6f steps_ms=%.6f graph_events=%zu graph_ms=%.6f\n",
                states.size(), std::chrono::duration<double, std::milli>(Clock::now() - started).count(), planning_ms,
                graph_events, graph_ms);
        return std::move(*result);
    } catch (...) {
        auto failure = std::current_exception();
        try {
            capture.drain();
        } catch (...) {
        }
        job = {};
        work.reset();
        loan.reset();
        std::rethrow_exception(failure);
    }
}

std::unique_ptr<models::Batch::Plan> plan_batch(models::Batch& batch, Executor& executor, weights::Cache& weights,
                                                Budget& budget, Device device,
                                                const std::vector<models::BatchRow>& rows, bool greedy) {
    const weights::Cache::PinnedRecovery required_pinned(weights, device);
    Capture capture(executor, weights, budget, device);
    std::unique_ptr<models::Batch::Plan> plan;
    StepSequence<std::unique_ptr<models::Batch::Plan>> job;
    try {
        job = batch.plan(rows, greedy);
        for (;;) {
            auto step = job.next();
            if (step.layer || step.workspace || (step.graph && step.value) ||
                (step.state == StepState::complete && (step.graph || step.value)))
                throw std::logic_error("invalid batch graph plan event");
            if (!step)
                break;
            if (step.state != StepState::advanced)
                throw std::logic_error("invalid batch graph plan event");
            if (step.graph) {
                if (plan)
                    throw std::logic_error("batch graph plan continued after its result");
                admit_graph_step(capture, *step.graph);
            } else if (step.value) {
                if (plan || !*step.value)
                    throw std::logic_error("invalid batch graph plan result");
                plan = std::move(*step.value);
            } else if (plan)
                throw std::logic_error("batch graph plan continued after its result");
        }
        capture.finish();
        job = {};
        return plan;
    } catch (...) {
        auto failure = std::current_exception();
        try {
            capture.drain();
        } catch (...) {
        }
        job = {};
        std::rethrow_exception(failure);
    }
}

std::optional<Tensor> capture_batch(models::Batch& batch, Executor& executor, weights::Cache& weights, Budget& budget,
                                    Device device, const std::vector<models::BatchRow>& rows, const Tensor& host_ids,
                                    bool greedy, const models::Batch::Plan& plan, bool needs_routed_restore,
                                    std::optional<std::size_t>* deferred_workspace,
                                    std::optional<std::size_t> dense_replay_growth) {
    Capture capture(executor, weights, budget, device, dense_replay_growth);
    StepSequence<std::optional<Tensor>> job;
    std::optional<std::optional<Tensor>> result;
    try {
        job = batch.capture(rows, host_ids, greedy, plan);
        while (auto step = job.next()) {
            if (step.state != StepState::advanced || step.layer || step.workspace || (step.graph && step.value) ||
                result)
                throw std::logic_error("invalid batch capture event");
            if (step.graph) {
                admit_graph_step(capture, *step.graph, needs_routed_restore, deferred_workspace);
                if (step.graph->phase == GraphPhase::installed)
                    needs_routed_restore = false;
            } else if (step.value)
                result.emplace(std::move(*step.value));
        }
        if (!result)
            throw std::runtime_error("batch capture ended without a result");
        if (*result) {
            if (needs_routed_restore)
                throw std::logic_error("batch graph skipped its residency boundary");
            std::vector<models::BatchState*> states;
            for (const auto& row : rows)
                if (row.eligible)
                    states.push_back(row.state);
            submit_batch(executor, std::span<const Tensor>{&**result, 1}, states);
        }
        capture.finish();
        job = {};
        return std::move(*result);
    } catch (...) {
        auto failure = std::current_exception();
        try {
            capture.drain();
        } catch (...) {
        }
        job = {};
        std::rethrow_exception(failure);
    }
}

} // namespace tyloi::engine
