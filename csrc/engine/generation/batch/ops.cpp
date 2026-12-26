#include "engine/generation/batch/ops.h"
#include "engine/models/common/block_planner.h"
#include "engine/engine.h"

#if TYLOINFER_HAS_CUDA
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/ops/sampling/launch.h"
#include "engine/backends/cuda/ops/tensor.h"
#endif

#include "components/error.h"
#include "engine/memory/budget.h"
#include "engine/config.h"
#include "engine/executor.h"
#include "engine/generation/batch/batch.h"
#include "engine/generation/batch/driver.h"
#include "engine/generation/batch/plan_cache.h"
#include "engine/generation/decode.h"
#include "engine/generation/mtp/generation.h"
#include "engine/requests/policy.h"
#include "engine/generation/mtp/cohort_policy.h"
#include "engine/generation/mtp/history_lookup.h"
#include "engine/generation/mtp/tree_policy.h"
#include "engine/ops/tree.h"
#include "engine/generation/batch/draft.h"
#include "engine/generation/prefill/budget.h"
#include "engine/generation/sampling.h"
#include "engine/generation/session.h"
#include "engine/models/batch.h"
#include "engine/models/causal_model.h"
#include "engine/models/common/mtp.h"
#include "engine/ops/ops.h"
#include "engine/state/session/sessions.h"
#include "engine/weights/cache/cache.h"
#include "engine/weights/cache/workspace.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <cmath>
#include <cstdio>
#include <exception>
#include <limits>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::engine {

namespace {

struct BatchRow : BatchRequest, BatchDraft {
    using BatchRequest::BatchRequest;
    std::optional<weights::Cache::Routes> planned_prefill_routes;
    std::optional<Sampler> sampler;
    Tensor counts, ids;
    std::vector<std::unique_ptr<Executor::Timer>> timers;
    std::unique_ptr<models::BatchState> state;
    std::int64_t row = -1;
    double packed_ms = 0;
    bool caching = false;
    bool speculative = false;
    std::size_t live_prefix_tokens = 0;
    bool short_continuation = false;
    std::uint64_t last_decode_epoch = 0;
    Tensor raw;
    models::Decoded verified;
    mtp::HistoryLookup history_lookup;
    bool history_draft = false;
    std::optional<models::MtpTree> tree;
    mtp::TreeLookup tree_lookup;
    std::size_t lookup_tokens = 0, maximum_tree_width = 0;
    std::vector<int> accepted_path;
    int tree_depth = 0;
    std::vector<std::int64_t> candidates;
    mtp::PolicyState policy;
    std::unique_ptr<mtp::DepthPolicy> depth;
    mtp::GenerationStats mtp_stats;
    mtp::DepthPolicy::Clock::time_point started;
    std::int64_t predictor_token = 0;
    std::vector<Tensor> predictor_history;
    std::vector<std::int64_t> predictor_history_ids;
    Tensor predictor_history_and_anchor;
    std::size_t accepted = 0, route_offset = 0;
    bool draft_initialized = false;
    bool confidence_window = false;
    bool unresolved = false;
};

std::exception_ptr prefill_failure(std::exception_ptr failure) {
    try {
        std::rethrow_exception(failure);
    } catch (const ResourceExhausted& error) {
        if (environment_enabled("TYLOINFER_TRACE_RESIDENCY_MEMORY", false))
            std::fprintf(stderr, "batch_prefill_resource_error %s\n", error.what());
        return std::make_exception_ptr(InferenceInputError(
            InferenceInputErrorCode::ContextLength, "insufficient GPU or pinned RAM for prefill workspace; reduce "
                                                    "concurrent requests or the packed prefill token budget"));
    } catch (...) {
    }
    return failure;
}

void merge_growth(models::BatchGrowth& target, const models::BatchGrowth& source) {
    for (const auto& [device, bytes] : source) {
        auto it = std::find_if(target.begin(), target.end(), [&](const auto& item) { return item.first == device; });
        if (it == target.end())
            target.emplace_back(device, bytes);
        else
            it->second = prefill_budget_add(it->second, bytes);
    }
}

class Ops {
  public:
    using Request = BatchRow;
    using State = BatchState<Request>;
    using Sample = models::BatchSample;
    struct Decoded {
        Tensor logits;
        std::vector<std::int64_t> sampled;
        bool speculative = false;
    };
    static constexpr bool isolate_prefill_failures = true;
    static constexpr bool isolate_context_growth_failures = true;

    Ops(models::CausalModel& model, std::unique_ptr<models::Batch> batch, Executor& executor, weights::Cache& weights,
        Budget& budget, state::Sessions& sessions, ContinuousBatchConfig config, Device device, bool packed,
        std::int64_t packed_tokens, models::ForwardOptions forward, Executor* predictor_execution)
        : model_(model), batch_(std::move(batch)), executor_(executor), weights_(weights), budget_(&budget),
          sessions_(sessions), config_(std::move(config)), device_(device), packed_(packed),
          packed_tokens_(packed_tokens), forward_(std::move(forward)), mtp_(model.predictor()),
          predictor_execution_(predictor_execution) {
        if (!batch_ || config_.max_sequences == 0 || config_.max_sequences > max_continuous_batch_sequences)
            throw std::invalid_argument("continuous batching supports 1..32 requests");
    }

    void bind(Budget& budget) noexcept { budget_ = &budget; }
    std::optional<std::size_t> warmup(std::int64_t prefill_chunk) {
        auto scope = executor_.enter();
        if (config_.preallocate && !states_prepared_) {
            std::vector<std::unique_ptr<models::BatchState>> prepared;
            prepared.reserve(config_.max_sequences);
            for (std::size_t i = 0; i < config_.max_sequences; ++i) {
                auto row = batch_->make_state(1);
                budget_->reserve(row->initial_growth_bytes(), true);
                row->initialize();
                if (auto* target = row->target()) {
                    budget_->reserve(target->preallocate_growth());
                    target->preallocate();
                }
                prepared.push_back(std::move(row));
            }
            executor_.drain();
            prepared_states_ = std::move(prepared);
            states_prepared_ = true;
        }
        if (!config_.cuda_graph || max_context() < 2 || !weights_.supports_graph_residency_restore(device_))
            return std::nullopt;
        const auto start = std::chrono::steady_clock::now();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        weights::Cache::Warmup freeze_routes(weights_, false);
        std::unique_ptr<models::BatchState> row;
        const auto release = [&] {
            executor_.drain();
            if (row)
                batch_->release(*row);
            if (row && config_.preallocate) {
                row->reset_for_next_request();
                prepared_states_.push_back(std::move(row));
            } else
                row.reset();
            batch_->retire(0);
            executor_.reclaim(device_);
        };
        try {
            constexpr auto margin = std::size_t(64) << 20;
            if (prepared_states_.empty())
                row = batch_->make_state(1);
            else {
                row = std::move(prepared_states_.back());
                prepared_states_.pop_back();
            }
            reserve(row->initial_growth_bytes(), margin);
            row->initialize();
            const std::int64_t token = 17 % vocab_size();
            const auto host = ops::reshape(ops::tensor(std::span{&token, 1}, Device(kCPU)), {1, 1});
            reserve(row->prefill_growth_bytes(1), margin);
            run_prefill({row.get()}, {ops::copy(host, device_)});
            reserve(batch_->activate_growth(*row), margin);
            batch_->activate(*row);
            const std::vector<models::BatchRow> rows{{row.get(), token, row->position(), 1, true, false}};
            reserve(batch_->decode_growth(rows), margin);
            batch_->prepare_decode(rows);
            auto plan = plan_graph(rows, false);
            if (plan && plan->restores_routed_on_install) {
                reserve_batch(*budget_, device_, plan->growth, margin, false, true, plan->pinned_growth);
                std::optional<std::size_t> workspace;
                auto output = capture_batch(*batch_, executor_, weights_, *budget_, device_, rows, host, false, *plan,
                                            false, &workspace);
                if (output && workspace && batch_->pause_decode(*row)) {
                    row->reset_for_next_request();
                    executor_.submit(row->storage());
                    executor_.drain();
                    const auto prompt_rows = std::min(prefill_chunk, max_context());
                    const auto workspace_bytes = row->prefill_workspace_bytes(prompt_rows);
                    const auto prefill_floor = budget_->batch_prefill_floor(
                        primary_growth_bytes(
                            row->prefill_growth_bytes(prompt_rows),
                            prefill_budget_add(
                                workspace_bytes.ordinary,
                                prefill_budget_add(workspace_bytes.loanable, workspace_bytes.contiguous_scratch))),
                        batch_->supports_prefill_workspace_loan());
                    idle_state_ = std::move(row);
                    paused_graph_ = idle_state_.get();
                    if (environment_enabled("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
                        std::fprintf(
                            stderr,
                            "runtime_batch_graph_warmup rows=1 workspace_bytes=%zu prefill_floor=%zu elapsed_ms=%.3f\n",
                            *workspace, prefill_floor,
                            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - start)
                                .count());
                    return std::max(*workspace, prefill_floor);
                }
            }
        } catch (...) {
            const auto failure = prefill_failure(std::current_exception());
            release();
            try {
                std::rethrow_exception(failure);
            } catch (const InferenceInputError& error) {
                if (error.code == InferenceInputErrorCode::ContextLength)
                    return std::nullopt;
                throw;
            }
        }
        release();
        return std::nullopt;
    }
    bool accepts(const EngineRequest& request) const {
        const auto& input = request.input;
        if (request.decision || input.media)
            return false;
        const bool persistent_prefix = input.prefix_cache_enabled &&
                                       (request.token_ids.empty() || input.cache_plan.stable_prefix_tokens) &&
                                       sessions_.persistent_prefix_enabled();
        const bool needs_session = !input.cache_plan.session_id.empty() || persistent_prefix;
        const bool needs_predictor = mtp_ && needs_mtp(input.sampling);
        return (!needs_session || supports_sessions()) && (!needs_predictor || supports_mtp());
    }
    bool supports_sessions() const noexcept { return batch_->supports_sessions(); }
    bool supports_mtp() const noexcept {
        return batch_->supports_mtp() && mtp_ && predictor_execution_ &&
               (!mtp_->blockwise_drafting() ||
                ((batch_->supports_target_taps() ||
                  (mtp_->target_context_window() == 1 && mtp_->target_layers().empty())) &&
                 !mtp_->split_target_verification()));
    }
    std::int64_t cache_length(const std::shared_ptr<Request>& request) const { return request->state->position(); }
    std::int64_t vocab_size() const { return model_.info().vocab_size; }
    std::int64_t max_context() const { return model_.info().max_context; }
    Metrics metrics() const {
        std::size_t bytes = 0, contexts = 0;
        for (const auto& weak : requests_)
            if (const auto request = weak.lock(); request && request->state) {
                bytes += request->state->resident_bytes();
                contexts += request->state->position() > 0;
            }
        auto result = batch_->metrics();
        result.emplace_back("continuous_batching_decode_batches", double(decode_batches_));
        result.emplace_back("continuous_batching_decode_tokens", double(decode_tokens_));
        result.emplace_back("continuous_batching_batched_greedy_batches", double(greedy_batches_));
        result.emplace_back("continuous_batching_packed_prefill_batches", double(packed_batches_));
        result.emplace_back("continuous_batching_packed_prefill_requests", double(packed_requests_));
        result.emplace_back("continuous_batching_packed_prefill_tokens", double(packed_rows_));
        if (std::none_of(result.begin(), result.end(), [](const auto& metric) {
                return metric.first == "continuous_batching_moe_cached_row_serial";
            }))
            result.emplace_back("continuous_batching_moe_cached_row_serial", 0.0);
        result.emplace_back("continuous_batching_request_kv_bytes", double(bytes));
        result.emplace_back("continuous_batching_request_contexts", double(contexts));
        result.emplace_back("continuous_batching_live_continuations", double(live_continuations_));
        result.emplace_back("continuous_batching_mtp_batches", double(mtp_batches_));
        result.emplace_back("continuous_batching_mtp_plain_batches", double(mtp_plain_batches_));
        result.emplace_back("continuous_batching_mtp_released_workspaces", double(mtp_released_workspaces_));
        result.emplace_back("continuous_batching_mtp_draft_batches", double(draft_batches_));
        result.emplace_back("continuous_batching_mtp_draft_rows", double(draft_rows_));
        result.emplace_back("continuous_batching_mtp_tree_batches", double(tree_batches_));
        result.emplace_back("continuous_batching_mtp_linear_tree_batches", double(linear_tree_batches_));
        result.emplace_back("continuous_batching_mtp_tree_branch_rows", double(tree_branch_rows_));
        return result;
    }
    void suspend_decode(bool retain_graphs = true) {
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        if (mtp_cohort_)
            mtp_cohort_->interrupt();
        std::exception_ptr failure;
        try {
            weights_.finish_exchange();
        } catch (...) {
            failure = std::current_exception();
        }
        try {
            leave_decode_graph(retain_graphs);
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
        if (failure)
            std::rethrow_exception(failure);
    }
    void suspend_prefill(const std::shared_ptr<Request>& request) {
        if (paused_graph_ && request && request->state.get() == paused_graph_)
            return;
        suspend_decode();
    }
    bool release_idle_graph(Device device) {
        if (device != device_ || unresolved_)
            return false;
        if (batch_->release_cached_graph())
            return true;
        if (!config_.preallocate && !prepared_states_.empty()) {
            batch_->release(*prepared_states_.back());
            prepared_states_.pop_back();
            return true;
        }
        if (!paused_graph_)
            return false;
        if (environment_enabled("TYLOINFER_TRACE_NATIVE_CUDA_GRAPH", false))
            std::fprintf(stderr, "runtime_live_session action=release_idle\n");
        // pause_decode already left the attention replay layout.
        batch_->clear();
        paused_graph_ = nullptr;
        recycle_idle_state();
        return true;
    }
    bool release_weight_graphs() {
        if (unresolved_)
            return false;
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        suspend_decode(false);
        for (const auto& weak : requests_) {
            const auto request = weak.lock();
            auto* target = request && request->state ? request->state->target() : nullptr;
            if (!target)
                continue;
            budget_->reserve(target->graph_exit_growth());
            target->release_graphs();
        }
        return true;
    }
    void resume_decode(std::int64_t position) {
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        batch_->resume(position);
    }
    std::int64_t prepare(const std::shared_ptr<Request>& request) {
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        finish_prefill_workspace();
        if (!idle_state_)
            suspend_decode();
        initialize(request, {}, true);
        auto* target = request->state->target();
        if (supports_sessions() && !target)
            throw std::logic_error("batch session state is unavailable");
        request->caching = supports_sessions() && target && target->supports_text_session_state() &&
                           request->cache_plan.stable_prefix_tokens > 0 &&
                           (!request->cache_plan.session_id.empty() || sessions_.persistent_prefix_enabled());
        if (!request->caching)
            return 0;
        request->prefix = std::min(request->cache_plan.stable_prefix_tokens, request->prompt.size() - 1);
        const auto system = std::min(request->cache_plan.system_prefix_tokens, request->prefix);
        if (system)
            sessions_.touch_prefix(std::span(request->prompt).first(system), {});
        if (request->live_prefix_tokens) {
            request->checkpoint = request->live_prefix_tokens;
            ++live_continuations_;
            if (environment_enabled("TYLOINFER_TRACE_NATIVE_CUDA_GRAPH", false))
                std::fprintf(stderr, "runtime_live_session action=reuse tokens=%zu\n", request->live_prefix_tokens);
            return static_cast<std::int64_t>(request->live_prefix_tokens);
        }
        const auto restored = sessions_.restore_best(
            *target, executor_, weights_, *budget_, request->speculative ? mtp_ : nullptr,
            request->cache_plan.session_id, request->prompt, request->cache_plan.stable_prefix_tokens, {}, [&] {
                if (paused_graph_ == request->state.get())
                    leave_decode_graph();
            });
        request->raw = restored.mtp_last_target_hidden;
        request->checkpoint = restored.tokens;
        decode_residency_dirty_ |= restored.tokens != 0;
        return static_cast<std::int64_t>(restored.tokens);
    }
    std::int64_t prefix_tokens(const std::shared_ptr<Request>& request) const {
        return static_cast<std::int64_t>(request->prefix);
    }
    std::size_t target_tap_workspace(const Request& request, std::int64_t chunk) const {
        if (!request.speculative || mtp_->target_layers().empty() || !mtp_->blockwise_drafting())
            return 0;
        const auto rows = std::size_t(mtp_->target_context_rows(chunk));
        const auto bytes = model_.info().raw_row_bytes;
        if (!rows || !bytes)
            return 0;
        if (rows > std::numeric_limits<std::size_t>::max() / bytes / 2)
            throw std::overflow_error("batch target tap workspace size overflow");
        // Layer outputs are live while the final packed feature tensor is written.
        return 2 * rows * bytes;
    }
    PrefillChunk fit_prefill(const Request& request, PrefillChunk chunk, bool allow_borrow = true) {
        return budget_->batch(
            device_, batch_->prefill_row_bytes(), chunk,
            [&](std::int64_t count) {
                auto workspace = request.state->prefill_workspace_bytes(count);
                workspace.ordinary =
                    primary_growth_bytes(request.state->prefill_growth_bytes(count),
                                         prefill_budget_add(workspace.ordinary, target_tap_workspace(request, count)));
                return workspace;
            },
            allow_borrow && batch_->supports_prefill_workspace_loan());
    }
    PrefillChunk prefill_chunk(const std::shared_ptr<Request>& request, PrefillChunk chunk) {
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        finish_prefill_workspace();
        if (!request->state)
            weights_.finish_exchange();
        initialize(request, chunk);
        const auto borrowed = weights_.dense_bytes_borrowed();
        const auto started = std::chrono::steady_clock::now();
        weights::Cache::Routes planning;
        if (chunk.count > 8 && chunk.count <= INT_MAX)
            planning.begin_prefill(weights_, static_cast<int>(chunk.count));
        auto planned = fit_prefill(*request, chunk);
        planning.detach_prefill();
        request->planned_prefill_routes.emplace(std::move(planning));
        if (weights_.dense_bytes_borrowed() != borrowed)
            request->packed_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
        return planned;
    }
    std::size_t prefill_batch_limit() const { return packed_ && batch_->supports_packed() ? config_.max_sequences : 1; }
    std::int64_t prefill_batch_token_budget() const { return packed_tokens_; }
    void retain_prefill_workspace(bool more_prefill) { retain_prefill_workspace_ = more_prefill; }
    void release_prefill_workspace() {
        if (!prefill_workspace_)
            return;
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        finish_prefill_workspace();
    }

    PrefillBatchResult<Sample> prefill(const std::shared_ptr<Request>& request, PrefillChunk& chunk) {
        decode_residency_dirty_ = true;
        try {
            auto scope = executor_.enter();
            const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
            initialize(request, chunk);
            auto timer = executor_.timer();
            weights::Cache::Routes routes;
            std::unique_ptr<weights::Loan> loan;
            Budget::BatchWorkspace workspace;
            bool publish = false;
            for (;;) {
                const int rows = chunk.count > 8 && chunk.count <= INT_MAX ? static_cast<int>(chunk.count) : 0;
                publish =
                    routes.begin_prefill(weights_, rows ? std::span<const int>{&rows, 1} : std::span<const int>{}) &&
                    rows;
                inherit_prefill_displacements(routes, *request);
                auto scratch = request->state->prefill_workspace_bytes(chunk.count);
                scratch.ordinary = prefill_budget_add(scratch.ordinary, target_tap_workspace(*request, chunk.count));
                try {
                    workspace = plan_prefill_workspace(loan, chunk.count,
                                                       request->state->prefill_growth_bytes(chunk.count), scratch);
                    if (!loan)
                        loan = open_prefill_workspace(workspace);
                    break;
                } catch (const InferenceInputError& error) {
                    // Replan only before executing the first layer. Preserve any
                    // evictions when rebinding the route journal to the new span.
                    if (error.code != InferenceInputErrorCode::ContextLength)
                        throw;
                    // An actual loan can fall short of the estimate. Do not count
                    // the same unavailable backing again when selecting a smaller span.
                    const auto smaller = fit_prefill(*request, chunk, !workspace.borrow);
                    if (smaller.count >= chunk.count)
                        throw;
                    routes.detach_prefill();
                    request->planned_prefill_routes.emplace(std::move(routes));
                    chunk = smaller;
                }
            }
            weights::Cache::PrefillReservation reservation(weights_, device_, workspace.bytes);
            std::vector<models::BatchState*> states{request->state.get()};
            std::vector<Tensor> ids{
                ops::contiguous(ops::slice(request->ids, 1, chunk.offset, chunk.offset + chunk.count))};
            auto result =
                run_prefill(std::move(states), std::move(ids), {}, loan.get(), nullptr, request->prefill_cancelled)
                    .at(0);
            routes.detach_prefill();
            if (loan)
                loan->suspend();
            prime_prompt(request, chunk, result.raw);
            auto hidden = std::move(result.hidden);
            Tensor next;
            if (chunk.offset + chunk.count == std::int64_t(request->prompt.size()))
                next =
                    sample_logits(*request->sampler, ops::reshape(model_.logits(ops::select(hidden, 1, -1)), {1, -1}),
                                  request->counts, cursor(request));
            timer->stop({hidden, next});
            return_prefill_workspace(std::move(loan), routes);
            request->timers.push_back(std::move(timer));
            checkpoint_prefill(request);
            PrefillBatchResult<Sample> sample{finish(request, std::move(next)), {}};
            if (publish) {
                auto publication = std::make_shared<weights::Cache::Routes>(std::move(routes));
                sample.publish_routes = [publication](bool accepted) { publication->finish_prefill(accepted); };
            }
            return sample;
        } catch (...) {
            std::rethrow_exception(prefill_failure(std::current_exception()));
        }
    }

    std::vector<PrefillBatchResult<Sample>>
    prefill_batch(std::vector<std::pair<std::shared_ptr<Request>, PrefillChunk>>& items) {
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        decode_residency_dirty_ |= !items.empty();
        weights_.retire_decode();
        std::vector<PrefillBatchResult<Sample>> result(items.size());
        std::vector<std::size_t> ready;
        for (std::size_t i = 0; i < items.size(); ++i) {
            try {
                initialize(items[i].first, items[i].second);
                ready.push_back(i);
            } catch (...) {
                result[i].failure = prefill_failure(std::current_exception());
            }
        }
        const auto execute = [&](auto&& self, const std::vector<std::size_t>& rows) -> void {
            if (rows.empty())
                return;
            if (rows.size() == 1) {
                const auto row = rows.front();
                try {
                    result[row] = prefill(items[row].first, items[row].second);
                } catch (...) {
                    result[row].failure = prefill_failure(std::current_exception());
                }
                return;
            }
            std::vector<models::BatchGrowthRow> spans;
            spans.reserve(rows.size());
            std::int64_t tokens = 0;
            PrefillWorkspaceBytes workspace;
            std::size_t taps = 0;
            for (auto row : rows) {
                const auto& [request, chunk] = items[row];
                tokens += chunk.count;
                spans.push_back({request->state.get(), chunk.count});
                // Attention consumes the temporary arena one request at a time.
                const auto lane = request->state->prefill_workspace_bytes(chunk.count);
                workspace.ordinary = std::max(workspace.ordinary, lane.ordinary);
                workspace.loanable = std::max(workspace.loanable, lane.loanable);
                workspace.contiguous_scratch = std::max(workspace.contiguous_scratch, lane.contiguous_scratch);
                taps = prefill_budget_add(taps, target_tap_workspace(*request, chunk.count));
            }
            workspace.ordinary = prefill_budget_add(workspace.ordinary, taps);
            auto timer = executor_.timer();
            Budget::BatchWorkspace admission;
            std::unique_ptr<weights::Loan> loan;
            weights::Cache::Routes routes;
            bool publish = false;
            try {
                admission = plan_prefill_workspace(loan, tokens, batch_->step_growth(spans, forward_), workspace);
                std::vector<int> prompt_rows;
                if (tokens > 8 && tokens <= INT_MAX)
                    for (const auto row : rows)
                        prompt_rows.push_back(static_cast<int>(items[row].second.count));
                publish = routes.begin_prefill(weights_, prompt_rows) && !prompt_rows.empty();
                for (const auto row : rows)
                    inherit_prefill_displacements(routes, *items[row].first);
                if (!loan)
                    loan = open_prefill_workspace(admission);
            } catch (const InferenceInputError& error) {
                if (error.code != InferenceInputErrorCode::ContextLength)
                    throw;
                if (admission.borrow) {
                    routes.detach_prefill();
                    items[rows.front()].first->planned_prefill_routes.emplace(std::move(routes));
                }
                const auto middle = rows.begin() + rows.size() / 2;
                self(self, std::vector<std::size_t>(rows.begin(), middle));
                self(self, std::vector<std::size_t>(middle, rows.end()));
                return;
            }
            try {
                weights::Cache::PrefillReservation reservation(weights_, device_, admission.bytes);
                std::vector<models::BatchState*> states;
                std::vector<Tensor> ids;
                for (auto row : rows) {
                    const auto& [request, chunk] = items[row];
                    states.push_back(request->state.get());
                    ids.push_back(
                        ops::contiguous(ops::slice(request->ids, 1, chunk.offset, chunk.offset + chunk.count)));
                }
                // One cancelled lane must not interrupt a shared numerical batch.
                auto outputs = run_prefill(std::move(states), std::move(ids), {}, loan.get(), nullptr, [&] {
                    return std::ranges::all_of(rows, [&](auto row) { return items[row].first->prefill_cancelled(); });
                });
                routes.detach_prefill();
                if (loan)
                    loan->suspend();
                if (outputs.size() != rows.size())
                    throw std::runtime_error("invalid packed prefill output count");
                std::vector<Tensor> hidden;
                for (std::size_t i = 0; i < rows.size(); ++i) {
                    prime_prompt(items[rows[i]].first, items[rows[i]].second, outputs[i].raw);
                    hidden.push_back(outputs[i].hidden);
                }
                std::vector<Tensor> last, next(items.size());
                std::vector<std::size_t> finished;
                for (std::size_t i = 0; i < rows.size(); ++i) {
                    const auto& [request, chunk] = items[rows[i]];
                    if (chunk.offset + chunk.count == std::int64_t(request->prompt.size())) {
                        last.push_back(hidden[i]);
                        finished.push_back(rows[i]);
                    }
                }
                if (!last.empty()) {
                    auto logits = ops::reshape(model_.logits(ops::cat(last, 0)), {std::int64_t(last.size()), -1});
                    for (std::size_t i = 0; i < finished.size(); ++i) {
                        const auto row = finished[i];
                        const auto& request = items[row].first;
                        next[row] = sample_logits(*request->sampler, ops::slice(logits, 0, i, i + 1), request->counts,
                                                  cursor(request));
                    }
                }
                executor_.submit(hidden);
                executor_.submit(next);
                timer->stop();
                return_prefill_workspace(std::move(loan), routes);
                const auto milliseconds = timer->elapsed_ms();
                for (auto row : rows) {
                    items[row].first->packed_ms += milliseconds * items[row].second.count / tokens;
                    const auto& request = items[row].first;
                    checkpoint_prefill(request);
                    result[row].sample = finish(items[row].first, std::move(next[row]));
                }
                if (publish) {
                    struct Publication {
                        weights::Cache::Routes routes;
                        std::vector<std::uint8_t> accepted;
                        std::size_t pending;
                    };
                    auto publication = std::make_shared<Publication>(
                        Publication{std::move(routes), std::vector<std::uint8_t>(rows.size()), rows.size()});
                    for (std::size_t i = 0; i < rows.size(); ++i)
                        result[rows[i]].publish_routes = [publication, i](bool accepted) {
                            publication->accepted[i] = accepted;
                            if (--publication->pending == 0)
                                publication->routes.finish_prefill(publication->accepted);
                        };
                }
                ++packed_batches_;
                packed_requests_ += rows.size();
                packed_rows_ += tokens;
            } catch (...) {
                const auto error = prefill_failure(std::current_exception());
                for (auto row : rows)
                    result[row].failure = error;
            }
        };
        execute(execute, ready);
        return result;
    }

    void activate(const std::shared_ptr<Request>& request, const Sample&) {
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        reserve(batch_->activate_growth(*request->state), std::size_t(64) << 20);
        batch_->activate(*request->state);
        for (const auto& weak : requests_)
            if (const auto row = weak.lock())
                row->short_continuation = false;
    }
    void discard_prefill(const std::shared_ptr<Request>& request) {
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        finish_prefill_workspace();
        request->planned_prefill_routes.reset();
        suspend_decode();
        rollback(request, false);
        drain_predictor();
        executor_.drain();
        if (request->state)
            batch_->release(*request->state);
        request->state.reset();
        request->ids = {};
        request->timers.clear();
        request->packed_ms = 0;
        request->raw = {};
        request->verified = {};
        request->depth.reset();
        if (weights_.has_borrowed_dense() &&
            std::ranges::none_of(requests_,
                                 [](const auto& weak) {
                                     const auto active = weak.lock();
                                     return active && active->state;
                                 }) &&
            budget_->retire_borrowed_dense_graphs())
            budget_->restore_dense(device_, 0);
    }
    void retire(const std::vector<std::shared_ptr<Request>>& retired, std::int64_t position) {
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        finish_prefill_workspace();
        weights_.finish_exchange();
        for (const auto& request : retired)
            rollback(request);
        drain_predictor();
        executor_.drain();
        const bool alone =
            retired.size() == 1 && std::none_of(requests_.begin(), requests_.end(), [&](const auto& weak) {
                const auto request = weak.lock();
                return request && request->state && request != retired.front();
            });
        for (const auto& request : retired) {
            if (request->completed)
                checkpoint(request);
            if (request->state) {
                if (alone && request->completed && batch_->pause_decode(*request->state)) {
                    if (environment_enabled("TYLOINFER_TRACE_NATIVE_CUDA_GRAPH", false))
                        std::fprintf(stderr, "runtime_live_session action=retain position=%lld\n",
                                     static_cast<long long>(request->state->position()));
                    auto* target = request->state->target();
                    if (request->caching && target) {
                        if (request->speculative)
                            flush_predictor_history(request);
                        retain_live_session(*target, sessions_, request->cache_plan.session_id, request->history, {},
                                            request->speculative ? mtp_ : nullptr, request->raw);
                        drain_predictor();
                    } else
                        request->state->reset_for_next_request();
                    idle_state_ = std::move(request->state);
                    paused_graph_ = idle_state_.get();
                    executor_.submit(idle_state_->storage());
                    executor_.drain();
                } else {
                    const bool retained = request->completed && batch_->pause_decode(*request->state);
                    if (!retained)
                        batch_->release(*request->state);
                    if (config_.preallocate || retained) {
                        request->state->reset_for_next_request();
                        prepared_states_.push_back(std::move(request->state));
                    }
                }
            }
            request->state.reset();
            request->ids = {};
            request->timers.clear();
            request->packed_ms = 0;
            request->raw = {};
            request->verified = {};
            request->depth.reset();
        }
        batch_->retire(position);
        if (config_.cuda_graph)
            for (const auto& weak : requests_) {
                const auto survivor = weak.lock();
                if (!survivor || !survivor->state || !survivor->last_decode_epoch)
                    continue;
                const auto remaining = std::min(std::int64_t(survivor->generation_limit) - survivor->produced,
                                                max_context() - survivor->state->position());
                if (remaining >= 2 && remaining < config_.cuda_graph_minimum_tokens &&
                    std::ranges::any_of(
                        retired,
                        [&](const auto& request) {
                            return request->completed && request->last_decode_epoch == survivor->last_decode_epoch;
                        })) {
                    survivor->short_continuation = true;
                }
            }
        const bool active = std::any_of(requests_.begin(), requests_.end(), [](const auto& weak) {
            const auto request = weak.lock();
            return request && request->state;
        });
        if (!active) {
            weights_.retire_decode();
            executor_.reclaim(device_);
            if (budget_->retire_borrowed_dense_graphs())
                budget_->restore_dense(device_, 0);
        }
    }
    Decoded decode(State& state) {
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        finish_prefill_workspace();
        paused_graph_ = nullptr;
        // Stable state slots keep one graph layout when request completion and
        // admission change scheduling order. Sampling remains request-owned.
        std::ranges::sort(state.active, [](const auto& a, const auto& b) {
            return std::less<models::BatchState*>{}(a->state.get(), b->state.get());
        });
        const bool speculative = std::any_of(state.active.begin(), state.active.end(), [](const auto& request) {
            return request->eligible && request->speculative;
        });
        if (!speculative)
            mtp_cohort_.reset();
        auto result = speculative ? decode_mtp(state) : decode_plain(state, false);
        if (config_.cuda_graph) {
            ++decode_epoch_;
            for (const auto& request : state.active)
                if (request->eligible)
                    request->last_decode_epoch = decode_epoch_;
        }
        return result;
    }
    Decoded decode_plain(State& state, bool retain_predictor) {
        const bool trace = environment_enabled("TYLOINFER_TRACE_MOE_SERVE", false);
        using Clock = std::chrono::steady_clock;
        auto previous = trace ? Clock::now() : Clock::time_point{};
        std::array<double, 8> phase_ms{};
        const auto measure = [&](std::size_t phase) {
            if (!trace)
                return;
            const auto now = Clock::now();
            phase_ms[phase] += std::chrono::duration<double, std::milli>(now - previous).count();
            previous = now;
        };
        std::vector<models::BatchRow> rows;
        std::vector<std::int64_t> tokens;
        for (const auto& request : state.active) {
            request->row = -1;
            if (!request->state || request->state->position() != request->cache_length)
                throw std::runtime_error("batch decode position mismatch");
            const bool row_greedy =
                request->sampler->greedy() && !request->sampler->has_penalties() && !request->token_constraint;
            rows.push_back(
                {request->state.get(), request->pending_token, request->cache_length,
                 request->generation_limit - request->produced, request->eligible, row_greedy,
                 retain_predictor && request->eligible && request->speculative ? &request->verified.raw : nullptr,
                 request->short_continuation, maximum_verification_width(*request)});
            if (!request->eligible)
                continue;
            request->row = std::int64_t(tokens.size());
            tokens.push_back(request->pending_token);
        }
        bool restore_dense = false;
        const auto growth = batch_decode_admission([&] {
            restore_dense = prepare_dense_decode();
            batch_->prefetch_decode_rows(rows);
            return batch_->decode_growth(rows);
        });
        measure(0);
        // The first step after prefill restores residency using the measured
        // workspace allowance. A zero-growth graph can prepare request
        // metadata while the previous route submission finishes.
        if (!decode_residency_dirty_)
            weights_.admit_routes(device_, config_.cuda_graph && growth.empty());
        measure(1);
        auto host = ops::reshape(ops::tensor(tokens, Device(kCPU)), {-1, 1});
        const bool greedy =
            config_.greedy && std::all_of(state.active.begin(), state.active.end(), [](const auto& request) {
                return !request->eligible ||
                       (request->sampler->greedy() && !request->sampler->has_penalties() && !request->token_constraint);
            });
        std::optional<Tensor> captured;
        bool capturing = false, reused_plan = false;
        Tensor deferred_logits;
        const bool per_row = std::ranges::any_of(state.active, [](const auto& request) {
            return request->eligible && (request->token_constraint || request->sampler->has_penalties());
        });
        try {
            reserve(growth, std::size_t(64) << 20);
            batch_->prepare_decode(rows);
            measure(2);
            if (config_.cuda_graph) {
                auto* plan = decode_residency_dirty_ ? nullptr : decode_plan_.reuse(rows, greedy);
                reused_plan = plan != nullptr;
                if (!plan)
                    plan = decode_plan_.replace(plan_graph(rows, greedy), rows, greedy);
                if (plan) {
                    weights_.finish_route_admission();
                    measure(3);
                    constexpr auto margin = std::size_t(64) << 20;
                    if (plan->rebuild) {
                        reserve_batch(*budget_, device_, plan->growth, margin, false, true, plan->pinned_growth);
                    }
                    const auto workspace = primary_growth_bytes(plan->growth, margin);
                    const bool defer_routed_restore = decode_residency_dirty_ && plan->restores_routed_on_install &&
                                                      weights_.supports_graph_residency_restore(device_);
                    // Graph discovery and recurrent snapshots can require more space than the initial plan.
                    std::optional<std::size_t> dense_replay_growth;
                    if (restore_dense && plan->rebuild) {
                        std::size_t sampling = 0;
                        for (const auto& request : state.active)
                            if (request->eligible) {
                                const auto bytes = greedy
                                                       ? sizeof(std::int64_t)
                                                       : ops::sample_workspace_bytes(device_, vocab_size(),
                                                                                     request->sampler->params().top_k,
                                                                                     request->sampler->greedy(),
                                                                                     bool(request->token_constraint));
                                sampling = prefill_budget_add(sampling, bytes);
                            }
                        dense_replay_growth = sampling;
                    }
                    if (defer_routed_restore) {
                        if (restore_dense && !dense_replay_growth)
                            budget_->restore_dense(device_, workspace);
                    } else {
                        restore_decode_residency(workspace, restore_dense && !dense_replay_growth, !plan->rebuild);
                    }
                    measure(4);
                    const bool rebuilt = plan->rebuild;
                    if (device_.is_cuda() && retain_predictor && per_row && tokens.size() > 1) {
                        // A predictor replay while sampling one row can overwrite the next row's logits.
                        const auto bytes =
                            prefill_budget_mul(tokens.size(), prefill_budget_mul(vocab_size(), sizeof(float)));
                        budget_->reserve_graph(models::BatchGrowth{{device_, bytes}});
                        deferred_logits = ops::empty({std::int64_t(tokens.size()), vocab_size()},
                                                     TensorOptions{}.device(device_).dtype(kFloat32));
                    }
                    // Graph admission failures inside capture carry the scheduler-retryable type.
                    capturing = true;
                    captured = capture_batch(*batch_, executor_, weights_, *budget_, device_, rows, host, greedy, *plan,
                                             defer_routed_restore, nullptr, dense_replay_growth);
                    if (captured)
                        decode_plan_.completed();
                    else
                        decode_plan_.reset();
                    measure(5);
                    if (captured && defer_routed_restore)
                        decode_residency_dirty_ = false;
                    if (captured && retain_predictor && rebuilt)
                        for (const auto& request : state.active)
                            if (request->eligible && request->speculative)
                                request->verified.initialized = true;
                }
            }
        } catch (const ResourceExhausted& error) {
            decode_plan_.reset();
            if (capturing)
                throw;
            const std::string message = error.what();
            if (environment_enabled("TYLOINFER_TRACE_RESIDENCY_MEMORY", false))
                std::fprintf(stderr, "runtime_batch_decode_workspace %s\n", message.c_str());
            throw InferenceInputError(
                InferenceInputErrorCode::ContextLength,
                "insufficient GPU or pinned RAM for the batch decode workspace; reduce concurrent requests: " +
                    message);
        } catch (...) {
            decode_plan_.reset();
            throw;
        }
        if (!captured) {
            deferred_logits = {};
            batch_decode_admission([&] {
                weights_.finish_route_admission();
                leave_decode_graph();
                std::vector<models::BatchGrowthRow> spans;
                spans.reserve(rows.size());
                for (const auto& row : rows)
                    if (row.eligible)
                        spans.push_back({row.state, 1});
                const auto growth = batch_->step_growth(spans, forward_);
                constexpr auto margin = std::size_t(64) << 20;
                const bool restoring = decode_residency_dirty_;
                if (restoring && restore_dense)
                    budget_->restore_dense(device_, primary_growth_bytes(growth, margin));
                restore_decode_residency();
                reserve(growth, margin, restoring);
            });
        }
        auto output = captured ? std::move(*captured) : batch_->decode(rows, ops::copy(host, device_), host);
        if (!captured) {
            std::vector<models::BatchState*> states;
            for (const auto& row : rows)
                if (row.eligible)
                    states.push_back(row.state);
            submit_batch(executor_, std::span<const Tensor>{&output, 1}, states);
        } else
            weights_.schedule_route_admission(device_);
        measure(6);
        std::vector<std::int64_t> selected;
        if (greedy) {
            selected = ops::read_integers(captured ? output : ops::sample_greedy(ops::contiguous(output)));
            ++greedy_batches_;
        }
#if TYLOINFER_HAS_CUDA
        else if (device_.is_cuda() && !per_row) {
            if (auto packed = sample_compatible_cuda_rows(state.active, tokens.size(), [&] { return output; });
                !packed.empty()) {
                selected = std::move(packed);
            } else {
                selected = sample_cuda_rows(state, output, tokens.size());
            }
        } else if (captured && deferred_logits) {
            ops::copy_into(deferred_logits, output);
            output = std::move(deferred_logits);
        }
#endif
        measure(7);
        if (trace)
            std::fprintf(stderr,
                         "runtime_batch_decode_step rows=%zu plan_reused=%d placement_ms=%.6f admission_ms=%.6f "
                         "prepare_ms=%.6f plan_ms=%.6f restore_ms=%.6f execute_ms=%.6f submit_ms=%.6f sample_ms=%.6f\n",
                         tokens.size(), int(reused_plan), phase_ms[0], phase_ms[1], phase_ms[2], phase_ms[3],
                         phase_ms[4], phase_ms[5], phase_ms[6], phase_ms[7]);
        ++decode_batches_;
        decode_tokens_ += tokens.size();
        return {std::move(output), std::move(selected)};
    }
#if TYLOINFER_HAS_CUDA
    template <class Logits>
    std::vector<std::int64_t> sample_compatible_cuda_rows(std::span<const std::shared_ptr<Request>> requests,
                                                          std::int64_t count, Logits logits) {
        if (count < 1)
            return {};
        const Sampler::Params* params = nullptr;
        for (const auto& request : requests)
            if (request->eligible) {
                const auto& sampler = *request->sampler;
                if (sampler.greedy())
                    return {};
                const auto& candidate = sampler.params();
                if (!params)
                    params = &candidate;
                else if (candidate.temperature != params->temperature || candidate.top_k != params->top_k ||
                         candidate.top_p != params->top_p)
                    return {};
            }
        if (!params)
            return {};
        const auto packed = ops::reshape(ops::contiguous(logits()), {count, -1});
        if (!sample_random_host_ || sample_random_host_.size(0) < count) {
            sample_random_host_ = ops::empty({count}, TensorOptions{}.device(kCPU).dtype(kFloat32).pinned_memory(true));
            sample_ids_host_ = ops::empty({count}, TensorOptions{}.device(kCPU).dtype(kInt64).pinned_memory(true));
        }
        const auto host = sample_random_host_.dense().narrow(0, 0, count);
        auto* values = host.data_ptr<float>();
        std::size_t index = 0;
        for (const auto& request : requests)
            if (request->eligible)
                values[index++] = request->sampler->next_uniform_float();
        if (params->top_k > 0) {
            const auto selected = sample_ids_host_.dense().narrow(0, 0, count);
            if (::sample_top_k_top_p_host_cuda(packed.dense(), host, selected, params->temperature, params->top_k,
                                               params->top_p)) {
                const auto* ids = selected.data_ptr<std::int64_t>();
                return {ids, ids + count};
            }
        }
        if (!sample_random_device_ || sample_random_device_.size(0) < count)
            sample_random_device_ = ops::empty({count}, TensorOptions{}.device(device_).dtype(kFloat32));
        auto random = sample_random_device_.dense().narrow(0, 0, count);
        cuda::ops::copy_into(random, host, true);
        return ops::read_integers(
            ops::sample_stochastic(packed, random, params->temperature, params->top_k, params->top_p));
    }
    static std::vector<std::int64_t> sample_cuda_rows(const State& state, const Tensor& output, std::size_t count) {
        std::vector<Tensor> samples;
        samples.reserve(count);
        for (const auto& request : state.active)
            if (request->eligible) {
                auto logits =
                    ops::reshape(ops::contiguous(ops::slice(output, 0, request->row, request->row + 1)), {1, -1});
                auto& sampler = *request->sampler;
                if (sampler.greedy()) {
                    samples.push_back(ops::sample_greedy(logits));
                    continue;
                }
                // Each request owns its pinned draw until the batched readback.
                const auto& host = sampler.next_random();
                auto random = sampler.device_random();
                cuda::ops::copy_into(random.dense(), host.dense(), true);
                const auto& params = sampler.params();
                samples.push_back(
                    ops::sample_stochastic(logits, random, params.temperature, params.top_k, params.top_p));
            }
        return ops::read_integers(samples.size() == 1 ? samples.front() : ops::cat(samples, 0));
    }
#endif
    Sample sample(const std::shared_ptr<Request>& request, const Decoded& decoded) {
        if (request->row < 0)
            throw std::runtime_error("batch sampled an inactive row");
        if (decoded.speculative) {
            Sample result;
            result.tokens = request->candidates;
            result.token = result.tokens.back();
            return result;
        }
        if (!decoded.sampled.empty())
            return {{}, decoded.sampled.at(std::size_t(request->row)), {}};
        auto next = sample_logits(*request->sampler, ops::slice(decoded.logits, 0, request->row, request->row + 1),
                                  request->counts, cursor(request));
        const auto token = ops::item(next);
        return {std::move(next), token, {}};
    }
    void accept(const std::shared_ptr<Request>& request, const Sample&, std::span<const std::int64_t> emitted) {
        if (request->unresolved)
            resolve(request, emitted);
        else if (request->speculative && request->verified.raw) {
            auto scope = executor_.enter();
            const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
            request->accepted = 0;
            commit_predictor(request);
        }
        for (const auto token : emitted) {
            if (request->token_constraint)
                request->token_constraint->accept(token);
            if (request->counts)
                ops::add_token_counts(request->counts, ids_for({token}));
        }
    }
    void report(const std::shared_ptr<Request>& request, InferenceOutput& output) const {
        output.metrics.mtp = request->mtp_stats;
    }
    void recover(State& state) {
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        std::exception_ptr failure;
        try {
            finish_prefill_workspace();
        } catch (...) {
            failure = std::current_exception();
        }
        try {
            weights_.drain();
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
        try {
            drain_predictor();
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
        try {
            executor_.drain();
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
        routes_.reset();
        route_keep_.clear();
        unresolved_ = 0;
        committed_.clear();
        verification_workspace_.reset();
        mtp_cohort_.reset();
        for (const auto& request : state.active)
            discard_prefill(request);
        for (const auto& request : state.prefilling)
            discard_prefill(request);
        batch_->recover();
        if (failure)
            std::rethrow_exception(failure);
    }

  private:
    void recycle_idle_state() {
        if (idle_state_ && (config_.preallocate || batch_->pause_decode(*idle_state_))) {
            idle_state_->reset_for_next_request();
            prepared_states_.push_back(std::move(idle_state_));
        } else {
            if (idle_state_)
                batch_->release(*idle_state_);
            idle_state_.reset();
        }
    }
    static void inherit_prefill_displacements(weights::Cache::Routes& routes, Request& request) {
        if (!request.planned_prefill_routes)
            return;
        routes.inherit_prefill_displacements(*request.planned_prefill_routes);
        request.planned_prefill_routes.reset();
    }
    void leave_decode_graph(bool retain_graphs = false) {
        decode_plan_.reset();
        const auto growth = batch_->graph_exit_growth();
        if (!growth.empty())
            budget_->reserve(growth);
        if (!retain_graphs || !batch_->pause_graphs())
            batch_->clear();
        paused_graph_ = nullptr;
        recycle_idle_state();
    }
    bool prepare_dense_decode() {
        if (!decode_residency_dirty_ || !weights_.has_borrowed_dense())
            return false;
        const bool unfinished = std::any_of(requests_.begin(), requests_.end(), [](const auto& weak) {
            const auto request = weak.lock();
            return request && request->state &&
                   request->state->position() < static_cast<std::int64_t>(request->prompt.size());
        });
        return !unfinished && budget_->retire_borrowed_dense_graphs();
    }
    void restore_decode_residency(std::optional<std::size_t> workspace = std::nullopt, bool restore_dense = false,
                                  bool reuse_graph = false) {
        if (!decode_residency_dirty_)
            return;
        if (restore_dense)
            budget_->restore_dense(device_, workspace.value_or(0));
        if (reuse_graph)
            weights_.retire_prefill();
        if (!reuse_graph || !weights_.restore_graph_residency(device_, workspace.value_or(0)))
            weights_.prepare(weights::Cache::Stage::decode, device_, nullptr, workspace);
        decode_residency_dirty_ = false;
    }
    void drain_predictor() {
        if (!predictor_execution_)
            return;
        auto scope = predictor_execution_->enter();
        predictor_execution_->drain();
    }
    void rollback(const std::shared_ptr<Request>& request, bool retain_state = true) {
        if (retain_state && request->state) {
            auto* target = request->state->target();
            if (target && target->tree_pending())
                target->resolve_tree(-1);
            else if (target && target->speculating())
                target->rollback_speculative(0);
        }
        if (request->unresolved) {
            request->unresolved = false;
            if (unresolved_ && !--unresolved_) {
                routes_->resolve(route_keep_);
                routes_.reset();
                route_keep_.clear();
                verification_workspace_.reset();
            }
        }
    }
    static MfqTokenConstraintPtr cursor(const std::shared_ptr<Request>& request) {
        auto value = request->token_constraint ? request->token_constraint->clone() : MfqTokenConstraintPtr{};
        if (request->token_constraint && !value)
            throw std::logic_error("batch constraint cursor is unavailable");
        return value;
    }
    Tensor ids_for(std::vector<std::int64_t> tokens) const {
        return ops::reshape(ops::tensor(tokens, device_), {1, -1});
    }
    models::MtpState& predictor(const std::shared_ptr<Request>& request) const {
        auto* target = request->state->target();
        if (!target || !target->predictor)
            throw std::logic_error("batch predictor state is unavailable");
        return *target->predictor;
    }
    void prime(const std::shared_ptr<Request>& request, Tensor hidden, Tensor ids) {
        auto& state = predictor(request);
        if (config_.cuda_graph) {
            auto options = forward_;
            options.serial_experts = false;
            if (mtp::run_predictor_graph(model_, *mtp_, {&state, hidden, ids}, models::MtpStepMode::history, options,
                                         *predictor_execution_, weights_, *budget_, device_,
                                         request->draft_initialized))
                return;
        }
        const auto count = ids.size(1);
        for (std::int64_t first = 0; first < count;) {
            const auto last = first + std::min(count - first, max_prefill_compute_chunk);
            const auto history =
                mtp::prime_history(*mtp_, state, executor_, *predictor_execution_, weights_, *budget_, device_,
                                   ops::slice(hidden, 1, first, last), ops::slice(ids, 1, first, last), {}, forward_);
            first += history.rows;
        }
    }
    void flush_predictor_history(const std::shared_ptr<Request>& request) {
        if (request->predictor_history_ids.empty())
            return;
        weights_.finish_exchange();
        auto hidden = request->predictor_history.size() == 1 ? request->predictor_history.front()
                                                             : ops::cat(request->predictor_history, 1);
        auto ids = ids_for(request->predictor_history_ids);
        prime(request, std::move(hidden), std::move(ids));
        request->predictor_history.clear();
        request->predictor_history_ids.clear();
        request->predictor_history_and_anchor = {};
    }
    models::MtpContextRow block_context(const std::shared_ptr<Request>& request, const Tensor& committed) {
        auto& state = predictor(request);
        const auto position = request->state->position();
        const auto window = mtp_->target_context_window();
        const auto rows = mtp_->target_context_rows(std::min(committed.size(1), position - state.position()));
        const auto from = position - rows;
        if (rows <= 0 || (from != state.position() && (!window || rows < window)))
            throw std::logic_error("batch block predictor requires a contiguous suffix or a complete window");
        auto hidden = ops::slice(committed, 1, committed.size(1) - rows, committed.size(1));
        return {&state, std::move(hidden), from};
    }
    void keep_block_context(const std::shared_ptr<Request>& request, const Tensor& committed) {
        const auto row = block_context(request, committed);
        auto& state = *row.state;
        const auto position = request->state->position();
        budget_->reserve(mtp_->target_context_growth(state, row.start, row.hidden.size(1)));
        auto scope = ops::dense_scope(predictor_execution_, device_);
        if (!state.position())
            mtp_->seed_target_context(state, row.hidden, position);
        else
            mtp_->append_target_context(state, row.hidden, row.start);
        if (state.position() != position)
            throw std::logic_error("batch block predictor boundary mismatch");
        if (predictor_execution_->requires_state_on_submit())
            predictor_execution_->submit(state.storage());
    }
    bool keep_block_context_batch(std::span<const std::shared_ptr<Request>> requests) {
        if (!mtp_->blockwise_drafting() || !mtp_->batches_target_context() ||
            std::ranges::count_if(requests, [](const auto& row) { return row->speculative; }) < 2)
            return false;
        const auto started = mtp::DepthPolicy::Clock::now();
        std::vector<models::MtpContextRow> rows;
        models::BatchGrowth growth;
        for (const auto& request : requests)
            if (request->speculative) {
                auto row = block_context(request, ops::slice(request->verified.raw, 1, 0, request->accepted + 1));
                if (!row.state->position())
                    throw std::logic_error("batched predictor context was not seeded");
                merge_growth(growth, mtp_->target_context_growth(*row.state, row.start, row.hidden.size(1)));
                rows.push_back(std::move(row));
            }
        budget_->reserve(growth);
        auto scope = ops::dense_scope(predictor_execution_, device_);
        mtp_->append_target_context_batch(rows);
        std::vector<Tensor> storage;
        for (const auto& request : requests)
            if (request->speculative) {
                auto& state = predictor(request);
                if (state.position() != request->state->position())
                    throw std::logic_error("batched predictor context boundary mismatch");
                if (predictor_execution_->requires_state_on_submit()) {
                    auto tensors = state.storage();
                    storage.insert(storage.end(), tensors.begin(), tensors.end());
                }
            }
        predictor_execution_->submit(storage);
        const auto elapsed =
            std::chrono::duration<double, std::milli>(mtp::DepthPolicy::Clock::now() - started).count();
        for (const auto& request : requests)
            if (request->speculative)
                request->mtp_stats.rollback_ms += elapsed;
        return true;
    }
    void prime_prompt(const std::shared_ptr<Request>& request, PrefillChunk chunk, const Tensor& raw) {
        if (!request->speculative)
            return;
        if (mtp_->blockwise_drafting()) {
            const auto rows = mtp_->target_context_rows(chunk.count);
            if (!raw || raw.dim() != 3 || raw.size(0) != 1 || raw.size(1) < rows || raw.size(1) > chunk.count)
                throw std::logic_error("batch block predictor requires the prompt context window");
            request->raw = ops::clone(ops::slice(raw, 1, raw.size(1) - 1, raw.size(1)));
            executor_.submit(std::span<const Tensor>{&request->raw, 1});
            keep_block_context(request, raw);
            return;
        }
        if (!raw || raw.dim() != 3 || raw.size(0) != 1 || raw.size(1) != chunk.count)
            throw std::logic_error("batch MTP prefill requires complete raw hidden rows");
        if (chunk.offset) {
            if (!request->raw)
                throw std::logic_error("batch MTP prompt boundary is unavailable");
            prime(request, request->raw, ops::slice(request->ids, 1, chunk.offset, chunk.offset + 1));
        }
        if (chunk.count > 1)
            prime(request, ops::slice(raw, 1, 0, chunk.count - 1),
                  ops::slice(request->ids, 1, chunk.offset + 1, chunk.offset + chunk.count));
        request->raw = ops::clone(ops::slice(raw, 1, chunk.count - 1, chunk.count));
        executor_.submit(std::span<const Tensor>{&request->raw, 1});
        if (predictor(request).position() != request->state->position() - 1)
            throw std::logic_error("batch MTP prompt history boundary mismatch");
    }
    Tensor probability_logits(Tensor logits, Tensor counts, const MfqSamplingParams& sampling) const {
        logits = ops::reshape(ops::contiguous(logits), {1, -1});
        if (counts) {
            logits = ops::clone(logits);
            ops::apply_penalties(logits, counts, sampling.presence_penalty, sampling.frequency_penalty,
                                 sampling.repetition_penalty);
        }
        return logits;
    }
    bool compact(const Request& request) const {
        return !request.sampler->greedy() && mtp::compact_sampling(request.sampling, device_);
    }
    std::int64_t maximum_verification_width(const Request& request) const {
        if (!request.speculative || !request.depth || mtp_->split_target_verification())
            return 1;
        return std::clamp<std::int64_t>(request.generation_limit - request.produced, 1,
                                        std::int64_t(request.depth->maximum_depth()) + 1);
    }
    bool tree_eligible(const std::vector<std::shared_ptr<Request>>& requests) const {
        if (!mtp_ || !mtp_->queues_greedy_tree() || requests.empty() ||
            !environment_enabled("TYLOINFER_METAL_DFLASH2_TREES", true))
            return false;
        const bool sampled = !requests.front()->sampler->greedy();
        if (sampled && !mtp_->queues_sampled_tree())
            return false;
        const bool wide = !sampled && requests.size() == 3 && mtp_->calibrated_tree_costs() &&
                          environment_enabled("TYLOINFER_METAL_DFLASH2_AUTO_TREE_ROWS", true) &&
                          std::ranges::all_of(requests, [](const auto& row) { return row->maximum_tree_width <= 3; });
        return std::ranges::all_of(requests, [&](const auto& row) {
            return row->speculative &&
                   (sampled ? compact(*row) && row->generation_limit - row->produced > 1 &&
                                  max_context() - row->state->position() > 1
                            : row->sampler->greedy()) &&
                   !row->counts && !row->token_constraint &&
                   batch_->supports_tree_verification(*row->state, wide ? 16 : row->depth->maximum_depth() + 1);
        });
    }
    std::size_t verification_rows(const Request& request) const {
        return request.tree ? request.tree->tokens.size() : request.drafts.size() + 1;
    }
    int draft_depth(const Request& request) const {
        return request.tree ? request.tree_depth : int(request.drafts.size());
    }
    void draft(const std::vector<std::shared_ptr<Request>>& requests, std::optional<int>& cohort_depth) {
        const bool trace = environment_enabled("TYLOINFER_PROFILE_MTP", false) &&
                           (environment_enabled("TYLOINFER_PROFILE_MTP_ALL_STEPS", false) || mtp_batches_ % 32 == 0);
        using Clock = std::chrono::steady_clock;
        const auto started = trace ? Clock::now() : Clock::time_point{};
        double history_ms = 0, weight_prepare_ms = 0;
        // The target anchor is already known while the predictor runs. Start
        // immutable row reads now; verification still owns context advancement.
        std::vector<models::BatchRow> anchors;
        anchors.reserve(requests.size());
        for (const auto& request : requests)
            if (request->speculative && request->eligible) {
                anchors.push_back({request->state.get(), request->pending_token, request->cache_length,
                                   request->generation_limit - request->produced, true, request->sampler->greedy()});
            }
        if (!anchors.empty())
            batch_->prefetch_decode_rows(anchors);
        const auto prefetched = trace ? Clock::now() : Clock::time_point{};
        struct Row {
            std::shared_ptr<Request> request;
            Tensor hidden, ids, counts;
            int depth;
            Tensor block;
        };
        const bool blockwise = mtp_->blockwise_drafting();
        const auto sample_row = [&](Row& row, int depth, auto draw) {
            return row.request->sample_draft(row.depth, depth, draw, [&](auto base) {
                // Block predictors store only committed context.
                if (!blockwise)
                    mtp_->trim_cache_to(predictor(row.request), base);
            });
        };
        const auto* conditional = blockwise ? dynamic_cast<const models::ConditionalBlockDraft*>(mtp_) : nullptr;
        // A conditional block already produces all positions in one pass.
        // A greedy walk can trim it before any target experts are requested.
        const bool probe =
            config_.cuda_graph && device_.is_cuda() && !tree_round_ && !cohort_depth && requests.size() == 1 &&
            requests.front()->speculative && !requests.front()->counts && !requests.front()->depth->fixed_depth() &&
            !requests.front()->depth->parked() && !requests.front()->token_constraint &&
            ((conditional && requests.front()->sampler->greedy()) || weights_.has_full_routed_residency());
        const bool adapt_block =
            conditional && probe && (compact(*requests.front()) || requests.front()->sampler->greedy());
        const bool adapt_chain = !blockwise && probe &&
                                 (compact(*requests.front()) || requests.front()->sampler->greedy()) &&
                                 !mtp_->split_target_verification() && mtp_->predictor_history_merge_limit() > 1 &&
                                 requests.front()->sampling.top_k <= 64;
        const auto* planner = adapt_block && requests.front()->sampler->greedy()
                                  ? dynamic_cast<const models::BlockPlanner*>(conditional)
                                  : nullptr;
        const bool allow_history =
            !tree_round_ && !mtp_->split_target_verification() && (blockwise || mtp_->teacher_forced_prompt_prime());
        bool weights_prepared = false;
        float reach = 1.0f;
        std::vector<Row> active;
        const bool wide_three =
            tree_round_ && requests.size() == 3 && mtp_->calibrated_tree_costs() &&
            environment_enabled("TYLOINFER_METAL_DFLASH2_AUTO_TREE_ROWS", true) &&
            std::ranges::all_of(requests, [](const auto& row) { return row->maximum_tree_width <= 3; });
        if (tree_round_)
            for (const auto& request : requests) {
                request->maximum_tree_width = std::max(request->maximum_tree_width, requests.size());
                request->tree = models::MtpTree{{request->pending_token}, {-1}, {1.0f}};
                request->tree_depth = 0;
            }
        for (const auto& request : requests)
            if (request->speculative) {
                request->started = mtp::DepthPolicy::Clock::now();
                auto& state = predictor(request);
                const auto pending = static_cast<std::int64_t>(request->predictor_history_ids.size());
                if (!mtp_->session_boundary(request->state->position(), state.position() + pending) || !request->raw)
                    throw std::logic_error("batch MTP committed history mismatch");
                request->draft_initialized = false;
                request->history_draft = false;
                request->confidence_window = adapt_block || adapt_chain;
                request->predictor_token = request->pending_token;
                const auto remaining = std::min<std::int64_t>(request->generation_limit - request->produced - 1,
                                                              max_context() - request->state->position() - 1);
                const auto limit = (tree_round_ || request->confidence_window) ? request->depth->maximum_depth()
                                   : cohort_depth ? std::min(*cohort_depth, request->depth->maximum_depth())
                                                  : request->depth->depth();
                auto depth = std::max(0, int(std::min<std::int64_t>(limit, remaining)));
                // Avoid capturing a new verification graph solely for the last few tokens.
                if (adapt_block && depth < limit && depth > 1) {
                    const auto room = max_context() - request->state->position() - 1;
                    const int middle = limit / 2;
                    if (planner && depth <= middle && room >= middle && request->mtp_stats.depth_cycles.at(middle))
                        depth = middle;
                    else
                        depth = mtp::block_tail_depth(depth, limit, room, request->sampler->greedy(),
                                                      request->mtp_stats.depth_cycles.at(limit) != 0);
                }
                if (!depth)
                    continue;
                if (!weights_prepared) {
                    const auto weights_started = trace ? Clock::now() : Clock::time_point{};
                    prepare_mtp_weights();
                    weights_prepared = true;
                    if (trace)
                        weight_prepare_ms +=
                            std::chrono::duration<double, std::milli>(Clock::now() - weights_started).count();
                }
                if (allow_history && mtp::HistoryLookup::eligible(request->sampler->greedy(), bool(request->counts),
                                                                  bool(request->token_constraint))) {
                    const auto width = std::min<std::int64_t>(depth, remaining);
                    const auto proposal = request->history_lookup.propose(request->history, width, vocab_size());
                    if (!proposal.empty()) {
                        mtp::assign_tokens(request->drafts, proposal, vocab_size());
                        request->history_draft = true;
                        if (trace)
                            std::fprintf(stderr, "batch_mtp_history_draft width=%zu\n", proposal.size());
                        continue;
                    }
                }
                const auto history_started = trace ? Clock::now() : Clock::time_point{};
                const bool merge_history = config_.cuda_graph && !tree_round_ && !blockwise && pending > 0 &&
                                           std::size_t(pending) < mtp_->predictor_history_merge_limit();
                if (!merge_history)
                    flush_predictor_history(request);
                if (trace)
                    history_ms += std::chrono::duration<double, std::milli>(Clock::now() - history_started).count();
                request->predictor_base = state.position() + (merge_history ? pending : 0);
                auto hidden = request->raw;
                std::vector<std::int64_t> ids;
                if (merge_history) {
                    if (request->predictor_history_and_anchor) {
                        hidden = request->predictor_history_and_anchor;
                    } else {
                        auto history = request->predictor_history;
                        history.push_back(hidden);
                        hidden = ops::cat(history, 1);
                    }
                    ids = request->predictor_history_ids;
                }
                ids.push_back(request->pending_token);
                active.push_back({request,
                                  std::move(hidden),
                                  ids_for(std::move(ids)),
                                  request->counts ? ops::clone(request->counts) : Tensor{},
                                  depth,
                                  {}});
            }
        auto options = forward_;
        options.serial_experts = false;
        if (tree_round_) {
            std::vector<models::MtpGreedyRow> rows;
            std::vector<models::MtpTreeInput> inputs;
            for (const auto& row : active) {
                auto& request = *row.request;
                rows.push_back({&predictor(row.request), row.hidden, request.pending_token, row.depth, {}});
                if (request.sampler->greedy()) {
                    if (request.lookup_tokens > request.history.size())
                        throw std::logic_error("tree lookup history shrank");
                    request.tree_lookup.append(std::span(request.history).subspan(request.lookup_tokens));
                    request.lookup_tokens = request.history.size();
                    inputs.push_back(request.tree_lookup.propose(row.depth, wide_three ? 16 : row.depth + 1));
                } else {
                    inputs.push_back(
                        {row.depth, row.depth + 1, {}, {}, request.sampling.temperature, [sampler = &*request.sampler] {
                             return sampler->next_uniform();
                         }});
                }
            }
            auto trees = mtp::run_greedy_tree_batch(model_, *mtp_, rows, inputs, options, *predictor_execution_,
                                                    weights_, *budget_, device_);
            if (trees.size() != active.size())
                throw std::logic_error("tree predictor omitted a request");
            const auto all_width = [&](std::size_t width) {
                return std::ranges::all_of(requests,
                                           [width](const auto& row) { return row->maximum_tree_width == width; });
            };
            const bool sampled = !inputs.empty() && bool(inputs.front().uniform);
            const bool calibrated = !sampled && mtp_->calibrated_tree_costs();
            tree_calibrated_ = all_width(3) && calibrated;
            const bool four = all_width(4) && requests.size() >= 3 && calibrated;
            const auto routing = weights_.routing();
            tree_price_wide_ = requests.size() >= 5 && calibrated && !routing.storage_misses;
            tree_adaptive_ = trees.size() == requests.size() &&
                             environment_enabled("TYLOINFER_METAL_DFLASH2_AUTO_TREE_ROWS", sampled || !all_width(2));
            if (tree_adaptive_ && (!tree_calibrated_ || requests.size() == 3)) {
                std::vector<double> weights;
                const int limit = requests.front()->generation_limit;
                if (tree_price_wide_ && all_width(8) && limit > 0 &&
                    std::ranges::all_of(requests,
                                        [limit](const auto& row) { return row->generation_limit == limit; })) {
                    double total = 0;
                    for (const auto& row : requests)
                        total += limit - row->produced;
                    if (total > 0)
                        for (const auto& row : requests)
                            weights.push_back(std::clamp((limit - row->produced) * requests.size() / total, .75, 1.25));
                }
                if (!tree_budget_)
                    tree_budget_ = mtp_->make_tree_policy();
                if (tree_budget_)
                    tree_budget_->choose(trees, tree_calibrated_ || four, tree_price_wide_, weights);
            }
            for (std::size_t lane = 0; lane < active.size(); ++lane) {
                auto& request = *active[lane].request;
                auto& tree = trees[lane];
                const auto depth = ops::tree_depths(tree.parents, 16, active[lane].depth + 1);
                if (tree.tokens.empty() || tree.tokens.front() != request.pending_token || tree.tokens.front() < 0 ||
                    tree.tokens.front() >= vocab_size())
                    throw std::logic_error("invalid tree predictor token");
                request.tree_depth = *std::max_element(depth.begin(), depth.end());
                mtp::assign_tokens(request.drafts, std::span(tree.tokens).subspan(1), vocab_size());
                request.draft_initialized = tree.initialized;
                request.tree = std::move(tree);
            }
            if (!active.empty()) {
                ++draft_batches_;
                draft_rows_ += active.size();
            }
            return;
        }
        if (active.empty())
            return;
        if (std::ranges::all_of(active, [](const auto& row) { return row.ids.size(1) == 1; }) &&
            mtp_->queues_greedy_draft() && !mtp_->split_target_verification() &&
            std::ranges::all_of(active,
                                [](const auto& row) { return row.request->sampler->greedy() && !row.counts; })) {
            std::vector<models::MtpGreedyRow> rows;
            for (const auto& row : active)
                rows.push_back({&predictor(row.request), row.hidden, row.request->pending_token, row.depth, {}});
            auto queued = mtp::run_greedy_draft_batch(model_, *mtp_, rows, options, *predictor_execution_, weights_,
                                                      *budget_, device_);
            if (!queued.empty()) {
                if (queued.size() != active.size())
                    throw std::logic_error("invalid queued predictor batch size");
                auto scope = ops::dense_scope(predictor_execution_, device_);
                std::vector<Tensor> windows;
                for (const auto& row : queued)
                    windows.push_back(row.ids);
                const auto ids = ops::read_integers(ops::cat(windows, 1));
                std::size_t offset = 0;
                for (std::size_t i = 0; i < active.size(); ++i) {
                    auto& row = active[i];
                    auto& request = *row.request;
                    const auto window = std::span(ids).subspan(offset, std::size_t(row.depth) + 1);
                    if (window.front() != request.pending_token)
                        throw std::logic_error("invalid queued predictor batch output");
                    mtp::assign_tokens(request.drafts, window.subspan(1), vocab_size());
                    request.draft_initialized = queued[i].initialized;
                    offset += window.size();
                }
                ++draft_batches_;
                draft_rows_ += active.size();
                return;
            }
        }
        if (!adapt_chain && !adapt_block && active.size() == 1 &&
            (active.front().ids.size(1) == 1 ||
             (!blockwise && device_.is_cuda() && mtp_->predictor_history_merge_limit() > 1)) &&
            (config_.cuda_graph || mtp_->queues_greedy_draft()) && !mtp_->split_target_verification()) {
            auto& row = active.front();
            auto& request = *row.request;
            if (request.sampler->greedy() && !row.counts) {
                auto queued =
                    mtp::run_greedy_draft(model_, *mtp_, {&predictor(row.request), row.hidden, row.ids}, row.depth,
                                          options, *predictor_execution_, weights_, *budget_, device_);
                if (queued.ids) {
                    auto scope = ops::dense_scope(predictor_execution_, device_);
                    const auto ids = ops::read_integers(queued.ids);
                    if (ids.empty() || ids.front() != request.pending_token)
                        throw std::logic_error("invalid queued batch predictor output");
                    mtp::assign_tokens(request.drafts, std::span(ids).subspan(1), vocab_size());
                    request.draft_initialized = queued.initialized;
                    request.predictor_history.clear();
                    request.predictor_history_ids.clear();
                    request.predictor_history_and_anchor = {};
                    ++draft_batches_;
                    ++draft_rows_;
                    return;
                }
            }
        }
        if (blockwise) {
            std::vector<models::MtpBlockRow> rows;
            for (const auto& row : active)
                rows.push_back({&predictor(row.request), row.ids, row.depth, {}});
            bool initialized = false;
            auto blocks = mtp::run_block_draft_batch(*mtp_, rows, config_.cuda_graph, *predictor_execution_, weights_,
                                                     *budget_, device_, initialized);
            for (std::size_t i = 0; i < active.size(); ++i) {
                auto& row = active[i];
                row.request->draft_initialized |= initialized;
                row.block = blocks.empty()
                                ? mtp::run_block_draft(*mtp_, predictor(row.request), *predictor_execution_, weights_,
                                                       *budget_, device_, row.ids, row.depth, config_.cuda_graph, {},
                                                       row.request->draft_initialized)
                                : std::move(blocks[i]);
            }
            const bool greedy_walk =
                conditional && std::ranges::all_of(active, [](const auto& row) {
                    return !row.counts && !row.request->token_constraint && row.request->sampler->greedy();
                });
            if (conditional && (greedy_walk || std::ranges::all_of(active, [&](const auto& row) {
                                    return !row.counts && !row.request->sampler->greedy() && compact(*row.request);
                                }))) {
                auto scope = ops::dense_scope(predictor_execution_, device_);
                std::vector<Tensor> edges;
                for (const auto& row : active) {
                    edges.push_back(
                        conditional->conditional_scores(predictor(row.request), row.ids, row.depth, greedy_walk));
                    if (greedy_walk &&
                        (edges.back().dim() != 2 || edges.back().size(0) != 1 || edges.back().size(1) != row.depth))
                        throw std::logic_error("invalid greedy draft block dimensions");
                }
                predictor_execution_->submit(edges);
                // A greedy block already contains the entire conditional walk.
                // Read every lane in one transfer instead of ranking the full
                // vocabulary and synchronizing once per draft position.
                std::vector<std::int64_t> walks;
                if (greedy_walk)
                    walks = ops::read_integers(edges.size() == 1 ? edges.front() : ops::cat(edges, 1));
                int shared_width = 0;
                if (greedy_walk && cohort_depth && *cohort_depth > 1 && !tree_round_ && config_.cuda_graph &&
                    device_.is_cuda() && active.size() == requests.size() &&
                    std::ranges::all_of(active, [&](const auto& row) {
                        return row.depth == *cohort_depth && row.depth == row.request->depth->maximum_depth();
                    })) {
                    shared_width = mtp::greedy_block_width(walks, *cohort_depth, mtp_cohort_->cost(*cohort_depth / 2),
                                                           mtp_cohort_->cost(*cohort_depth));
                    cohort_depth = shared_width;
                }
                std::size_t offset = 0;
                int longest = 0;
                for (std::size_t i = 0; i < active.size(); ++i) {
                    auto& request = *active[i].request;
                    if (greedy_walk) {
                        const auto depth = std::size_t(active[i].depth);
                        auto walk = std::span(walks).subspan(offset, shared_width ? shared_width : depth);
                        int chosen = 0;
                        if (planner && depth == request.depth->maximum_depth() && depth > 1) {
                            const int remaining =
                                int(std::min<std::int64_t>(depth, request.generation_limit - request.produced - 1));
                            chosen = planner->verification_width(
                                walk, remaining, request.depth->measured_cycle_ms(int(depth / 2)).value_or(0.),
                                request.depth->measured_cycle_ms(int(depth)).value_or(0.),
                                request.mtp_stats.position_accepted.at(depth / 2 - 1),
                                request.mtp_stats.position_drafted.at(depth / 2 - 1));
                            if (chosen == int(depth / 2) || chosen == int(depth))
                                walk = walk.first(chosen);
                            else
                                chosen = 0;
                        }
                        mtp::take_greedy_block(walk, vocab_size(), request.drafts, adapt_block && !chosen);
                        offset += depth;
                    } else
                        sample_row(active[i], 0, [&] {
                            mtp::draw_conditional_block(
                                edges[i], active[i].depth, vocab_size(), mtp_->draft_sampling(request.sampling, true),
                                [&] { return request.sampler->next_uniform(); }, request.drafts,
                                request.compact_proposals, adapt_block);
                        });
                    longest = std::max(longest, static_cast<int>(request.drafts.size()));
                    draft_rows_ += request.drafts.size();
                }
                draft_batches_ += longest;
                return;
            }
        }
        for (int depth = 0; !active.empty(); ++depth) {
            const auto step_started = trace ? Clock::now() : Clock::time_point{};
            std::vector<models::MtpStep> outputs;
            if (blockwise) {
                auto scope = ops::dense_scope(predictor_execution_, device_);
                for (const auto& row : active) {
                    auto logits =
                        mtp_->draft_next(predictor(row.request), ops::slice(row.block, 1, depth, depth + 1), row.ids);
                    predictor_execution_->submit(std::span<const Tensor>{&logits, 1});
                    outputs.push_back({.sample_logits = std::move(logits)});
                }
            } else {
                std::vector<models::MtpRow> rows;
                models::BatchGrowth growth;
                for (const auto& row : active) {
                    auto& state = predictor(row.request);
                    const auto sampling = mtp_->draft_sampling(row.request->sampling, compact(*row.request));
                    // Retained predictor graphs expose an optional 64-candidate packet.
                    // Penalties require ranking the adjusted logits instead.
                    const bool ranked = adapt_chain || (!row.counts && compact(*row.request) && sampling.top_k <= 64);
                    rows.push_back({&state, row.hidden, row.ids, {}, {}, ranked});
                    merge_growth(growth, mtp_->growth(state, row.hidden, row.ids, {}, options));
                }
                reserve(growth, std::size_t(64) << 20);
                auto scope = ops::dense_scope(predictor_execution_, device_);
                if (config_.cuda_graph) {
                    bool initialized = false;
                    auto result = mtp::run_predictor_batch_graph(model_, *mtp_, rows, options, *predictor_execution_,
                                                                 weights_, *budget_, device_, initialized);
                    if (result)
                        outputs = std::move(*result);
                    for (auto& row : active)
                        row.request->draft_initialized |= initialized;
                }
                if (outputs.empty()) {
                    // A predictor without a combined graph still uses its existing
                    // history implementation before the ordinary one-row batch.
                    for (std::size_t i = 0; i < active.size(); ++i) {
                        auto& row = active[i];
                        if (row.request->predictor_history_ids.empty())
                            continue;
                        flush_predictor_history(row.request);
                        row.hidden = row.request->raw;
                        row.ids = ids_for({row.request->pending_token});
                        rows[i].hidden = row.hidden;
                        rows[i].ids = row.ids;
                    }
                    outputs = mtp_->batch_step(rows, options);
                }
                for (const auto& row : active) {
                    row.request->predictor_history.clear();
                    row.request->predictor_history_ids.clear();
                    row.request->predictor_history_and_anchor = {};
                }
                if (outputs.size() != rows.size())
                    throw std::logic_error("invalid batched predictor output count");
                std::vector<Tensor> roots;
                for (std::size_t i = 0; i < rows.size(); ++i) {
                    auto storage = predictor_execution_->requires_state_on_submit() ? rows[i].state->storage()
                                                                                    : std::vector<Tensor>{};
                    const auto& value = outputs[i];
                    const std::array<Tensor, 3> output_roots{value.sample_hidden, value.chain_hidden,
                                                             value.sample_logits};
                    if (device_.is_metal()) {
                        roots.insert(roots.end(), storage.begin(), storage.end());
                        roots.insert(roots.end(), output_roots.begin(), output_roots.end());
                    } else {
                        predictor_execution_->submit(storage);
                        predictor_execution_->submit(output_roots);
                    }
                }
                if (device_.is_metal())
                    predictor_execution_->submit(roots);
            }
            const auto predictor_finished = trace ? Clock::now() : Clock::time_point{};
            Tensor logits;
            if (std::any_of(outputs.begin(), outputs.end(), [](const auto& value) { return !value.sample_logits; })) {
                std::vector<Tensor> hidden;
                for (const auto& value : outputs)
                    hidden.push_back(value.sample_hidden);
                auto input = ops::contiguous(ops::cat(hidden, 0));
                if (!mtp_->preserve_output_dtype())
                    input = ops::cast(input, kFloat16);
                logits = ops::reshape(model_.logits(input, true, models::LogitPrecision::input),
                                      {std::int64_t(active.size()), vocab_size()});
            }
            std::vector<Tensor> adjusted;
            std::vector<MfqSamplingParams> parameters;
            adjusted.reserve(active.size());
            parameters.reserve(active.size());
            for (std::size_t i = 0; i < active.size(); ++i) {
                const auto& row = active[i];
                const auto& request = *row.request;
                parameters.push_back(mtp_->draft_sampling(request.sampling, compact(request)));
                auto projected = outputs[i].sample_logits ? ops::reshape(outputs[i].sample_logits, {1, vocab_size()})
                                                          : ops::slice(logits, 0, i, i + 1);
                adjusted.push_back(probability_logits(std::move(projected), row.counts, parameters.back()));
            }

            std::vector<std::int64_t> greedy_tokens(active.size(), -1);
            std::vector<mtp::CompactDistribution> proposals(active.size());
            std::vector<std::size_t> unranked;
            for (std::size_t i = 0; i < active.size(); ++i)
                try {
                    const auto& row = active[i];
                    const auto& output = outputs[i];
                    const bool packed = !row.counts && output.sample_compact && output.sample_compact.dim() == 2 &&
                                        output.sample_compact.size(0) == 1 && output.sample_compact.size(1) > 0 &&
                                        parameters[i].top_k <= output.sample_compact.size(1);
                    if (adapt_chain && packed) {
                        // Decide before drawing to preserve the proposal distribution.
                        const auto [scores, ids] =
                            ops::unpack_topk(output.sample_compact, output.sample_compact.size(1));
                        float mass = 0;
                        for (float x : scores)
                            mass += std::exp(x - scores.front());
                        reach *= 1.0f / mass;
                        if (depth && reach < 0.30f)
                            return;
                        // Each additional chain step requires another predictor pass.
                        // Require stronger evidence before paying for a third draft.
                        const float extend = depth == 0 ? 0.75f : 0.94f;
                        if (reach < extend ||
                            (row.depth > depth + 1 && !mtp::chain_extension_pays(row.request->mtp_stats, depth + 1)))
                            active[i].depth = depth + 1;
                        if (row.request->sampler->greedy()) {
                            greedy_tokens[i] = ids.front();
                        } else {
                            proposals[i] =
                                mtp::compact_distribution_from_topk(scores.data(), ids.data(), parameters[i].top_k,
                                                                    parameters[i].temperature, parameters[i].top_p);
                        }
                    } else if (!row.counts && row.request->sampler->greedy() && output.greedy_token >= 0) {
                        greedy_tokens[i] = output.greedy_token;
                    } else if (packed && compact(*row.request)) {
                        proposals[i] =
                            std::move(mtp::compact_rows_from_packed(output.sample_compact, parameters[i]).front());
                    } else
                        unranked.push_back(i);
                } catch (const mtp::InvalidLogits&) {
                    unranked.push_back(i);
                }
            if (unranked.size() > 1 && std::ranges::all_of(unranked, [&](auto i) {
                    return adjusted[i].scalar_type() == adjusted[unranked.front()].scalar_type() &&
                           adjusted[i].device() == adjusted[unranked.front()].device();
                })) {
                std::vector<Tensor> pending_logits;
                std::vector<MfqSamplingParams> pending_parameters;
                for (const auto i : unranked) {
                    pending_logits.push_back(adjusted[i]);
                    pending_parameters.push_back(parameters[i]);
                }
                if (std::ranges::all_of(unranked, [&](auto i) { return active[i].request->sampler->greedy(); })) {
                    const auto selected = ops::read_integers(ops::sample_greedy(ops::cat(pending_logits, 0)));
                    for (std::size_t i = 0; i < unranked.size(); ++i)
                        greedy_tokens[unranked[i]] = selected[i];
                } else if (std::ranges::all_of(unranked, [&](auto i) { return compact(*active[i].request); })) {
                    try {
                        auto selected = mtp::compact_rows(ops::cat(pending_logits, 0), pending_parameters);
                        for (std::size_t i = 0; i < unranked.size(); ++i)
                            proposals[unranked[i]] = std::move(selected[i]);
                    } catch (const mtp::InvalidLogits&) {
                        // Retry each row below so one bad draft cannot discard its peers.
                    }
                }
            }
            for (std::size_t i = 0; i < active.size(); ++i) {
                auto& row = active[i];
                auto& request = *row.request;
                const auto& sampling = parameters[i];
                const auto& values = adjusted[i];
                std::int32_t token;
                if (request.sampler->greedy())
                    token = greedy_tokens[i] < 0 ? ops::item(ops::sample_greedy(values)) : greedy_tokens[i];
                else if (!sample_row(row, depth, [&] {
                             if (compact(request)) {
                                 auto& proposal = proposals[i];
                                 if (proposal.tokens.empty())
                                     proposal = std::move(mtp::compact_rows(values, sampling).front());
                                 token = mtp::sample_compact(proposal, request.sampler->next_uniform());
                                 request.compact_proposals.push_back(std::move(proposal));
                             } else {
                                 auto proposal = mtp::probabilities(values, sampling);
                                 token = mtp::sample(proposal, request.sampler->next_uniform());
                                 request.proposals.push_back(std::move(proposal));
                             }
                         }))
                    continue;
                if (token < 0 || token >= vocab_size())
                    throw std::logic_error("batch predictor token outside vocabulary");
                request.drafts.push_back(token);
                if (row.depth > depth + 1) {
                    row.hidden = outputs[i].chain_hidden;
                    row.ids = ids_for({token});
                    if (row.counts)
                        ops::add_token_counts(row.counts, row.ids);
                }
            }
            ++draft_batches_;
            draft_rows_ += active.size();
            if (trace)
                std::fprintf(stderr,
                             "batch_mtp_draft rows=%zu depth=%d history_ms=%.3f prepare_ms=%.3f predictor_ms=%.3f "
                             "sampling_ms=%.3f prefetch_ms=%.3f weight_prepare_ms=%.3f\n",
                             active.size(), depth + 1, history_ms,
                             std::chrono::duration<double, std::milli>(step_started - started).count() - history_ms,
                             std::chrono::duration<double, std::milli>(predictor_finished - step_started).count(),
                             std::chrono::duration<double, std::milli>(Clock::now() - predictor_finished).count(),
                             std::chrono::duration<double, std::milli>(prefetched - started).count(),
                             weight_prepare_ms);
            std::erase_if(active, [&](const auto& row) { return row.depth <= depth + 1; });
        }
    }
    struct VerificationRanks {
        std::optional<std::int32_t> sampled;
        std::vector<std::int32_t> greedy;
        std::vector<mtp::CompactDistribution> compact;
    };

    std::vector<VerificationRanks> rank_verification(const std::vector<std::shared_ptr<Request>>& requests) {
        std::vector<VerificationRanks> ranks(requests.size());
        for (std::size_t lane = 0; lane < requests.size(); ++lane) {
            const auto& request = *requests[lane];
            const auto& packet = request.verified.compact;
            if (packet && !request.counts && !request.token_constraint && compact(request) && packet.dim() == 2 &&
                packet.size(0) == verification_rows(request) && request.sampling.top_k <= packet.size(1))
                ranks[lane].compact = mtp::compact_rows_from_packed(packet, request.sampling);
        }
        for (const bool greedy : {true, false}) {
            std::vector<std::size_t> lanes;
            std::vector<Tensor> logits;
            std::vector<MfqSamplingParams> parameters;
            for (std::size_t lane = 0; lane < requests.size(); ++lane) {
                const auto& request = *requests[lane];
                if (!ranks[lane].compact.empty() || request.counts || request.token_constraint ||
                    request.sampler->greedy() != greedy || (!greedy && (request.drafts.empty() || !compact(request))))
                    continue;

                const auto& values = request.verified.logits;
                if (!logits.empty() && (values.device() != logits.front().device() ||
                                        values.scalar_type() != logits.front().scalar_type()))
                    continue;

                const auto rows = verification_rows(request);
                lanes.push_back(lane);
                logits.push_back(ops::reshape(values, {static_cast<std::int64_t>(rows), vocab_size()}));
                if (!greedy)
                    parameters.insert(parameters.end(), rows, request.sampling);
            }
            if (lanes.size() < 2)
                continue;
            const auto packed = ops::cat(logits, 0);
            std::size_t offset = 0;
            if (greedy) {
                const auto selected = ops::read_integers(ops::sample_greedy(packed));
                for (const auto lane : lanes) {
                    const auto count = verification_rows(*requests[lane]);
                    mtp::assign_tokens(ranks[lane].greedy, std::span(selected).subspan(offset, count), vocab_size());
                    offset += count;
                }
            } else {
                auto selected = mtp::compact_rows(packed, parameters);
                for (const auto lane : lanes) {
                    const auto count = verification_rows(*requests[lane]);
                    auto& target = ranks[lane].compact;
                    target.reserve(count);
                    for (std::size_t i = 0; i < count; ++i)
                        target.push_back(std::move(selected[offset + i]));
                    offset += count;
                }
            }
        }
#if TYLOINFER_HAS_CUDA
        if (device_.is_cuda()) {
            std::vector<std::shared_ptr<Request>> stochastic;
            std::vector<Tensor> logits;
            for (const auto& request : requests) {
                const auto& values = request->verified.logits;
                if (!request->drafts.empty() || request->token_constraint || request->sampler->greedy() ||
                    request->sampler->has_penalties() || values.device() != device_ ||
                    (!logits.empty() && values.scalar_type() != logits.front().scalar_type()))
                    continue;
                stochastic.push_back(request);
                logits.push_back(ops::reshape(values, {1, vocab_size()}));
            }
            const auto selected =
                sample_compatible_cuda_rows(stochastic, stochastic.size(), [&] { return ops::cat(logits, 0); });
            for (std::size_t index = 0; index < selected.size(); ++index)
                ranks[stochastic[index]->row].sampled = static_cast<std::int32_t>(selected[index]);
        }
#endif
        return ranks;
    }

    void verify(const std::shared_ptr<Request>& request, VerificationRanks ranks) {
        auto& value = *request;
        if (value.tree) {
            const auto& tree = *value.tree;
            auto selected = std::move(ranks.greedy);
            if (!value.sampler->greedy()) {
                if (!tree.sample)
                    throw std::logic_error("sampled tree omitted its verifier");
                if (ranks.compact.empty())
                    ranks.compact = mtp::compact_rows(
                        ops::reshape(value.verified.logits, {int64_t(tree.tokens.size()), vocab_size()}),
                        value.sampling);
                selected = tree.sample(ranks.compact, [&] { return value.sampler->next_uniform(); });
            } else if (selected.empty()) {
                const auto values = ops::read_integers(ops::sample_greedy(
                    ops::reshape(value.verified.logits, {int64_t(tree.tokens.size()), vocab_size()})));
                mtp::assign_tokens(selected, values, vocab_size());
            }
            if (selected.size() != tree.tokens.size())
                throw std::logic_error("tree verification rank count differs");
            value.accepted_path = {0};
            value.candidates.clear();
            int node = 0;
            for (;;) {
                const int token = selected[node];
                if (token < 0 || token >= vocab_size())
                    throw std::logic_error("invalid tree target prediction");
                value.candidates.push_back(token);
                int child = -1;
                for (int next = node + 1; next < int(tree.tokens.size()); ++next)
                    if (tree.parents[next] == node && tree.tokens[next] == token) {
                        child = next;
                        break;
                    }
                if (child < 0)
                    break;
                node = child;
                value.accepted_path.push_back(node);
            }
            value.accepted = value.accepted_path.size() - 1;
            return;
        }
        const auto count = value.drafts.size();
        auto logits = ops::reshape(value.verified.logits, {std::int64_t(count) + 1, vocab_size()});
        auto counts = value.counts ? ops::clone(value.counts) : Tensor{};
        mtp::ChainVerification result;
        if (!count) {
            if (ranks.sampled)
                result = {0, *ranks.sampled, true};
            else if (!ranks.greedy.empty())
                result = {0, ranks.greedy.front(), true};
            else {
                auto next = sample_logits(*value.sampler, ops::slice(logits, 0, 0, 1), counts, cursor(request));
                result = {0, std::int32_t(ops::item(next)), true};
            }
        } else {
            auto& targets = ranks.greedy;
            auto& compact_targets = ranks.compact;
            std::vector<std::vector<float>> probabilities;
            const bool greedy = value.sampler->greedy();
            const bool compact_sampling = compact(value);
            if (!greedy && value.token_constraint)
                logits = constrain_verification(logits, value.drafts, value.token_constraint);
            if (targets.empty() && compact_targets.empty()) {
                if (!counts && greedy) {
                    const auto ranked = ops::read_integers(ops::sample_greedy(ops::contiguous(logits)));
                    mtp::assign_tokens(targets, ranked, vocab_size());
                } else if (!counts && compact_sampling) {
                    compact_targets = mtp::compact_rows(ops::contiguous(logits), value.sampling);
                } else {
                    for (std::size_t i = 0; i <= count; ++i) {
                        auto row = probability_logits(ops::slice(logits, 0, i, i + 1), counts, value.sampling);
                        if (greedy)
                            targets.push_back(ops::item(ops::sample_greedy(row)));
                        else if (compact_sampling)
                            compact_targets.push_back(mtp::compact_rows(row, value.sampling).at(0));
                        else
                            probabilities.push_back(mtp::probabilities(row, value.sampling));
                        if (counts && i < count)
                            ops::add_token_counts(counts, ids_for({value.drafts[i]}));
                    }
                }
            }
            if (greedy)
                result = mtp::verify_greedy(value.drafts, targets);
            else {
                std::vector<double> uniforms(count);
                std::generate(uniforms.begin(), uniforms.end(), [&] { return value.sampler->next_uniform(); });
                const auto bonus_uniform = value.sampler->next_uniform();
                result = compact_sampling ? mtp::verify_compact_chain(value.drafts, value.compact_proposals,
                                                                      compact_targets, uniforms, bonus_uniform)
                                          : mtp::verify_stochastic_chain(value.drafts, value.proposals, probabilities,
                                                                         uniforms, bonus_uniform);
            }
            auto constraint = cursor(request);
            if (constraint) {
                counts = value.counts ? ops::clone(value.counts) : Tensor{};
                for (std::size_t i = 0; i <= result.accepted_drafts; ++i) {
                    const auto token = i < result.accepted_drafts ? value.drafts[i] : result.next_token;
                    if (!constraint->allows(token)) {
                        result.accepted_drafts = i;
                        auto next = sample_logits(*value.sampler, ops::slice(logits, 0, i, i + 1), counts, constraint);
                        result.next_token = ops::item(next);
                        break;
                    }
                    constraint->accept(token);
                    if (counts)
                        ops::add_token_counts(counts, ids_for({token}));
                }
            }
        }
        if (result.accepted_drafts > count || result.next_token < 0 || result.next_token >= vocab_size())
            throw std::logic_error("invalid batch MTP verification result");
        mtp::bound_verified_output(result, value.drafts, value.generation_limit - value.produced);
        value.accepted = result.accepted_drafts;
        value.candidates.assign(value.drafts.begin(), value.drafts.begin() + value.accepted);
        value.candidates.push_back(result.next_token);
    }
    Decoded decode_mtp(State& state) {
        const bool trace = environment_enabled("TYLOINFER_PROFILE_MTP", false) &&
                           (environment_enabled("TYLOINFER_PROFILE_MTP_ALL_STEPS", false) || mtp_batches_ % 32 == 0);
        std::vector<std::shared_ptr<Request>> requests;
        for (const auto& request : state.active)
            if (request->eligible) {
                if (!request->state || request->state->position() != request->cache_length || request->unresolved)
                    throw std::logic_error("batch MTP target position mismatch");
                request->row = std::int64_t(requests.size());
                if (request->speculative)
                    request->predictor_base = predictor(request).position() + request->predictor_history_ids.size();
                requests.push_back(request);
            }
        tree_round_ = tree_eligible(requests);
        if (tree_round_)
            mtp_cohort_.reset();
        auto cohort_depth = tree_round_ ? std::optional<int>{} : select_cohort_depth(requests);
        cohort_started_ = mtp::DepthPolicy::Clock::now();
        return verify_draft_round(
            requests, [&](bool& committed) { return verify_round(state, requests, cohort_depth, trace, committed); },
            [&](const auto& request) {
                if (!request->speculative || mtp_->blockwise_drafting())
                    return;
                auto& cache = predictor(request);
                // Merged history is now committed in KV. Unflushed history stays queued.
                if (cache.position() > request->predictor_base)
                    mtp_->trim_cache_to(cache, request->predictor_base);
            });
    }
    Decoded verify_round(State& state, const std::vector<std::shared_ptr<Request>>& requests,
                         std::optional<int> cohort_depth, bool trace, bool& committed) {
        using TraceClock = std::chrono::steady_clock;
        const auto draft_started = cohort_started_;
        draft(requests, cohort_depth);
        const auto draft_ms =
            std::chrono::duration<double, std::milli>(mtp::DepthPolicy::Clock::now() - draft_started).count();
        const auto draft_finished = trace ? TraceClock::now() : TraceClock::time_point{};
        for (const auto& request : requests)
            if (request->speculative)
                request->mtp_stats.head_ms += draft_ms;
        const bool has_drafts =
            std::ranges::any_of(requests, [](const auto& request) { return !request->drafts.empty(); });
        // Keep installed programs through ordinary intervals. Inactive graphs
        // are reclaimed by memory admission, independently of draft selection.
        if (!has_drafts && batch_->supports_decode_raw()) {
            for (const auto& request : requests)
                request->tree.reset();
            tree_round_ = false;
            const auto started = mtp::DepthPolicy::Clock::now();
            auto output = decode_plain(state, true);
            committed = true;
            for (const auto& request : requests)
                if (request->speculative && !request->verified.raw)
                    throw std::logic_error("batch decode omitted a predictor input");
            const auto elapsed =
                std::chrono::duration<double, std::milli>(mtp::DepthPolicy::Clock::now() - started).count();
            for (const auto& request : requests)
                if (request->speculative)
                    request->mtp_stats.target_ms += elapsed;
            if (trace) {
                const auto now = TraceClock::now();
                std::fprintf(stderr,
                             "runtime_batch_mtp_profile requests=%zu rows=%zu draft_ms=%.6f prepare_ms=%.6f "
                             "target_ms=%.6f rank_ms=0 verify_ms=0 depth=0\n",
                             requests.size(), requests.size(), draft_ms,
                             std::chrono::duration<double, std::milli>(started - draft_finished).count(),
                             std::chrono::duration<double, std::milli>(now - started).count());
            }
            observe_cohort(requests, 0);
            ++mtp_plain_batches_;
            return output;
        }
        cohort_depth_ = has_drafts ? cohort_depth.value_or(0) : 0;
        if (!has_drafts)
            prepare_mtp_weights();
        const bool restore_dense = prepare_dense_decode();
        const bool linear_trees = !tree_round_ && !mtp_->blockwise_drafting() && device_.is_metal() &&
                                  requests.size() >= 2 && requests.size() <= 4 && !weights_.routing().storage_misses &&
                                  std::ranges::all_of(requests, [&](const auto& row) {
                                      return row->speculative && !row->drafts.empty() &&
                                             batch_->supports_tree_verification(*row->state, row->drafts.size() + 1);
                                  });
        std::vector<std::shared_ptr<Request>> grouped;
        if (batch_->prefers_uniform_verification()) {
            const auto width = [](const auto& a, const auto& b) { return a->drafts.size() < b->drafts.size(); };
            if (!std::ranges::is_sorted(requests, width)) {
                grouped = requests;
                std::stable_sort(grouped.begin(), grouped.end(), width);
            }
        }
        // Execution order packs matching windows. Sampling stays in request order.
        const auto& target_requests = grouped.empty() ? requests : grouped;
        std::vector<models::BatchState*> states;
        states.reserve(requests.size());
        std::vector<Tensor> ids;
        ids.reserve(requests.size());
        std::vector<models::VerificationRow> verification;
        verification.reserve(requests.size());
        std::vector<models::BatchGrowthRow> spans;
        spans.reserve(requests.size());
        std::size_t tokens = 0;
        for (const auto& request : target_requests) {
            states.push_back(request->state.get());
            std::vector<std::int64_t> window{request->pending_token};
            window.insert(window.end(), request->drafts.begin(), request->drafts.end());
            if (request->tree)
                window = request->tree->tokens;
            verification.push_back(
                {std::move(window), request->generation_limit - request->produced,
                 std::max(maximum_verification_width(*request), std::int64_t(request->drafts.size() + 1)),
                 request->tree ? request->tree->parents : std::vector<int>{},
                 request->tree && mtp_->calibrated_tree_costs() ? int(request->maximum_tree_width) : 0});
            verification.back().compact_sampling = !request->counts && !request->token_constraint &&
                                                   !request->drafts.empty() && compact(*request) &&
                                                   request->sampling.top_k <= 64;
            if (linear_trees) {
                for (int node = 0; node < int(verification.back().tokens.size()); ++node)
                    verification.back().parents.push_back(node - 1);
                verification.back().tuned_width = int(requests.size());
            }
            ids.push_back(ops::reshape(ops::tensor(verification.back().tokens, Device(kCPU)), {1, -1}));
            spans.push_back({request->state.get(), ids.back().size(1), &ids.back(), request->drafts.empty() ? 0 : 1,
                             !verification.back().parents.empty()});
            request->route_offset = tokens;
            tokens += ids.back().size(1);
        }
        constexpr auto margin = std::size_t(64) << 20;
        const auto growth = batch_->step_growth(spans, forward_);
        reserve(growth, margin);
        restore_decode_residency(primary_growth_bytes(growth, margin), restore_dense,
                                 config_.cuda_graph && device_.is_cuda());
        auto routes = std::make_unique<weights::Cache::Routes>();
        routes->begin(weights_, int(tokens));
        route_keep_.reserve(tokens);
        std::optional<std::size_t> workspace;
        const auto target_started = trace ? TraceClock::now() : TraceClock::time_point{};
        auto timer = executor_.timer();
        auto outputs = run_prefill(std::move(states), std::move(ids), verification, nullptr, &workspace);
        const auto target_finished = trace ? TraceClock::now() : TraceClock::time_point{};
        if (outputs.size() != requests.size())
            throw std::logic_error("invalid MTP target output count");
        for (std::size_t i = 0; i < target_requests.size(); ++i) {
            auto& request = *target_requests[i];
            request.verified = std::move(outputs[i]);
            request.verified.initialized |= request.draft_initialized;
            request.unresolved = true;
        }
        route_keep_.assign(tokens, 0);
        routes_ = std::move(routes);
        verification_workspace_ = workspace;
        unresolved_ = requests.size();
        committed = true;
        std::vector<VerificationRanks> ranks;
        try {
            ranks = rank_verification(requests);
        } catch (const mtp::InvalidLogits&) {
            // Empty ranks select per-request verification from the original logits.
            ranks.resize(requests.size());
        }
        const auto ranked = trace ? TraceClock::now() : TraceClock::time_point{};
        for (std::size_t i = 0; i < requests.size(); ++i)
            try {
                verify(requests[i], std::move(ranks[i]));
            } catch (const mtp::InvalidLogits&) {
                requests[i]->decode_failure = std::current_exception();
                rollback(requests[i]);
            }
        const auto verified = trace ? TraceClock::now() : TraceClock::time_point{};
        timer->stop();
        const auto elapsed = timer->elapsed_ms();
        if (trace) {
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            const auto timed = TraceClock::now();
            std::fprintf(stderr,
                         "runtime_batch_mtp_profile requests=%zu rows=%zu draft_ms=%.6f prepare_ms=%.6f target_ms=%.6f "
                         "rank_ms=%.6f verify_ms=%.6f verify_cpu_ms=%.6f timer_ms=%.6f\n",
                         requests.size(), tokens, draft_ms, ms(draft_finished, target_started),
                         ms(target_started, target_finished), ms(target_finished, ranked), ms(ranked, timed),
                         ms(ranked, verified), ms(verified, timed));
        }
        for (const auto& request : requests)
            if (request->speculative)
                request->mtp_stats.target_ms += elapsed;
        if (linear_trees)
            ++linear_tree_batches_;
        if (tree_round_) {
            ++tree_batches_;
            for (const auto& request : requests) {
                std::array<bool, 16> seen{};
                for (const int parent : std::span(request->tree->parents).subspan(1)) {
                    tree_branch_rows_ += seen[parent];
                    seen[parent] = true;
                }
            }
            if (tree_adaptive_ && !tree_calibrated_ && tree_budget_)
                tree_budget_->observe(
                    int(requests.size()), int(tokens),
                    std::chrono::duration<double, std::milli>(mtp::DepthPolicy::Clock::now() - cohort_started_).count(),
                    tree_price_wide_);
        }
        ++mtp_batches_;
        ++decode_batches_;
        decode_tokens_ += tokens;
        return {{}, {}, true};
    }
    void prepare_mtp_weights() {
        if (!decode_residency_dirty_)
            weights_.admit_routes(device_);
        weights_.finish_exchange();
    }
    std::optional<int> select_cohort_depth(const std::vector<std::shared_ptr<Request>>& requests) {
        const bool fixed = std::ranges::any_of(
            requests, [](const auto& request) { return request->speculative && request->depth->fixed_depth() > 0; });
        const bool continuing_cohort =
            requests.size() == 1 && mtp_cohort_ &&
            std::ranges::find(mtp_cohort_->requests(), requests.front()->id) != mtp_cohort_->requests().end();
        if (fixed || (requests.size() < 2 && !device_.is_metal() && !continuing_cohort)) {
            mtp_cohort_.reset();
            return std::nullopt;
        }
        const auto context = max_context();
        std::vector<std::string> ids;
        int maximum = 0;
        for (const auto& request : requests)
            if (request->speculative) {
                ids.push_back(request->id);
                maximum = std::max(maximum, request->depth->maximum_depth());
            }
        const auto ordinary = requests.size() - ids.size();
        if (!ordinary && batch_->prefers_uniform_verification())
            for (const auto& request : requests)
                maximum = std::min(maximum, request->depth->maximum_depth());
        if (!mtp_cohort_ || mtp_cohort_->requests() != ids || mtp_cohort_->ordinary_requests() != ordinary ||
            (device_.is_metal() && mtp_cohort_->maximum() != maximum)) {
            mtp_cohort_.emplace(std::move(ids), maximum, ordinary, device_.is_metal());
            if (device_.is_cuda() && config_.cuda_graph && !ordinary && maximum > 1 && !mtp_->blockwise_drafting())
                mtp_cohort_->begin_graph_calibration(weights_.activity().streamed_bytes);
        }
        auto horizon = std::numeric_limits<std::int64_t>::max();
        for (const auto& request : requests)
            if (request->speculative)
                horizon = std::min({horizon, context - request->state->position(),
                                    std::int64_t(request->generation_limit) - request->produced});
        const bool probe_block =
            !ordinary && maximum > 1 && device_.is_cuda() && config_.cuda_graph && mtp_->blockwise_drafting() &&
            std::ranges::all_of(requests,
                                [maximum](const auto& request) {
                                    return !request->token_constraint && request->depth->maximum_depth() == maximum;
                                }) &&
            (weights_.has_full_routed_residency() ||
             (dynamic_cast<const models::ConditionalBlockDraft*>(mtp_) &&
              std::ranges::all_of(requests, [](const auto& row) { return !row->counts && row->sampler->greedy(); })));
        const auto* planner =
            probe_block && requests.size() > 1 &&
                    std::ranges::all_of(requests,
                                        [](const auto& row) { return !row->counts && row->sampler->greedy(); })
                ? dynamic_cast<const models::BlockPlanner*>(mtp_)
                : nullptr;
        const int first = planner       ? std::clamp(planner->initial_width(maximum, int(requests.size())), 1, maximum)
                          : probe_block ? maximum
                                        : 1;
        mtp_cohort_->set_probe_horizon(horizon, first, probe_block, planner != nullptr);
        if (ordinary)
            return mtp_cohort_->depth();
        // Reuse a measured width near the end instead of introducing a new graph.
        const auto limit = static_cast<int>(std::clamp<std::int64_t>(horizon - 1, 0, maximum));
        return mtp_cohort_->depth(limit);
    }
    void observe_cohort(const std::vector<std::shared_ptr<Request>>& rows, int depth) {
        if (!mtp_cohort_)
            return;
        if (rows.size() != mtp_cohort_->requests().size() + mtp_cohort_->ordinary_requests()) {
            mtp_cohort_->interrupt();
            return;
        }
        std::vector<mtp::BatchAcceptance> accepted;
        bool ready = true;
        for (const auto& row : rows) {
            if (row->speculative)
                accepted.push_back({static_cast<int>(row->drafts.size()), depth ? static_cast<int>(row->accepted) : 0});
            ready &= !row->verified.initialized;
        }
        mtp_cohort_->check_transfers([&] { return weights_.activity().streamed_bytes; });
        const auto parks = mtp_cohort_->parks();
        const bool was_parked = mtp_cohort_->remaining() != 0;
        mtp_cohort_->observe(depth, accepted, cohort_started_, mtp::DepthPolicy::Clock::now(), ready, false);
        for (const auto& row : rows)
            if (row->speculative) {
                row->mtp_stats.park_count += mtp_cohort_->parks() - parks;
                row->mtp_stats.reentry_probes += was_parked && !mtp_cohort_->remaining();
            }
    }
    void resolve(const std::shared_ptr<Request>& request, std::span<const std::int64_t> emitted) {
        auto scope = executor_.enter();
        const weights::Cache::PinnedRecovery required_pinned(weights_, device_);
        const auto accepted = std::min(request->accepted, emitted.size());
        auto* target = request->state->target();
        if (request->tree) {
            target->resolve_tree(request->accepted_path.at(accepted));
            std::vector<Tensor> selected;
            for (std::size_t i = 0; i <= accepted; ++i) {
                const auto node = request->accepted_path[i];
                selected.push_back(ops::slice(request->verified.raw, 1, node, node + 1));
                if (!emitted.empty())
                    route_keep_.at(request->route_offset + node) = 1;
            }
            request->verified.raw = ops::contiguous(selected.size() == 1 ? selected.front() : ops::cat(selected, 1));
        } else if (target->tree_pending())
            target->resolve_tree(int(accepted));
        else if (!request->drafts.empty()) {
            if (accepted == request->drafts.size())
                target->commit_speculative();
            else {
                if (!target->retains_partial_prefix(accepted))
                    throw std::logic_error("batched MTP target cannot retain the accepted prefix");
                request->verified.initialized |=
                    mtp::rollback_target(*target, accepted, config_.cuda_graph, executor_, weights_, *budget_, device_);
            }
        }
        request->accepted = accepted;
        if (!emitted.empty() && !request->tree)
            std::fill_n(route_keep_.begin() + request->route_offset, accepted + 1, std::uint8_t(1));
        request->unresolved = false;
        committed_.push_back(request);
        if (--unresolved_)
            return;
        const bool trace =
            environment_enabled("TYLOINFER_PROFILE_MTP", false) &&
            (environment_enabled("TYLOINFER_PROFILE_MTP_ALL_STEPS", false) || (mtp_batches_ - 1) % 32 == 0);
        using CommitClock = std::chrono::steady_clock;
        const auto commit_started = trace ? CommitClock::now() : CommitClock::time_point{};
        routes_->resolve(route_keep_);
        routes_.reset();
        route_keep_.clear();
        observe_cohort(committed_, cohort_depth_);
        const auto routes_finished = trace ? CommitClock::now() : CommitClock::time_point{};
        // Predictor replay can visit the same expert pool after target learning commits.
        const bool context_committed = keep_block_context_batch(committed_);
        const auto context_finished = trace ? CommitClock::now() : CommitClock::time_point{};
        const auto committed_rows = committed_.size();
        for (const auto& row : committed_)
            commit_predictor(row, context_committed);
        committed_.clear();
        const auto predictor_finished = trace ? CommitClock::now() : CommitClock::time_point{};
        // Installed verification graphs can borrow expert backing at capture.
        // Refill after the committed routes and predictor state are available.
        if (const auto workspace = std::exchange(verification_workspace_, std::nullopt))
            weights_.restore_graph_residency(device_, *workspace);
        else
            weights_.schedule_route_admission(device_);
        if (trace) {
            const auto ms = [](auto a, auto b) { return std::chrono::duration<double, std::milli>(b - a).count(); };
            std::fprintf(stderr,
                         "runtime_batch_mtp_commit_profile requests=%zu routes_ms=%.6f context_ms=%.6f "
                         "predictor_ms=%.6f residency_ms=%.6f\n",
                         committed_rows, ms(commit_started, routes_finished), ms(routes_finished, context_finished),
                         ms(context_finished, predictor_finished), ms(predictor_finished, CommitClock::now()));
        }
    }
    void commit_predictor(const std::shared_ptr<Request>& request, bool context_committed = false) {
        const auto started = mtp::DepthPolicy::Clock::now();
        const auto accepted = request->accepted;
        auto* target = request->state->target();
        if (request->speculative) {
            auto& state = predictor(request);
            const bool blockwise = mtp_->blockwise_drafting();
            request->predictor_history_and_anchor = {};
            Tensor retained_raw;
            if (!blockwise) {
                if (!request->drafts.empty() && !request->history_draft) {
                    const bool replay_anchor =
                        !accepted && config_.cuda_graph && mtp_->predictor_history_merge_limit() > 1;
                    mtp_->trim_cache_to(state, request->predictor_base + (replay_anchor ? 0 : 1));
                    if (replay_anchor) {
                        // Replaying the committed anchor keeps the next combined
                        // history/draft width stable after a rejected proposal.
                        request->predictor_history.push_back(request->raw);
                        request->predictor_history_ids.push_back(request->predictor_token);
                    }
                    if (accepted) {
                        std::vector<std::int64_t> ids(request->drafts.begin(), request->drafts.begin() + accepted);
                        if (config_.cuda_graph && mtp_->predictor_history_merge_limit()) {
                            // History and the next anchor share one owned copy;
                            // neither may alias the next target graph replay.
                            retained_raw = ops::clone(ops::slice(request->verified.raw, 1, 0, accepted + 1));
                            request->predictor_history.push_back(ops::slice(retained_raw, 1, 0, accepted));
                            request->predictor_history_ids.insert(request->predictor_history_ids.end(), ids.begin(),
                                                                  ids.end());
                            request->predictor_history_and_anchor = retained_raw;
                        } else
                            prime(request, ops::slice(request->verified.raw, 1, 0, accepted), ids_for(std::move(ids)));
                    }
                } else {
                    request->predictor_history.push_back(std::move(request->raw));
                    request->predictor_history_ids.push_back(request->predictor_token);
                    // No predictor step ran for this window. Queue the accepted
                    // rows only, paired with their preceding target states.
                    if (accepted) {
                        request->predictor_history.push_back(
                            ops::clone(ops::slice(request->verified.raw, 1, 0, accepted)));
                        request->predictor_history_ids.insert(request->predictor_history_ids.end(),
                                                              request->drafts.begin(),
                                                              request->drafts.begin() + accepted);
                    }
                    const bool parked = mtp_cohort_ ? mtp_cohort_->remaining() != 0 : request->depth->parked();
                    const auto limit = parked ? mtp_->predictor_parked_history_flush_threshold()
                                              : mtp_->predictor_history_flush_threshold();
                    if (request->predictor_history_ids.size() >= limit)
                        flush_predictor_history(request);
                }
            }
            request->raw = retained_raw ? ops::slice(retained_raw, 1, accepted, accepted + 1)
                                        : ops::clone(ops::slice(request->verified.raw, 1, accepted, accepted + 1));
            executor_.submit(std::span<const Tensor>{&request->raw, 1});
            if (blockwise && !context_committed)
                keep_block_context(request, ops::slice(request->verified.raw, 1, 0, accepted + 1));
            const auto pending = static_cast<std::int64_t>(request->predictor_history_ids.size());
            if (!mtp_->session_boundary(target->position(), state.position() + pending))
                throw std::logic_error("batch MTP committed predictor boundary mismatch");
            const auto finished = mtp::DepthPolicy::Clock::now();
            const int depth = draft_depth(*request);
            const bool time_sample = !request->verified.initialized && !request->draft_initialized;
            auto& stats = request->mtp_stats;
            if (!mtp_cohort_ && !request->tree) {
                const auto parks = request->depth->parks();
                const auto reentries = request->depth->reentries();
                if (depth)
                    request->depth->observe_window(depth, accepted, request->started, finished, time_sample);
                else
                    request->depth->observe_plain_window(request->started, finished, time_sample);
                stats.park_count += request->depth->parks() - parks;
                stats.reentry_probes += request->depth->reentries() - reentries;
            }
            ++stats.cycles;
            stats.drafted_tokens += request->tree ? request->tree->tokens.size() - 1 : depth;
            stats.accepted_tokens += accepted;
            ++stats.depth_cycles.at(depth);
            for (int i = 0; i < depth; ++i)
                ++stats.position_drafted.at(i);
            for (std::size_t i = 0; i < accepted; ++i)
                ++stats.position_accepted.at(i);
            if (!depth)
                ++stats.standard_tokens;
            stats.selected_depth = (request->tree || request->confidence_window) ? depth
                                   : mtp_cohort_ ? std::min(mtp_cohort_->depth(), request->depth->maximum_depth())
                                                 : request->depth->depth();
            stats.rollback_ms += std::chrono::duration<double, std::milli>(finished - started).count();
            for (int i = 0; i <= request->depth->maximum_depth(); ++i)
                if (auto cost = mtp_cohort_ ? mtp_cohort_->cost(i) : request->depth->measured_cycle_ms(i))
                    stats.measured_depth_ms.at(i) = *cost;
        }
        request->verified = {};
        request->clear_draft();
        request->tree.reset();
        request->accepted_path.clear();
        request->tree_depth = 0;
        request->candidates.clear();
    }
    void checkpoint_prefill(const std::shared_ptr<Request>& request) {
        const auto position = static_cast<std::size_t>(request->state->position());
        if (position == request->prefix || position == request->cache_plan.system_prefix_tokens)
            checkpoint(request);
    }
    void checkpoint(const std::shared_ptr<Request>& request) {
        if (!request->caching || !request->state || !sessions_.snapshot_enabled() ||
            request->state->position() == static_cast<std::int64_t>(request->checkpoint))
            return;
        if (request->speculative)
            flush_predictor_history(request);
        const auto saved = save_session(*request->state->target(), sessions_, request->cache_plan.session_id,
                                        request->history, {}, request->speculative ? mtp_ : nullptr, request->raw);
        if (saved)
            request->checkpoint = saved;
    }
    std::size_t primary_growth_bytes(const models::BatchGrowth& growth, std::size_t workspace) const {
        for (const auto& [device, bytes] : growth)
            if (device == device_)
                workspace = prefill_budget_add(workspace, bytes);
        return workspace;
    }
    Budget::BatchWorkspace admit_prefill(std::int64_t tokens, models::BatchGrowth growth,
                                         PrefillWorkspaceBytes workspace) {
        workspace.ordinary = primary_growth_bytes(growth, workspace.ordinary);
        std::erase_if(growth, [&](const auto& item) { return item.first == device_; });
        reserve(growth, std::size_t(64) << 20);
        Budget::BatchWorkspace admission;
        budget_->batch(
            device_, batch_->prefill_row_bytes(), {0, tokens}, [workspace](std::int64_t) { return workspace; },
            batch_->supports_prefill_workspace_loan(), &admission);
        return admission;
    }
    Budget::BatchWorkspace plan_prefill_workspace(std::unique_ptr<weights::Loan>& loan, std::int64_t tokens,
                                                  const models::BatchGrowth& growth, PrefillWorkspaceBytes workspace) {
        loan = std::move(prefill_workspace_);
        if (loan && loan->resume()) {
            try {
                const auto admission = admit_prefill(tokens, growth, workspace);
                if (!admission.borrow)
                    return admission;
            } catch (const InferenceInputError& error) {
                if (error.code != InferenceInputErrorCode::ContextLength)
                    throw;
            }
        }
        if (loan) {
            loan->finish();
            loan.reset();
        }
        return admit_prefill(tokens, growth, workspace);
    }
    std::unique_ptr<weights::Loan> open_prefill_workspace(const Budget::BatchWorkspace& admission) {
        if (!admission.borrow)
            return {};
        auto loan = std::make_unique<weights::Loan>(weights_);
        budget_->open_batch_workspace(device_, admission, *loan);
        return loan;
    }
    void return_prefill_workspace(std::unique_ptr<weights::Loan> loan, const weights::Cache::Routes& routes) {
        if (!loan)
            return;
        if (retain_prefill_workspace_) {
            loan->suspend();
            prefill_workspace_ = std::move(loan);
        } else
            routes.finish_loan(*loan);
    }
    void finish_prefill_workspace() {
        if (auto loan = std::move(prefill_workspace_))
            loan->finish();
    }
    void reserve(const models::BatchGrowth& values, std::size_t margin, bool primary = false) {
        reserve_batch(*budget_, device_, values, margin, primary);
    }
    std::vector<models::Decoded> run_prefill(std::vector<models::BatchState*> states, std::vector<Tensor> ids,
                                             std::span<const models::VerificationRow> verification = {},
                                             weights::Loan* loan = nullptr,
                                             std::optional<std::size_t>* deferred_workspace = nullptr,
                                             const std::function<bool()>& cancelled = {}) {
#if TYLOINFER_HAS_CUDA
        const cuda::options::VerificationFfnScope ffn(device_.is_cuda() && config_.cuda_graph &&
                                                      !verification.empty() && weights_.has_full_routed_residency());
#endif
        return tyloi::engine::prefill_batch(*batch_, executor_, weights_, *budget_, device_, std::move(states),
                                            std::move(ids), verification, loan, deferred_workspace, cancelled);
    }
    std::unique_ptr<models::Batch::Plan> plan_graph(const std::vector<models::BatchRow>& rows, bool greedy) {
        return plan_batch(*batch_, executor_, weights_, *budget_, device_, rows, greedy);
    }
    void initialize(const std::shared_ptr<Request>& request, PrefillChunk chunk, bool preparing = false) {
        if (!request->state) {
            if (chunk.offset != 0)
                throw std::runtime_error("batch lost request state");
            std::erase_if(requests_, [](const auto& weak) { return weak.expired(); });
            const bool active = std::any_of(requests_.begin(), requests_.end(), [](const auto& weak) {
                const auto row = weak.lock();
                return row && row->state;
            });
            if (!active) {
                weights_.retire_decode();
                executor_.reclaim(device_);
            }
            requests_.push_back(request);
            request->speculative = needs_mtp(request->sampling) && supports_mtp();
            if (idle_state_) {
                request->state = std::move(idle_state_);
                auto* target = request->state->target();
                const bool caching = preparing && supports_sessions() && target &&
                                     target->supports_text_session_state() &&
                                     request->cache_plan.stable_prefix_tokens > 0 &&
                                     (!request->cache_plan.session_id.empty() || sessions_.persistent_prefix_enabled());
                if (caching) {
                    auto restored = take_live_session(*target, sessions_, request->cache_plan.session_id,
                                                      request->prompt, request->cache_plan.stable_prefix_tokens, {},
                                                      request->speculative ? mtp_ : nullptr);
                    request->live_prefix_tokens = restored.tokens;
                    request->raw = std::move(restored.mtp_last_target_hidden);
                } else if (target)
                    target->live_session.reset();
                if (!request->live_prefix_tokens)
                    request->state->reset_for_next_request();
            } else {
                std::unique_ptr<models::BatchState> state;
                const bool reused = !prepared_states_.empty();
                if (!reused)
                    state = batch_->make_state(static_cast<std::int64_t>(request->prompt.size()));
                else {
                    state = std::move(prepared_states_.back());
                    prepared_states_.pop_back();
                }
                budget_->reserve(state->initial_growth_bytes(), true);
                request->state = std::move(state);
                if (!reused)
                    request->state->initialize();
            }
            if (request->speculative) {
                auto* target = request->state->target();
                if (!target)
                    throw std::logic_error("batch predictor requires an independent target state");
                if (!target->predictor || !target->predictor->belongs_to(*mtp_))
                    target->predictor = target->make_predictor(*mtp_);
                if (!request->live_prefix_tokens) {
                    budget_->reserve(mtp_->reset_growth(*target->predictor, 1));
                    mtp_->reset_for_request(*target->predictor, 1);
                }
                const bool compact = mtp::compact_sampling(request->sampling, device_);
                const bool greedy = request->sampling.temperature <= 0 || request->sampling.top_k == 1;
                const auto max_depth =
                    mtp_->blockwise_drafting() ? mtp::kMaximumBlockwiseDraftDepth : mtp::kMaximumDraftDepth;
                const int maximum = std::min(
                    mtp_->maximum_draft_depth(),
                    !greedy && !compact ? 1 : std::clamp<int>(request->sampling.mtp_max_draft_tokens, 1, max_depth));
                request->depth = mtp::make_depth_policy(*mtp_, maximum, request->policy,
                                                        mtp::depth_cost(model_.info(), weights_, config_.cuda_graph));
                request->mtp_stats.available = request->mtp_stats.used = true;
            } else if (auto* target = request->state->target()) {
                target->predictor.reset();
            }
            request->ids = ops::reshape(ops::tensor(request->prompt, device_), {1, -1});
            request->sampler.emplace(request->sampling, device_);
            if (request->sampler->has_penalties()) {
                request->counts = ops::zeros({vocab_size()}, TensorOptions().device(device_).dtype(kInt32));
                ops::add_token_counts(request->counts, request->ids);
            }
        }
        if (!(preparing && request->live_prefix_tokens) && request->state->position() != chunk.offset)
            throw std::runtime_error("batch prefill position mismatch");
    }
    Sample finish(const std::shared_ptr<Request>& request, Tensor next) {
        if (!next)
            return {};
        const auto token = ops::item(next);
        double ms = request->packed_ms;
        for (const auto& timer : request->timers)
            ms += timer->elapsed_ms();
        request->timers.clear();
        request->ids = {};
        request->packed_ms = 0;
        return {std::move(next), token, {request->prompt.size(), ms, 0.0, ms}};
    }
    models::CausalModel& model_;
    std::unique_ptr<models::BatchState> idle_state_;
    std::vector<std::unique_ptr<models::BatchState>> prepared_states_;
    bool states_prepared_ = false;
    std::unique_ptr<models::Batch> batch_;
    models::BatchState* paused_graph_ = nullptr;
    Executor& executor_;
    weights::Cache& weights_;
    Budget* budget_;
    state::Sessions& sessions_;
    ContinuousBatchConfig config_;
    Device device_;
    bool packed_;
    BatchPlanCache decode_plan_;
    bool decode_residency_dirty_ = false;
    bool retain_prefill_workspace_ = false;
    std::unique_ptr<weights::Loan> prefill_workspace_;
    std::int64_t packed_tokens_;
    models::ForwardOptions forward_;
    models::Mtp* mtp_;
    Executor* predictor_execution_;
    std::unique_ptr<models::MtpTreePolicy> tree_budget_;
    bool tree_round_ = false, tree_adaptive_ = false, tree_calibrated_ = false, tree_price_wide_ = false;
    std::int64_t tree_batches_ = 0, tree_branch_rows_ = 0, linear_tree_batches_ = 0;
    std::optional<mtp::CohortPolicy> mtp_cohort_;
    mtp::DepthPolicy::Clock::time_point cohort_started_;
    int cohort_depth_ = 0;
    std::optional<std::size_t> verification_workspace_;
    std::uint64_t decode_epoch_ = 0;
    std::unique_ptr<weights::Cache::Routes> routes_;
    std::vector<std::uint8_t> route_keep_;
    std::size_t unresolved_ = 0;
    std::vector<std::shared_ptr<Request>> committed_;
    std::vector<std::weak_ptr<Request>> requests_;
#if TYLOINFER_HAS_CUDA
    Tensor sample_random_host_, sample_random_device_, sample_ids_host_;
#endif
    std::int64_t decode_batches_ = 0, decode_tokens_ = 0, greedy_batches_ = 0;
    std::int64_t packed_batches_ = 0, packed_requests_ = 0, packed_rows_ = 0;
    std::int64_t mtp_batches_ = 0, mtp_plain_batches_ = 0, draft_batches_ = 0, draft_rows_ = 0;
    std::int64_t mtp_released_workspaces_ = 0;
    std::uint64_t live_continuations_ = 0;
};
} // namespace

std::unique_ptr<Batch> make_batch(models::CausalModel& model, Executor& executor, weights::Cache& weights,
                                  Budget& budget, state::Sessions& sessions, const Config& config,
                                  const models::ForwardOptions& forward, Executor* predictor_execution) {
    const auto& settings = config.continuous_batch;
    auto scope = executor.enter();
    auto batch = model.make_batch({settings.max_sequences, settings.paged_kv, settings.preallocate,
                                   settings.cpu_offload, settings.cached_slots, settings.cuda_graph, settings.greedy,
                                   settings.cuda_graph_minimum_tokens, forward});
    if (!batch)
        return {};
    try {
        reserve_batch(budget, config.device, batch->initial_growth_bytes(), std::size_t(64) << 20);
        batch->initialize();
        weights.finish_exchange();
        executor.drain();
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            weights.finish_exchange();
        } catch (...) {
        }
        try {
            executor.drain();
        } catch (...) {
        }
        batch.reset();
        std::rethrow_exception(failure);
    }
    return std::make_unique<ContinuousBatch<Ops>>(
        config.generation.prefill_chunk_size, config.continuous_batch.prefill_token_budget, model, std::move(batch),
        executor, weights, budget, sessions, config.continuous_batch, config.device,
        config.continuous_batch.packed_prefill, config.continuous_batch.packed_tokens, forward, predictor_execution);
}
} // namespace tyloi::engine
