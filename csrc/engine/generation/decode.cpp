#include "engine/generation/decode.h"
#include "engine/models/causal_model.h"
#include "engine/memory/budget.h"
#include "engine/generation/prefill/budget.h"
#include "engine/requests/request.h"
#include "components/error.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <exception>
#include <cstdio>
#include <cstdlib>
#include <stdexcept>
#include <utility>

namespace tyloi::engine {
namespace {
using GraphTraceClock = std::chrono::steady_clock;
thread_local std::uint64_t graph_trace_job = 0;

bool trace_graph_phases() {
    const auto* value = std::getenv("TYLOINFER_TRACE_NATIVE_CUDA_GRAPH");
    return value && value[0] == '2';
}

const char* graph_phase_name(GraphPhase phase) {
    switch (phase) {
    case GraphPhase::admit:
        return "admit";
    case GraphPhase::snapshot:
        return "snapshot";
    case GraphPhase::prepare:
        return "prepare";
    case GraphPhase::ready:
        return "ready";
    case GraphPhase::before_discovery:
        return "before_discovery";
    case GraphPhase::before_validation:
        return "before_validation";
    case GraphPhase::before_recording:
        return "before_recording";
    case GraphPhase::installed:
        return "installed";
    case GraphPhase::warmup:
        return "warmup";
    case GraphPhase::target:
        return "target";
    case GraphPhase::settle:
        return "settle";
    }
    return "unknown";
}

struct GraphPhaseTrace {
    bool enabled = trace_graph_phases();
    GraphPhase phase;
    GraphTraceClock::time_point mark = enabled ? GraphTraceClock::now() : GraphTraceClock::time_point{};
    double join_ms = 0, budget_ms = 0;

    explicit GraphPhaseTrace(GraphPhase value) : phase(value) {}
    double elapsed() {
        const auto now = GraphTraceClock::now();
        const auto ms = std::chrono::duration<double, std::milli>(now - mark).count();
        mark = now;
        return ms;
    }
    void joined() {
        if (enabled)
            join_ms = elapsed();
    }
    void budgeted() {
        if (enabled)
            budget_ms = elapsed();
    }
    ~GraphPhaseTrace() {
        if (enabled)
            std::fprintf(stderr, "runtime_decode_phase job=%llu phase=%s join_ms=%.3f budget_ms=%.3f action_ms=%.3f\n",
                         static_cast<unsigned long long>(graph_trace_job), graph_phase_name(phase), join_ms, budget_ms,
                         elapsed());
    }
};

struct GraphJobTrace {
    bool enabled = trace_graph_phases();
    std::uint64_t previous = graph_trace_job;
    std::uint64_t id = 0;
    std::int64_t rows;
    explicit GraphJobTrace(std::int64_t count) : rows(count) {
        static std::atomic<std::uint64_t> sequence{0};
        if (enabled)
            graph_trace_job = id = sequence.fetch_add(1, std::memory_order_relaxed) + 1;
    }
    ~GraphJobTrace() { graph_trace_job = previous; }
    auto start() const { return enabled ? GraphTraceClock::now() : GraphTraceClock::time_point{}; }
    void report(const char* from, const char* to, GraphTraceClock::time_point started) const {
        if (!enabled)
            return;
        const auto ms = std::chrono::duration<double, std::milli>(GraphTraceClock::now() - started).count();
        std::fprintf(stderr, "runtime_decode_job job=%llu rows=%lld from=%s to=%s ms=%.3f\n",
                     static_cast<unsigned long long>(id), static_cast<long long>(rows), from, to, ms);
    }
};
} // namespace

models::DecodeOptions model_graph_policy(const models::Info& info, bool enabled) {
    models::DecodeOptions options;
    options.enabled = enabled && info.decode_graph;
    return options;
}

Capture::Capture(Executor& executor, weights::Cache& weights, Budget& budget, Device device,
                 std::optional<std::size_t> dense_replay_growth)
    : executor_(executor), weights_(weights), budget_(budget), device_(device),
      dense_replay_growth_(dense_replay_growth) {}
Capture::~Capture() = default;
void Capture::step(GraphRequest request, bool needs_routed_restore, std::optional<std::size_t>* deferred_workspace) {
    GraphPhaseTrace trace(request.phase);
    // Graph planning can inspect stable metadata during submission. Resource
    // changes must wait for the cache's new placement to be published.
    weights_.finish_route_admission();
    trace.joined();
    if (request.phase == GraphPhase::snapshot) {
        if (!request.prepared)
            throw std::invalid_argument("graph snapshot needs a placement result");
        *request.prepared = budget_.place_graph_snapshots(request.growth);
        trace.budgeted();
        return;
    }
    if (request.phase == GraphPhase::admit && request.prepared) {
        // A previously observed allocation shape is optional. The caller
        // can discover the current shape instead if it cannot reserve it.
        *request.prepared = false;
        try {
            budget_.reserve_graph(request.growth, request.measured, request.pinned_growth);
            *request.prepared = true;
        } catch (const ResourceExhausted&) {
        } catch (const InferenceInputError& error) {
            if (error.code != InferenceInputErrorCode::ContextLength)
                throw;
        }
        trace.budgeted();
        return;
    }
    if (request.phase != GraphPhase::installed)
        budget_.reserve_graph(request.growth, request.measured, request.pinned_growth);
    trace.budgeted();
    switch (request.phase) {
    case GraphPhase::admit:
    case GraphPhase::snapshot:
        break;
    case GraphPhase::prepare: {
        const bool prepared = executor_.prepare_routed_graph(device_);
        if (request.prepared)
            *request.prepared = prepared;
        break;
    }
    case GraphPhase::ready:
        weights_.retire_prefill();
        drain();
        break;
    case GraphPhase::before_discovery: {
        // Pending upload storage and discovery execution coexist. Reclaim
        // their combined demand before submitting the packet allocations.
        std::size_t pending = 0;
        for (const auto& [device, bytes] : request.growth)
            if (device == device_)
                pending = prefill_budget_add(pending, bytes);
        weights_.reserve_graph_residency(device_, 0, pending);
        break;
    }
    case GraphPhase::before_validation:
    case GraphPhase::before_recording:
        if (dense_replay_growth_ && !warmup_ && weights_.has_borrowed_dense()) {
            auto remaining = *dense_replay_growth_;
            for (const auto& [device, bytes] : request.growth)
                if (device == device_)
                    remaining = prefill_budget_add(remaining, bytes);
            if (request.phase == GraphPhase::before_validation) {
                const std::array devices{device_};
                const auto available = executor_.memory(devices).front().allocatable;
                if (prefill_budget_add(remaining, weights_.borrowed_dense_bytes(device_)) > available)
                    break;
            } else
                dense_replay_growth_.reset();
            drain();
            const std::array pending{std::pair{device_, remaining}};
            budget_.restore_dense(device_, pending);
        }
        break;
    case GraphPhase::installed: {
        if (warmup_)
            break;
        std::size_t remaining = 0;
        for (const auto& [device, bytes] : request.growth)
            if (device == device_)
                remaining = prefill_budget_add(remaining, bytes);
        if (deferred_workspace) {
            // Verification defers heat-driven refill until acceptance. Its
            // first replay still needs the installed Graph's execution room.
            weights_.reserve_graph_residency(device_, remaining);
            *deferred_workspace = std::max(deferred_workspace->value_or(0), remaining);
            break;
        }
        if (!weights_.restore_graph_residency(device_, remaining) && needs_routed_restore)
            weights_.prepare(weights::Cache::Stage::decode, device_, nullptr, remaining);
        break;
    }
    case GraphPhase::warmup:
        if (warmup_)
            throw std::logic_error("graph warmup already started");
        warmup_ = std::make_unique<weights::Cache::Warmup>(weights_, true);
        break;
    case GraphPhase::target:
        if (!warmup_)
            throw std::logic_error("graph warmup not started");
        drain();
        warmup_->release(device_, true);
        target_ = true;
        break;
    case GraphPhase::settle:
        if (!warmup_ || !target_)
            throw std::logic_error("graph warmup target not reached");
        drain();
        warmup_->release(device_, false);
        warmup_.reset();
        target_ = false;
        break;
    }
}
void Capture::finish() {
    if (warmup_) {
        drain();
        warmup_->release(device_, target_ ? false : true);
        warmup_.reset();
        target_ = false;
    }
}
void Capture::drain() {
    std::exception_ptr failure;
    try {
        weights_.drain();
    } catch (...) {
        failure = std::current_exception();
    }
    try {
        executor_.drain();
    } catch (...) {
        if (!failure)
            failure = std::current_exception();
    }
    if (failure)
        std::rethrow_exception(failure);
}

namespace {
std::optional<models::Decoded> run_decode(StepSequence<models::Decoded> job, models::State& state, Executor& executor,
                                          weights::Cache& weights, Budget& budget, Device device, bool require_result,
                                          std::optional<std::size_t> dense_replay_growth = std::nullopt,
                                          std::optional<std::size_t>* deferred_routed_restore = nullptr,
                                          std::int64_t rows = 0) {
    const weights::Cache::PinnedRecovery required_pinned(weights, device);
    GraphJobTrace trace(rows);
    Capture capture(executor, weights, budget, device, dense_replay_growth);
    auto work = executor.work();
    std::optional<models::Decoded> result;
    bool observed = false;
    const char* previous = "begin";
    try {
        for (;;) {
            StepResult<models::Decoded> step;
            const auto started = trace.start();
            {
                auto scope = work->enter();
                step = job.next();
            }
            const auto* event = step.graph ? graph_phase_name(step.graph->phase) : step.value ? "result" : "end";
            trace.report(previous, event, started);
            previous = event;
            if (step.workspace || step.layer || (step.graph && step.value) || (!step && (step.graph || step.value)))
                throw std::logic_error("invalid decode job event");
            if (!step)
                break;
            if (result)
                throw std::logic_error("decode job continued after its result");
            if (step.graph) {
                observed = true;
                capture.step(*step.graph, false, deferred_routed_restore);
            } else if (step.value) {
                observed = true;
                result = std::move(*step.value);
            }
        }
        if (observed && require_result && !result)
            throw std::logic_error("decode job ended without a result");
        const auto finishing = trace.start();
        if (result) {
            if (executor.requires_state_on_submit())
                executor.submit(state.storage());
            const std::array<Tensor, 5> outputs{result->hidden, result->raw, result->logits, result->compact,
                                                result->ids};
            executor.submit(outputs);
        }
        capture.finish();
        work->finish();
        job = {};
        trace.report("end", "finish", finishing);
        return result;
    } catch (...) {
        auto failure = std::current_exception();
        if (std::getenv("TYLOINFER_TRACE_NATIVE_CUDA_GRAPH")) {
            try {
                std::rethrow_exception(failure);
            } catch (const std::exception& error) {
                std::fprintf(stderr, "runtime_decode_failure before_cleanup=1 message=%s\n", error.what());
            } catch (...) {
            }
        }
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
} // namespace

std::optional<models::Decoded> decode(const models::CausalModel& model, models::State& state, Executor& executor,
                                      weights::Cache& weights, Budget& budget, const models::ForwardOptions& options,
                                      models::Input input, models::DecodeOptions decode_options,
                                      std::optional<std::size_t> dense_replay_growth,
                                      std::optional<std::size_t>* deferred_routed_restore) {
    const auto device = input.ids.device();
    const auto rows = input.ids.numel();
    auto* raw = input.raw_hidden;
    decode_options.replay_growth = dense_replay_growth.value_or(0);
    auto result = run_decode(model.decode(std::move(input), state, options, decode_options), state, executor, weights,
                             budget, device, true, dense_replay_growth, deferred_routed_restore, rows);
    if (raw && result && result->raw)
        *raw = result->raw;
    return result;
}
void warmup(const models::CausalModel& model, models::State& state, Executor& executor, weights::Cache& weights,
            Budget& budget, Device device, models::DecodeOptions options) {
    (void)run_decode(model.warmup(state, options), state, executor, weights, budget, device, false);
}

std::int64_t decode_bucket(std::int64_t planned_len, std::int64_t context_capacity) {
    const std::int64_t quantum = planned_len <= 4096 ? 512 : (planned_len <= 16384 ? 1024 : 2048);
    return std::min(((planned_len + quantum - 1) / quantum) * quantum, context_capacity);
}

Decode::Decode(std::int64_t capacity, Device target, std::unique_ptr<Executor::Graph> execution_graph)
    : device(target), graph(std::move(execution_graph)), generated_capacity(std::max<std::int64_t>(capacity, 2048)) {}
void Decode::ensure_storage(std::int64_t vocabulary) {
    const auto i64 = TensorOptions().dtype(kInt64).device(device);
    if (!static_input)
        static_input = ops::empty({1, 1}, i64);
    if (!static_pos)
        static_pos = ops::empty({1}, i64);
    if (!static_len)
        static_len = ops::empty({1}, i64);
    if (!static_step)
        static_step = ops::empty({1}, i64);
    if (!generated)
        generated = ops::empty({generated_capacity}, i64);
    if (!random)
        random = ops::empty({1}, TensorOptions().dtype(kFloat32).device(device));
    if (!counts)
        counts = ops::empty({vocabulary}, TensorOptions().dtype(kInt32).device(device));
}
void Decode::initialize_inputs(const Tensor& pending, std::int64_t position, Tensor& random_host) {
    ops::copy_into(static_input, ops::reshape(pending, {1, 1}));
    auto first_generated = ops::slice(generated, 0, 0, 1);
    ops::copy_into(first_generated, ops::reshape(pending, {1}));
    ops::fill(static_pos, position);
    ops::fill(static_len, position + 1);
    ops::fill(static_step, 1);
    ops::fill(random_host, 0.5);
    upload_random(random_host);
    graph->wait();
}
void Decode::upload_random(const Tensor& random_host) { ops::copy_into(random, random_host); }
void Decode::capture_next(Tensor next) {
    static_next = std::move(next);
    ops::decode_commit(static_next, generated, static_step, static_input, static_pos, static_len);
}
bool Decode::matches(std::int64_t planned, const MfqSamplingParams& sampling, bool greedy,
                     std::span<const Tensor> owners) const {
    return valid_ && planned_len == planned && greedy_ == greedy &&
           (greedy || (temperature_ == sampling.temperature && top_k_ == sampling.top_k && top_p_ == sampling.top_p)) &&
           presence_ == sampling.presence_penalty && frequency_ == sampling.frequency_penalty &&
           repetition_ == sampling.repetition_penalty && graph->matches(owners);
}
void Decode::set_key(std::int64_t planned, const MfqSamplingParams& sampling, bool greedy) {
    planned_len = planned;
    greedy_ = greedy;
    temperature_ = sampling.temperature;
    top_k_ = sampling.top_k;
    top_p_ = sampling.top_p;
    presence_ = sampling.presence_penalty;
    frequency_ = sampling.frequency_penalty;
    repetition_ = sampling.repetition_penalty;
    valid_ = true;
}
void Decode::invalidate() {
    if (graph)
        graph->invalidate();
    static_next = {};
    valid_ = false;
}
} // namespace tyloi::engine
