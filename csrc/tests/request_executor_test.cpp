#include "engine/config.h"
#include "engine/load.h"
#include "engine/generation/step.h"
#include "engine/generation/mtp/policy.h"
#include "engine/requests/policy.h"
#include "engine/scheduler/request.h"

#include <algorithm>
#include <atomic>
#include <cassert>
#include <chrono>
#include <cstdlib>
#include <iterator>
#include <stdexcept>
#include <thread>

namespace {
using namespace tyloi::engine;
using namespace std::chrono_literals;

template <class F> void rejects(F run) {
    bool rejected = false;
    try {
        run();
    } catch (const std::exception&) {
        rejected = true;
    }
    assert(rejected);
}

EngineRequest request(std::string id, std::string session = {}) {
    EngineRequest result;
    result.id = std::move(id);
    result.token_ids = {1, 2, 3, 4, 5};
    result.input.sampling.max_tokens = 2;
    result.input.cache_plan.session_id = std::move(session);
    return result;
}

class TestEngine final : public ScheduledEngine {
  public:
    explicit TestEngine(int context) : context_(context) { start(); }
    ~TestEngine() override { shutdown(); }

    void reload_on_worker() {
        reloader_ = std::jthread([this] {
            while (auto job = next_reload()) {
                assert(live_ == 0);
                if (job->context == 40) {
                    job->reply.set_exception(std::make_exception_ptr(std::runtime_error("test reload failed")));
                    continue;
                }
                context_ = int(job->context);
                ready_ = true;
                job->reply.set_value();
            }
        });
        enable_reload();
    }

    int released() const { return released_; }
    int live() const { return live_; }
    bool paused() const { return paused_; }
    void allow_pause(bool allowed) { pausable_ = allowed; }

  protected:
    EngineInfo describe() const override {
        EngineInfo info;
        info.max_requests = 2;
        info.max_context = context_;
        info.vocab_size = 32;
        info.reload = true;
        return info;
    }
    bool ready() const override { return ready_; }
    bool can_batch(const EngineRequest&) const override { return true; }
    std::unique_ptr<tyloi::Executor::Scope> enter() override { return {}; }
    void execute(const std::vector<RequestId>&) override { ++executions_; }
    void unload_model() override {
        assert(live_ == 0);
        ready_ = false;
    }

    void prepare_request(Request& item, bool batched) override {
        tyloi::engine::prepare_request(item, nullptr, describe(), batched, false);
    }

    Generation generate(const RequestId& id, Request& item) override {
        auto& output = *item.output;
        ++live_;
        ExecutionCleanup cleanup{output.cleanup_failure, [&] {
                                     --live_;
                                     ++released_;
                                     if (id == "wait-cleanup-error")
                                         throw std::runtime_error("test cleanup failed");
                                 }};
        if (id == "invalid")
            throw InferenceInputError(InferenceInputErrorCode::Invalid, "test invalid input");
        if (id == "invalid-logits")
            throw mtp::InvalidLogits("invalid target");
        if (id == "backend-error")
            throw std::runtime_error("test backend failed");
        if (id == "long-prefill") {
            const auto deadline = Clock::now() + 3s;
            while (Clock::now() < deadline) {
                if (output.prefill_cancelled())
                    co_return;
                std::this_thread::sleep_for(1ms);
            }
            throw std::runtime_error("cancellation did not reach the active prefill");
        }
        const bool first_delta_ready = id == "ready-first-delta";
        const auto prefill_execution = executions_;
        co_yield PrefillProgress{{item.input.prompt.size(), 2.0, 0.0, 2.0}, false, first_delta_ready};
        if (first_delta_ready) {
            assert(executions_ == prefill_execution && output.metrics.saw_prefill);
        }
        if (id.starts_with("wait")) {
            while (!output.stopped())
                co_yield StepState::waiting;
        } else {
            while (!output.stopped()) {
                std::vector<std::int64_t> tokens{10 + output.result.completion_tokens};
                co_yield output.append(tokens);
            }
        }
        cleanup.finish();
    }

    void retire_request(Request& item) noexcept override { item.generation = {}; }
    void pause_execution() override { paused_ = true; }
    bool can_pause_execution() const override { return pausable_; }
    void resume_execution() override { paused_ = false; }

    ControlResult control_command(ControlRequest command) override {
        if (std::holds_alternative<GetMetrics>(command))
            return Metrics{{"released", double(released_)}};
        throw std::invalid_argument("unsupported test control");
    }
    SessionResult session_command(const SessionCommand& command) override {
        if (command.kind == SessionCommand::Kind::clear)
            return {std::exchange(sessions_, 0), {}};
        if (command.kind == SessionCommand::Kind::metrics)
            return {0, {{"sessions", double(sessions_)}}};
        throw std::invalid_argument("unsupported test cache operation");
    }

  private:
    std::atomic<int> context_;
    std::atomic<bool> ready_{true};
    std::atomic<int> live_{0}, released_{0};
    std::atomic<bool> paused_{false};
    std::atomic<bool> pausable_{true};
    std::uint64_t executions_ = 0;
    std::uint64_t sessions_ = 3;
    std::jthread reloader_;
};

std::vector<EngineEvent> finish(const std::shared_ptr<Output>& box) {
    std::vector<EngineEvent> result;
    const auto deadline = Clock::now() + 5s;
    while (!box->done() && Clock::now() < deadline) {
        auto events = box->wait_for(250ms);
        result.insert(result.end(), std::make_move_iterator(events.begin()), std::make_move_iterator(events.end()));
    }
    assert(box->done());
    assert(std::count_if(result.begin(), result.end(), [](const auto& event) { return terminal(event.data); }) == 1);
    assert(terminal(result.back().data));
    return result;
}

void wait_prefill(const std::shared_ptr<Output>& box) {
    const auto events = box->wait_for(5s);
    assert(events.size() == 1 && std::holds_alternative<PrefillProgress>(events.front().data));
}

void check_engine_lifecycle() {
    TestEngine first(32), second(64);
    assert(first.info().max_context == 32 && second.info().max_context == 64);
    assert(first.session({SessionCommand::Kind::clear}).count == 3);
    assert(first.session({SessionCommand::Kind::metrics}).metrics == Metrics({{"sessions", 0}}));
    rejects([&] { first.control(CountTokens{"prompt"}); });

    const auto invalid = finish(first.submit(request("invalid")));
    assert(std::get<Failed>(invalid.back().data).code == "invalid_request");
    assert(first.status().healthy && first.released() == 1);

    const auto normal = finish(first.submit(request("ready-first-delta")));
    assert(normal.size() >= 3 && std::holds_alternative<PrefillProgress>(normal.front().data));
    assert(std::get<OutputDelta>(normal[1].data).token_ids == std::vector<std::int64_t>{10});
    const auto& result = std::get<Completed>(normal.back().data);
    assert((result.finish_reason == "length" && result.usage.completion_tokens == 2 &&
            result.metrics.prefill_tokens == 5));
    assert(first.released() == 2 && first.live() == 0);

    rejects([&] { first.reload(48); });

    auto a = first.submit(request("wait-a", "session-a"));
    auto b = first.submit(request("wait-b", "session-b"));
    wait_prefill(a);
    wait_prefill(b);
    assert(first.status().available == 0 && first.live() == 2);
    rejects([&] { first.submit(request("wait-a")); });
    rejects([&] { first.submit(request("same-session", "session-b")); });
    rejects([&] { first.session({SessionCommand::Kind::clear}); });

    assert(first.cancel_session("session-a"));
    const auto cancelled = finish(a);
    assert(std::holds_alternative<Cancelled>(cancelled.back().data));
    assert(first.released() == 3 && first.live() == 1);
    assert(first.status().available == 1);

    first.reload_on_worker();
    assert(first.reload(48) == 48 && first.info().max_context == 48 && first.status().healthy);
    assert(std::holds_alternative<Cancelled>(finish(b).back().data));
    assert(first.released() == 4 && first.live() == 0 && second.info().max_context == 64);

    const auto bad_row = finish(second.submit(request("invalid-logits")));
    assert(std::get<Failed>(bad_row.back().data).code == "backend_failure");
    assert(second.status().healthy && second.live() == 0);
    assert(std::holds_alternative<Completed>(finish(second.submit(request("after-invalid-logits"))).back().data));

    const auto failed = finish(first.submit(request("backend-error")));
    assert(std::get<Failed>(failed.back().data).code == "backend_failure" && !first.status().healthy);
    rejects([&] { first.reload(40); });
    assert(!first.status().healthy && first.reload(36) == 36 && first.status().healthy);

    auto pending = first.submit(request("wait-shutdown"));
    wait_prefill(pending);
    first.shutdown();
    first.shutdown();
    assert(std::holds_alternative<Cancelled>(finish(pending).back().data));
    assert(first.live() == 0 && first.released() == 6 && second.status().healthy);
}

void check_prefill_cancellation() {
    TestEngine engine(32);
    for (int mode = 0; mode < 3; ++mode) {
        auto box = engine.submit(request("long-prefill", "session"));
        const auto deadline = Clock::now() + 2s;
        while (!engine.live() && Clock::now() < deadline)
            std::this_thread::sleep_for(1ms);
        assert(engine.live() == 1);
        if (mode == 0)
            engine.cancel_async("long-prefill");
        if (mode == 1) {
            const auto cancelled = engine.cancel_session("session");
            assert(cancelled);
        }
        if (mode == 2) {
            const auto cancelled = engine.cancel("long-prefill");
            assert(cancelled);
        }
        const auto end = finish(box);
        assert(end.size() == 2 && std::holds_alternative<Cancelled>(end.back().data));
        assert(engine.live() == 0 && engine.status().healthy);
        const auto next = finish(engine.submit(request("resume", "session")));
        assert(std::holds_alternative<Completed>(next.back().data));
    }
}

void check_cleanup_failure() {
    TestEngine engine(32);
    auto box = engine.submit(request("wait-cleanup-error"));
    wait_prefill(box);
    assert(engine.cancel("wait-cleanup-error"));
    const auto failed = finish(box);
    assert(std::get<Failed>(failed.back().data).message == "test cleanup failed");
    assert(!engine.status().healthy && engine.live() == 0 && engine.released() == 1);
    rejects([&] { engine.submit(request("after-cleanup-error")); });
}

void check_cooperative_execution() {
    using Group = ExecutionGroup;
    auto group = std::make_shared<Group>();
    TestEngine primary(64), background(32), urgent(32);
    primary.coordinate(group, Group::Role::primary);
    background.coordinate(group, Group::Role::auxiliary, Group::Priority::primary);
    urgent.coordinate(group, Group::Role::auxiliary, Group::Priority::auxiliary);
    auto main = primary.submit(request("wait-main"));
    wait_prefill(main);
    auto queued = background.submit(request("background"));
    assert(queued->wait_for(25ms).empty());
    assert(primary.live() == 1 && primary.released() == 0);

    primary.allow_pause(false);
    auto decision = urgent.submit(request("wait-decision"));
    assert(decision->wait_for(25ms).empty());
    assert(!primary.paused());
    primary.allow_pause(true);
    wait_prefill(decision);
    assert(primary.paused() && primary.live() == 1 && primary.released() == 0);
    assert(!primary.status().healthy == false);
    auto metrics = std::async(std::launch::async, [&] { return primary.control(GetMetrics{}); });
    assert(metrics.wait_for(25ms) == std::future_status::timeout);
    assert(primary.cancel("wait-main"));
    assert(main->wait_for(25ms).empty());
    assert(urgent.cancel("wait-decision"));
    assert(std::holds_alternative<Cancelled>(finish(decision).back().data));
    assert(std::holds_alternative<Cancelled>(finish(main).back().data));
    assert(metrics.wait_for(5s) == std::future_status::ready);
    (void)metrics.get();
    assert(std::holds_alternative<Completed>(finish(queued).back().data));
    assert(primary.released() == 1 && primary.live() == 0);
    assert(std::holds_alternative<Completed>(finish(primary.submit(request("resumed"))).back().data));

    auto second = primary.submit(request("wait-after-error"));
    wait_prefill(second);
    assert(std::holds_alternative<Failed>(finish(urgent.submit(request("backend-error"))).back().data));
    assert(primary.cancel("wait-after-error"));
    assert(std::holds_alternative<Cancelled>(finish(second).back().data));
    assert(primary.status().healthy);
}

struct Environment {
    const char* name;
    std::optional<std::string> previous;
    Environment(const char* name, const char* value) : name(name) {
        if (const char* old = std::getenv(name))
            previous = old;
        set(value);
    }
    void set(const char* value) {
#ifdef _WIN32
        _putenv_s(name, value ? value : "");
#else
        if (value)
            setenv(name, value, 1);
        else
            unsetenv(name);
#endif
    }
    ~Environment() { set(previous ? previous->c_str() : nullptr); }
};

static void check_runtime_config() {
    Environment sessions("TYLOINFER_RUNTIME_MAX_KV_SESSIONS", "3");
    Environment block("TYLOINFER_RUNTIME_PREFIX_CACHE_BLOCK_TOKENS", "512");
    Environment directory("TYLOINFER_RUNTIME_PREFIX_CACHE_DIR", "cache-example");
    Environment budget("TYLOINFER_CONTINUOUS_BATCH_PREFILL_TOKEN_BUDGET", "7");
    auto config = resolve_config(16);
    assert(config.continuous_batch.max_sequences == default_concurrent_requests);
    EngineOptions options;
    options.device = tyloi::Device(tyloi::kCUDA);
    assert(resolve_config(options).continuous_batch.max_sequences == default_concurrent_requests);
    options.continuous_batching = 1;
    assert(resolve_config(options).continuous_batch.max_sequences == 1);
    options.continuous_batching = 0;
    assert(resolve_config(options).continuous_batch.max_sequences == 0);
    options.continuous_batching = -2;
    rejects([&] { resolve_config(options); });
    options.continuous_batching = -1;
    options.device = tyloi::Device(tyloi::kCPU);
    assert(resolve_config(options).continuous_batch.max_sequences == 0);
    assert(config.generation.prefill_chunk_size == 16);
    assert(config.session_cache.snapshots.max_sessions == 3);
    assert(config.prefix_cache.block_tokens == 512 && config.prefix_cache.directory == "cache-example");
    directory.set(nullptr);
#ifdef _WIN32
    Environment home("USERPROFILE", "test-home");
#else
    Environment home("HOME", "test-home");
#endif
    assert(resolve_config(16).prefix_cache.directory == std::filesystem::path("test-home") / ".tyloinfer" / "cache");
    auto batch = resolve_batch_config(2, 16);
    assert(batch.max_sequences == 2 && batch.prefill_token_budget == 7);
    assert(resolve_batch_config(0, 16).max_sequences == 0);
    assert(resolve_batch_config(32, 16).max_sequences == 32);
    rejects([] { resolve_batch_config(33, 16); });
    assert(resolve_config(0).prefill_chunk_auto);
    rejects([] { resolve_config(-1); });
    rejects([] { resolve_batch_config(-1, 16); });
    for (const char* bad : {"-1", "12x", "18446744073709551616"}) {
        sessions.set(bad);
        rejects([] { resolve_config(16); });
    }
    sessions.set("3");
    for (const char* bad : {"0", "65537"}) {
        block.set(bad);
        rejects([] { resolve_config(16); });
    }
    budget.set("0");
    rejects([] { resolve_batch_config(2, 16); });
    budget.set(nullptr);
    assert(resolve_batch_config(2, 16).prefill_token_budget == 16);
    Environment packed("TYLOINFER_BATCH_PACKED_PREFILL_TOKEN_BUDGET", nullptr);
    assert(resolve_batch_config(3, 2048).packed_tokens == 2048);
    packed.set("256");
    assert(resolve_batch_config(3, 2048).packed_tokens == 256);
    assert(resolve_batch_config(3, 128).packed_tokens == 128);
    packed.set("0");
    rejects([] { resolve_batch_config(3, 2048); });
    Environment enabled("TYLOINFER_RUNTIME_TRACE_SESSION_CACHE", "false");
    rejects([] { environment_enabled("TYLOINFER_RUNTIME_TRACE_SESSION_CACHE"); });
}

void check_draft_eligibility() {
    const auto tokens = request("draft-limit").token_ids;
    MfqSamplingParams sampling;
    for (int limit : {0, 1, 2, 7}) {
        sampling.max_tokens = limit;
        sampling.enable_mtp = true;
        assert(needs_mtp(sampling) == (limit > 1));
        sampling.enable_mtp = false;
        assert(!needs_mtp(sampling));
    }
    // A long prompt can leave only the prefill token even with a larger request budget.
    sampling.enable_mtp = true;
    sampling.max_tokens = plan_generation(tokens, 32, 6, 8).generation_tokens;
    assert(sampling.max_tokens == 1 && !needs_mtp(sampling));
}

void check_prefix_boundary() {
    const auto tokens = request("plan").token_ids;
    const auto plan = plan_generation(tokens, 32, 7, 8, 9);
    assert(plan.prompt_tokens == 5 && plan.generation_tokens == 2 && plan.stable_prefix_tokens == 5);
    const auto tail = next_prefill_chunk(5, 4, 2);
    assert(tail.offset == 4 && tail.count == 1 && tail.last);
    require_cached_prefix(4, 4);
    rejects([] { require_cached_prefix(4, 3); });
}
} // namespace

int main() {
    check_cooperative_execution();
    check_runtime_config();
    check_prefix_boundary();
    check_draft_eligibility();
    check_engine_lifecycle();
    check_prefill_cancellation();
    check_cleanup_failure();
}
