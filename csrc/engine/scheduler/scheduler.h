#pragma once

#include "engine/engine.h"
#include "request.h"

#include <condition_variable>
#include <deque>
#include <future>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <utility>

namespace tyloi::engine {

class Scheduler {
  public:
    struct Limits {
        std::size_t events = 64, bytes = 1024 * 1024;
        std::size_t requests = 64, input_bytes = 16 * 1024 * 1024, commands = 128;
        std::size_t pixel_bytes = 2ull << 30; // Match the prepared media tensor limit.
    };
    explicit Scheduler(ScheduledEngine& engine);
    Scheduler(ScheduledEngine& engine, Limits limits);
    ~Scheduler();
    std::shared_ptr<Output> submit(EngineRequest request) const;
    bool cancel_request(const std::string& id) const;
    void cancel_async(const std::string& id) const;
    bool cancel_session(const std::string& id) const;
    bool cancel_all() const;
    void shutdown();
    void coordinate(std::shared_ptr<ExecutionGroup>, ExecutionGroup::Role, ExecutionGroup::Priority);
    EngineInfo info() const;
    EngineStatus status() const;
    ScheduledEngine::Snapshot snapshot() const;
    ControlResult control(ControlRequest request) const;
    SessionResult session(SessionCommand command) const;
    std::int64_t reload(std::int64_t context) const;
    void enable_reload();
    std::optional<ScheduledEngine::Reload> next_reload();

  private:
    struct Submit {
        EngineRequest input;
        std::shared_ptr<Output> outbox;
        std::promise<void> reply;
        std::size_t input_bytes, pixel_bytes;
    };
    struct Cancel {
        std::string id;
        bool session = false, all = false;
        std::promise<bool> reply;
        bool observed = false;
        bool asynchronous = false;
        bool matches(const Request& request) const {
            return all || (session ? request.submitted.input.cache_plan.session_id : request.submitted.id) == id;
        }
    };
    struct Control {
        ControlRequest request;
        std::promise<ControlResult> reply;
    };
    struct Session {
        SessionCommand request;
        std::promise<SessionResult> reply;
    };
    struct Reload {
        std::int64_t context;
        std::promise<std::int64_t> reply;
    };
    struct Status {
        std::promise<EngineStatus> reply;
    };
    struct Coordinate {
        std::shared_ptr<ExecutionGroup> group;
        ExecutionGroup::Role role;
        ExecutionGroup::Priority priority;
        std::promise<void> reply;
    };
    using Command = std::variant<Submit, Cancel, Control, Session, Reload, Status, Coordinate>;
    void enqueue(Command command) const;
    void loop() noexcept;
    void publish(Request& request, EngineEvent event);
    void deliver(Request& request, EngineEvent event, std::size_t bytes);
    void flush(Request& request);
    void cancel(Request& request);
    void poll_cancellation(Request& request);
    bool has_active() const;
    EngineStatus execution_status() const;
    std::pair<bool, std::vector<EngineEvent>> advance(const std::vector<RequestId>& eligible);
    void retire_failed() noexcept;
    void refresh_snapshot(bool healthy, bool blocked, bool metrics);

    ScheduledEngine& engine_;
    Limits limits_;
    mutable std::mutex mutex_;
    std::shared_ptr<std::condition_variable> wake_ = std::make_shared<std::condition_variable>();
    std::condition_variable reload_wake_;
    std::optional<ScheduledEngine::Reload> reload_job_;
    mutable std::deque<Command> mailbox_;
    mutable std::size_t input_bytes_ = 0, pixel_bytes_ = 0, request_count_ = 0;
    EngineInfo info_;
    ScheduledEngine::Snapshot snapshot_;
    std::optional<RequestActivity> last_activity_;
    Clock::time_point expert_activity_at_{};
    mutable bool snapshot_requested_ = false;
    bool stopping_ = false;
    bool reload_enabled_ = false;
    bool healthy_ = true;
    std::exception_ptr shutdown_failure_;
    std::thread worker_;
    std::unordered_map<std::string, Request> requests_;
    std::deque<std::string> order_;
    std::unique_ptr<ExecutionGroup::Member> coordination_;
    bool owns_turn_ = false;
    friend class Engine;
};

} // namespace tyloi::engine
