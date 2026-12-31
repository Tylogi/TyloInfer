#pragma once
namespace tyloi {
class Residency;
}

#include "control.h"
#include "models/metadata.h"
#include "models/source/decision.h"
#include "scheduler/activity.h"
#include "scheduler/admission.h"
#include "requests/request.h"
#include "requests/result.h"
#include "engine/weights/moe/metrics.h"
#include "executor.h"
#include "generation/sequence.h"
#include "generation/batch/batch.h"
#include "generation/mtp/state.h"
#include "config.h"
#include "engine/budget.h"
#include "generation/decode.h"
#include "models/causal_model.h"
#include "scheduler/execution_group.h"

#include <chrono>
#include <condition_variable>
#include <cstddef>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <thread>
#include <utility>
#include <variant>
#include <vector>

namespace tyloi::models {
class CausalModel;
class State;
} // namespace tyloi::models
namespace tyloi {
class ModelSource;
}
namespace tyloi::weights {
class Memory;
} // namespace tyloi::weights
namespace tyloi::state {
class Sessions;
}

namespace tyloi::text {
class TextProcessor;
}

namespace tyloi::engine {

std::vector<std::string> optimization_packages();

class Scheduler;
class InferenceOutput;
struct Request;
struct EngineOptions;

class Output {
  public:
    std::vector<EngineEvent> wait();
    std::vector<EngineEvent> wait_for(std::chrono::milliseconds timeout);
    bool done() const;

  private:
    friend class Scheduler;
    mutable std::mutex mutex_;
    std::condition_variable ready_;
    std::deque<EngineEvent> events_;
    std::size_t bytes_ = 0;
    bool terminal_ = false;
    std::shared_ptr<std::condition_variable> wake_;
};

struct EngineInfo {
    std::size_t max_requests = 1;
    std::int64_t max_context = 0;
    std::int32_t vocab_size = 0;
    bool multimodal = false, duplex = false, reload = false;
    ChatTemplateCapabilities chat;
    std::string model_type;
    models::ModelCapabilities capabilities;
    bool probability = false;
    std::unordered_set<std::int64_t> stop_token_ids;
    bool decisions = false;
    models::ModelCapabilities decision_capabilities;
    bool mtp_available = false;
};
struct EngineStatus {
    std::size_t available = 0;
    bool healthy = true;
};
class ScheduledEngine {
  public:
    // Start one consumer before enable_reload(); next_reload() delivers posted work before shutdown.
    // Complete reply only after binding and its execution scopes have exited.
    struct Reload {
        std::int64_t context;
        std::promise<void> reply;
    };
    struct Snapshot {
        EngineStatus status;
        Metrics engine, session;
        Clock::time_point captured;
        std::size_t requests = 0, input_bytes = 0;
        std::vector<RequestActivity> activity;
        std::optional<RequestActivity> last_request;
        weights::ExpertActivitySnapshot experts;
    };
    virtual ~ScheduledEngine();
    std::shared_ptr<Output> submit(EngineRequest request) const;
    bool cancel(const std::string& id) const;
    void cancel_async(const std::string& id) const;
    bool cancel_session(const std::string& id) const;
    bool cancel_all() const;
    EngineInfo info() const;
    EngineStatus status() const;
    Snapshot snapshot() const;
    ControlResult control(ControlRequest request) const;
    SessionResult session(SessionCommand command) const;
    std::int64_t reload(std::int64_t context) const;
    void enable_reload();
    std::optional<Reload> next_reload();
    void shutdown();
    // Join while idle. An auxiliary runs exclusively between primary execution steps.
    void coordinate(std::shared_ptr<ExecutionGroup> group, ExecutionGroup::Role role,
                    ExecutionGroup::Priority priority = ExecutionGroup::Priority::primary);

    bool supports_multimodal_generation() const { return info().multimodal; }
    bool supports_reload() const { return info().reload; }
    auto chat_template_capabilities() const { return info().chat; }
    std::int32_t vocab_size() const { return info().vocab_size; }
    void prepare_duplex_session(const std::string& prompt, DuplexSessionParams& params) const;
    void prepare_duplex_step(const std::string& text, DuplexStepInput& input) const;
    std::string decode_tokens(const std::vector<std::int64_t>& tokens,
                              const std::unordered_set<std::int64_t>& excluded = {}) const;

  protected:
    ScheduledEngine();
    // Start after loading; shut down before derived members are destroyed.
    void start();
    virtual EngineInfo describe() const = 0;
    virtual bool ready() const = 0;
    virtual bool can_batch(const EngineRequest& request) const = 0;
    virtual bool exclusive() const { return false; }
    virtual std::unique_ptr<tyloi::Executor::Scope> enter() = 0;
    virtual void prepare_request(Request& request, bool batched) = 0;
    virtual tyloi::StepSequence<EventData> generate(const RequestId& id, Request& request) = 0;
    virtual void retire_request(Request& request) noexcept = 0;
    virtual void pause_execution() { auto scope = enter(); }
    virtual bool can_pause_execution() const { return true; }
    virtual void resume_execution() {}
    virtual void execute(const std::vector<RequestId>& eligible) = 0;
    virtual SessionResult session_command(const SessionCommand& command) = 0;
    virtual void unload_model() = 0;
    virtual ControlResult control_command(ControlRequest request) = 0;
    virtual weights::ExpertActivitySnapshot expert_activity() const { return {}; }
    virtual Engine* execution_lender() { return nullptr; }
    std::unique_ptr<Scheduler> scheduler_;
    std::jthread reload_worker_;

  private:
    friend class Scheduler;
};

class Engine : public ScheduledEngine {
  public:
    // A batch borrows the model and execution resources; Engine retires it first.
    Engine(std::unique_ptr<models::CausalModel> model, std::unique_ptr<tyloi::Executor> executor, Config config,
           std::shared_ptr<const ModelSource> source, std::shared_ptr<weights::Memory> memory,
           std::unique_ptr<models::State> model_state, std::unique_ptr<state::Sessions> sessions,
           std::unique_ptr<text::TextProcessor> text, models::ForwardOptions forward,
           std::unique_ptr<tyloi::Executor::Graph> graph, std::unique_ptr<Batch> batch = {},
           std::unique_ptr<tyloi::Executor> predictor_execution = {});
    // Retire active requests first. Failed retirement leaves incoming owners with the caller.
    void rebind(std::unique_ptr<models::CausalModel>&& model, std::unique_ptr<tyloi::Executor>&& executor,
                Config config, std::shared_ptr<const ModelSource>&& source, std::shared_ptr<weights::Memory>&& memory,
                std::unique_ptr<models::State>&& model_state, std::unique_ptr<state::Sessions>&& sessions,
                std::unique_ptr<text::TextProcessor>&& text, models::ForwardOptions forward,
                std::unique_ptr<tyloi::Executor::Graph>&& graph, std::unique_ptr<Batch>&& batch = {},
                std::unique_ptr<tyloi::Executor>&& predictor_execution = {});
    ~Engine() override;

  protected:
    Engine();
    EngineInfo describe() const override;
    bool ready() const override;
    bool can_batch(const EngineRequest& request) const override;
    std::unique_ptr<tyloi::Executor::Scope> enter() override;
    void prepare_request(Request& request, bool batched) override;
    tyloi::StepSequence<EventData> generate(const RequestId& id, Request& request) override;
    void retire_request(Request& request) noexcept override;
    void pause_execution() override;
    bool can_pause_execution() const override;
    void execute(const std::vector<RequestId>& eligible) override;
    SessionResult session_command(const SessionCommand& command) override;
    void unload_model() override;
    ControlResult control_command(ControlRequest request) override;
    void reset_states(std::int64_t batch);
    void drain();
    void borrow_execution_storage(tensor::Device device, std::size_t bytes, std::size_t contiguous_bytes = 0);
    void return_execution_storage();
    std::unique_ptr<models::CausalModel> model_;
    std::unique_ptr<tyloi::Executor> executor_;
    models::ForwardOptions forward_options_{};
    std::optional<Budget> budget_;

  private:
    friend class Scheduler;
    weights::ExpertActivitySnapshot expert_activity() const override;
    Engine* execution_lender() override { return this; }
    friend std::unique_ptr<Engine> load(EngineOptions options);
    void install(std::unique_ptr<tyloi::Executor::Graph> graph);
    tyloi::StepSequence<EventData> generate_decisions(Request& request);
    void start_reload(EngineOptions options);

    SessionResult set_budget(const SessionCommand&);
    void discard_idle_serial_state();
    void clear_bindings() noexcept;
    std::unique_ptr<tyloi::Executor> predictor_execution_;
    std::unique_ptr<tyloi::Executor::MemoryLoan> execution_loan_;
    void borrow_execution_storage(const Request& request);
    mtp::State mtp_state_;
    Config config_;
    std::shared_ptr<const ModelSource> source_;
    std::shared_ptr<weights::Memory> ledger_;
    std::unique_ptr<models::State> idle_state_;
    // Requests temporarily hold idle_state_; this borrow keeps telemetry available during generation.
    models::State* serial_state_ = nullptr;
    models::Info model_info_{};
    std::optional<Decode> graph_;
    std::unique_ptr<state::Sessions> cache_;
    std::unique_ptr<Batch> batch_;
    std::unique_ptr<text::TextProcessor> text_;
    std::optional<models::DecisionSpec> decision_spec_;
    EngineInfo info_;
    bool ready_ = false;
};

} // namespace tyloi::engine
