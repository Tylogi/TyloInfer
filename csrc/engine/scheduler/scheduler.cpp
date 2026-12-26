#include "scheduler.h"
#include "admission.h"
#include "components/error.h"
#include "request.h"
#include "engine/models/common/mtp.h"

#include <algorithm>
#include <exception>
#include <iostream>
#include <stdexcept>
#include <utility>

namespace tyloi::engine {

namespace {
constexpr std::size_t terminal_reserve = sizeof(EngineEvent) + 128 + 64 + 512;
std::size_t request_bytes(const EngineRequest& request) {
    const auto& input = request.input;
    std::size_t bytes = sizeof(request) + request.id.size() + input.prompt.size() + input.cache_plan.session_id.size() +
                        request.token_ids.size() * sizeof(std::int64_t);
    for (const auto& stop : input.stops)
        bytes += sizeof(stop) + stop.size();
    if (const auto& decision = request.decision) {
        bytes += decision->cache_salt.size() + decision->model_format_request.size();
        for (const auto& [key, value] : decision->chat_template_kwargs)
            bytes += sizeof(key) + sizeof(value) + key.size() + value.size();
        for (const auto& read : decision->reads) {
            bytes +=
                sizeof(read) + read.prompt.size() + read.state.size() + read.instructions.size() + read.type.size();
            for (const auto& label : read.labels)
                bytes += sizeof(label) + label.size();
            for (const auto& option : read.option_texts)
                bytes += sizeof(option) + option.size();
        }
    }
    if (input.chat_input) {
        const auto& chat = *input.chat_input;
        const auto& value = chat.template_inputs;
        bytes += sizeof(chat) + value.grammar.size() + value.json_schema.size();
        if (chat.preformatted_prompt)
            bytes += chat.preformatted_prompt->size();
        for (const auto& message : value.messages) {
            bytes += sizeof(message) + message.role.size() + message.content.size() + message.reasoning_content.size() +
                     message.tool_name.size() + message.tool_call_id.size();
            for (const auto& part : message.content_parts)
                bytes += sizeof(part) + part.type.size() + part.text.size();
            for (const auto& call : message.tool_calls)
                bytes += sizeof(call) + call.id.size() + call.name.size() + call.arguments.size();
            for (const auto& [key, field] : message.extra_fields)
                bytes += sizeof(key) + sizeof(field) + key.size() + field.size();
        }
        for (const auto& tool : value.tools)
            bytes += sizeof(tool) + tool.name.size() + tool.description.size() + tool.parameters.size();
        for (const auto& [key, field] : value.chat_template_kwargs)
            bytes += sizeof(key) + sizeof(field) + key.size() + field.size();
    }
    if (input.media) {
        const auto& m = *input.media;
        const auto count = [](const auto& values) {
            return values.size() * sizeof(typename std::decay_t<decltype(values)>::value_type);
        };
        bytes += sizeof(m) + m.processor_name.size() + count(m.pixel_shape) + count(m.patch_mask) +
                 count(m.patch_mask_shape) + count(m.target_sizes) + count(m.target_sizes_shape) +
                 count(m.vision_grid) + count(m.vision_grid_shape) + count(m.vision_types) + count(m.image_grid) +
                 count(m.image_grid_shape) + count(m.video_grid) + count(m.video_grid_shape) + count(m.image_bounds) +
                 count(m.image_permutation) + count(m.image_permutation_offsets) + count(m.audio_features) +
                 count(m.audio_features_shape) + count(m.audio_lengths) + count(m.audio_bounds);
        for (const auto& hash : m.cached_video_hashes)
            bytes += sizeof(hash) + hash.size();
    }
    return bytes;
}
std::size_t event_bytes(const EventData& data) {
    return std::visit(
        [](const auto& value) -> std::size_t {
            using T = std::decay_t<decltype(value)>;
            std::size_t bytes = sizeof(EngineEvent);
            if constexpr (std::is_same_v<T, OutputDelta>) {
                bytes +=
                    value.token_ids.size() * sizeof(std::int64_t) + value.diffs.size() * sizeof(common_chat_msg_diff);
                for (const auto& diff : value.diffs) {
                    bytes += diff.content_delta.size() + diff.reasoning_content_delta.size();
                    bytes += diff.tool_call_delta.name.size() + diff.tool_call_delta.arguments.size() +
                             diff.tool_call_delta.id.size();
                }
            } else if constexpr (std::is_same_v<T, DecisionReadResult>) {
                bytes += value.probabilities.size() * sizeof(double);
            } else if constexpr (std::is_same_v<T, Completed>) {
                bytes += value.finish_reason.size();
            } else if constexpr (std::is_same_v<T, Failed>) {
                bytes += value.code.size() + value.message.size();
            }
            return bytes;
        },
        data);
}
} // namespace

ScheduledEngine::ScheduledEngine() = default;
ScheduledEngine::~ScheduledEngine() = default;

void ScheduledEngine::start() {
    try {
        scheduler_ = std::make_unique<Scheduler>(*this);
    } catch (...) {
        try {
            unload_model();
        } catch (const std::exception& error) {
            std::cerr << "runtime_unload_cleanup error=" << error.what() << '\n';
            std::terminate();
        } catch (...) {
            std::cerr << "runtime_unload_cleanup error=unknown\n";
            std::terminate();
        }
        throw;
    }
}
std::shared_ptr<Output> ScheduledEngine::submit(EngineRequest request) const {
    return scheduler_->submit(std::move(request));
}
bool ScheduledEngine::cancel(const std::string& id) const { return scheduler_->cancel_request(id); }
void ScheduledEngine::cancel_async(const std::string& id) const { scheduler_->cancel_async(id); }
bool ScheduledEngine::cancel_session(const std::string& id) const { return scheduler_->cancel_session(id); }
bool ScheduledEngine::cancel_all() const { return scheduler_->cancel_all(); }
void ScheduledEngine::coordinate(std::shared_ptr<ExecutionGroup> group, ExecutionGroup::Role role,
                                 ExecutionGroup::Priority priority) {
    scheduler_->coordinate(std::move(group), role, priority);
}
EngineInfo ScheduledEngine::info() const { return scheduler_->info(); }
EngineStatus ScheduledEngine::status() const { return scheduler_->status(); }
ScheduledEngine::Snapshot ScheduledEngine::snapshot() const { return scheduler_->snapshot(); }
ControlResult ScheduledEngine::control(ControlRequest request) const { return scheduler_->control(std::move(request)); }
SessionResult ScheduledEngine::session(SessionCommand command) const { return scheduler_->session(std::move(command)); }
std::int64_t ScheduledEngine::reload(std::int64_t context) const { return scheduler_->reload(context); }
void ScheduledEngine::enable_reload() { scheduler_->enable_reload(); }
std::optional<ScheduledEngine::Reload> ScheduledEngine::next_reload() { return scheduler_->next_reload(); }
void ScheduledEngine::shutdown() {
    std::exception_ptr failure;
    try {
        if (scheduler_)
            scheduler_->shutdown();
        else
            unload_model();
    } catch (...) {
        failure = std::current_exception();
    }
    if (reload_worker_.joinable())
        reload_worker_.join();
    if (failure)
        std::rethrow_exception(failure);
}
void ScheduledEngine::prepare_duplex_session(const std::string& prompt, MfqDuplexSessionParams& params) const {
    params = std::get<MfqDuplexSessionParams>(control(PrepareDuplex{prompt, params}));
}
void ScheduledEngine::prepare_duplex_step(const std::string& text, MfqDuplexStepInput& input) const {
    input = std::get<MfqDuplexStepInput>(control(PrepareDuplexStep{text, input}));
}
std::string ScheduledEngine::decode_tokens(const std::vector<std::int64_t>& tokens,
                                           const std::unordered_set<std::int64_t>& excluded) const {
    return std::get<std::string>(control(DecodeTokens{tokens, excluded}));
}

std::vector<EngineEvent> Output::wait() { return wait_for(std::chrono::milliseconds::max()); }
std::vector<EngineEvent> Output::wait_for(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    const auto ready = [&] { return terminal_ || !events_.empty(); };
    if (timeout == std::chrono::milliseconds::max())
        ready_.wait(lock, ready);
    else
        ready_.wait_for(lock, timeout, ready);
    std::vector<EngineEvent> result;
    while (!events_.empty()) {
        result.push_back(std::move(events_.front()));
        events_.pop_front();
    }
    bytes_ = 0;
    lock.unlock();
    wake_->notify_one();
    return result;
}

bool Output::done() const {
    std::lock_guard lock(mutex_);
    return terminal_ && events_.empty();
}

Scheduler::Scheduler(ScheduledEngine& engine) : Scheduler(engine, Limits{}) {}
Scheduler::Scheduler(ScheduledEngine& engine, Limits limits)
    : engine_(engine), limits_(limits), info_(engine.describe()) {
    if (limits.events < 4 || limits.bytes < 4096 || !limits.requests || !limits.input_bytes || !limits.commands)
        throw std::invalid_argument("outbox requires at least 4 events and 4096 bytes");
    std::promise<void> ready;
    auto initialized = ready.get_future();
    worker_ = std::thread([this, &ready] {
        try {
            refresh_snapshot(true, false, true);
            ready.set_value();
        } catch (...) {
            ready.set_exception(std::current_exception());
            return;
        }
        loop();
    });
    try {
        initialized.get();
    } catch (...) {
        worker_.join();
        throw;
    }
}
Scheduler::~Scheduler() {
    try {
        shutdown();
    } catch (const std::exception& error) {
        std::cerr << "runtime_shutdown error=" << error.what() << '\n';
    } catch (...) {
        std::cerr << "runtime_shutdown error=unknown\n";
    }
}
void Scheduler::shutdown() {
    {
        std::lock_guard lock(mutex_);
        stopping_ = true;
        snapshot_.status.available = 0;
    }
    wake_->notify_one();
    reload_wake_.notify_all();
    if (worker_.joinable())
        worker_.join();
    if (shutdown_failure_)
        std::rethrow_exception(shutdown_failure_);
}
void Scheduler::enqueue(Command command) const {
    std::lock_guard lock(mutex_);
    if (stopping_)
        throw std::runtime_error("scheduler is stopping");
    if (const auto* submit = std::get_if<Submit>(&command)) {
        if (submit->input_bytes > limits_.input_bytes || submit->pixel_bytes > limits_.pixel_bytes)
            throw AdmissionError(AdmissionError::Reason::too_large, "request exceeds scheduler input capacity");
        if (request_count_ >= limits_.requests || submit->input_bytes > limits_.input_bytes - input_bytes_ ||
            submit->pixel_bytes > limits_.pixel_bytes - pixel_bytes_)
            throw AdmissionError(AdmissionError::Reason::busy, "scheduler request or input budget is exhausted");
    }
    if (mailbox_.size() >= limits_.commands) {
        // Keep one stop slot per admitted request plus one for shutdown.
        const auto* stop = std::get_if<Cancel>(&command);
        if (stop && stop->asynchronous) {
            for (auto it = mailbox_.rbegin(); it != mailbox_.rend(); ++it) {
                if (const auto* submit = std::get_if<Submit>(&*it); submit && submit->input.id == stop->id)
                    break;
                const auto* queued = std::get_if<Cancel>(&*it);
                if (queued && (queued->all || (!queued->session && queued->id == stop->id)))
                    return;
            }
        }
        const auto extra = mailbox_.size() - limits_.commands;
        if (!stop || extra > request_count_ || (extra == request_count_ && !stop->all))
            throw AdmissionError(AdmissionError::Reason::busy, "scheduler command queue is full");
    }
    mailbox_.push_back(std::move(command));
    if (const auto* submit = std::get_if<Submit>(&mailbox_.back())) {
        ++request_count_;
        input_bytes_ += submit->input_bytes;
        pixel_bytes_ += submit->pixel_bytes;
    }
    wake_->notify_one();
}
EngineInfo Scheduler::info() const {
    std::lock_guard lock(mutex_);
    auto info = info_;
    info.reload &= reload_enabled_ && !stopping_;
    return info;
}
void Scheduler::enable_reload() {
    std::lock_guard lock(mutex_);
    if (stopping_)
        throw std::runtime_error("scheduler is stopping");
    if (reload_enabled_)
        throw std::runtime_error("reload owner already enabled");
    reload_enabled_ = true;
}
std::optional<ScheduledEngine::Reload> Scheduler::next_reload() {
    std::unique_lock lock(mutex_);
    reload_wake_.wait(lock, [&] { return reload_job_.has_value() || stopping_; });
    if (!reload_job_)
        return std::nullopt;
    auto job = std::move(reload_job_);
    reload_job_.reset();
    return job;
}
EngineStatus Scheduler::status() const {
    Status command;
    auto result = command.reply.get_future();
    enqueue(std::move(command));
    return result.get();
}
ScheduledEngine::Snapshot Scheduler::snapshot() const {
    std::lock_guard lock(mutex_);
    if (!stopping_ && Clock::now() - snapshot_.captured >= std::chrono::milliseconds(250)) {
        snapshot_requested_ = true;
        wake_->notify_one();
    }
    auto result = snapshot_;
    result.requests = request_count_;
    result.input_bytes = input_bytes_ + pixel_bytes_;
    return result;
}
void Scheduler::refresh_snapshot(bool healthy, bool blocked, bool metrics) {
    auto status = execution_status();
    status.healthy &= healthy;
    if (blocked || !status.healthy)
        status.available = 0;
    std::optional<Metrics> engine_metrics, session;
    std::vector<RequestActivity> activity;
    std::optional<weights::ExpertActivitySnapshot> experts;
    if (metrics) {
        const auto now = Clock::now();
        if (now - expert_activity_at_ >= std::chrono::seconds(1)) {
            experts = engine_.expert_activity();
            expert_activity_at_ = now;
        }
        for (auto& [id, request] : requests_) {
            if (request.finished)
                continue;
            if (request.output)
                activity.push_back(request_activity(id, request.input.prompt.size(), request.output->result,
                                                    request.output->metrics, request.decode_rate, false, now));
            else {
                RequestActivity queued;
                queued.id = id;
                queued.phase = "queued";
                activity.push_back(std::move(queued));
            }
        }
        try {
            engine_metrics = std::get<Metrics>(engine_.control_command(GetMetrics{}));
        } catch (...) {
        }
        try {
            session = engine_.session_command({SessionCommand::Kind::metrics}).metrics;
        } catch (...) {
        }
    }
    std::lock_guard lock(mutex_);
    if (stopping_)
        status.available = 0;
    snapshot_.status = status;
    if (experts)
        snapshot_.experts = std::move(*experts);
    if (metrics) {
        snapshot_.activity = std::move(activity);
        snapshot_.last_request = last_activity_;
    }
    const auto merge = [](Metrics& target, const Metrics& updates) {
        for (const auto& value : updates) {
            auto found = std::find_if(target.begin(), target.end(),
                                      [&](const auto& existing) { return existing.first == value.first; });
            if (found == target.end())
                target.push_back(value);
            else
                found->second = value.second;
        }
    };
    if (engine_metrics)
        merge(snapshot_.engine, *engine_metrics);
    if (session)
        merge(snapshot_.session, *session);
    if (engine_metrics && session)
        snapshot_.captured = Clock::now();
}
std::shared_ptr<Output> Scheduler::submit(EngineRequest input) const {
    if (input.id.empty() || input.id.size() > 128)
        throw std::invalid_argument("request ID must contain 1-128 bytes");
    auto outbox = std::make_shared<Output>();
    outbox->wake_ = wake_;
    const auto bytes = request_bytes(input);
    const auto pixels = input.input.media ? input.input.media->pixel_values.size() * sizeof(float) : 0;
    Submit command{std::move(input), outbox, {}, bytes, pixels};
    auto result = command.reply.get_future();
    enqueue(std::move(command));
    result.get();
    return outbox;
}
void Scheduler::cancel_async(const std::string& id) const {
    Cancel command{id, false, false, {}};
    command.asynchronous = true;
    enqueue(std::move(command));
}
bool Scheduler::cancel_request(const std::string& id) const {
    Cancel command{id, false, false, {}};
    auto result = command.reply.get_future();
    enqueue(std::move(command));
    return result.get();
}
bool Scheduler::cancel_session(const std::string& id) const {
    // An empty ID denotes unrelated, anonymous requests.
    if (id.empty())
        return false;
    Cancel command{id, true, false, {}};
    auto result = command.reply.get_future();
    enqueue(std::move(command));
    return result.get();
}
bool Scheduler::cancel_all() const {
    Cancel command{{}, false, true, {}};
    auto result = command.reply.get_future();
    enqueue(std::move(command));
    return result.get();
}
void Scheduler::coordinate(std::shared_ptr<ExecutionGroup> group, ExecutionGroup::Role role,
                           ExecutionGroup::Priority priority) {
    Coordinate command{std::move(group), role, priority, {}};
    auto result = command.reply.get_future();
    enqueue(std::move(command));
    result.get();
}
ControlResult Scheduler::control(ControlRequest request) const {
    Control command{std::move(request), {}};
    auto result = command.reply.get_future();
    enqueue(std::move(command));
    return result.get();
}
SessionResult Scheduler::session(SessionCommand request) const {
    Session command{std::move(request), {}};
    auto result = command.reply.get_future();
    enqueue(std::move(command));
    return result.get();
}
std::int64_t Scheduler::reload(std::int64_t context) const {
    Reload command{context, {}};
    auto result = command.reply.get_future();
    {
        std::lock_guard lock(mutex_);
        if (stopping_)
            throw std::runtime_error("scheduler is stopping");
        if (!reload_enabled_ || !info_.reload)
            throw std::runtime_error("reload is unavailable");
        if (mailbox_.size() >= limits_.commands)
            throw ResourceExhausted("scheduler command queue is full");
        mailbox_.push_back(std::move(command));
    }
    wake_->notify_one();
    return result.get();
}
void Scheduler::publish(Request& request, EngineEvent event) {
    auto& box = *request.outbox;
    std::unique_lock lock(box.mutex_);
    if (box.terminal_)
        return;
    const bool end = terminal(event.data);
    request.finished |= end;
    if (request.failure) {
        if (!end)
            return;
        event.data = *request.failure;
    }
    if (auto* failed = std::get_if<Failed>(&event.data)) {
        failed->code.resize(std::min<std::size_t>(failed->code.size(), 64));
        failed->message.resize(std::min<std::size_t>(failed->message.size(), 512));
    }
    if (auto* completed = std::get_if<Completed>(&event.data))
        completed->finish_reason.resize(std::min<std::size_t>(completed->finish_reason.size(), 64));
    if (end) {
        std::visit(
            [&](const auto& terminal) {
                using T = std::decay_t<decltype(terminal)>;
                if constexpr (std::is_same_v<T, Completed> || std::is_same_v<T, Cancelled>) {
                    InferenceResult result;
                    result.completion_tokens = static_cast<std::int32_t>(terminal.usage.completion_tokens);
                    auto progress = request_activity(event.id, terminal.usage.prompt_tokens, result, terminal.metrics,
                                                     request.decode_rate, true);
                    if constexpr (std::is_same_v<T, Cancelled>)
                        progress.phase = "cancelled";
                    last_activity_ = std::move(progress);
                }
            },
            event.data);
        std::lock_guard snapshot_lock(mutex_);
        snapshot_.last_request = last_activity_;
        snapshot_requested_ = true;
    }
    const auto bytes = event_bytes(event.data) + event.id.size();
    if (!end && bytes > limits_.bytes - terminal_reserve) {
        request.failure = Failed{"output_limit", "engine output exceeds the request outbox budget"};
        lock.unlock();
        cancel(request);
        return;
    }
    if (!request.pending.empty() ||
        (!end && (box.events_.size() >= limits_.events - 1 || box.bytes_ + bytes > limits_.bytes - terminal_reserve))) {
        request.pending.push_back(std::move(event));
        return;
    }
    deliver(request, std::move(event), bytes);
}

// The caller holds the outbox lock. Release admission only when the terminal
// can actually be consumed, including terminals delayed by backpressure.
void Scheduler::deliver(Request& request, EngineEvent event, std::size_t bytes) {
    auto& box = *request.outbox;
    const bool end = terminal(event.data);
    box.events_.push_back(std::move(event));
    box.bytes_ += bytes;
    if (end) {
        std::lock_guard lock(mutex_);
        --request_count_;
        input_bytes_ -= request.input_bytes;
        pixel_bytes_ -= request.pixel_bytes;
        box.terminal_ = true;
    }
    box.ready_.notify_all();
}
void Scheduler::flush(Request& request) {
    auto& box = *request.outbox;
    std::lock_guard lock(box.mutex_);
    while (!request.pending.empty()) {
        auto& event = request.pending.front();
        const bool end = terminal(event.data);
        const auto bytes = event_bytes(event.data) + event.id.size();
        if (!end && (box.events_.size() >= limits_.events - 1 || box.bytes_ + bytes > limits_.bytes - terminal_reserve))
            break;
        deliver(request, std::move(event), bytes);
        request.pending.pop_front();
    }
}
void Scheduler::poll_cancellation(Request& request) {
    // Do not run other mailbox commands while a numerical operation owns the workspace.
    bool stop = request.submitted.deadline && *request.submitted.deadline <= Clock::now();
    {
        std::lock_guard lock(mutex_);
        stop |= stopping_;
        for (auto& command : mailbox_) {
            auto* pending = std::get_if<Cancel>(&command);
            if (pending && pending->matches(request)) {
                pending->observed = true;
                stop = true;
            }
        }
    }
    if (stop)
        cancel(request);
}

void Scheduler::cancel(Request& request) {
    if (request.finished) {
        if (request.pending.empty())
            return;
        auto terminal = std::move(request.pending.back());
        request.pending.clear();
        publish(request, std::move(terminal));
        return;
    }
    if (request.cancelling)
        return;
    request.cancelling = true;
    request.pending.clear();
    if (request.output)
        request.output->result.cancelled = true;
    else {
        publish(request, {request.submitted.id, Cancelled{}});
    }
}

bool Scheduler::has_active() const {
    return std::any_of(requests_.begin(), requests_.end(),
                       [](const auto& entry) { return entry.second.output.has_value(); });
}

EngineStatus Scheduler::execution_status() const {
    if (!healthy_ || !engine_.ready())
        return {0, false};
    if (engine_.exclusive())
        return {0, true};
    std::size_t active = 0;
    for (const auto& [id, request] : requests_) {
        if (!request.output)
            continue;
        if (!request.batched)
            return {0, true};
        ++active;
    }
    return {info_.max_requests - active, true};
}

std::pair<bool, std::vector<EngineEvent>> Scheduler::advance(const std::vector<RequestId>& eligible) {
    auto scope = engine_.enter();
    try {
        engine_.execute(eligible);
    } catch (const GraphMemoryBudgetExceeded&) {
        // Batch recovery discarded started generations. A cleanup failure escapes as a fatal error.
        for (auto& [id, request] : requests_)
            if (request.output && request.started)
                request.complete(std::current_exception());
    } catch (...) {
        healthy_ = false;
        for (auto& [id, request] : requests_)
            if (request.output)
                request.complete(std::current_exception());
    }
    bool advanced = false;
    std::vector<EngineEvent> events;
    for (auto& [id, request] : requests_) {
        if (!request.output)
            continue;
        if (!request.done &&
            (request.output->result.cancelled || std::find(eligible.begin(), eligible.end(), id) != eligible.end())) {
            try {
                if (!request.started) {
                    request.started = true;
                    request.generation = engine_.generate(id, request);
                }
                auto step = request.generation.next();
                if (step.state == StepState::advanced)
                    advanced = true;
                if (step.value) {
                    bool first_delta_ready = false;
                    if (auto* progress = std::get_if<PrefillProgress>(&*step.value)) {
                        request.output->metrics.mark_prefill(progress->timing);
                        first_delta_ready = progress->first_delta_ready;
                    }
                    events.push_back({id, std::move(*step.value)});
                    if (first_delta_ready && !request.output->stopped()) {
                        auto delta = request.generation.next();
                        if (!delta.value || !std::holds_alternative<OutputDelta>(*delta.value))
                            throw std::logic_error("prefill did not publish its ready delta");
                        events.push_back({id, std::move(*delta.value)});
                    }
                }
                if (!step)
                    request.complete();
            } catch (...) {
                request.complete(std::current_exception());
            }
        }
        if (!request.done)
            continue;
        engine_.retire_request(request);
        if (request.output->cleanup_failure) {
            healthy_ = false;
            request.error = request.output->cleanup_failure;
        }
        finish_request(id, request, healthy_, events);
        request.error = {};
        request.output.reset();
        request.input = {};
    }
    return {advanced, std::move(events)};
}

void Scheduler::retire_failed() noexcept {
    std::exception_ptr failure;
    const auto remember = [&](std::exception_ptr error) {
        if (!failure)
            failure = std::move(error);
    };
    for (auto& [id, request] : requests_)
        if (request.output)
            request.output->result.cancelled = true;
    if (has_active() && engine_.ready())
        try {
            (void)advance({});
        } catch (...) {
            remember(std::current_exception());
        }
    const auto clear = [&] {
        for (auto& [id, request] : requests_) {
            if (!request.output)
                continue;
            engine_.retire_request(request);
            if (request.output->cleanup_failure) {
                healthy_ = false;
                remember(request.output->cleanup_failure);
            }
            request.error = {};
            request.output.reset();
            request.input = {};
        }
    };
    if (has_active()) {
        if (engine_.ready()) {
            try {
                auto scope = engine_.enter();
                clear();
            } catch (...) {
                healthy_ = false;
                remember(std::current_exception());
                clear();
            }
        } else
            clear();
    }
    if (failure) {
        try {
            std::rethrow_exception(failure);
        } catch (const std::exception& error) {
            std::cerr << "request_cleanup error=" << error.what() << '\n';
        } catch (...) {
            std::cerr << "request_cleanup error=unknown\n";
        }
    }
}

void Scheduler::loop() noexcept {
    std::optional<Reload> reload;
    bool duplex_active = false;
    std::deque<Command> deferred;
    for (;;) {
        std::deque<Command> commands;
        bool stopping;
        {
            std::lock_guard lock(mutex_);
            commands.swap(mailbox_);
            stopping = stopping_;
        }
        const auto process = [&](Command& command) {
            std::visit(
                [&](auto& value) {
                    using T = std::decay_t<decltype(value)>;
                    try {
                        if constexpr (std::is_same_v<T, Submit>) {
                            auto& input = value.input;
                            const auto id = input.id;
                            if (stopping || !healthy_ || reload || duplex_active)
                                throw std::runtime_error("scheduler is not accepting requests");
                            if (requests_.contains(id))
                                throw std::invalid_argument("request ID is already active");
                            const auto& session = input.input.cache_plan.session_id;
                            if (!session.empty())
                                for (const auto& [other_id, other] : requests_)
                                    if (other.submitted.input.cache_plan.session_id == session)
                                        throw std::invalid_argument("session already has an active request");
                            requests_.try_emplace(id, std::move(input), std::move(value.outbox));
                            requests_.at(id).input_bytes = value.input_bytes;
                            requests_.at(id).pixel_bytes = value.pixel_bytes;
                            try {
                                order_.push_back(id);
                            } catch (...) {
                                requests_.erase(id);
                                throw;
                            }
                            value.reply.set_value();
                        } else if constexpr (std::is_same_v<T, Cancel>) {
                            bool found = value.observed;
                            for (auto& [id, request] : requests_) {
                                if (value.matches(request)) {
                                    cancel(request);
                                    found = true;
                                }
                            }
                            value.reply.set_value(found);
                        } else if constexpr (std::is_same_v<T, Control>) {
                            if ((std::holds_alternative<ScoreText>(value.request) ||
                                 std::holds_alternative<ScoreTokens>(value.request)) &&
                                (duplex_active || !requests_.empty()))
                                throw std::runtime_error("probability scoring requires an idle runtime");
                            const bool start_duplex = std::holds_alternative<MfqDuplexSessionParams>(value.request);
                            const bool stop_duplex = std::holds_alternative<StopDuplex>(value.request);
                            if (reload)
                                throw std::runtime_error("reload is pending");
                            if ((std::holds_alternative<MfqDuplexSessionParams>(value.request) ||
                                 std::holds_alternative<MfqDuplexStepInput>(value.request) ||
                                 std::holds_alternative<StopDuplex>(value.request)) &&
                                !requests_.empty())
                                throw std::runtime_error("duplex conflicts with active generation");
                            auto result = engine_.control_command(std::move(value.request));
                            if (start_duplex)
                                duplex_active = true;
                            if (stop_duplex)
                                duplex_active = false;
                            refresh_snapshot(healthy_, duplex_active || stopping, true);
                            value.reply.set_value(std::move(result));
                        } else if constexpr (std::is_same_v<T, Session>) {
                            if (value.request.kind != SessionCommand::Kind::metrics) {
                                if (duplex_active || reload)
                                    throw std::runtime_error("session operation conflicts with runtime control");
                                for (const auto& [id, request] : requests_) {
                                    const auto& session = request.submitted.input.cache_plan.session_id;
                                    if (value.request.kind == SessionCommand::Kind::clear ||
                                        value.request.kind == SessionCommand::Kind::memory_budget ||
                                        value.request.kind == SessionCommand::Kind::refresh ||
                                        (value.request.kind == SessionCommand::Kind::close &&
                                         session == value.request.source) ||
                                        (value.request.kind == SessionCommand::Kind::fork &&
                                         (session == value.request.source || session == value.request.target)))
                                        throw std::runtime_error("session operation conflicts with active generation");
                                }
                            }
                            auto result = engine_.session_command(value.request);
                            refresh_snapshot(healthy_, reload.has_value() || duplex_active || stopping, true);
                            value.reply.set_value(std::move(result));
                        } else if constexpr (std::is_same_v<T, Status>) {
                            auto status = execution_status();
                            if (!status.healthy || reload || duplex_active || stopping)
                                status.available = 0;
                            value.reply.set_value(status);
                        } else if constexpr (std::is_same_v<T, Coordinate>) {
                            if (coordination_ &&
                                (has_active() || !requests_.empty() || reload || duplex_active || !deferred.empty()))
                                throw std::runtime_error("execution group changes require an idle runtime");
                            if (owns_turn_) {
                                engine_.pause_execution();
                                coordination_->release();
                                owns_turn_ = false;
                            }
                            coordination_ = value.group ? value.group->join(value.role, value.priority, wake_,
                                                                            engine_.execution_lender())
                                                        : nullptr;
                            owns_turn_ = coordination_ && value.role == ExecutionGroup::Role::primary;
                            value.reply.set_value();
                        } else {
                            if (reload)
                                throw std::runtime_error("reload already pending");
                            if (duplex_active) {
                                (void)engine_.control_command(StopDuplex{});
                                duplex_active = false;
                            }
                            for (auto& [id, request] : requests_)
                                cancel(request);
                            reload.emplace(std::move(value));
                        }
                    } catch (...) {
                        if constexpr (std::is_same_v<T, Submit>) {
                            std::lock_guard lock(mutex_);
                            --request_count_;
                            input_bytes_ -= value.input_bytes;
                            pixel_bytes_ -= value.pixel_bytes;
                        }
                        value.reply.set_exception(std::current_exception());
                    }
                },
                command);
        };
        for (auto& command : commands) {
            const bool execution = std::holds_alternative<Control>(command) ||
                                   std::holds_alternative<Reload>(command) ||
                                   (std::holds_alternative<Session>(command) &&
                                    std::get<Session>(command).request.kind != SessionCommand::Kind::metrics);
            if (coordination_ && execution) {
                if (deferred.size() >= limits_.commands) {
                    const auto failure = std::make_exception_ptr(ResourceExhausted("execution command queue is full"));
                    std::visit([&](auto& value) { value.reply.set_exception(failure); }, command);
                } else
                    deferred.push_back(std::move(command));
            } else
                process(command);
        }
        bool executable = false;
        auto wake_at = Clock::time_point::max();
        try {
            bool allowed = true;
            if (coordination_) {
                const bool pending = stopping || reload || duplex_active || !deferred.empty() ||
                                     std::any_of(requests_.begin(), requests_.end(),
                                                 [](const auto& entry) { return !entry.second.finished; });
                coordination_->demand(pending);
                allowed = coordination_->acquire();
                if (!allowed && owns_turn_ && !engine_.can_pause_execution())
                    allowed = true;
                if (!allowed && owns_turn_) {
                    engine_.pause_execution();
                    coordination_->release();
                    owns_turn_ = false;
                } else if (allowed && !owns_turn_) {
                    owns_turn_ = true;
                    engine_.resume_execution();
                }
            }
            if (allowed) {
                auto work = std::move(deferred);
                deferred.clear();
                for (auto& command : work)
                    process(command);
            }
            std::vector<RequestId> eligible;
            std::vector<RequestId> ordered(order_.begin(), order_.end());
            std::stable_sort(ordered.begin(), ordered.end(), [&](const auto& a, const auto& b) {
                return requests_.at(a).submitted.priority > requests_.at(b).submitted.priority;
            });
            bool admission_blocked = false;
            for (const auto& id : ordered) {
                auto& request = requests_.at(id);
                flush(request);
                if (stopping || (request.submitted.deadline && *request.submitted.deadline <= Clock::now()))
                    cancel(request);
                if (request.finished)
                    continue;
                if (request.submitted.deadline && !request.cancelling)
                    wake_at = std::min(wake_at, *request.submitted.deadline);
                if (request.cancelling) {
                    executable |= allowed && bool(request.output);
                    continue;
                }
                if (!allowed)
                    continue;
                if (!request.output && !reload && !admission_blocked && execution_status().available > 0) {
                    try {
                        auto scope = engine_.enter();
                        const bool batched = engine_.can_batch(request.submitted);
                        const bool active = has_active();
                        if (!batched && active)
                            admission_blocked = true;
                        else {
                            engine_.prepare_request(request, batched);
                            if (request.output)
                                request.output->poll_cancellation = [this, &request] { poll_cancellation(request); };
                        }
                    } catch (const InferenceInputError& error) {
                        publish(request,
                                {id, Failed{error.code == InferenceInputErrorCode::Unsupported ? "unsupported_input"
                                                                                               : "invalid_request",
                                            error.what()}});
                        continue;
                    } catch (const std::invalid_argument& error) {
                        publish(request, {id, Failed{"invalid_request", error.what()}});
                        continue;
                    }
                }
                if (!request.output)
                    continue;
                if (!request.pending.empty())
                    continue;
                auto& box = *request.outbox;
                std::lock_guard lock(box.mutex_);
                // Reserve one quantum and a separate terminal slot. No wait or
                // consumer acknowledgement occurs on the execution thread.
                if (!box.terminal_ && box.events_.size() + 3 < limits_.events &&
                    box.bytes_ < (limits_.bytes - terminal_reserve) / 2)
                    eligible.push_back(id);
            }
            executable |= !eligible.empty();
            if (executable) {
                auto [advanced, events] = advance(eligible);
                auto status = execution_status();
                // Teardown has completed when the engine becomes idle. Publish
                // its final resource snapshot before the terminal response;
                // otherwise a short request can leave prefill usage visible.
                if (!has_active() &&
                    std::any_of(events.begin(), events.end(), [](const auto& event) { return terminal(event.data); }))
                    refresh_snapshot(healthy_ && status.healthy, reload.has_value() || duplex_active || stopping, true);
                for (auto& event : events) {
                    auto found = requests_.find(event.id);
                    if (found != requests_.end())
                        publish(found->second, std::move(event));
                }
                if (!status.healthy)
                    throw std::runtime_error("engine is unhealthy");
                executable = advanced || !events.empty();
            }
            bool refresh;
            {
                std::lock_guard lock(mutex_);
                refresh = std::exchange(snapshot_requested_, false);
            }
            refresh_snapshot(healthy_, reload.has_value() || duplex_active || stopping, !commands.empty() || refresh);
        } catch (const std::exception& error) {
            healthy_ = false;
            {
                std::lock_guard lock(mutex_);
                snapshot_.status = {0, false};
            }
            retire_failed();
            for (auto& [id, request] : requests_)
                if (!request.finished)
                    try {
                        publish(request, {id, Failed{"backend_failure", error.what()}});
                    } catch (...) {
                    }
        } catch (...) {
            healthy_ = false;
            {
                std::lock_guard lock(mutex_);
                snapshot_.status = {0, false};
            }
            retire_failed();
            for (auto& [id, request] : requests_)
                if (!request.finished)
                    try {
                        publish(request, {id, Failed{"backend_failure", "unknown backend error"}});
                    } catch (...) {
                    }
        }
        for (auto it = order_.begin(); it != order_.end();) {
            auto box = requests_.at(*it).outbox;
            std::lock_guard lock(box->mutex_);
            if (box->terminal_) {
                requests_.erase(*it);
                it = order_.erase(it);
            } else
                ++it;
        }
        if (reload && requests_.empty() && (!coordination_ || owns_turn_)) {
            bool unloading = false;
            try {
                if (reload->context < 1)
                    throw std::invalid_argument("reload context must be positive");
                unloading = true;
                engine_.unload_model();
                ScheduledEngine::Reload job{reload->context, {}};
                auto done = job.reply.get_future();
                {
                    std::lock_guard lock(mutex_);
                    if (stopping_ || !reload_enabled_)
                        throw std::runtime_error("reload owner is unavailable");
                    snapshot_.status = {0, false};
                    reload_job_.emplace(std::move(job));
                }
                reload_wake_.notify_one();
                done.get();
                if (!engine_.ready())
                    throw std::runtime_error("reload did not load the engine");
                auto info = engine_.describe();
                const auto context = info.max_context;
                {
                    std::lock_guard lock(mutex_);
                    info_ = std::move(info);
                }
                healthy_ = true;
                refresh_snapshot(healthy_, stopping, true);
                reload->reply.set_value(context);
            } catch (...) {
                const auto failure = std::current_exception();
                healthy_ = false;
                if (unloading) {
                    try {
                        engine_.unload_model();
                    } catch (const std::exception& error) {
                        std::cerr << "runtime_unload_cleanup error=" << error.what() << '\n';
                    } catch (...) {
                        std::cerr << "runtime_unload_cleanup error=unknown\n";
                    }
                }
                try {
                    refresh_snapshot(healthy_, stopping, true);
                } catch (...) {
                }
                reload->reply.set_exception(failure);
            }
            reload.reset();
        }
        if (!order_.empty()) {
            order_.push_back(order_.front());
            order_.pop_front();
        }
        if (stopping && requests_.empty() && (!coordination_ || owns_turn_)) {
            try {
                engine_.unload_model();
            } catch (...) {
                shutdown_failure_ = std::current_exception();
                healthy_ = false;
                std::lock_guard lock(mutex_);
                snapshot_.status.healthy = false;
                snapshot_.status.available = 0;
            }
            if (coordination_) {
                coordination_->demand(false);
                coordination_->release();
                coordination_.reset();
                owns_turn_ = false;
            }
            return;
        }
        if (!executable) {
            std::unique_lock lock(mutex_);
            if (mailbox_.empty() && (!stopping_ || (coordination_ && !owns_turn_))) {
                // A timed recheck also covers a drain racing the wait setup.
                wake_->wait_until(lock, std::min(wake_at, Clock::now() + std::chrono::milliseconds(10)));
            }
        }
    }
}

} // namespace tyloi::engine
