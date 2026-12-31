#include "control.h"

#include "runtime.h"
#include "transport/rpc/transport.h"
#include "transport/rpc/wire.h"

#include "engine/engine.h"
#include "engine/requests/result.h"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <exception>
#include <limits>
#include <stdexcept>
#include <string>
#include <utility>

namespace tyloi::worker {
namespace {

using grpc::ServerContext;
using grpc::Status;
using grpc::StatusCode;

constexpr std::int32_t kDefaultGraceMs = 10'000;
constexpr std::int32_t kMaximumGraceMs = 60'000;

Status reject(ServerContext& context, StatusCode status, ErrorCode code, std::string message,
              const char* field = nullptr) {
    ErrorDetail detail;
    detail.set_code(code);
    detail.set_message(std::move(message));
    if (field)
        (*detail.mutable_metadata())["field_path"] = field;
    return rpc::failure(context, status, detail);
}

Status exception_status(ServerContext& context, const std::exception& error) {
    if (context.IsCancelled())
        return Status::CANCELLED;
    if (dynamic_cast<const std::invalid_argument*>(&error) != nullptr)
        return reject(context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, error.what());
    return reject(context, StatusCode::FAILED_PRECONDITION, ERROR_CODE_MODEL_UNSUPPORTED, error.what());
}

std::int32_t grace(const ShutdownRequest& request) {
    if (!request.has_grace_ms())
        return kDefaultGraceMs;
    if (request.grace_ms() < 0 || request.grace_ms() > kMaximumGraceMs)
        throw std::invalid_argument("grace_ms must be between 0 and 60000");
    return request.grace_ms();
}

bool valid_spec(const LoadSpec& spec) {
    if (!spec.has_source() || !spec.source().has_model_path() || spec.source().model_path().empty() ||
        spec.source().model_path().find('\0') != std::string::npos)
        return false;
    if (spec.has_instance_id() && (spec.instance_id().empty() || spec.instance_id().find('\0') != std::string::npos))
        return false;
    for (const auto& path : spec.source().companion_paths())
        if (path.empty() || path.find('\0') != std::string::npos)
            return false;
    return true;
}

std::string runtime_instance_id(const Runtime& runtime) {
    return runtime.spec().has_instance_id() && !runtime.spec().instance_id().empty() ? runtime.spec().instance_id()
                                                                                     : "worker";
}

std::uint64_t nonnegative_metric(const std::vector<std::pair<std::string, double>>& metrics, const std::string& key,
                                 std::uint64_t fallback = 0) {
    for (const auto& [name, value] : metrics)
        if (name == key)
            return static_cast<std::uint64_t>(std::max(0.0, value));
    return fallback;
}

std::uint64_t resident(const engine::ScheduledEngine::Snapshot& snapshot) {
    return nonnegative_metric(snapshot.engine, "resident_memory_used_bytes",
                              nonnegative_metric(snapshot.engine, "resident_weight_bytes") +
                                  nonnegative_metric(snapshot.engine, "resident_buffer_bytes"));
}

std::uint64_t host_ram(const engine::ScheduledEngine::Snapshot& snapshot) {
    return nonnegative_metric(snapshot.engine, "ram_weight_bytes") +
           nonnegative_metric(snapshot.engine, "qsa_kv_ram_bytes") +
           nonnegative_metric(snapshot.session, "prefix_cache_ram_bytes");
}

void capabilities(const models::ModelCapabilities& input, RuntimeCapabilities& output) {
    output.set_family(input.family);
    output.set_text(input.text);
    output.set_image_input(input.image_input);
    output.set_video_input(input.video_input);
    output.set_audio_input(input.audio_input);
    output.set_audio_output(input.audio_output);
    output.set_full_duplex(input.full_duplex);
    output.set_mtp(input.mtp);
    output.set_source(input.source);
    output.set_interleaved_vision(input.interleaved_vision);
    output.set_media_processor(input.media_processor);
}

void calibrate_ready(const Runtime& runtime, const engine::ScheduledEngine::Snapshot& snapshot,
                     InstanceSnapshot& instance) {
    const auto info = runtime.engine().info();
    auto& out = *instance.mutable_runtime();
    out.set_model_type(info.model_type);
    out.set_max_context(info.max_context);
    out.set_max_requests(static_cast<std::uint32_t>(info.max_requests));
    out.set_vocab_size(info.vocab_size);
    capabilities(info.capabilities, *out.mutable_capabilities());
    const auto decision = runtime.decisions().info();
    if (decision.decisions)
        capabilities(decision.decision_capabilities, *out.mutable_decision_capabilities());
    out.set_thinking(info.chat.thinking);
    out.mutable_reasoning_effort_values()->Assign(info.chat.reasoning_effort_values.begin(),
                                                  info.chat.reasoning_effort_values.end());
    out.set_mtp_available(info.mtp_available);
    out.set_duplex(info.duplex);
    out.set_probability(info.probability);
    auto& metrics = *out.mutable_metrics();
    for (const auto* group : {&snapshot.engine, &snapshot.session})
        for (const auto& [key, value] : *group)
            if (std::isfinite(value))
                metrics[key] = value;
    metrics["active_requests"] = static_cast<double>(snapshot.requests);
    auto gpu = resident(snapshot);
    auto ram = host_ram(snapshot);
    if (&runtime.engine() != &runtime.decisions()) {
        const auto paired = runtime.decisions().snapshot();
        gpu += resident(paired);
        ram += host_ram(paired);
    }
    instance.set_reserved_vram_bytes(gpu);
    instance.set_reserved_ram_bytes(ram);
}

void telemetry(const Runtime& runtime, WorkerTelemetrySnapshot& output, bool include_static) {
    const auto snapshot = runtime.engine().snapshot();
    const auto id = runtime_instance_id(runtime);
    if (include_static) {
        auto* initial = output.mutable_static_snapshot();
        initial->set_host_version(TYLOINFER_HOST_VERSION);
        auto* instance = initial->add_instances();
        *instance = runtime.ready();
        calibrate_ready(runtime, snapshot, *instance);
    }

    auto* dynamic = output.mutable_dynamic_metrics();
    dynamic->set_sampled_at_unix_ms(rpc::unix_ms());
    auto* instance_metrics = dynamic->add_instances();
    instance_metrics->set_instance_id(id);
    instance_metrics->set_active_requests(
        static_cast<std::int32_t>(std::min<std::size_t>(snapshot.requests, std::numeric_limits<std::int32_t>::max())));
    if (snapshot.last_request)
        instance_metrics->set_tokens_per_second(snapshot.last_request->average_decode_tps);
    const auto bytes = [&](const std::string& key) { return nonnegative_metric(snapshot.engine, key); };
    instance_metrics->set_kv_cache_bytes(bytes("kv_cache_bytes"));
    instance_metrics->set_prefix_cache_bytes(nonnegative_metric(snapshot.session, "prefix_cache_bytes"));

#if TYLOINFER_WORKER_CUDA
    constexpr auto backend = BACKEND_KIND_CUDA;
#elif TYLOINFER_WORKER_METAL
    constexpr auto backend = BACKEND_KIND_METAL;
#else
    constexpr auto backend = BACKEND_KIND_CPU;
#endif
    const auto& devices = runtime.spec().placement().devices();
    for (int i = 0; i < std::max(1, devices.size()); ++i) {
        auto* device = dynamic->add_devices();
        auto* identity = device->mutable_device();
        if (!devices.empty())
            *identity = devices.Get(i);
        identity->set_backend(backend);
        if (!identity->has_index())
            identity->set_index(0);
        const auto prefix = "gpu_" + std::to_string(backend == BACKEND_KIND_CUDA ? i : identity->index()) + "_";
        auto gpu = nonnegative_metric(snapshot.engine, prefix + "resident_bytes", devices.size() <= 1 ? resident(snapshot) : 0);
        if (i == 0 && &runtime.engine() != &runtime.decisions())
            gpu += resident(runtime.decisions().snapshot());
        device->set_used_vram_bytes(gpu);
        device->set_kv_cache_bytes(bytes(prefix + "kv_bytes"));
        device->set_prefix_cache_bytes(bytes(prefix + "prefix_cache_bytes"));
    }
}

} // namespace

WorkerControl::WorkerControl(std::function<void()> request_stop) : request_stop_(std::move(request_stop)) {}
WorkerControl::~WorkerControl() {
    try {
        shutdown(0);
    } catch (...) {
    }
}

void WorkerControl::authenticate(grpc::ServerBuilder& builder, const std::string& token) {
    if (token.empty())
        return;
    auth_.emplace(token);
    builder.experimental().SetInterceptorCreators(auth_->make_interceptor_creators());
}

Status WorkerControl::authorize(const ServerContext& context) const {
    return auth_ ? auth_->check(context) : Status::OK;
}

std::shared_ptr<Runtime> WorkerControl::acquire(grpc::ServerContext* stream) {
    std::lock_guard lock(mutex_);
    if (stopping_ || transitioning_ || !runtime_)
        return {};
    if (stream)
        streams_.insert(stream);
    ++active_;
    auto held = runtime_;
    auto* raw = held.get();
    return std::shared_ptr<Runtime>(raw, [this, stream, held = std::move(held)](Runtime*) mutable {
        held.reset();
        release(stream);
    });
}

void WorkerControl::release(grpc::ServerContext* stream) {
    std::lock_guard lock(mutex_);
    if (stream)
        streams_.erase(stream);
    if (active_ > 0)
        --active_;
    wake_.notify_all();
}

bool WorkerControl::stopping() const {
    std::lock_guard lock(mutex_);
    return stopping_;
}

bool WorkerControl::wait_for_lease(std::chrono::milliseconds timeout) {
    std::unique_lock lock(mutex_);
    return wake_.wait_for(lock, timeout, [this] { return leased_ || stopping_; });
}

bool WorkerControl::shutdown(std::int32_t grace_ms) {
    if (grace_ms < 0)
        grace_ms = 0;
    std::shared_ptr<Runtime> old;
    std::shared_ptr<Runtime> active_runtime;
    std::function<void()> stop;
    bool drained = false;
    {
        std::unique_lock lock(mutex_);
        if (shutdown_started_) {
            wake_.wait(lock, [this] { return !shutdown_started_; });
            return last_shutdown_drained_;
        }
        if (stopping_)
            return last_shutdown_drained_;
        shutdown_started_ = true;
        stopping_ = true;
        wake_.notify_all();
        active_runtime = runtime_;
        // A client can leave a streaming handler blocked in Read without submitting any engine work.
        for (auto* stream : streams_)
            stream->TryCancel();
    }
    if (active_runtime) {
        try {
            active_runtime->engine().cancel_all();
        } catch (...) {
        }
        if (&active_runtime->decisions() != &active_runtime->engine()) {
            try {
                active_runtime->decisions().cancel_all();
            } catch (...) {
            }
        }
    }
    {
        std::unique_lock lock(mutex_);
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(grace_ms);
        drained = wake_.wait_until(lock, deadline, [this] { return active_ == 0 && !transitioning_; });
        old = std::move(runtime_);
        stop = request_stop_;
    }
    // On timeout, active handlers still own the runtime. Its last owner drains it.
    if (old && drained) {
        try {
            old->stop();
        } catch (...) {
        }
    }
    old.reset();
    if (stop)
        stop();
    {
        std::lock_guard lock(mutex_);
        last_shutdown_drained_ = drained;
        shutdown_started_ = false;
        wake_.notify_all();
    }
    return drained;
}

bool WorkerControl::valid_instance(const Runtime& runtime, const std::string& instance_id) const {
    return instance_id == runtime_instance_id(runtime);
}

Status WorkerControl::load(ServerContext& context, const LoadSpec& spec, grpc::ServerWriter<LoadEvent>& writer,
                           bool replace) {
    if (!valid_spec(spec))
        return reject(context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, "Invalid load specification",
                      "source.model_path");

    std::shared_ptr<Runtime> old;
    {
        std::unique_lock lock(mutex_);
        if (stopping_)
            return reject(context, StatusCode::FAILED_PRECONDITION, ERROR_CODE_INSTANCE_BUSY, "Worker is stopping");
        if (transitioning_)
            return reject(context, StatusCode::UNAVAILABLE, ERROR_CODE_INSTANCE_BUSY, "Worker is transitioning");
        if ((replace && !runtime_) || (!replace && runtime_))
            return reject(context, replace ? StatusCode::FAILED_PRECONDITION : StatusCode::ALREADY_EXISTS,
                          ERROR_CODE_INSTANCE_BUSY,
                          replace ? "Worker is not initialized" : "Worker is already initialized");
        transitioning_ = true;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(10);
        if (!wake_.wait_until(lock, deadline, [this] { return stopping_ || active_ == 0; })) {
            transitioning_ = false;
            wake_.notify_all();
            return reject(context, StatusCode::DEADLINE_EXCEEDED, ERROR_CODE_INSTANCE_BUSY,
                          "Active worker requests did not drain");
        }
        if (stopping_ || context.IsCancelled()) {
            transitioning_ = false;
            wake_.notify_all();
            return Status::CANCELLED;
        }
        old = std::move(runtime_);
    }
    if (old) {
        try {
            old->stop();
        } catch (const std::exception& error) {
            std::lock_guard lock(mutex_);
            transitioning_ = false;
            wake_.notify_all();
            return exception_status(context, error);
        }
    }
    old.reset();

    bool cancelled = false;
    std::optional<LoadEvent> ready;
    try {
        auto emit = [&](const LoadEvent& event) {
            if (event.has_ready()) {
                ready = event;
                return !context.IsCancelled();
            }
            cancelled = context.IsCancelled() || !writer.Write(event);
            return !cancelled;
        };
        auto next = std::make_shared<Runtime>(spec, emit);
        if (ready) {
            calibrate_ready(*next, next->engine().snapshot(), *ready->mutable_ready());
            cancelled = context.IsCancelled() || !writer.Write(*ready);
        }
        if (cancelled || context.IsCancelled()) {
            next->stop();
            std::lock_guard lock(mutex_);
            transitioning_ = false;
            wake_.notify_all();
            return Status::CANCELLED;
        }
        bool abort = false;
        {
            std::lock_guard lock(mutex_);
            if (stopping_) {
                transitioning_ = false;
                wake_.notify_all();
                abort = true;
            } else {
                runtime_ = std::move(next);
                transitioning_ = false;
                wake_.notify_all();
            }
        }
        if (abort) {
            next->stop();
            return Status::CANCELLED;
        }
        return Status::OK;
    } catch (const std::exception& error) {
        std::lock_guard lock(mutex_);
        transitioning_ = false;
        wake_.notify_all();
        return exception_status(context, error);
    }
}

Status WorkerControl::AttachLease(ServerContext* context, grpc::ServerReaderWriter<LeasePong, LeasePing>* stream) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    {
        std::lock_guard lock(mutex_);
        if (leased_ || stopping_)
            return {StatusCode::ALREADY_EXISTS, "Worker already has an owner"};
        leased_ = true;
        wake_.notify_all();
    }
    LeasePing ping;
    while (stream->Read(&ping)) {
        LeasePong pong;
        pong.set_sequence(ping.sequence());
        pong.set_acknowledged_at_unix_ms(rpc::unix_ms());
        if (!stream->Write(pong))
            break;
    }
    if (!stopping())
        shutdown(kDefaultGraceMs);
    return context->IsCancelled() ? Status::CANCELLED : Status::OK;
}

Status WorkerControl::Initialize(ServerContext* context, const LoadSpec* request,
                                 grpc::ServerWriter<LoadEvent>* writer) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    if (!request)
        return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, "Missing load specification");
    return load(*context, *request, *writer, false);
}

Status WorkerControl::Reload(ServerContext* context, const ReloadWorkerRequest* request,
                             grpc::ServerWriter<LoadEvent>* writer) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    if (!request || !request->has_replacement())
        return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC,
                      "Missing replacement load specification", "replacement");
    return load(*context, request->replacement(), *writer, true);
}

Status WorkerControl::UpdateMemoryBudget(ServerContext* context, const UpdateMemoryBudgetRequest* request,
                                         MemoryBudgetResponse* response) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    auto runtime = acquire();
    if (!runtime)
        return reject(*context, StatusCode::FAILED_PRECONDITION, ERROR_CODE_INSTANCE_NOT_FOUND, "Worker is not ready");
    if (!valid_instance(*runtime, request->instance_id()))
        return reject(*context, StatusCode::NOT_FOUND, ERROR_CODE_INSTANCE_NOT_FOUND, "Instance not found",
                      "instance_id");
    if (!request->has_gpu_budget_bytes() && !request->has_ram_budget_bytes() && !request->has_resident_budget_bytes())
        return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, "No memory budget was provided");
    try {
        const auto& engine = runtime->engine();
        auto metrics = engine.snapshot();
        if (request->has_resident_budget_bytes() || request->has_gpu_budget_bytes()) {
            engine::SessionCommand command;
            command.kind = engine::SessionCommand::Kind::memory_budget;
            command.bytes = request->has_resident_budget_bytes()
                                ? request->resident_budget_bytes()
                                : nonnegative_metric(metrics.engine, "resident_memory_budget_bytes");
            if (request->has_gpu_budget_bytes())
                command.weight_bytes = request->gpu_budget_bytes();
            engine.session(command);
        }
        if (request->has_ram_budget_bytes()) {
            engine::SessionCommand cache;
            cache.kind = engine::SessionCommand::Kind::budget;
            cache.bytes = nonnegative_metric(metrics.session, "prefix_cache_max_bytes");
            cache.ram_bytes = request->ram_budget_bytes();
            engine.session(cache);
        }
        metrics = engine.snapshot();
        response->set_instance_id(runtime_instance_id(*runtime));
        response->set_gpu_budget_bytes(nonnegative_metric(metrics.engine, "resident_weight_budget_bytes"));
        response->set_ram_budget_bytes(nonnegative_metric(metrics.session, "prefix_cache_ram_max_bytes"));
        response->set_resident_budget_bytes(nonnegative_metric(metrics.engine, "resident_memory_budget_bytes"));
        return Status::OK;
    } catch (const std::exception& error) {
        return exception_status(*context, error);
    }
}

Status WorkerControl::ManageCache(ServerContext* context, const ManageCacheRequest* request,
                                  ManageCacheResponse* response) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    auto runtime = acquire();
    if (!runtime)
        return reject(*context, StatusCode::FAILED_PRECONDITION, ERROR_CODE_INSTANCE_NOT_FOUND, "Worker is not ready");
    if (!valid_instance(*runtime, request->instance_id()))
        return reject(*context, StatusCode::NOT_FOUND, ERROR_CODE_INSTANCE_NOT_FOUND, "Instance not found",
                      "instance_id");
    try {
        engine::SessionCommand command;
        switch (request->operation()) {
        case CACHE_OPERATION_CLEAR:
            command.kind = engine::SessionCommand::Kind::clear;
            break;
        case CACHE_OPERATION_TRIM:
            command.kind = engine::SessionCommand::Kind::trim;
            command.bytes = request->budget_bytes();
            break;
        case CACHE_OPERATION_REFRESH:
            command.kind = engine::SessionCommand::Kind::refresh;
            break;
        case CACHE_OPERATION_SET_BUDGET:
            command.kind = engine::SessionCommand::Kind::budget;
            if (!request->has_budget_bytes())
                return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC,
                              "SET_BUDGET requires budget_bytes", "budget_bytes");
            command.bytes = request->budget_bytes();
            if (request->has_ram_budget_bytes())
                command.ram_bytes = request->ram_budget_bytes();
            if (request->has_disk_budget_bytes())
                command.disk_bytes = request->disk_budget_bytes();
            break;
        default:
            return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, "Unknown cache operation",
                          "operation");
        }
        const auto used = [&] {
            const auto snapshot = runtime->engine().snapshot();
            return nonnegative_metric(snapshot.session, "prefix_cache_bytes") +
                   nonnegative_metric(snapshot.session, "prefix_cache_disk_bytes");
        };
        const auto before = used();
        runtime->engine().session(command);
        const auto remaining = used();
        response->set_instance_id(runtime_instance_id(*runtime));
        response->set_affected_bytes(before - std::min(before, remaining));
        response->set_remaining_bytes(remaining);
        return Status::OK;
    } catch (const std::exception& error) {
        return exception_status(*context, error);
    }
}

Status WorkerControl::ManageSession(ServerContext* context, const ManageSessionRequest* request,
                                    ManageSessionResponse* response) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    auto runtime = acquire();
    if (!runtime)
        return reject(*context, StatusCode::FAILED_PRECONDITION, ERROR_CODE_INSTANCE_NOT_FOUND, "Worker is not ready");
    if (!valid_instance(*runtime, request->instance_id()))
        return reject(*context, StatusCode::NOT_FOUND, ERROR_CODE_INSTANCE_NOT_FOUND, "Instance not found",
                      "instance_id");
    if (request->session_id().empty())
        return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, "Missing session_id",
                      "session_id");
    try {
        std::string state;
        switch (request->operation()) {
        case SESSION_OPERATION_FORK: {
            if (!request->has_parent_session_id() || request->parent_session_id().empty())
                return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC,
                              "FORK requires parent_session_id", "parent_session_id");
            engine::SessionCommand command;
            command.kind = engine::SessionCommand::Kind::fork;
            command.source = request->parent_session_id();
            command.target = request->session_id();
            runtime->engine().session(command);
            state = "forked";
            break;
        }
        case SESSION_OPERATION_CLOSE: {
            engine::SessionCommand command;
            command.kind = engine::SessionCommand::Kind::close;
            command.source = request->session_id();
            runtime->engine().session(command);
            state = "closed";
            break;
        }
        case SESSION_OPERATION_CANCEL:
            runtime->engine().cancel_session(request->session_id());
            if (&runtime->decisions() != &runtime->engine())
                runtime->decisions().cancel_session(request->session_id());
            state = "cancelled";
            break;
        default:
            return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, "Unknown session operation",
                          "operation");
        }
        response->set_instance_id(runtime_instance_id(*runtime));
        response->set_session_id(request->session_id());
        response->set_state(state);
        return Status::OK;
    } catch (const std::exception& error) {
        return exception_status(*context, error);
    }
}

Status WorkerControl::GetTelemetry(ServerContext* context, const WorkerTelemetryRequest* request,
                                   WorkerTelemetrySnapshot* response) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    auto runtime = acquire();
    if (!runtime)
        return reject(*context, StatusCode::FAILED_PRECONDITION, ERROR_CODE_INSTANCE_NOT_FOUND, "Worker is not ready");
    try {
        telemetry(*runtime, *response, request->include_static());
        return Status::OK;
    } catch (const std::exception& error) {
        return exception_status(*context, error);
    }
}

Status WorkerControl::Shutdown(ServerContext* context, const ShutdownRequest* request, ShutdownResponse* response) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    try {
        const auto drained = shutdown(request ? grace(*request) : kDefaultGraceMs);
        response->set_drained(drained);
        return Status::OK;
    } catch (const std::exception& error) {
        return exception_status(*context, error);
    }
}

} // namespace tyloi::worker
