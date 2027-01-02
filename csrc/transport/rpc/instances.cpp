#include "instances.h"
#include "config.h"
#include "transport.h"
#include "wire.h"
#include "worker.grpc.pb.h"

#include <algorithm>
#include <chrono>
#include <filesystem>
#include <optional>
#include <thread>
#include <type_traits>

namespace tyloi::rpc {
namespace {
using namespace std::chrono_literals;
using grpc::ServerContext;
using grpc::Status;
using grpc::StatusCode;
using Clock = std::chrono::system_clock;
constexpr auto grace_period = 10s;

Status reject(ServerContext& ctx, StatusCode status, ErrorCode code, const std::string& message, const std::string& id,
              const std::string& reason = {}) {
    ErrorDetail detail;
    detail.set_code(code);
    detail.set_message(message);
    (*detail.mutable_metadata())["instance_id"] = id;
    if (!reason.empty())
        (*detail.mutable_metadata())["reason"] = reason;
    return failure(ctx, status, detail);
}

Status relay(ServerContext& ctx, const grpc::ClientContext& downstream, const Status& status) {
    if (auto detail = read_error(downstream, status))
        ctx.AddTrailingMetadata(error_metadata_key, detail->SerializeAsString());
    return status;
}

Status missing(ServerContext& ctx, const std::string& id) {
    return reject(ctx, StatusCode::NOT_FOUND, ERROR_CODE_INSTANCE_NOT_FOUND, "Instance not found", id);
}

Status busy(ServerContext& ctx, const std::string& id) {
    return reject(ctx, StatusCode::ABORTED, ERROR_CODE_INSTANCE_BUSY, "Instance is changing state", id);
}

std::string visible_devices(const LoadSpec& spec) {
    std::string indices;
    for (const auto& device : spec.placement().devices()) {
        if (!device.has_index() || device.index() < 0 || !device.uuid().empty())
            throw std::invalid_argument("Worker placement requires non-negative device indices");
        if (!indices.empty())
            indices += ',';
        indices += std::to_string(device.index());
    }
    return indices;
}

void prepare_reservation(const HardwareInfo& sample, const LoadSpec& spec, PlanModelRequest& request) {
    *request.mutable_load_spec() = spec;
    snapshot(sample, *request.mutable_hardware());
    if (spec.kv().placement() == KV_PLACEMENT_MODE_AUTO_SSD) {
        const auto& directory =
            spec.kv().qsa_ssd_directory().empty() ? spec.prefix_cache().directory() : spec.kv().qsa_ssd_directory();
        auto path =
            directory.empty()
                ? std::filesystem::temp_directory_path()
                : std::filesystem::absolute(std::filesystem::path(std::u8string(directory.begin(), directory.end())));
        while (path.has_relative_path() && !std::filesystem::exists(path))
            path = path.parent_path();
        request.set_ssd_available_bytes(std::filesystem::space(path).available);
    }
}

bool matches(const WatchTelemetryRequest& request, const std::string& id) {
    const auto& ids = request.instance_ids();
    return ids.empty() || std::find(ids.begin(), ids.end(), id) != ids.end();
}
} // namespace

struct Instances::Entry {
    explicit Entry(std::string key) : id(std::move(key)) { info.set_instance_id(id); }
    std::string id;
    InstanceSnapshot info;
    std::mutex change;
    std::unique_ptr<WorkerProcess> process;
    Channels channels;
    std::unique_ptr<WorkerControlService::Stub> stub;
    grpc::ClientContext lease;
    bool expected = false, exited = false, attached = false, disconnected = false;
    std::jthread reader;

    void authenticate(grpc::ClientContext& context) const {
        if (!process->token().empty())
            context.AddMetadata("authorization", "Bearer " + process->token());
    }

    void calibrate(const Control& control, const WorkerTelemetrySnapshot& sample, const InstanceSnapshot& ready) {
        if (ready.has_runtime())
            *info.mutable_runtime() = ready.runtime();
        DeviceBytes measured;
        std::uint64_t total = 0;
        for (const auto& device : sample.dynamic_metrics().devices()) {
            measured.emplace_back(device.device().has_uuid() ? device.device().uuid()
                                                             : std::to_string(device.device().index()),
                                  device.used_vram_bytes());
            total += device.used_vram_bytes();
        }
        const bool sampled = !sample.dynamic_metrics().devices().empty();
        control.calibrate(id, measured, sampled ? ready.reserved_ram_bytes() : 0);
        if (sampled)
            info.set_reserved_vram_bytes(total);
        else if (ready.reserved_vram_bytes())
            info.set_reserved_vram_bytes(ready.reserved_vram_bytes());
        if (sampled)
            info.set_reserved_ram_bytes(ready.reserved_ram_bytes());
        else if (ready.reserved_ram_bytes())
            info.set_reserved_ram_bytes(ready.reserved_ram_bytes());
    }

    WorkerTelemetrySnapshot sample(bool include_static = false) const {
        grpc::ClientContext ctx;
        authenticate(ctx);
        ctx.set_deadline(Clock::now() + 500ms);
        WorkerTelemetryRequest request;
        request.set_include_static(include_static);
        WorkerTelemetrySnapshot response;
        if (!stub->GetTelemetry(&ctx, request, &response).ok())
            response.Clear();
        return response;
    }
};

Instances::Instances(Control control) : control_(std::move(control)) {}

Instances::~Instances() {
    std::vector<Worker> pending;
    {
        std::lock_guard lock(mutex_);
        for (const auto& [_, worker] : workers_)
            pending.push_back(worker);
    }
    std::vector<std::future<Status>> drains;
    for (auto& worker : pending)
        drains.push_back(std::async(std::launch::async, &Instances::shutdown, this, worker, grace_period));
    for (auto& drain : drains)
        drain.wait();
    for (auto& monitor : monitors_)
        monitor.wait();
}

void Instances::stop() {
    std::lock_guard lock(mutex_);
    stopping_ = true;
    wake_.notify_all();
}

Instances::Worker Instances::find(const std::string& id) {
    std::lock_guard lock(mutex_);
    auto it = workers_.find(id);
    return it == workers_.end() ? nullptr : it->second;
}

Route Instances::lookup(const std::string& id) {
    std::lock_guard lock(mutex_);
    auto it = workers_.find(id);
    if (stopping_ || it == workers_.end() || it->second->info.state() != "ACTIVE")
        return {};
    return {it->second->channels.inference, it->second->process->token()};
}

void Instances::collect() {
    std::erase_if(monitors_, [](auto& monitor) { return monitor.wait_for(0s) == std::future_status::ready; });
}

void Instances::monitor(Worker worker) {
    const auto code = worker->process->wait();
    worker->lease.TryCancel();
    std::lock_guard lock(mutex_);
    worker->exited = true;
    control_.release(worker->id);
    workers_.erase(worker->id);
    if (!worker->expected && !stopping_) {
        auto& event = crashes_.emplace_back();
        event.set_code(ERROR_CODE_WORKER_CRASHED);
        event.set_message("Worker exited unexpectedly");
        (*event.mutable_metadata())["instance_id"] = worker->id;
        (*event.mutable_metadata())["exit_code"] = std::to_string(code);
        (*event.mutable_metadata())["event"] = "INSTANCE_CRASHED";
        ++next_crash_;
        if (crashes_.size() > 256)
            crashes_.pop_front();
    }
    wake_.notify_all();
}

Status Instances::shutdown(const Worker& worker, std::chrono::milliseconds grace) {
    {
        std::lock_guard lock(mutex_);
        if (worker->exited)
            return Status::OK;
        worker->expected = true;
        worker->info.set_state("UNLOADING");
    }
    const auto deadline = Clock::now() + grace;
    Status status;
    if (worker->stub) {
        grpc::ClientContext ctx;
        worker->authenticate(ctx);
        ctx.set_deadline(deadline);
        ShutdownRequest request;
        request.set_grace_ms(static_cast<int>(grace.count()));
        ShutdownResponse response;
        status = worker->stub->Shutdown(&ctx, request, &response);
        if (status.ok() && !response.drained())
            status = {StatusCode::DEADLINE_EXCEEDED, "Worker did not drain"};
    }
    worker->lease.TryCancel();
    std::unique_lock lock(mutex_);
    if (!wake_.wait_until(lock, deadline, [&] { return worker->exited; })) {
        lock.unlock();
        worker->process->terminate();
        lock.lock();
        wake_.wait(lock, [&] { return worker->exited; });
        return {StatusCode::DEADLINE_EXCEEDED, "Worker exceeded shutdown grace period"};
    }
    return status;
}

Status Instances::ListInstances(ServerContext* context, const ListInstancesRequest* request,
                                ListInstancesResponse* response) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    if (request->page_size() < 0)
        return {StatusCode::INVALID_ARGUMENT, "Invalid page size"};
    const auto limit = request->page_size() ? std::min(1024, request->page_size()) : 1024;
    std::lock_guard lock(mutex_);
    auto it = workers_.upper_bound(request->page_token());
    for (; it != workers_.end() && response->instances_size() < limit; ++it)
        *response->add_instances() = it->second->info;
    if (it != workers_.end())
        response->set_next_page_token(std::prev(it)->first);
    return Status::OK;
}

Status Instances::LoadInstance(ServerContext* context, const LoadSpec* request, grpc::ServerWriter<LoadEvent>* writer) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    return load(*context, *request, false, *writer);
}

Status Instances::ReloadInstance(ServerContext* context, const ReloadInstanceRequest* request,
                                 grpc::ServerWriter<LoadEvent>* writer) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    auto replacement = request->replacement();
    if (request->instance_id().empty() ||
        (replacement.has_instance_id() && replacement.instance_id() != request->instance_id()))
        return {StatusCode::INVALID_ARGUMENT, "Reload must target one instance"};
    replacement.set_instance_id(request->instance_id());
    return load(*context, std::move(replacement), true, *writer);
}

Status Instances::load(ServerContext& ctx, LoadSpec spec, bool reload, grpc::ServerWriter<LoadEvent>& writer) {
    if (!spec.has_instance_id()) {
        std::lock_guard lock(mutex_);
        do
            spec.set_instance_id("instance-" + std::to_string(next_id_++));
        while (workers_.contains(spec.instance_id()));
    }
    const auto& id = spec.instance_id();
    if (id.empty() || id.size() > 256 || id.find('\0') != std::string::npos)
        return reject(ctx, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, "Invalid instance ID", id);
    Worker worker = reload ? find(id) : std::make_shared<Entry>(id);
    if (!worker)
        return missing(ctx, id);
    std::unique_lock barrier(worker->change, std::try_to_lock);
    if (!barrier)
        return busy(ctx, id);
    bool admitted = false, monitored = reload;
    auto rollback = [&](Status status) {
        if (admitted) {
            if (monitored) {
                shutdown(worker, grace_period);
            } else {
                if (worker->process) {
                    worker->process->terminate();
                    worker->process->wait();
                }
                std::lock_guard lock(mutex_);
                control_.release(id);
                workers_.erase(id);
            }
        }
        return status;
    };
    try {
        const auto devices = visible_devices(spec);
        PlanModelRequest reservation;
        const auto hardware = control_.hardware();
        prepare_reservation(hardware, spec, reservation);
        auto prepared = prepare_plan(control_, reservation, reservation.hardware());
        PlanResult plan;
        {
            std::lock_guard lock(mutex_);
            if (stopping_ || ctx.IsCancelled())
                return Status::CANCELLED;
            if (reload) {
                if (worker->exited)
                    return missing(ctx, id);
                if (worker->info.state() != "ACTIVE")
                    return busy(ctx, id);
                if (devices != visible_devices(worker->info.effective_load_spec().effective()))
                    return reject(ctx, StatusCode::FAILED_PRECONDITION, ERROR_CODE_INVALID_SPEC,
                                  "Changing visible devices requires a new worker", id);
            } else if (workers_.contains(id)) {
                return reject(ctx, StatusCode::ALREADY_EXISTS, ERROR_CODE_INSTANCE_BUSY, "Instance already exists", id);
            }
            write_plan(control_.plan(std::move(prepared), id, hardware), reservation, reservation.hardware(), plan);
            if (!plan.feasible()) {
                const auto reason = plan.blocking_reasons(0);
                const auto code = reason == "model_context_limit"      ? ERROR_CODE_CONTEXT_EXCEEDED
                                  : reason == "memory_limit"           ? ERROR_CODE_VRAM_INSUFFICIENT
                                  : reason == "kv_memory_insufficient" ? ERROR_CODE_RAM_INSUFFICIENT
                                                                       : ERROR_CODE_INVALID_SPEC;
                return reject(ctx, StatusCode::FAILED_PRECONDITION, code, "Load blocked: " + reason, id, reason);
            }
            admitted = true;
            worker->info.set_state(reload ? "RELOADING" : "SPAWNING");
            worker->info.set_model_path(spec.source().model_path());
            worker->info.set_reserved_ram_bytes(plan.required_ram_bytes());
            std::uint64_t total = 0;
            for (const auto& device : plan.per_device())
                total += device.total_required_bytes();
            worker->info.set_reserved_vram_bytes(total);
            *worker->info.mutable_effective_load_spec() = plan.projected_spec();
            if (!reload)
                workers_.emplace(id, worker);
        }
        if (!reload) {
            if (ctx.IsCancelled())
                return rollback(Status::CANCELLED);
            // Linux delivers PDEATHSIG when the spawning thread exits. A gRPC poller
            // may retire between calls, so the reaper must also launch the child.
            std::promise<void> launched;
            auto started = launched.get_future();
            {
                std::lock_guard lock(mutex_);
                collect();
                monitors_.reserve(monitors_.size() + 1);
                monitors_.push_back(std::async(
                    std::launch::async, [this, entry = worker, devices, signal = std::move(launched)]() mutable {
                        try {
                            entry->process = control_.spawn(devices);
                            entry->channels = make_channels(entry->process->address());
                            entry->stub = WorkerControlService::NewStub(entry->channels.control);
                            entry->authenticate(entry->lease);
                            entry->lease.set_wait_for_ready(true);
                        } catch (...) {
                            signal.set_exception(std::current_exception());
                            entry.reset();
                            return;
                        }
                        signal.set_value();
                        monitor(std::move(entry));
                    }));
            }
            started.get();
            monitored = true;
            // The lease is independent of the loading RPC and remains open until either process exits.
            worker->reader = std::jthread([this, entry = worker.get()] {
                auto stream = entry->stub->AttachLease(&entry->lease);
                LeasePing ping;
                ping.set_sequence(1);
                ping.set_sent_at_unix_ms(unix_ms());
                LeasePong pong;
                if (stream->Write(ping) && stream->Read(&pong) && pong.sequence() == ping.sequence()) {
                    {
                        std::lock_guard lock(mutex_);
                        entry->attached = true;
                        wake_.notify_all();
                    }
                    while (stream->Read(&pong)) {
                    }
                }
                stream->Finish();
                std::unique_lock lock(mutex_);
                entry->disconnected = true;
                wake_.notify_all();
                if (!entry->expected && !entry->exited) {
                    entry->info.set_state("DISCONNECTED");
                    if (!wake_.wait_for(lock, grace_period, [&] { return entry->exited; })) {
                        lock.unlock();
                        entry->process->terminate();
                    }
                }
            });
            std::unique_lock lock(mutex_);
            const auto deadline = std::chrono::steady_clock::now() + grace_period;
            while (!worker->attached && !worker->disconnected && !worker->exited && !stopping_ && !ctx.IsCancelled() &&
                   std::chrono::steady_clock::now() < deadline)
                wake_.wait_for(lock, 50ms);
            if (stopping_ || ctx.IsCancelled() || worker->disconnected || worker->exited || !worker->attached) {
                lock.unlock();
                return rollback(ctx.IsCancelled() ? Status::CANCELLED
                                                  : reject(ctx, StatusCode::UNAVAILABLE, ERROR_CODE_WORKER_CRASHED,
                                                           "Could not attach worker lease", id));
            }
            worker->info.set_state("INITIALIZING");
        }
        auto child = grpc::ClientContext::FromServerContext(ctx);
        worker->authenticate(*child);
        const auto& effective = plan.projected_spec().effective();
        std::unique_ptr<grpc::ClientReader<LoadEvent>> stream;
        if (reload) {
            ReloadWorkerRequest request;
            *request.mutable_replacement() = effective;
            stream = worker->stub->Reload(child.get(), request);
        } else {
            stream = worker->stub->Initialize(child.get(), effective);
        }
        LoadEvent event;
        InstanceSnapshot ready;
        bool failed = false;
        while (stream->Read(&event)) {
            if (event.has_ready()) {
                ready = event.ready();
                continue;
            }
            if (event.has_error())
                failed = true;
            if (!writer.Write(event)) {
                child->TryCancel();
                failed = true;
                break;
            }
        }
        const auto status = stream->Finish();
        if (!status.ok())
            return rollback(relay(ctx, *child, status));
        if (ctx.IsCancelled())
            return rollback(Status::CANCELLED);
        if (failed || ready.instance_id() != id)
            return rollback(
                reject(ctx, StatusCode::INTERNAL, ERROR_CODE_WORKER_CRASHED, "Worker did not become ready", id));
        const auto sample = worker->sample();
        event.Clear();
        {
            std::unique_lock lock(mutex_);
            if (worker->exited || worker->disconnected || stopping_) {
                lock.unlock();
                return rollback(
                    reject(ctx, StatusCode::UNAVAILABLE, ERROR_CODE_WORKER_CRASHED, "Worker lost during load", id));
            }
            worker->calibrate(control_, sample, ready);
            auto& info = worker->info;
            if (ready.effective_load_spec().has_effective()) {
                auto& projection = *info.mutable_effective_load_spec();
                *projection.mutable_effective() = ready.effective_load_spec().effective();
                for (const auto& adjustment : ready.effective_load_spec().adjustments())
                    *projection.add_adjustments() = adjustment;
            }
            info.set_loaded_at_unix_ms(unix_ms());
            info.set_state("ACTIVE");
            *event.mutable_ready() = info;
        }
        if (!writer.Write(event))
            return rollback(Status::CANCELLED);
        return Status::OK;
    } catch (const planning::Error& e) {
        return rollback(reject(
            ctx, e.code == "model_not_found" ? StatusCode::NOT_FOUND : StatusCode::FAILED_PRECONDITION,
            e.code == "model_not_found" ? ERROR_CODE_MODEL_NOT_FOUND : ERROR_CODE_INVALID_SPEC, e.what(), id, e.code));
    } catch (const std::invalid_argument& e) {
        return rollback(reject(ctx, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, e.what(), id));
    } catch (const std::exception& e) {
        return rollback(reject(ctx, admitted ? StatusCode::UNAVAILABLE : StatusCode::FAILED_PRECONDITION,
                               admitted ? ERROR_CODE_WORKER_CRASHED : ERROR_CODE_MODEL_UNSUPPORTED, e.what(), id));
    }
}

Status Instances::UnloadInstance(ServerContext* context, const UnloadInstanceRequest* request,
                                 UnloadInstanceResponse* response) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    if (request->grace_ms() < 0 || request->grace_ms() > 60'000)
        return {StatusCode::INVALID_ARGUMENT, "grace_ms must be between 0 and 60000"};
    auto worker = find(request->instance_id());
    if (!worker)
        return missing(*context, request->instance_id());
    std::unique_lock barrier(worker->change, std::try_to_lock);
    if (!barrier)
        return busy(*context, worker->id);
    auto status =
        shutdown(worker, request->has_grace_ms() ? std::chrono::milliseconds(request->grace_ms()) : grace_period);
    if (status.ok()) {
        auto& info = *response->mutable_instance();
        info = worker->info;
        info.set_state("REMOVED");
        info.set_reserved_vram_bytes(0);
        info.set_reserved_ram_bytes(0);
    }
    return status;
}

template <class Request, class Response, class Method>
Status Instances::change(ServerContext& ctx, const Request& request, Response& response, Method method) {
    if (auto status = authorize(ctx); !status.ok())
        return status;
    auto worker = find(request.instance_id());
    if (!worker)
        return missing(ctx, request.instance_id());
    std::unique_lock barrier(worker->change, std::try_to_lock);
    if (!barrier)
        return busy(ctx, worker->id);
    HardwareInfo hardware;
    if constexpr (std::is_same_v<Request, UpdateMemoryBudgetRequest>)
        hardware = control_.hardware();
    bool growing = false;
    {
        std::lock_guard lock(mutex_);
        if (worker->exited)
            return missing(ctx, worker->id);
        if (stopping_ || worker->info.state() != "ACTIVE")
            return busy(ctx, worker->id);
        if constexpr (std::is_same_v<Request, UpdateMemoryBudgetRequest>) {
            const auto& metrics = worker->info.runtime().metrics();
            const auto budget = [&](const char* key) -> std::uint64_t {
                auto at = metrics.find(key);
                return at != metrics.end() && at->second > 0 ? static_cast<std::uint64_t>(at->second) : 0;
            };
            const auto current = std::max({worker->info.reserved_vram_bytes(), budget("resident_weight_budget_bytes"),
                                           budget("resident_memory_budget_bytes")});
            const auto target = std::max(request.gpu_budget_bytes(), request.resident_budget_bytes());
            const auto ram = budget("prefix_cache_ram_max_bytes");
            const auto gpu_growth = target - std::min(current, target);
            const auto ram_growth = request.ram_budget_bytes() - std::min(ram, request.ram_budget_bytes());
            growing = gpu_growth || ram_growth;
            if (growing && !control_.reserve_budget(worker->id, hardware, gpu_growth, ram_growth))
                return reject(ctx, StatusCode::RESOURCE_EXHAUSTED,
                              gpu_growth ? ERROR_CODE_VRAM_INSUFFICIENT : ERROR_CODE_RAM_INSUFFICIENT,
                              "Memory budget exceeds pending reservations", worker->id);
        }
    }
    auto child = grpc::ClientContext::FromServerContext(ctx);
    worker->authenticate(*child);
    auto status = (worker->stub.get()->*method)(child.get(), request, &response);
    if constexpr (std::is_same_v<Request, UpdateMemoryBudgetRequest> || std::is_same_v<Request, ManageCacheRequest>) {
        const auto sample = status.ok() ? worker->sample(true) : WorkerTelemetrySnapshot{};
        std::lock_guard lock(mutex_);
        if (!worker->exited) {
            if (status.ok() && sample.static_snapshot().instances_size())
                worker->calibrate(control_, sample, sample.static_snapshot().instances(0));
            else if (growing && status.ok())
                control_.calibrate(worker->id, {}, 0);
            else if (growing)
                control_.rollback_budget(worker->id);
        }
    }
    return relay(ctx, *child, status);
}

Status Instances::ManageCache(ServerContext* context, const ManageCacheRequest* request,
                              ManageCacheResponse* response) {
    return change(*context, *request, *response, &WorkerControlService::Stub::ManageCache);
}

Status Instances::ManageSession(ServerContext* context, const ManageSessionRequest* request,
                                ManageSessionResponse* response) {
    return change(*context, *request, *response, &WorkerControlService::Stub::ManageSession);
}

Status Instances::UpdateMemoryBudget(ServerContext* context, const UpdateMemoryBudgetRequest* request,
                                     MemoryBudgetResponse* response) {
    return change(*context, *request, *response, &WorkerControlService::Stub::UpdateMemoryBudget);
}

Status Instances::WatchTelemetry(ServerContext* context, const WatchTelemetryRequest* request,
                                 grpc::ServerWriter<TelemetryEvent>* writer) {
    if (auto status = authorize(*context); !status.ok())
        return status;
    const auto interval = std::chrono::milliseconds(request->has_interval_ms() ? request->interval_ms() : 1000);
    if (interval < 1ms || interval > 60s)
        return {StatusCode::INVALID_ARGUMENT, "Invalid telemetry interval"};
    try {
        auto hardware = control_.hardware();
        TelemetryEvent event;
        auto& initial = *event.mutable_static_snapshot();
        initial.set_host_version(TYLOINFER_HOST_VERSION);
        snapshot(hardware, *initial.mutable_hardware());
        std::uint64_t cursor;
        {
            std::lock_guard lock(mutex_);
            cursor = next_crash_;
            for (const auto& [id, worker] : workers_)
                if (matches(*request, id))
                    *initial.add_instances() = worker->info;
        }
        auto next = std::chrono::steady_clock::now() + interval;
        while (writer->Write(event)) {
            event.Clear();
            std::vector<Worker> active;
            {
                std::unique_lock lock(mutex_);
                while (!stopping_ && !context->IsCancelled()) {
                    cursor = std::max<std::uint64_t>(cursor, next_crash_ - crashes_.size());
                    while (cursor < next_crash_) {
                        const auto& error = crashes_[cursor++ - (next_crash_ - crashes_.size())];
                        if (matches(*request, error.metadata().at("instance_id"))) {
                            *event.mutable_error() = error;
                            break;
                        }
                    }
                    const auto now = std::chrono::steady_clock::now();
                    if (event.has_error() || now >= next)
                        break;
                    wake_.wait_until(lock, std::min(next, now + 100ms));
                }
                if (stopping_ || context->IsCancelled())
                    break;
                if (event.has_error())
                    continue;
                for (const auto& [id, worker] : workers_)
                    if (worker->info.state() == "ACTIVE" && matches(*request, id))
                        active.push_back(worker);
            }
            next = std::chrono::steady_clock::now() + interval;
            control_.refresh(hardware);
            auto& frame = *event.mutable_dynamic_metrics();
            metrics(hardware, frame);
            for (const auto& worker : active) {
                if (context->IsCancelled())
                    return Status::CANCELLED;
                const auto snapshot = worker->sample(true);
                if (snapshot.static_snapshot().instances_size()) {
                    std::lock_guard lock(mutex_);
                    if (worker->info.state() == "ACTIVE" && !worker->exited)
                        *worker->info.mutable_runtime() = snapshot.static_snapshot().instances(0).runtime();
                }
                for (const auto& instance : snapshot.dynamic_metrics().instances())
                    *frame.add_instances() = instance;
                for (const auto& sample : snapshot.dynamic_metrics().devices()) {
                    for (auto& device : *frame.mutable_devices()) {
                        if (device.device().index() != sample.device().index() ||
                            device.device().backend() != sample.device().backend())
                            continue;
                        device.set_kv_cache_bytes(device.kv_cache_bytes() + sample.kv_cache_bytes());
                        device.set_prefix_cache_bytes(device.prefix_cache_bytes() + sample.prefix_cache_bytes());
                        break;
                    }
                }
            }
        }
        return Status::OK;
    } catch (const std::exception& e) {
        return {StatusCode::UNAVAILABLE, e.what()};
    }
}

} // namespace tyloi::rpc
