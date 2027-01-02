#include "auth.h"
#include "server.h"
#include "host.grpc.pb.h"
#include "transport.h"

#include <grpcpp/client_context.h>

#include <absl/log/absl_check.h>

#include <chrono>
#include <filesystem>
#include <fstream>
#include <future>
#include <string>
#include <string_view>
#include <thread>
#include <utility>
#include <vector>

#ifdef _WIN32
#include <windows.h>
#endif

namespace tyloi::host {
rpc::Control supervisor_control(const std::filesystem::path& worker);
}

namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;
using namespace tyloi;

struct LoadResult {
    std::string id;
    grpc::Status status;
};

class Harness final {
  public:
    explicit Harness(const fs::path& worker) {
        const auto suffix = std::chrono::steady_clock::now().time_since_epoch().count();
        root_ = fs::temp_directory_path() / ("tyloinfer-rpc-supervisor-" + std::to_string(suffix));
#ifndef _WIN32
        fs::create_directories(root_);
        fs::permissions(root_, fs::perms::owner_all, fs::perm_options::replace);
#endif
        try {
#ifdef _WIN32
            address_ = "127.0.0.1:0";
            endpoint_file_ = root_ / "host.endpoint.json";
#else
            address_ = "unix://" + (root_ / "host.sock").string();
#endif
            server_ = std::make_unique<rpc::Server>(address_, endpoint_file_, host::supervisor_control(worker));
#ifdef _WIN32
            const auto endpoint = rpc::read_endpoint(endpoint_file_, GetCurrentProcessId());
#else
            rpc::Endpoint endpoint{address_, {}};
#endif
            token_ = endpoint.token;
            channels_ = rpc::make_channels(endpoint.address);
            host_ = HostControlService::NewStub(channels_.control);
            inference_ = HostInferenceService::NewStub(channels_.inference);
        } catch (...) {
            server_.reset();
            fs::remove_all(root_);
            throw;
        }
    }

    ~Harness() {
        server_.reset();
        std::error_code error;
        fs::remove_all(root_, error);
    }

    fs::path model(const std::string& name) const {
        const auto path = root_ / name;
        std::ofstream output(path);
        output.put('\n');
        return path;
    }

    bool wait_marker(const fs::path& model_path, std::string_view suffix,
                     std::chrono::milliseconds timeout = 5s) const {
        const auto marker = model_path.string() + std::string(suffix);
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            if (fs::exists(marker))
                return true;
            std::this_thread::sleep_for(10ms);
        }
        return fs::exists(marker);
    }

    bool wait_empty(std::chrono::milliseconds timeout = 5s) {
        const auto deadline = std::chrono::steady_clock::now() + timeout;
        while (std::chrono::steady_clock::now() < deadline) {
            const auto [status, ids] = list();
            if (status.ok() && ids.empty())
                return true;
            std::this_thread::sleep_for(10ms);
        }
        const auto [status, ids] = list();
        return status.ok() && ids.empty();
    }

    void close_host() { server_.reset(); }

    LoadResult load(const std::string& id, const fs::path& path, int device = 0, bool cancel = false) {
        grpc::ClientContext context;
        authenticate(context);
        context.set_deadline(std::chrono::system_clock::now() + 5s);
        LoadSpec request;
        request.set_instance_id(id);
        request.mutable_placement()->add_devices()->set_index(device);
        request.mutable_context()->set_max_tokens(8);
        request.mutable_source()->set_model_path(path.string());
        auto reader = host_->LoadInstance(&context, request);
        LoadEvent event;
        if (cancel) {
            ABSL_CHECK(wait_marker(path, ".initialized"));
            context.TryCancel();
        }
        bool ready = false;
        while (reader->Read(&event)) {
            if (event.has_ready()) {
                ABSL_CHECK(event.ready().instance_id() == id);
                ready = true;
            }
        }
        auto status = reader->Finish();
        ABSL_CHECK(!status.ok() || ready);
        return {id, std::move(status)};
    }

    grpc::Status unload(const std::string& id) {
        grpc::ClientContext context;
        authenticate(context);
        context.set_deadline(std::chrono::system_clock::now() + 5s);
        UnloadInstanceRequest request;
        request.set_instance_id(id);
        request.set_grace_ms(1000);
        UnloadInstanceResponse response;
        return host_->UnloadInstance(&context, request, &response);
    }

    std::pair<grpc::Status, std::vector<std::string>> list() {
        grpc::ClientContext context;
        authenticate(context);
        context.set_deadline(std::chrono::system_clock::now() + 5s);
        ListInstancesResponse response;
        const auto status = host_->ListInstances(&context, {}, &response);
        std::vector<std::string> ids;
        for (const auto& instance : response.instances())
            ids.push_back(instance.instance_id());
        return {status, std::move(ids)};
    }

    void authenticate(grpc::ClientContext& context) const {
        if (!token_.empty())
            context.AddMetadata("authorization", "Bearer " + token_);
    }

    auto& inference() { return inference_; }
    auto& host() { return host_; }

  private:
    fs::path root_;
    std::string address_;
    fs::path endpoint_file_;
    std::string token_;
    rpc::Channels channels_;
    std::unique_ptr<rpc::Server> server_;
    std::unique_ptr<HostControlService::Stub> host_;
    std::unique_ptr<HostInferenceService::Stub> inference_;
};

void check_lease_shutdown_and_cleanup(const fs::path& worker) {
    Harness harness(worker);
    const auto model = harness.model("clean.model");
    ABSL_CHECK(harness.load("clean", model).status.ok());
    harness.close_host();
    ABSL_CHECK(harness.wait_marker(model, ".shutdown"));
    ABSL_CHECK(harness.wait_marker(model, ".lease-ended"));
    ABSL_CHECK(harness.wait_marker(model, ".exit"));
}

void check_device_change_requires_rebuild(const fs::path& worker) {
    Harness harness(worker);
    const auto original = harness.model("original.model");
    const auto replacement = harness.model("replacement.model");
    ABSL_CHECK(harness.load("changing", original, 0).status.ok());
    grpc::ClientContext context;
    harness.authenticate(context);
    context.set_deadline(std::chrono::system_clock::now() + 5s);
    ReloadInstanceRequest request;
    request.set_instance_id("changing");
    auto* spec = request.mutable_replacement();
    spec->mutable_source()->set_model_path(replacement.string());
    spec->mutable_placement()->add_devices()->set_index(1);
    auto reader = harness.host()->ReloadInstance(&context, request);
    LoadEvent event;
    ABSL_CHECK(!reader->Read(&event));
    ABSL_CHECK(reader->Finish().error_code() == grpc::StatusCode::FAILED_PRECONDITION);
    ABSL_CHECK(harness.unload("changing").ok());
    ABSL_CHECK(harness.wait_marker(original, ".exit"));
    ABSL_CHECK(harness.load("changing", replacement, 1).status.ok());
    ABSL_CHECK(harness.load("other", original, 0).status.ok());
}

void check_crash_recovery_and_sibling_isolation(const fs::path& worker) {
    Harness harness(worker);
    const auto healthy = harness.model("healthy.model");
    const auto crash = harness.model("crash-after-ready.model");
    ABSL_CHECK(harness.load("healthy", healthy).status.ok());
    ABSL_CHECK(harness.load("crash", crash, 1).status.ok());
    grpc::ClientContext watch;
    harness.authenticate(watch);
    watch.set_deadline(std::chrono::system_clock::now() + 5s);
    auto telemetry = harness.host()->WatchTelemetry(&watch, {});
    TelemetryEvent update;
    ABSL_CHECK(telemetry->Read(&update) && update.has_static_snapshot());
    grpc::ClientContext trigger;
    harness.authenticate(trigger);
    trigger.set_deadline(std::chrono::system_clock::now() + 5s);
    GenerateRequest crash_request;
    crash_request.set_instance_id("crash");
    crash_request.set_raw_prompt("trigger");
    auto crashing = harness.inference()->Generate(&trigger, crash_request);
    GenerateEvent ignored;
    ABSL_CHECK(!crashing->Read(&ignored));
    ABSL_CHECK(!crashing->Finish().ok());
    while (telemetry->Read(&update) && !update.has_error()) {
    }
    ABSL_CHECK(update.error().code() == ERROR_CODE_WORKER_CRASHED);
    ABSL_CHECK(update.error().metadata().at("instance_id") == "crash");
    ABSL_CHECK(update.error().metadata().at("event") == "INSTANCE_CRASHED");
    watch.TryCancel();
    telemetry->Finish();
    const auto [status, ids] = harness.list();
    ABSL_CHECK(status.ok() && ids.size() == 1 && ids.front() == "healthy");
    ABSL_CHECK(harness.load("recovered", harness.model("recovered.model"), 1).status.ok());

    grpc::ClientContext context;
    harness.authenticate(context);
    context.set_deadline(std::chrono::system_clock::now() + 5s);
    GenerateRequest request;
    request.set_instance_id("healthy");
    request.set_raw_prompt("sibling");
    auto reader = harness.inference()->Generate(&context, request);
    GenerateEvent event;
    ABSL_CHECK(reader->Read(&event) && event.has_delta());
    ABSL_CHECK(event.delta().content_delta() == "controlled-worker");
    while (reader->Read(&event)) {
    }
    ABSL_CHECK(reader->Finish().ok());
}

void check_calibration_and_growth() {
    constexpr std::uint64_t gib = 1ull << 30;
    const auto control = host::supervisor_control({});
    auto sample = control.hardware();
    planning::Request request;
    request.model = control.metadata({});
    request.settings.reserve_percent = 0;
    request.hardware.backend = "cuda";
    for (const auto& device : sample.devices)
        request.hardware.devices.push_back({device.id, device.available_bytes});
    request.hardware.unified = true;
    sample.available_ram_bytes = 10 * gib;
    const auto admit = [&](const char* id) {
        auto result = control.plan(request, id, sample);
        ABSL_CHECK(result.blocking_reasons.empty());
        return result;
    };
    const auto initial = admit("unified");
    control.calibrate("unified", {}, 0);
    ABSL_CHECK(admit("unified").available_bytes == 10 * gib + initial.required_ram_bytes);
    control.calibrate("unified", {{"0", 2 * gib}}, gib);
    ABSL_CHECK(admit("unified").available_bytes == 13 * gib);
    control.calibrate("unified", {{"0", 2 * gib}}, gib);
    control.calibrate("unified", {{"0", 0}}, 0);
    ABSL_CHECK(admit("unified").available_bytes == 10 * gib);
    control.release("unified");

    request.hardware.unified = false;
    admit("a");
    control.calibrate("a", {{"0", 0}}, 0);
    admit("b");
    ABSL_CHECK(!control.reserve_budget("a", sample, 3 * gib, 0));
    control.calibrate("b", {{"0", gib}}, 0);
    ABSL_CHECK(control.reserve_budget("a", sample, 2 * gib, 0));
    ABSL_CHECK(!control.reserve_budget("b", sample, 2 * gib, 0));
    control.rollback_budget("a");
    ABSL_CHECK(control.reserve_budget("b", sample, 2 * gib, 0));
}

void check_overreservation_and_rollback(const fs::path& worker) {
    Harness harness(worker);
    const auto first = harness.model("first.model");
    const auto second = harness.model("second.model");
    auto first_future = std::async(std::launch::async, [&] { return harness.load("first", first); });
    auto second_future = std::async(std::launch::async, [&] { return harness.load("second", second); });
    const auto first_result = first_future.get();
    const auto second_result = second_future.get();
    ABSL_CHECK(first_result.status.ok() != second_result.status.ok());
    const auto& winner = first_result.status.ok() ? first_result : second_result;
    const auto& loser = first_result.status.ok() ? second_result : first_result;
    ABSL_CHECK(loser.status.error_code() == grpc::StatusCode::FAILED_PRECONDITION);
    ABSL_CHECK(harness.unload(winner.id).ok());

    const auto retry_path = loser.id == "first" ? first : second;
    ABSL_CHECK(harness.load(loser.id, retry_path).status.ok());
    ABSL_CHECK(harness.unload(loser.id).ok());

    const auto cancelled = harness.model("cancel-load.model");
    ABSL_CHECK(harness.load("cancelled", cancelled, 0, true).status.error_code() == grpc::StatusCode::CANCELLED);
    ABSL_CHECK(harness.wait_marker(cancelled, ".load-cancelled"));
    ABSL_CHECK(harness.wait_marker(cancelled, ".exit"));
    // Client-side TryCancel returns before the host monitor finishes reaping the worker and releasing its reservation.
    ABSL_CHECK(harness.wait_empty());

    const auto failed = harness.model("fail-init.model");
    const auto failed_result = harness.load("failed", failed);
    ABSL_CHECK(failed_result.status.error_code() == grpc::StatusCode::INTERNAL) << failed_result.status.error_message();
    ABSL_CHECK(harness.wait_marker(failed, ".init-failed"));
    const auto recovered = harness.model("recovered.model");
    ABSL_CHECK(harness.load("recovered", recovered).status.ok());
    ABSL_CHECK(harness.unload("recovered").ok());
}

void check_large_frame_control_isolation_and_cancellation(const fs::path& worker) {
    Harness harness(worker);
    const auto large = harness.model("large-frame.model");
    ABSL_CHECK(harness.load("large", large).status.ok());
    grpc::ClientContext large_context;
    harness.authenticate(large_context);
    large_context.set_deadline(std::chrono::system_clock::now() + 5s);
    GenerateRequest large_request;
    large_request.set_instance_id("large");
    large_request.set_raw_prompt("large frame");
    auto large_reader = harness.inference()->Generate(&large_context, large_request);
    ABSL_CHECK(harness.wait_marker(large, ".generate-started"));
    const auto [list_status, ids] = harness.list();
    ABSL_CHECK(list_status.ok() && ids.size() == 1 && ids.front() == "large");
    GenerateEvent event;
    ABSL_CHECK(large_reader->Read(&event) && event.has_delta());
    ABSL_CHECK(event.delta().content_delta().size() == (40u << 20));
    while (large_reader->Read(&event)) {
    }
    ABSL_CHECK(large_reader->Finish().ok());
    ABSL_CHECK(harness.unload("large").ok());

    const auto blocked = harness.model("block-generate.model");
    ABSL_CHECK(harness.load("blocked", blocked).status.ok());
    grpc::ClientContext blocked_context;
    harness.authenticate(blocked_context);
    blocked_context.set_deadline(std::chrono::system_clock::now() + 5s);
    GenerateRequest blocked_request;
    blocked_request.set_instance_id("blocked");
    blocked_request.set_raw_prompt("cancel");
    auto blocked_reader = harness.inference()->Generate(&blocked_context, blocked_request);
    ABSL_CHECK(harness.wait_marker(blocked, ".generate-started"));
    blocked_context.TryCancel();
    while (blocked_reader->Read(&event)) {
    }
    ABSL_CHECK(blocked_reader->Finish().error_code() == grpc::StatusCode::CANCELLED);
    ABSL_CHECK(harness.wait_marker(blocked, ".generate-cancelled"));
}

void check_early_rejection(const fs::path& worker) {
    Harness harness(worker);
    const auto model = harness.model("reject.model");
    ABSL_CHECK(harness.load("reject", model).status.ok());
    const auto check = [](const grpc::ClientContext& context, const grpc::Status& status) {
        ABSL_CHECK(status.error_code() == grpc::StatusCode::FAILED_PRECONDITION) << status.error_message();
        const auto detail = rpc::read_error(context, status);
        ABSL_CHECK(detail && detail->code() == ERROR_CODE_MODEL_UNSUPPORTED);
        ABSL_CHECK(detail->metadata().at("stage") == "worker");
    };

    grpc::ClientContext realtime;
    harness.authenticate(realtime);
    realtime.set_deadline(std::chrono::system_clock::now() + 5s);
    auto stream = harness.inference()->Realtime(&realtime);
    RealtimeClientEvent init;
    init.mutable_init()->set_instance_id("reject");
    ABSL_CHECK(stream->Write(init));
    // Do not half-close. A rejected init must finish even while a caller waits for ready.
    RealtimeServerEvent event;
    ABSL_CHECK(!stream->Read(&event));
    check(realtime, stream->Finish());

    grpc::ClientContext media;
    harness.authenticate(media);
    media.set_deadline(std::chrono::system_clock::now() + 5s);
    PrepareMediaResponse response;
    auto upload = harness.inference()->PrepareMedia(&media, &response);
    PrepareMediaChunk chunk;
    chunk.set_instance_id("reject");
    ABSL_CHECK(upload->Write(chunk));
    ABSL_CHECK(harness.wait_marker(model, ".upload-rejected"));
    chunk.set_data(std::string(1u << 20, 'x'));
    for (int i = 0; i < 16 && upload->Write(chunk); ++i) {
    }
    upload->WritesDone();
    check(media, upload->Finish());
}

void check_realtime_exchange(const fs::path& worker) {
    Harness harness(worker);
    const auto model = harness.model("realtime.model");
    ABSL_CHECK(harness.load("realtime", model).status.ok());
    grpc::ClientContext decode_context;
    harness.authenticate(decode_context);
    decode_context.set_deadline(std::chrono::system_clock::now() + 5s);
    DecodeAudioRequest decode_request;
    decode_request.set_instance_id("realtime");
    decode_request.set_data("fixture-audio");
    DecodeAudioResponse decode_response;
    ABSL_CHECK(harness.inference()->DecodeAudio(&decode_context, decode_request, &decode_response).ok());
    ABSL_CHECK(decode_response.pcm_f32() == "fixture-audio");
    grpc::ClientContext context;
    harness.authenticate(context);
    context.set_deadline(std::chrono::system_clock::now() + 5s);
    auto stream = harness.inference()->Realtime(&context);
    RealtimeClientEvent init;
    init.mutable_init()->set_instance_id("realtime");
    ABSL_CHECK(stream->Write(init));
    RealtimeServerEvent event;
    ABSL_CHECK(stream->Read(&event) && event.has_ready() && event.ready());

    RealtimeClientEvent step;
    step.mutable_step()->set_text("hello");
    step.mutable_step()->set_force_speak(true);
    ABSL_CHECK(stream->Write(step));
    ABSL_CHECK(stream->Read(&event) && event.has_step());
    ABSL_CHECK(event.step().mode() == "speak");
    ABSL_CHECK(event.step().text_delta() == "hello");
    ABSL_CHECK(event.step().audio_tokens_size() == 1 && event.step().audio_tokens(0) == 7);
    ABSL_CHECK(event.step().turn_eos());

    stream->WritesDone();
    while (stream->Read(&event)) {
    }
    ABSL_CHECK(stream->Finish().ok());
    ABSL_CHECK(harness.wait_marker(model, ".realtime-started"));
    ABSL_CHECK(harness.wait_marker(model, ".realtime-done"));
}
} // namespace

int main(int argc, char** argv) {
    ABSL_CHECK(argc == 2);
    const fs::path worker = argv[1];
    check_lease_shutdown_and_cleanup(worker);
    check_device_change_requires_rebuild(worker);
    check_crash_recovery_and_sibling_isolation(worker);
    check_calibration_and_growth();
    check_overreservation_and_rollback(worker);
    check_large_frame_control_isolation_and_cancellation(worker);
    check_realtime_exchange(worker);
    check_early_rejection(worker);
}
