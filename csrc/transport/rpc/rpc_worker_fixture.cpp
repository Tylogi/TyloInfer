#include "auth.h"
#include "bearer.h"
#include "transport.h"
#include "wire.h"
#include "worker.grpc.pb.h"

#include <grpcpp/server_builder.h>

#include <atomic>
#include <chrono>
#include <cstdint>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <future>
#include <functional>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <thread>
#ifdef _WIN32
#include <windows.h>
#else
#include <csignal>
#endif

namespace {
namespace fs = std::filesystem;
using namespace std::chrono_literals;
using namespace tyloi;

struct Options {
    std::string listen;
    fs::path endpoint_file;
};

bool option(std::string_view value) {
    return value == "--listen" || value == "--endpoint-file" || value == "--log-level";
}

Options parse(int argc, char** argv) {
    Options result;
    for (int index = 1; index < argc; index += 2) {
        const std::string_view key = argv[index];
        if (!option(key) || index + 1 >= argc || !*argv[index + 1] || option(argv[index + 1]))
            throw std::invalid_argument("Expected a worker bootstrap option and value");
        const std::string value = argv[index + 1];
        if (key == "--listen" && result.listen.empty())
            result.listen = value;
        else if (key == "--endpoint-file" && result.endpoint_file.empty())
            result.endpoint_file = fs::path(std::u8string(value.begin(), value.end()));
        else if (key == "--log-level") {
            // The fixture accepts the production bootstrap surface but does not log.
        } else {
            throw std::invalid_argument("Duplicate worker bootstrap option");
        }
    }
    if (result.listen.empty())
        throw std::invalid_argument("--listen is required");
    return result;
}

class ControlledWorker final : public WorkerControlService::Service, public WorkerInferenceService::Service {
  public:
    explicit ControlledWorker(std::function<void()> stop) : stop_(std::move(stop)) {}

    ~ControlledWorker() override { mark(".exit"); }

    void authenticate(grpc::ServerBuilder& builder, const std::string& token) {
        if (token.empty())
            return;
        auth_.emplace(token);
        builder.experimental().SetInterceptorCreators(auth_->make_interceptor_creators());
    }

    grpc::Status AttachLease(grpc::ServerContext* context,
                             grpc::ServerReaderWriter<LeasePong, LeasePing>* stream) override {
        LeasePing ping;
        while (stream->Read(&ping)) {
            LeasePong pong;
            pong.set_sequence(ping.sequence());
            pong.set_acknowledged_at_unix_ms(rpc::unix_ms());
            if (!stream->Write(pong))
                break;
        }
        mark(".lease-ended");
        stop();
        return context->IsCancelled() ? grpc::Status::CANCELLED : grpc::Status::OK;
    }

    grpc::Status Initialize(grpc::ServerContext* context, const LoadSpec* request,
                            grpc::ServerWriter<LoadEvent>* writer) override {
        if (request->source().model_path().empty())
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "fixture model path is required");
        {
            std::lock_guard lock(mutex_);
            model_path_ =
                fs::path(std::u8string(request->source().model_path().begin(), request->source().model_path().end()));
            ready_.Clear();
            ready_.set_instance_id(request->has_instance_id() ? request->instance_id() : "worker");
            ready_.set_state("ACTIVE");
            ready_.set_model_path(request->source().model_path());
            *ready_.mutable_effective_load_spec()->mutable_requested() = *request;
            *ready_.mutable_effective_load_spec()->mutable_effective() = *request;
            auto* runtime = ready_.mutable_runtime();
            runtime->set_model_type("controlled-worker");
            runtime->set_max_context(8);
            runtime->set_max_requests(4);
            runtime->mutable_capabilities()->set_text(true);
        }
        mark(".initialized");

        const auto path = current_path();
        const auto name = path.string();
        if (name.find("cancel-load") != std::string::npos) {
            while (!context->IsCancelled())
                std::this_thread::sleep_for(10ms);
            mark(".load-cancelled");
            stop();
            return grpc::Status::CANCELLED;
        }
        if (name.find("fail-init") != std::string::npos) {
            LoadEvent event;
            auto* error = event.mutable_error();
            error->set_code(ERROR_CODE_MODEL_UNSUPPORTED);
            error->set_message("controlled worker initialization failure");
            writer->Write(event);
            mark(".init-failed");
            return grpc::Status::OK;
        }

        LoadEvent event;
        *event.mutable_ready() = ready_snapshot();
        if (!writer->Write(event))
            return grpc::Status::CANCELLED;
        return grpc::Status::OK;
    }

    grpc::Status GetTelemetry(grpc::ServerContext*, const WorkerTelemetryRequest* request,
                              WorkerTelemetrySnapshot* response) override {
        const auto ready = ready_snapshot();
        if (request->include_static())
            *response->mutable_static_snapshot()->add_instances() = ready;
        auto* metrics = response->mutable_dynamic_metrics();
        metrics->set_sampled_at_unix_ms(rpc::unix_ms());
        metrics->add_instances()->set_instance_id(ready.instance_id());
        if (ready.has_effective_load_spec()) {
            auto* device = metrics->add_devices();
            *device->mutable_device() = ready.effective_load_spec().effective().placement().devices(0);
            device->set_used_vram_bytes(2ull << 30);
        }
        return grpc::Status::OK;
    }

    grpc::Status Shutdown(grpc::ServerContext*, const ShutdownRequest*, ShutdownResponse* response) override {
        mark(".shutdown");
        response->set_drained(true);
        stop();
        return grpc::Status::OK;
    }

    grpc::Status Generate(grpc::ServerContext* context, const GenerateRequest* request,
                          grpc::ServerWriter<GenerateEvent>* writer) override {
        const auto path = current_path();
        if (request->instance_id().empty() || request->instance_id() != ready_snapshot().instance_id())
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "fixture instance mismatch");
        if (path.filename() == "crash-after-ready.model") {
#ifdef _WIN32
            TerminateProcess(GetCurrentProcess(), 42);
#else
            std::raise(SIGKILL);
#endif
            return grpc::Status::CANCELLED;
        }
        if (path.filename() == "block-generate.model") {
            mark(".generate-started");
            while (!context->IsCancelled())
                std::this_thread::sleep_for(10ms);
            mark(".generate-cancelled");
            return grpc::Status::CANCELLED;
        }
        GenerateEvent delta;
        if (path.string().find("large-frame") != std::string::npos)
            delta.mutable_delta()->set_content_delta(std::string(40u << 20, 'x'));
        else
            delta.mutable_delta()->set_content_delta("controlled-worker");
        mark(".generate-started");
        if (!writer->Write(delta))
            return grpc::Status::CANCELLED;
        GenerateEvent completed;
        completed.mutable_completed()->set_finish_reason("stop");
        writer->Write(completed);
        return grpc::Status::OK;
    }

    grpc::Status PrepareMedia(grpc::ServerContext* context, grpc::ServerReader<PrepareMediaChunk>* reader,
                              PrepareMediaResponse*) override {
        PrepareMediaChunk first;
        if (!reader->Read(&first))
            return grpc::Status::CANCELLED;
        mark(".upload-rejected");
        return reject(*context);
    }

    grpc::Status DecodeAudio(grpc::ServerContext*, const DecodeAudioRequest* request,
                             DecodeAudioResponse* response) override {
        if (request->instance_id() != ready_snapshot().instance_id())
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "fixture instance mismatch");
        response->set_pcm_f32(request->data());
        return grpc::Status::OK;
    }

    grpc::Status Realtime(grpc::ServerContext* context,
                          grpc::ServerReaderWriter<RealtimeServerEvent, RealtimeClientEvent>* stream) override {
        RealtimeClientEvent first;
        if (!stream->Read(&first) || !first.has_init())
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "fixture realtime requires init");
        if (first.init().instance_id() != ready_snapshot().instance_id())
            return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "fixture realtime instance mismatch");
        if (first.init().instance_id() == "reject")
            return reject(*context);
        mark(".realtime-started");
        RealtimeServerEvent ready;
        ready.set_ready(true);
        if (!stream->Write(ready))
            return grpc::Status::CANCELLED;

        RealtimeClientEvent input;
        while (stream->Read(&input)) {
            if (!input.has_step())
                return grpc::Status(grpc::StatusCode::INVALID_ARGUMENT, "fixture realtime expects step events");
            RealtimeServerEvent output;
            auto* step = output.mutable_step();
            step->set_mode(input.step().force_speak() ? "speak" : "listen");
            step->set_text_delta(input.step().has_text() ? input.step().text() : "fixture");
            step->add_audio_tokens(7);
            step->set_chunk_eos(true);
            step->set_turn_eos(input.step().force_speak());
            if (!stream->Write(output))
                break;
        }
        mark(".realtime-done");
        return context->IsCancelled() ? grpc::Status::CANCELLED : grpc::Status::OK;
    }

  private:
    static grpc::Status reject(grpc::ServerContext& context) {
        ErrorDetail detail;
        detail.set_code(ERROR_CODE_MODEL_UNSUPPORTED);
        detail.set_message("controlled rejection");
        (*detail.mutable_metadata())["stage"] = "worker";
        return rpc::failure(context, grpc::StatusCode::FAILED_PRECONDITION, detail);
    }

    void stop() {
        if (!stopping_.exchange(true))
            stop_();
    }

    fs::path current_path() const {
        std::lock_guard lock(mutex_);
        return model_path_;
    }

    InstanceSnapshot ready_snapshot() const {
        std::lock_guard lock(mutex_);
        return ready_;
    }

    void mark(std::string_view suffix) const {
        const auto path = current_path();
        if (path.empty())
            return;
        std::ofstream output(path.string() + std::string(suffix), std::ios::app);
        output << '1';
    }

    std::function<void()> stop_;
    mutable std::mutex mutex_;
    fs::path model_path_;
    InstanceSnapshot ready_;
    std::atomic<bool> stopping_ = false;
    std::optional<rpc::BearerAuth> auth_;
};
} // namespace

int main(int argc, char** argv) {
    try {
        const auto options = parse(argc, argv);
        auto endpoint = [&] {
            if (options.listen == "127.0.0.1:0" && !options.endpoint_file.empty())
                return rpc::EndpointLease::prepare_loopback(options.endpoint_file);
#ifndef _WIN32
            if (options.listen.starts_with("unix:///") && options.endpoint_file.empty())
                return rpc::EndpointLease::prepare_unix(options.listen.substr(7));
#endif
            throw std::invalid_argument("Expected a Unix socket or 127.0.0.1:0 with --endpoint-file");
        }();

        std::promise<void> stopped;
        auto done = stopped.get_future();
        ControlledWorker service([&] { stopped.set_value(); });
        grpc::ServerBuilder builder;
        rpc::configure_server(builder);
        if (endpoint.bearer_required())
            service.authenticate(builder, endpoint.bearer_token());
        int port = 0;
        builder.AddListeningPort(endpoint.address(), grpc::InsecureServerCredentials(), &port);
        builder.RegisterService(static_cast<WorkerControlService::Service*>(&service));
        builder.RegisterService(static_cast<WorkerInferenceService::Service*>(&service));
        auto server = builder.BuildAndStart();
        if (!server)
            throw std::runtime_error("Could not start controlled worker");
        endpoint.publish(static_cast<std::uint16_t>(port));
        done.wait();
        server->Shutdown(std::chrono::system_clock::now() + 200ms);
        server->Wait();
        return 0;
    } catch (const std::exception& error) {
        std::fprintf(stderr, "%s\n", error.what());
        return 1;
    }
}
