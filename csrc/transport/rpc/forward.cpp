#include "forward.h"

#include "transport.h"
#include "host.grpc.pb.h"
#include "worker.grpc.pb.h"

#include <grpcpp/client_context.h>
#include <grpcpp/support/sync_stream.h>

#include <mutex>
#include <string_view>
#include <utility>

namespace tyloi::rpc {
namespace {
using grpc::ClientContext;
using grpc::ServerContext;
using grpc::ServerContextBase;
using grpc::Status;
using grpc::StatusCode;
using Authorize = std::function<Status(const ServerContextBase&)>;

Status invalid(ServerContextBase& context, std::string message, std::string field = {}) {
    ErrorDetail detail;
    detail.set_code(ERROR_CODE_INVALID_SPEC);
    detail.set_message(std::move(message));
    if (!field.empty())
        (*detail.mutable_metadata())["field_path"] = std::move(field);
    return failure(context, StatusCode::INVALID_ARGUMENT, detail);
}

Status missing_route(ServerContextBase& context, std::string_view instance_id) {
    ErrorDetail detail;
    detail.set_code(ERROR_CODE_INSTANCE_NOT_FOUND);
    detail.set_message("Instance not found");
    if (!instance_id.empty())
        (*detail.mutable_metadata())["instance_id"] = std::string(instance_id);
    return failure(context, StatusCode::NOT_FOUND, detail);
}

void copy_trailing_metadata(ServerContextBase& destination, const ClientContext& source) {
    for (const auto& [key, value] : source.GetServerTrailingMetadata()) {
        const std::string name(key.data(), key.size());
        if (name == "grpc-status" || name == "grpc-message")
            continue;
        destination.AddTrailingMetadata(name, std::string(value.data(), value.size()));
    }
}

std::unique_ptr<ClientContext> child_context(const ServerContextBase& source, const Route& route) {
    auto child = ClientContext::FromServerContext(source);
    if (!route.token.empty())
        child->AddMetadata("authorization", "Bearer " + route.token);
    return child;
}

class Forwarder final : public HostInferenceService::WithCallbackMethod_Realtime<HostInferenceService::Service> {
  public:
    Forwarder(Lookup lookup, Authorize authorize) : lookup_(std::move(lookup)), authorize_(std::move(authorize)) {}

    Status Generate(ServerContext* context, const GenerateRequest* request,
                    grpc::ServerWriter<GenerateEvent>* writer) override {
        if (auto status = authorize(*context); !status.ok())
            return status;
        const auto route = route_for(*context, request->instance_id());
        if (!route)
            return route.error;

        auto child = child_context(*context, route.value);
        auto stub = WorkerInferenceService::NewStub(route.value.channel);
        auto reader = stub->Generate(child.get(), *request);
        GenerateEvent event;
        while (reader->Read(&event)) {
            if (!writer->Write(event)) {
                child->TryCancel();
                break;
            }
        }
        const auto status = reader->Finish();
        copy_trailing_metadata(*context, *child);
        return status;
    }

    Status Decide(ServerContext* context, const DecideRequest* request, DecideResponse* response) override {
        return unary(context, request->instance_id(), *request, response, &WorkerInferenceService::Stub::Decide);
    }

    grpc::ServerBidiReactor<RealtimeClientEvent, RealtimeServerEvent>*
    Realtime(grpc::CallbackServerContext* context) override {
        return new RealtimeRelay(*this, *context);
    }

    Status CountTokens(ServerContext* context, const CountTokensRequest* request,
                       CountTokensResponse* response) override {
        return unary(context, request->instance_id(), *request, response, &WorkerInferenceService::Stub::CountTokens);
    }

    Status Score(ServerContext* context, const ScoreRequest* request, ScoreResponse* response) override {
        return unary(context, request->instance_id(), *request, response, &WorkerInferenceService::Stub::Score);
    }

    Status PrepareMedia(ServerContext* context, grpc::ServerReader<PrepareMediaChunk>* reader,
                        PrepareMediaResponse* response) override {
        if (auto status = authorize(*context); !status.ok())
            return status;

        PrepareMediaChunk first;
        if (!reader->Read(&first))
            return context->IsCancelled() ? Status::CANCELLED : invalid(*context, "PrepareMedia stream is empty");
        if (first.instance_id().empty())
            return invalid(*context, "Missing instance_id", "instance_id");
        const auto route = route_for(*context, first.instance_id());
        if (!route)
            return route.error;

        auto child = child_context(*context, route.value);
        auto stub = WorkerInferenceService::NewStub(route.value.channel);
        auto downstream = stub->PrepareMedia(child.get(), response);
        const auto finish = [&] {
            const auto status = downstream->Finish();
            copy_trailing_metadata(*context, *child);
            return status;
        };
        if (!downstream->Write(first))
            return finish();
        PrepareMediaChunk chunk;
        while (reader->Read(&chunk)) {
            if (chunk.instance_id() != first.instance_id()) {
                child->TryCancel();
                downstream->Finish();
                return invalid(*context, "PrepareMedia instance_id changed during stream", "instance_id");
            }
            if (!downstream->Write(chunk))
                return finish();
        }
        if (!context->IsCancelled())
            downstream->WritesDone();
        return finish();
    }

    Status ComputeMel(ServerContext* context, const ComputeMelRequest* request, ComputeMelResponse* response) override {
        return unary(context, request->instance_id(), *request, response, &WorkerInferenceService::Stub::ComputeMel);
    }

    Status DecodeAudio(ServerContext* context, const DecodeAudioRequest* request,
                       DecodeAudioResponse* response) override {
        return unary(context, request->instance_id(), *request, response, &WorkerInferenceService::Stub::DecodeAudio);
    }

  private:
    struct RouteResult {
        Route value;
        Status error = Status::OK;

        explicit operator bool() const { return value.channel != nullptr; }
    };

    Status authorize(const ServerContextBase& context) const { return authorize_ ? authorize_(context) : Status::OK; }

    RouteResult route_for(ServerContextBase& context, std::string_view instance_id) const {
        if (instance_id.empty())
            return {{}, invalid(context, "Missing instance_id", "instance_id")};
        if (!lookup_)
            return {{}, missing_route(context, instance_id)};
        auto route = lookup_(std::string(instance_id));
        if (!route.channel)
            return {{}, missing_route(context, instance_id)};
        return {std::move(route), Status::OK};
    }

    template <typename Request, typename Response>
    Status unary(ServerContext* context, std::string_view instance_id, const Request& request, Response* response,
                 Status (WorkerInferenceService::Stub::*method)(ClientContext*, const Request&, Response*)) {
        if (auto status = authorize(*context); !status.ok())
            return status;
        const auto route = route_for(*context, instance_id);
        if (!route)
            return route.error;
        auto child = child_context(*context, route.value);
        auto stub = WorkerInferenceService::NewStub(route.value.channel);
        const auto status = (stub.get()->*method)(child.get(), request, response);
        copy_trailing_metadata(*context, *child);
        return status;
    }

    // Worker EOF must be able to finish the RPC even while the caller is idle in a read.
    class RealtimeRelay final : public grpc::ServerBidiReactor<RealtimeClientEvent, RealtimeServerEvent> {
      public:
        RealtimeRelay(Forwarder& host, grpc::CallbackServerContext& context) : host_(host), context_(context) {
            if (auto status = host_.authorize(context); !status.ok())
                Finish(status);
            else
                StartRead(&input_);
        }

        void OnReadDone(bool ok) override {
            if (!child_) {
                if (!ok || !input_.has_init() || input_.init().instance_id().empty()) {
                    Finish(context_.IsCancelled()
                               ? Status::CANCELLED
                               : invalid(context_, "Realtime stream must start with init", "init.instance_id"));
                    return;
                }
                const auto route = host_.route_for(context_, input_.init().instance_id());
                if (!route) {
                    Finish(route.error);
                    return;
                }
                child_ = child_context(context_, route.value);
                auto stub = WorkerInferenceService::NewStub(route.value.channel);
                stub->async()->Realtime(child_.get(), &worker_);
                // The caller's reads/writes can start child operations outside of child reactions.
                worker_.AddHold();
                worker_.StartWrite(&input_);
                worker_.StartRead(&output_);
                worker_.StartCall();
                return;
            }
            const std::lock_guard lock(mutex_);
            if (ended_)
                return;
            if (ok)
                worker_.StartWrite(&input_);
            else if (!context_.IsCancelled())
                worker_.StartWritesDone();
        }

        void OnWriteDone(bool ok) override {
            if (ok) {
                worker_.StartRead(&output_);
            } else {
                child_->TryCancel();
                end_output();
            }
        }

        void OnDone() override { delete this; }

      private:
        struct Worker final : grpc::ClientBidiReactor<RealtimeClientEvent, RealtimeServerEvent> {
            explicit Worker(RealtimeRelay& relay) : relay_(relay) {}

            void OnReadDone(bool ok) override {
                if (ok)
                    relay_.StartWrite(&relay_.output_);
                else
                    relay_.end_output();
            }

            void OnWriteDone(bool ok) override {
                if (ok)
                    relay_.StartRead(&relay_.input_);
            }

            void OnDone(const Status& status) override {
                copy_trailing_metadata(relay_.context_, *relay_.child_);
                relay_.Finish(status);
            }

            RealtimeRelay& relay_;
        };

        void end_output() {
            {
                const std::lock_guard lock(mutex_);
                ended_ = true;
            }
            worker_.RemoveHold();
        }

        Forwarder& host_;
        grpc::CallbackServerContext& context_;
        std::unique_ptr<ClientContext> child_;
        Worker worker_{*this};
        RealtimeClientEvent input_;
        RealtimeServerEvent output_;
        std::mutex mutex_;
        bool ended_ = false;
    };

    Lookup lookup_;
    Authorize authorize_;
};
} // namespace

std::unique_ptr<grpc::Service> make_forwarder(Lookup lookup, Authorize authorize) {
    return std::make_unique<Forwarder>(std::move(lookup), std::move(authorize));
}

} // namespace tyloi::rpc
