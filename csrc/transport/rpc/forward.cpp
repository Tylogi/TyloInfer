#include "forward.h"

#include "transport.h"
#include "host.grpc.pb.h"
#include "worker.grpc.pb.h"

#include <grpcpp/client_context.h>
#include <grpcpp/support/sync_stream.h>

#include <atomic>
#include <string_view>
#include <thread>
#include <utility>

namespace tyloi::rpc {
namespace {
using grpc::ClientContext;
using grpc::ServerContext;
using grpc::Status;
using grpc::StatusCode;
using Authorize = std::function<Status(const ServerContext&)>;

Status invalid(ServerContext& context, std::string message, std::string field = {}) {
    ErrorDetail detail;
    detail.set_code(ERROR_CODE_INVALID_SPEC);
    detail.set_message(std::move(message));
    if (!field.empty())
        (*detail.mutable_metadata())["field_path"] = std::move(field);
    return failure(context, StatusCode::INVALID_ARGUMENT, detail);
}

Status missing_route(ServerContext& context, std::string_view instance_id) {
    ErrorDetail detail;
    detail.set_code(ERROR_CODE_INSTANCE_NOT_FOUND);
    detail.set_message("Instance not found");
    if (!instance_id.empty())
        (*detail.mutable_metadata())["instance_id"] = std::string(instance_id);
    return failure(context, StatusCode::NOT_FOUND, detail);
}

void copy_trailing_metadata(ServerContext& destination, const ClientContext& source) {
    for (const auto& [key, value] : source.GetServerTrailingMetadata()) {
        const std::string name(key.data(), key.size());
        if (name == "grpc-status" || name == "grpc-message")
            continue;
        destination.AddTrailingMetadata(name, std::string(value.data(), value.size()));
    }
}

std::unique_ptr<ClientContext> child_context(const ServerContext& source, const Route& route) {
    auto child = ClientContext::FromServerContext(source);
    if (!route.token.empty())
        child->AddMetadata("authorization", "Bearer " + route.token);
    return child;
}

class Forwarder final : public HostInferenceService::Service {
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

    Status Realtime(ServerContext* context,
                    grpc::ServerReaderWriter<RealtimeServerEvent, RealtimeClientEvent>* stream) override {
        if (auto status = authorize(*context); !status.ok())
            return status;

        RealtimeClientEvent first;
        if (!stream->Read(&first))
            return context->IsCancelled() ? Status::CANCELLED
                                          : invalid(*context, "Realtime stream must start with init");
        if (!first.has_init() || first.init().instance_id().empty())
            return invalid(*context, "Realtime stream must start with init", "init.instance_id");
        const auto route = route_for(*context, first.init().instance_id());
        if (!route)
            return route.error;

        auto child = child_context(*context, route.value);
        auto stub = WorkerInferenceService::NewStub(route.value.channel);
        auto downstream = stub->Realtime(child.get());
        if (!downstream->Write(first)) {
            child->TryCancel();
            const auto status = downstream->Finish();
            copy_trailing_metadata(*context, *child);
            return status;
        }

        std::atomic<bool> input_done = false;
        std::thread input([&] {
            RealtimeClientEvent event;
            while (stream->Read(&event) && downstream->Write(event)) {
            }
            downstream->WritesDone();
            input_done.store(true, std::memory_order_release);
        });

        RealtimeServerEvent event;
        while (downstream->Read(&event)) {
            if (!stream->Write(event)) {
                child->TryCancel();
                break;
            }
        }
        if (!input_done.load(std::memory_order_acquire)) {
            // The client may still be blocked in Read after the worker closes its output.
            context->TryCancel();
            child->TryCancel();
        }
        input.join();
        const auto status = downstream->Finish();
        copy_trailing_metadata(*context, *child);
        return status;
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
        if (!downstream->Write(first)) {
            child->TryCancel();
            const auto status = downstream->Finish();
            copy_trailing_metadata(*context, *child);
            return status;
        }

        PrepareMediaChunk chunk;
        while (reader->Read(&chunk)) {
            if (chunk.instance_id() != first.instance_id()) {
                child->TryCancel();
                downstream->Finish();
                return invalid(*context, "PrepareMedia instance_id changed during stream", "instance_id");
            }
            if (!downstream->Write(chunk)) {
                child->TryCancel();
                break;
            }
        }
        if (!context->IsCancelled())
            downstream->WritesDone();
        const auto status = downstream->Finish();
        copy_trailing_metadata(*context, *child);
        return status;
    }

    Status ComputeMel(ServerContext* context, const ComputeMelRequest* request, ComputeMelResponse* response) override {
        return unary(context, request->instance_id(), *request, response, &WorkerInferenceService::Stub::ComputeMel);
    }

  private:
    struct RouteResult {
        Route value;
        Status error = Status::OK;

        explicit operator bool() const { return value.channel != nullptr; }
    };

    Status authorize(const ServerContext& context) const { return authorize_ ? authorize_(context) : Status::OK; }

    RouteResult route_for(ServerContext& context, std::string_view instance_id) const {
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

    Lookup lookup_;
    Authorize authorize_;
};
} // namespace

std::unique_ptr<grpc::Service> make_forwarder(Lookup lookup, Authorize authorize) {
    return std::make_unique<Forwarder>(std::move(lookup), std::move(authorize));
}

} // namespace tyloi::rpc
