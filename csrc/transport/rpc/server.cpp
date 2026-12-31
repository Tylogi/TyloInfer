#include "server.h"
#include "auth.h"
#include "bearer.h"
#include "wire.h"
#include "transport.h"
#include "instances.h"

#include <algorithm>
#include <atomic>
#include <charconv>
#include <chrono>
#include <condition_variable>
#include <mutex>
#include <stdexcept>

namespace tyloi::rpc {
namespace {
using namespace std::chrono_literals;
using grpc::ServerContext;
using grpc::Status;
using grpc::StatusCode;

EndpointLease prepare_endpoint(const std::string& address, const std::filesystem::path& file) {
    if (address == "127.0.0.1:0" && !file.empty())
        return EndpointLease::prepare_loopback(file);
#ifndef _WIN32
    if (address.starts_with("unix:///") && file.empty())
        return EndpointLease::prepare_unix(address.substr(7));
#endif
    throw std::invalid_argument("Expected a local Unix socket or loopback listener with an endpoint file");
}

Status reject(ServerContext& context, StatusCode status, ErrorCode code, const std::string& message,
              const char* field = nullptr) {
    ErrorDetail detail;
    detail.set_code(code);
    detail.set_message(message);
    if (field)
        (*detail.mutable_metadata())["field_path"] = field;
    return failure(context, status, detail);
}

template <class Function> Status with_model(ServerContext& context, const std::string& path, Function run) {
    if (path.empty() || path.find('\0') != std::string::npos)
        return reject(context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, "Invalid model path",
                      "model_path");
    try {
        auto model = std::filesystem::path(std::u8string(path.begin(), path.end()));
        if (!std::filesystem::exists(model))
            return reject(context, StatusCode::NOT_FOUND, ERROR_CODE_MODEL_NOT_FOUND, "Model not found", "model_path");
        if (context.IsCancelled())
            return Status::CANCELLED;
        run(std::move(model));
        return Status::OK;
    } catch (const std::invalid_argument& e) {
        return reject(context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, e.what());
    } catch (const std::exception& e) {
        return reject(context, StatusCode::FAILED_PRECONDITION, ERROR_CODE_MODEL_UNSUPPORTED, e.what());
    }
}

class HostControl final : public Instances {
  public:
    using Instances::Instances;

    void authenticate(grpc::ServerBuilder& builder, const std::string& token) {
        auth_.emplace(token);
        builder.experimental().SetInterceptorCreators(auth_->make_interceptor_creators());
    }

    Status AttachOwnerLease(ServerContext* context, grpc::ServerReaderWriter<LeasePong, LeasePing>* stream) override {
        if (auto status = authorize(*context); !status.ok())
            return status;
        if (owned_.exchange(true))
            return {StatusCode::ALREADY_EXISTS, "Host already has an owner"};
        LeasePing ping;
        while (stream->Read(&ping)) {
            LeasePong pong;
            pong.set_sequence(ping.sequence());
            pong.set_acknowledged_at_unix_ms(unix_ms());
            if (!stream->Write(pong))
                break;
        }
        control_.owner_lost();
        return context->IsCancelled() ? Status::CANCELLED : Status::OK;
    }

    Status GetHardware(ServerContext* context, const GetHardwareRequest*, HardwareSnapshot* out) override {
        if (auto status = authorize(*context); !status.ok())
            return status;
        try {
            snapshot(control_.hardware(), *out);
            return Status::OK;
        } catch (const std::exception& e) {
            return reject(*context, StatusCode::UNAVAILABLE, ERROR_CODE_UNSPECIFIED, e.what());
        }
    }

    Status InspectModel(ServerContext* context, const InspectModelRequest* request, ModelInspection* out) override {
        if (auto status = authorize(*context); !status.ok())
            return status;
        InspectRequest input;
        if (request->page_size() < 0)
            return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, "Invalid page size",
                          "page_size");
        input.limit = request->page_size() > 0 ? std::min(1024, request->page_size()) : 1024;
        if (const auto& token = request->page_token(); !token.empty()) {
            const auto* end = token.data() + token.size();
            const auto result = std::from_chars(token.data(), end, input.offset);
            if (result.ec != std::errc{} || result.ptr != end)
                return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, "Invalid page token",
                              "page_token");
        }
        return with_model(*context, request->model_path(), [&](std::filesystem::path path) {
            input.model_path = std::move(path);
            input.analysis = request->analysis();
            input.config_path = request->config_path();
            if (input.config_path.find('\0') != std::string::npos)
                throw std::invalid_argument("Invalid configuration path");
            for (const auto& companion : request->companion_paths()) {
                if (companion.empty() || companion.find('\0') != std::string::npos)
                    throw std::invalid_argument("Invalid companion path");
                input.companion_paths.emplace_back(std::u8string(companion.begin(), companion.end()));
            }
            inspection(control_.inspect(input), *out);
        });
    }

    Status PlanModel(ServerContext* context, const PlanModelRequest* request, PlanResult* out) override {
        if (auto status = authorize(*context); !status.ok())
            return status;
        if (!request->has_load_spec())
            return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, "Missing load specification",
                          "load_spec");
        if (context->IsCancelled())
            return Status::CANCELLED;
        try {
            plan_model(control_, *request, *out);
            return context->IsCancelled() ? Status::CANCELLED : Status::OK;
        } catch (const planning::Error& e) {
            if (e.code == "model_not_found")
                return reject(*context, StatusCode::NOT_FOUND, ERROR_CODE_MODEL_NOT_FOUND, e.what(),
                              "load_spec.source.model_path");
            ErrorDetail detail;
            detail.set_code(ERROR_CODE_INVALID_SPEC);
            detail.set_message(e.what());
            (*detail.mutable_metadata())["reason"] = e.code;
            return failure(*context,
                           e.code == "hardware_stale" ? StatusCode::UNAVAILABLE : StatusCode::FAILED_PRECONDITION,
                           detail);
        } catch (const std::invalid_argument& e) {
            return reject(*context, StatusCode::INVALID_ARGUMENT, ERROR_CODE_INVALID_SPEC, e.what());
        } catch (const std::exception& e) {
            return reject(*context, StatusCode::FAILED_PRECONDITION, ERROR_CODE_MODEL_UNSUPPORTED, e.what());
        }
    }

    Status DecodeTokens(ServerContext* context, const DecodeTokensRequest* request,
                        DecodeTokensResponse* out) override {
        if (auto status = authorize(*context); !status.ok())
            return status;
        return with_model(*context, request->model_path(), [&](std::filesystem::path path) {
            DecodeRequest input;
            input.model_path = std::move(path);
            input.token_ids.assign(request->token_ids().begin(), request->token_ids().end());
            out->set_text(control_.decode(input));
        });
    }

    Status authorize(const grpc::ServerContextBase& context) const override {
        return auth_ ? auth_->check(context) : Status::OK;
    }

  private:
    std::optional<BearerAuth> auth_;
    std::atomic<bool> owned_{false};
};
} // namespace

struct Server::Impl {
    EndpointLease endpoint;
    HostControl service;
    std::unique_ptr<grpc::Service> inference;
    std::unique_ptr<grpc::Server> server;

    Impl(const std::string& address, const std::filesystem::path& file, Control control)
        : endpoint(prepare_endpoint(address, file)), service(std::move(control)) {
        grpc::ServerBuilder builder;
        configure_server(builder);
        int port = 0;
        if (endpoint.bearer_required())
            service.authenticate(builder, endpoint.bearer_token());
        builder.AddListeningPort(endpoint.address(), grpc::InsecureServerCredentials(), &port);
        inference = make_forwarder([this](const std::string& id) { return service.lookup(id); },
                                   [this](const grpc::ServerContextBase& ctx) { return service.authorize(ctx); });
        builder.RegisterService(&service);
        builder.RegisterService(inference.get());
        server = builder.BuildAndStart();
        if (!server)
            throw std::runtime_error("Could not bind host listener");
        try {
            endpoint.publish(static_cast<std::uint16_t>(port));
        } catch (...) {
            server->Shutdown();
            throw;
        }
    }

    ~Impl() {
        service.stop();
        server->Shutdown(std::chrono::system_clock::now() + 2s);
        server->Wait();
    }
};

Server::Server(const std::string& address, const std::filesystem::path& file, Control control)
    : impl_(std::make_unique<Impl>(address, file, std::move(control))) {}
Server::~Server() = default;
} // namespace tyloi::rpc
