#pragma once

#include "common.pb.h"
#include <grpcpp/channel.h>
#include <grpcpp/client_context.h>
#include <grpcpp/server_builder.h>
#include <grpcpp/server_context.h>

#include <memory>
#include <optional>
#include <string>

namespace tyloi::rpc {

struct Channels {
    std::shared_ptr<grpc::Channel> control;
    std::shared_ptr<grpc::Channel> inference;
};

Channels make_channels(const std::string& endpoint);
void configure_server(grpc::ServerBuilder& builder);
grpc::Status failure(grpc::ServerContextBase& context, grpc::StatusCode status, const ErrorDetail& detail);
std::optional<ErrorDetail> read_error(const grpc::ClientContext& context, const grpc::Status& status);

} // namespace tyloi::rpc
