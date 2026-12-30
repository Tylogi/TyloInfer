#pragma once

#include <grpcpp/channel.h>
#include <grpcpp/impl/service_type.h>
#include <grpcpp/server_context.h>
#include <grpcpp/support/status.h>

#include <functional>
#include <memory>
#include <string>

namespace tyloi::rpc {

struct Route {
    std::shared_ptr<grpc::Channel> channel;
    std::string token;
};

using Lookup = std::function<Route(const std::string&)>;
std::unique_ptr<grpc::Service> make_forwarder(Lookup lookup,
                                              std::function<grpc::Status(const grpc::ServerContextBase&)> authorize);

} // namespace tyloi::rpc
