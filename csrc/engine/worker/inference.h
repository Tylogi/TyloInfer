#pragma once

#include <grpcpp/impl/service_type.h>
#include <grpcpp/server_context.h>

#include <functional>
#include <memory>

namespace tyloi::worker {
class Runtime;

using Authorize = std::function<grpc::Status(const grpc::ServerContext&)>;

std::unique_ptr<grpc::Service> make_inference(std::function<std::shared_ptr<Runtime>()> acquire, Authorize authorize);
} // namespace tyloi::worker
