#pragma once

#include <grpcpp/impl/service_type.h>

#include <memory>

namespace tyloi::worker {
class WorkerControl;

std::unique_ptr<grpc::Service> make_inference(WorkerControl& control);
} // namespace tyloi::worker
