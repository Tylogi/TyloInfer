#pragma once

#include <grpcpp/server_context.h>
#include <grpcpp/support/server_interceptor.h>
#include <grpcpp/support/status.h>

#include <memory>
#include <string>
#include <vector>

namespace tyloi::rpc::internal {

// Insecure gRPC transports reject AuthMetadataProcessor registration. This
// native interceptor verifies metadata and fixes the final status, while
// check() is the required first line of each typed handler and supplies
// deterministic UNAUTHENTICATED before any handler side effect.
// shortcut: grpc-js insecure loopback cannot use a secure server credential,
// use TLS credentials when transport confidentiality is required.
class BearerAuth final {
  public:
    explicit BearerAuth(std::string bearer_token);

    BearerAuth(const BearerAuth&) = delete;
    BearerAuth& operator=(const BearerAuth&) = delete;

    grpc::Status check(const grpc::ServerContextBase& context) const;

    std::vector<std::unique_ptr<grpc::experimental::ServerInterceptorFactoryInterface>>
    make_interceptor_creators() const;

  private:
    std::string token_;
};

} // namespace tyloi::rpc::internal
