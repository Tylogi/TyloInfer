#include "tests/support/check.h"
#include "host.grpc.pb.h"

#include <grpcpp/server.h>
#include <grpcpp/server_builder.h>

#include <chrono>
#include <cstdio>
#include <cstdint>
#include <future>
#include <limits>
#include <string_view>

namespace {
using namespace tyloi;
using test_check::require;

void check_load_spec() {
    LoadSpec input;
    input.set_deterministic(false);
    input.mutable_context()->set_max_tokens(0);
    input.mutable_batching()->set_prefill_chunk_tokens(std::numeric_limits<std::int64_t>::min());
    input.mutable_batching()->set_resident_budget_bytes(std::numeric_limits<std::uint64_t>::max());

    LoadSpec decoded;
    require(decoded.ParseFromString(input.SerializeAsString()));
    require(decoded.has_deterministic() && !decoded.deterministic());
    require(decoded.context().has_max_tokens() && decoded.context().max_tokens() == 0);
    require(!decoded.context().has_enable_yarn());
    require(!decoded.batching().has_max_concurrent_requests());
    require(decoded.batching().prefill_chunk_tokens() == std::numeric_limits<std::int64_t>::min());
    require(decoded.batching().resident_budget_bytes() == std::numeric_limits<std::uint64_t>::max());
}

class PlanFixture final : public HostControlService::Service {
public:
    grpc::Status PlanModel(grpc::ServerContext* context, const PlanModelRequest* request, PlanResult* result) override {
        if (request->has_load_spec()) {
            *result->mutable_projected_spec()->mutable_requested() = request->load_spec();
            return grpc::Status::OK;
        }
        ErrorDetail detail;
        detail.set_code(ERROR_CODE_INVALID_SPEC);
        detail.set_message("Missing LoadSpec");
        (*detail.mutable_metadata())["field_path"] = "load_spec";
        context->AddTrailingMetadata("tyloi-error-bin", detail.SerializeAsString());
        finished.set_value();
        return {grpc::StatusCode::INVALID_ARGUMENT, detail.message()};
    }

    std::promise<void> finished;
};
} // namespace

int main(int argc, char** argv) {
    check_load_spec();
    if (argc == 1)
        return 0;
    require(argc == 2 && std::string_view(argv[1]) == "serve");

    PlanFixture fixture;
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&fixture);
    auto server = builder.BuildAndStart();
    require(server && port != 0);
    std::printf("127.0.0.1:%d\n", port);
    require(std::fflush(stdout) == 0);
    auto finished = fixture.finished.get_future();
    require(finished.wait_for(std::chrono::seconds(20)) == std::future_status::ready);
    server->Shutdown();
}
