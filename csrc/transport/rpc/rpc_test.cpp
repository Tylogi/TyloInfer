#include <absl/log/absl_check.h>
#include "host.grpc.pb.h"
#include "transport.h"

#include <grpc/impl/channel_arg_names.h>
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

void check_load_spec() {
    LoadSpec input;
    input.set_deterministic(false);
    input.mutable_context()->set_max_tokens(0);
    input.mutable_batching()->set_prefill_chunk_tokens(std::numeric_limits<std::int64_t>::min());
    input.mutable_batching()->set_resident_budget_bytes(std::numeric_limits<std::uint64_t>::max());

    LoadSpec decoded;
    ABSL_CHECK(decoded.ParseFromString(input.SerializeAsString()));
    ABSL_CHECK(decoded.has_deterministic() && !decoded.deterministic());
    ABSL_CHECK(decoded.context().has_max_tokens() && decoded.context().max_tokens() == 0);
    ABSL_CHECK(!decoded.context().has_enable_yarn());
    ABSL_CHECK(!decoded.batching().has_max_concurrent_requests());
    ABSL_CHECK(decoded.batching().prefill_chunk_tokens() == std::numeric_limits<std::int64_t>::min());
    ABSL_CHECK(decoded.batching().resident_budget_bytes() == std::numeric_limits<std::uint64_t>::max());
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
        finished.set_value();
        return rpc::failure(*context, grpc::StatusCode::INVALID_ARGUMENT, detail);
    }

    std::promise<void> finished;
};
} // namespace

int main(int argc, char** argv) {
    check_load_spec();
    ABSL_CHECK(argc == 1 || (argc == 2 && std::string_view(argv[1]) == "serve"));

    PlanFixture fixture;
    grpc::ServerBuilder builder;
    // gRPC uses the first matching argument, so set the test interval before configure_server for back-to-back pings.
    if (argc == 2)
        builder.AddChannelArgument(GRPC_ARG_HTTP2_MIN_RECV_PING_INTERVAL_WITHOUT_DATA_MS, 0);
    rpc::configure_server(builder);
    int port = 0;
    builder.AddListeningPort("127.0.0.1:0", grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&fixture);
    auto server = builder.BuildAndStart();
    ABSL_CHECK(server && port != 0);
    if (argc == 1) {
        const auto channels = rpc::make_channels("127.0.0.1:" + std::to_string(port));
        ABSL_CHECK(channels.control != channels.inference);
        auto client = HostControlService::NewStub(channels.control);
        grpc::ClientContext context;
        context.set_deadline(std::chrono::system_clock::now() + std::chrono::seconds(5));
        PlanResult result;
        auto status = client->PlanModel(&context, {}, &result);
        ABSL_CHECK(status.error_code() == grpc::StatusCode::INVALID_ARGUMENT);
        auto detail = rpc::read_error(context, status);
        ABSL_CHECK(detail && detail->code() == ERROR_CODE_INVALID_SPEC);
        ABSL_CHECK(detail->message() == status.error_message() && detail->metadata().at("field_path") == "load_spec");
    } else {
        std::printf("127.0.0.1:%d\n", port);
        ABSL_CHECK(std::fflush(stdout) == 0);
    }
    auto finished = fixture.finished.get_future();
    ABSL_CHECK(finished.wait_for(std::chrono::seconds(20)) == std::future_status::ready);
    server->Shutdown();
}
