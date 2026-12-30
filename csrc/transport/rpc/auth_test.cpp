#include "auth.h"
#include "bearer.h"
#include "host.grpc.pb.h"

#include <grpcpp/create_channel.h>
#include <grpcpp/server_builder.h>

#include <atomic>
#include <chrono>
#include <filesystem>
#include <fstream>
#include <string>
#ifndef _WIN32
#include <cerrno>
#include <cstring>
#include <sys/socket.h>
#include <sys/un.h>
#include <sys/stat.h>
#include <unistd.h>
#else
#include <windows.h>
#endif

#include <absl/log/absl_check.h>

namespace {
using namespace tyloi;

class Fixture final : public HostControlService::Service {
  public:
    explicit Fixture(const rpc::internal::BearerAuth* auth = nullptr) : auth_(auth) {}

    grpc::Status PlanModel(grpc::ServerContext* context, const PlanModelRequest*, PlanResult*) override {
        if (auth_ != nullptr) {
            const auto status = auth_->check(*context);
            if (!status.ok())
                return status;
        }
        ++calls;
        return grpc::Status::OK;
    }

    // Exercise the interceptor itself, separately from the guard protecting writes.
    grpc::Status GetHardware(grpc::ServerContext*, const GetHardwareRequest*, HardwareSnapshot*) override {
        return grpc::Status::OK;
    }

    std::atomic<int> calls = 0;

  private:
    const rpc::internal::BearerAuth* const auth_;
};

void check_native_bearer_rejection() {
    auto lease = rpc::EndpointLease::prepare_loopback();
    const auto token = lease.bearer_token();
    rpc::internal::BearerAuth auth(token);
    Fixture fixture(&auth);
    grpc::ServerBuilder builder;
    int port = 0;
    builder.AddListeningPort(lease.address(), grpc::InsecureServerCredentials(), &port);
    builder.experimental().SetInterceptorCreators(auth.make_interceptor_creators());
    builder.RegisterService(&fixture);
    auto server = builder.BuildAndStart();
    ABSL_CHECK(server && port != 0);
    lease.publish(static_cast<std::uint16_t>(port));

    auto channel = grpc::CreateChannel(lease.address(), grpc::InsecureChannelCredentials());
    auto stub = HostControlService::NewStub(channel);
    PlanModelRequest request;
    PlanResult result;

    grpc::ClientContext unauthenticated;
    HardwareSnapshot snapshot;
    ABSL_CHECK(stub->GetHardware(&unauthenticated, {}, &snapshot).error_code() == grpc::StatusCode::UNAUTHENTICATED);

    grpc::ClientContext rejected_context;
    rejected_context.AddMetadata("authorization", "Bearer wrong");
    const auto rejected = stub->PlanModel(&rejected_context, request, &result);
    ABSL_CHECK(rejected.error_code() == grpc::StatusCode::UNAUTHENTICATED);
    ABSL_CHECK(fixture.calls.load() == 0);

    grpc::ClientContext accepted_context;
    accepted_context.AddMetadata("authorization", "Bearer " + token);
    const auto accepted = stub->PlanModel(&accepted_context, request, &result);
    ABSL_CHECK(accepted.ok());
    ABSL_CHECK(fixture.calls.load() == 1);
    server->Shutdown();
}

void check_unix_lifetime_and_permissions() {
#ifndef _WIN32
    const auto path = std::filesystem::path("/tmp") / ("tyloinfer-auth-" + std::to_string(getpid())) / "host.sock";
    ABSL_CHECK(mkdir(path.parent_path().c_str(), 0700) == 0);
    sockaddr_un address{};
    address.sun_family = AF_UNIX;
    ABSL_CHECK(path.native().size() < sizeof(address.sun_path));
    std::memcpy(address.sun_path, path.c_str(), path.native().size() + 1);
    const int stale = socket(AF_UNIX, SOCK_STREAM, 0);
    ABSL_CHECK(stale >= 0);
    ABSL_CHECK(bind(stale, reinterpret_cast<const sockaddr*>(&address), sizeof(address)) == 0);
    ABSL_CHECK(close(stale) == 0);
    {
        auto lease = rpc::EndpointLease::prepare_unix(path);
        Fixture fixture;
        grpc::ServerBuilder builder;
        builder.AddListeningPort(lease.address(), grpc::InsecureServerCredentials());
        builder.RegisterService(&fixture);
        auto server = builder.BuildAndStart();
        ABSL_CHECK(server);
        lease.publish(0);

        struct stat info{};
        ABSL_CHECK(stat(path.c_str(), &info) == 0);
        ABSL_CHECK((info.st_mode & 0777) == 0600);
        try {
            rpc::EndpointLease::prepare_unix(path);
            ABSL_CHECK(false) << "A second listener must not replace a live socket";
        } catch (const std::runtime_error&) {
            ABSL_CHECK(std::filesystem::exists(path));
        }
        server->Shutdown();
    }
    struct stat info{};
    ABSL_CHECK(stat(path.c_str(), &info) != 0);
    ABSL_CHECK(errno == ENOENT);
    ABSL_CHECK(std::filesystem::remove(path.parent_path()));
#endif
}

void check_unix_symlinked_ancestor() {
#ifndef _WIN32
    const auto root = std::filesystem::temp_directory_path() /
                      ("tyloinfer-auth-symlink-" + std::to_string(static_cast<unsigned long long>(getpid())));
    const auto target = root / "target";
    const auto alias = root / "alias";
    const auto socket = alias / "runtime" / "host.sock";
    ABSL_CHECK(mkdir(root.c_str(), 0700) == 0);
    ABSL_CHECK(mkdir(target.c_str(), 0700) == 0);
    ABSL_CHECK(symlink(target.c_str(), alias.c_str()) == 0);
    {
        auto lease = rpc::EndpointLease::prepare_unix(socket);
        struct stat info{};
        ABSL_CHECK(stat(socket.parent_path().c_str(), &info) == 0);
        ABSL_CHECK((info.st_mode & 0777) == 0700);
    }
    ABSL_CHECK(std::filesystem::remove(socket.parent_path()));
    try {
        rpc::EndpointLease::prepare_unix(alias / "host.sock");
        ABSL_CHECK(false) << "A symlink must not be the private runtime directory";
    } catch (const std::runtime_error&) {
        ABSL_CHECK(std::filesystem::is_symlink(alias));
    }
    ABSL_CHECK(std::filesystem::remove(alias));
    ABSL_CHECK(std::filesystem::remove(target));
    ABSL_CHECK(std::filesystem::remove(root));
#endif
}

void check_unix_target_validation() {
#ifndef _WIN32
    const auto directory = std::filesystem::temp_directory_path() /
                           ("tyloinfer-auth-target-" + std::to_string(static_cast<unsigned long long>(getpid())));
    const auto socket = directory / "host.sock";
    ABSL_CHECK(mkdir(directory.c_str(), 0700) == 0);
    {
        std::ofstream output(socket);
        ABSL_CHECK(output.good());
        output << "not a socket";
    }
    try {
        rpc::EndpointLease::prepare_unix(socket);
        ABSL_CHECK(false) << "A non-socket target must be rejected";
    } catch (const std::runtime_error&) {
        ABSL_CHECK(std::filesystem::is_regular_file(socket));
    }
    ABSL_CHECK(std::filesystem::remove(socket));
    ABSL_CHECK(std::filesystem::remove(directory));
#endif
}

void check_atomic_endpoint_file() {
    const auto file = std::filesystem::temp_directory_path() /
                      ("tyloinfer-auth-file-" + std::to_string(static_cast<unsigned long long>(
#ifdef _WIN32
                                                    GetCurrentProcessId()
#else
                                                    getpid()
#endif
                                                        ))) /
                      "host.endpoint.json";
    {
        auto lease = rpc::EndpointLease::prepare_loopback(file);
        const auto token = lease.bearer_token();
        ABSL_CHECK(token.size() == 64);
        lease.publish(4321, 42);
        std::ifstream input(file, std::ios::binary);
        ABSL_CHECK(input.good());
        const std::string json((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
        ABSL_CHECK(json.find("\"endpoint\":\"127.0.0.1:4321\"") != std::string::npos);
        ABSL_CHECK(json.find("\"token\":\"" + token + "\"") != std::string::npos);
        ABSL_CHECK(json.find("\"pid\":42") != std::string::npos);
#ifndef _WIN32
        struct stat info{};
        ABSL_CHECK(stat(file.c_str(), &info) == 0);
        ABSL_CHECK((info.st_mode & 0777) == 0600);
#endif
    }
    ABSL_CHECK(!std::filesystem::exists(file));
    {
        auto lease = rpc::EndpointLease::prepare_loopback(file);
        lease.publish(4321, 42);
        std::filesystem::remove(file);
        std::ofstream(file) << "replacement";
    }
    ABSL_CHECK(std::filesystem::is_regular_file(file));
    ABSL_CHECK(std::filesystem::remove(file));
    ABSL_CHECK(std::filesystem::remove(file.parent_path()));
}
} // namespace

int main() {
    check_native_bearer_rejection();
    check_unix_lifetime_and_permissions();
    check_unix_symlinked_ancestor();
    check_unix_target_validation();
    check_atomic_endpoint_file();
}
