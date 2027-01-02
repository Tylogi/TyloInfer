#include "control.h"
#include "engine/util/log.h"
#include "runtime.h"

#include "transport/rpc/auth.h"
#include "inference.h"
#include "transport/rpc/transport.h"

#include <future>
#include <chrono>
#include <filesystem>
#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>
#include <system_error>

#ifdef __linux__
#include <csignal>
#include <pthread.h>
#include <sys/prctl.h>
#include <unistd.h>
#elif defined(_WIN32)
#include <windows.h>
#endif

namespace {
namespace fs = std::filesystem;

struct Options {
    std::string listen;
    fs::path endpoint_file;
    std::string log_level;
};

bool option(std::string_view value) {
    return value == "--listen" || value == "--endpoint-file" || value == "--log-level";
}

Options parse(int argc, char** argv) {
    Options result;
    for (int index = 1; index < argc; index += 2) {
        const std::string_view key = argv[index];
        if (!option(key) || index + 1 >= argc || !*argv[index + 1] || option(argv[index + 1]))
            throw std::invalid_argument("Expected --listen, --endpoint-file, or --log-level with a value");
        const std::string value = argv[index + 1];
        if (key == "--listen" && result.listen.empty())
            result.listen = value;
        else if (key == "--endpoint-file" && result.endpoint_file.empty())
            result.endpoint_file = fs::path(std::u8string(value.begin(), value.end()));
        else if (key == "--log-level" && result.log_level.empty())
            result.log_level = value;
        else
            throw std::invalid_argument("Duplicate worker bootstrap option");
    }
    if (result.listen.empty())
        throw std::invalid_argument("--listen is required");
    return result;
}

tyloi::rpc::EndpointLease endpoint(const Options& options) {
    if (options.listen == "127.0.0.1:0" && !options.endpoint_file.empty())
        return tyloi::rpc::EndpointLease::prepare_loopback(options.endpoint_file);
#ifndef _WIN32
    if (options.listen.starts_with("unix:///") && options.endpoint_file.empty())
        return tyloi::rpc::EndpointLease::prepare_unix(options.listen.substr(7));
#endif
    throw std::invalid_argument("Expected a Unix socket or 127.0.0.1:0 with --endpoint-file");
}

int run(int argc, char** argv) {
#ifdef __linux__
    const auto parent = getppid();
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGTERM);
    if (const int error = pthread_sigmask(SIG_BLOCK, &signals, nullptr))
        throw std::system_error(error, std::generic_category(), "Block SIGTERM");
    if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0)
        throw std::system_error(errno, std::generic_category(), "Set parent death signal");
    if (parent != getppid())
        return 0;
#endif

    const auto options = parse(argc, argv);
    if (!options.log_level.empty())
        tyloi::util::set_log_level(options.log_level);
#ifdef __linux__
    auto request_stop = [owner = pthread_self()] { (void)pthread_kill(owner, SIGTERM); };
#else
    std::promise<void> stopped;
    auto request_stop = [&] { stopped.set_value(); };
#endif

    auto endpoint_lease = endpoint(options);
    tyloi::worker::WorkerControl control(request_stop);
    grpc::ServerBuilder builder;
    tyloi::rpc::configure_server(builder);
    if (endpoint_lease.bearer_required())
        control.authenticate(builder, endpoint_lease.bearer_token());
    int port = 0;
    builder.AddListeningPort(endpoint_lease.address(), grpc::InsecureServerCredentials(), &port);
    builder.RegisterService(&control);
    auto inference = tyloi::worker::make_inference(control);
    builder.RegisterService(inference.get());
    auto server = builder.BuildAndStart();
    if (!server)
        throw std::runtime_error("Could not bind worker listener");
    try {
        endpoint_lease.publish(static_cast<std::uint16_t>(port));
    } catch (...) {
        server->Shutdown();
        server->Wait();
        throw;
    }

    LOG_DBG("Worker control service listening on %s\n", endpoint_lease.address().c_str());

#ifdef __linux__
    int signal = 0;
    if (const int error = sigwait(&signals, &signal))
        throw std::system_error(error, std::generic_category(), "Wait for owner");
#else
#ifdef __APPLE__
    if (!control.wait_for_lease(std::chrono::seconds(10)))
        control.shutdown(0);
#endif
    stopped.get_future().wait();
#endif
    control.shutdown();
    server->Shutdown(std::chrono::system_clock::now() + std::chrono::seconds(10));
    server->Wait();
    return 0;
}

} // namespace

#ifdef _WIN32
extern "C" __declspec(dllexport) int tyloi_engine_main(int argc, char** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
