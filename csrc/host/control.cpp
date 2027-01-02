#include "executable.h"
#include "ledger.h"
#include "process.h"
#include "hardware.h"
#include "model/inspect.h"
#include "transport/rpc/server.h"

#include <cstdlib>
#include <filesystem>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string_view>
#include <system_error>

#ifdef _WIN32
#include <windows.h>
#else
#include <unistd.h>
#endif
#ifdef __linux__
#include <csignal>
#include <pthread.h>
#include <sys/prctl.h>
#endif

namespace {
namespace fs = std::filesystem;

struct Options {
    std::string listen;
    fs::path endpoint_file;
    fs::path worker_bin;
    std::string log_level;
};

bool bootstrap(std::string_view option) {
    return option == "--listen" || option == "--endpoint-file" || option == "--worker-bin" || option == "--log-level";
}

Options parse(int argc, char** argv) {
    Options result;
    for (int i = 1; i < argc; i += 2) {
        std::string_view key = argv[i];
        if (!bootstrap(key) || i + 1 >= argc || !*argv[i + 1] || bootstrap(argv[i + 1]))
            throw std::invalid_argument("Expected a host bootstrap option and value");
        const std::string value = argv[i + 1];
        if (key == "--listen" && result.listen.empty())
            result.listen = value;
        else if (key == "--endpoint-file" && result.endpoint_file.empty())
            result.endpoint_file = std::u8string(value.begin(), value.end());
        else if (key == "--worker-bin" && result.worker_bin.empty())
            result.worker_bin = std::u8string(value.begin(), value.end());
        else if (key == "--log-level" && result.log_level.empty())
            result.log_level = value;
        else
            throw std::invalid_argument("Duplicate host bootstrap option");
    }
    if (result.listen.empty())
        throw std::invalid_argument("--listen is required");
    if (result.log_level.empty()) {
        if (const auto* level = std::getenv("TYLOINFER_LOG_LEVEL"))
            result.log_level = level;
    }
    const auto& level = result.log_level;
    if (!level.empty() && level != "debug" && level != "info" && level != "warn" && level != "warning" &&
        level != "error" && level != "off" && level != "none")
        throw std::invalid_argument("Expected log level debug, info, warn, error or off");
    return result;
}

int run(int argc, char** argv) {
    using namespace tyloi;
#ifdef __linux__
    const auto parent = getppid();
    // Block before gRPC creates threads. Both parent death and lease EOF wake
    // the main thread, which can safely drain the server outside a signal handler.
    sigset_t signals;
    sigemptyset(&signals);
    sigaddset(&signals, SIGTERM);
    if (const int error = pthread_sigmask(SIG_BLOCK, &signals, nullptr))
        throw std::system_error(error, std::generic_category(), "Block SIGTERM");
    if (prctl(PR_SET_PDEATHSIG, SIGTERM) != 0)
        throw std::system_error(errno, std::generic_category(), "Set parent death signal");
    const auto current_parent = getppid();
    if (parent != current_parent)
        return 0;
    auto stop = [owner = pthread_self()] { pthread_kill(owner, SIGTERM); };
#else
    std::promise<void> stopped;
    auto stop = [&] { stopped.set_value(); };
#endif
    auto options = parse(argc, argv);
    if (options.worker_bin.empty()) {
#ifdef _WIN32
        options.worker_bin = host::executable_path().parent_path() / "tyloi-engine.exe";
#else
        options.worker_bin = host::executable_path().parent_path() / "tyloi-engine";
#endif
    }
    host::Ledger ledger;
    rpc::Server server(options.listen, options.endpoint_file,
                       {host::sample_hardware, host::refresh_hardware, host::inspect_model, host::decode_tokens,
                        host::planning_metadata,
                        [&](planning::Request request, const std::string& id, const rpc::HardwareInfo& sample) {
                            return ledger.plan(std::move(request), id, sample);
                        },
                        [&](const std::string& id, const rpc::DeviceBytes& bytes, std::uint64_t ram) {
                            ledger.calibrate(id, bytes, ram);
                        },
                        [&](const std::string& id, const rpc::HardwareInfo& sample, std::uint64_t gpu,
                            std::uint64_t ram) { return ledger.reserve_budget(id, sample, gpu, ram); },
                        [&](const std::string& id) { ledger.rollback_budget(id); },
                        [&](const std::string& id) { ledger.release(id); },
                        [&](const std::string& devices) {
                            return std::make_unique<host::Process>(options.worker_bin, devices, options.log_level);
                        },
                        stop});
    if (options.log_level == "debug")
        std::clog << "Host control service listening on " << options.listen << '\n';
#ifdef __linux__
    int signal = 0;
    if (const int error = sigwait(&signals, &signal))
        throw std::system_error(error, std::generic_category(), "Wait for owner");
#else
    stopped.get_future().wait();
#endif
    return 0;
}
} // namespace

int main(int argc, char** argv) {
    try {
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
