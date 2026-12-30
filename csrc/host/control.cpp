#include "executable.h"
#include "engine/plan.h"
#include "hardware.h"
#include "model/inspect.h"
#include "transport/rpc/server.h"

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
    return result;
}

#if TYLOINFER_LEGACY_HOST_ENTRY
// Only pre-migration entry points load the GPU runtime. Keep the same process
// and inherited pipes so existing --serve owners can still supervise it.
int legacy(int argc, char** argv) {
    const auto directory = tyloi::host::executable_path().parent_path();
#ifdef _WIN32
    auto module = LoadLibraryExW((directory / "tyloi-runtime.dll").c_str(), nullptr, LOAD_WITH_ALTERED_SEARCH_PATH);
    if (!module)
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "Load tyloi-runtime");
    auto entry = reinterpret_cast<int (*)(int, char**)>(GetProcAddress(module, "tyloi_host_main"));
    if (!entry)
        throw std::system_error(static_cast<int>(GetLastError()), std::system_category(), "Find tyloi_host_main");
    return entry(argc, argv);
#else
    (void)argc;
    execv((directory / "tyloi-engine").c_str(), argv);
    throw std::system_error(errno, std::generic_category(), "Start tyloi-engine");
#endif
}
#endif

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
    if (parent != current_parent || current_parent == 1)
        return 0;
    auto stop = [owner = pthread_self()] { pthread_kill(owner, SIGTERM); };
#else
    std::promise<void> stopped;
    auto stop = [&] { stopped.set_value(); };
#endif
    const auto options = parse(argc, argv);
    rpc::Server server(options.listen, options.endpoint_file,
                       {host::sample_hardware, host::refresh_hardware, host::model::inspect_model,
                        host::model::decode_tokens, host::model::planning_metadata, planning::plan, stop});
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
#if TYLOINFER_LEGACY_HOST_ENTRY
        if (argc < 2 || !bootstrap(argv[1]))
            return legacy(argc, argv);
#endif
        return run(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
