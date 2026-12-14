#include "commands/run.h"
#include "transport/include/transport.h"
#include <string_view>
#include <iostream>

#ifdef _WIN32
extern "C" __declspec(dllexport) int tyloi_engine_main(int argc, char** argv) {
#else
int main(int argc, char** argv) {
#endif
    if (argc < 2 || std::string_view(argv[1]) != "--worker") {
        std::cerr << "Use tyloi-host for the command line.\n";
        return 2;
    }
    prepare_mfq_ipc_transport();
    return tyloi::commands::run_runtime(argc - 1, argv + 1, true);
}
