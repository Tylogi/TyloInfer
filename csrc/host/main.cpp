#include "commands/run.h"
#include "engine/io/path.h"
#include "host.h"
#include <iostream>
#include <string_view>

#ifdef _WIN32
extern "C" __declspec(dllexport) int tyloi_host_main(int argc, char** argv) {
#else
int main(int argc, char** argv) {
#endif
    try {
        if (argc == 2 && std::string_view(argv[1]) == "--hardware-json") {
            std::cout << tyloi::host::hardware().dump() << '\n';
            return 0;
        }
        if (argc == 2 && std::string_view(argv[1]) == "--serve") {
            auto path = std::filesystem::canonical(tyloi::path_from_utf8(argv[0])).parent_path();
#ifdef _WIN32
            path /= "tyloi-engine.exe";
#else
            path /= "tyloi-engine";
#endif
            auto utf8 = path.u8string();
            return tyloi::host::serve(std::string(utf8.begin(), utf8.end()));
        }
        return tyloi::commands::run_runtime(argc, argv);
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
