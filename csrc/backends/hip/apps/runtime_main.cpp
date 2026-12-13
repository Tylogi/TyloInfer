#include "host/host.h"

#include <iostream>
#include <string_view>

namespace mfq::cuda::commands {
int run_runtime(int argc, char** argv);
}

int main(int argc, char** argv) {
    if (argc == 2 && std::string_view(argv[1]) == "--hardware-json") {
        std::cout << tyloi::host::hardware().dump() << '\n';
        return 0;
    }
    return mfq::cuda::commands::run_runtime(argc, argv);
}
