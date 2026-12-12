#include "engine/backends/cuda/tests/gguf_cpu_activation_test.h"
#include "engine/backends/cuda/tests/gguf_cpu_quantize_test.h"

#include <exception>
#include <iostream>
#include <stdexcept>
#include <string_view>

int main(int argc, char** argv) try {
    if (argc == 2) {
        const std::string_view mode = argv[1];
        if (mode == "--cpu-activation-check") {
            gguf_cpu_activation_test::check();
            return 0;
        }
        if (mode == "--cpu-quantize-check") {
            gguf_cpu_quantize_test::check();
            return 0;
        }
        if (mode == "--cpu-activation-bench") {
            gguf_cpu_activation_test::bench();
            return 0;
        }
        if (mode == "--cpu-quantize-bench") {
            gguf_cpu_quantize_test::bench();
            return 0;
        }
    }
    throw std::invalid_argument("expected a CPU GGUF activation or quantization check");
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
