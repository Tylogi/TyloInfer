#include "dflash2_cases.h"
#include "engine/plugins/dflash2/bridge.h"
#include "engine/plugins/loader.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include <array>
#include <bit>
#include <cmath>
#include <climits>
#include <cstring>
#include <iostream>

namespace dflash2_test {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

} // namespace dflash2_test

int main(int argc, char** argv) {
    using namespace dflash2_test;
    // These checks exercise host packing and must work without a CUDA device.
    if (argc == 2 && std::string(argv[1]) == "--weight-quant-check") {
        try {
            check_weight_quantization();
            return 0;
        } catch (const std::exception& error) {
            std::cerr << error.what() << '\n';
            return 1;
        }
    }
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || !count)
        return 77;
    try {
        // Keep the stream owner alive across short, independently allocated
        // fixtures and their graph executables, including instrumented runs.
        tyloi::cuda::Executor executor({}, mfq_current_cuda_device());
        auto execution = executor.enter();
        std::cout << std::unitbuf;
        if (argc == 2 && std::string(argv[1]) == "--dense-target-hidden-check") {
            check_dense_target_hidden();
            return 0;
        }
        if (argc == 3 && (std::string(argv[1]) == "--package-present" || std::string(argv[1]) == "--package-off")) {
            const bool present = std::string(argv[1]) == "--package-present";
            require(bool(tyloi::optimizations::dflash2::resolve()) == present, "DFlash2 plugin selection differs");
            require(tyloi::plugins::loaded("dflash2") == present, "disabled DFlash2 plugin was mapped");
            if (present) {
                check_greedy_selector_walk();
                auto* api = tyloi::optimizations::dflash2::resolve();
                require(api->struct_size >= sizeof(*api) && api->verification_width, "missing DFlash2 planner");
                const auto certain = std::int64_t(std::uint64_t(std::bit_cast<std::uint32_t>(1.f)) << 32);
                const std::array walk{certain, certain, certain, certain, certain, certain, certain};
                require(api->initial_width && api->initial_width(7, 1) == 7 && api->initial_width(7, 2) == 3 &&
                            api->initial_width(7, 3) == 1 && api->initial_width(3, 8) == 1,
                        "DFlash2 initial draft budget differs");
                require(api->verification_width(walk.data(), 7, 7, 12., 15.) == 7 &&
                            api->verification_width(walk.data(), 7, 3, 12., 15.) == 3 &&
                            api->verification_width(walk.data(), 7, 7, 6., 15.) == 3 &&
                            api->verification_width(nullptr, 7, 7, 12., 15.) == 0,
                        "DFlash2 planner width differs");
                require(api->plan_with_history && api->plan_with_history(walk.data(), 7, 7, 12., 15., 0, 0) == 7 &&
                            api->plan_with_history(walk.data(), 7, 7, 12., 15., 0, 7) == 3 &&
                            api->plan_with_history(walk.data(), 7, 7, 12., 15., 8, 15) == 7 &&
                            api->plan_with_history(walk.data(), 7, 7, 12., 15., 2, 1) == 0,
                        "DFlash2 verification history differs");
            }
            run(argv[2]);
            batch_draft_reference(std::filesystem::path(argv[2]) / "batch");
            return 0;
        }
        if (argc != 2)
            throw std::invalid_argument("DFlash2 test requires a workspace fixture directory");
        check_draft_inputs();
        check_greedy_selector_walk();
        check_device_enqueue();
        check_mapped_selector();
        check_mapped_selector(true);
        check_bf16_context();
        check_pointwise_q8();
        check_rms_q8();
        check_tiled_attention();
        check_rotary_table();
        check_tiled_gemm();
        check_kernels();
        run(argv[1]);
        run(std::filesystem::path(argv[1]) / "shared-pool", true);
        context_overlap_reference(std::filesystem::path(argv[1]) / "overlap");
        std::cout << "DFlash2 convolution/RMS/RoPE/attention/loader/block draft/selector/ring/target capture passed\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
