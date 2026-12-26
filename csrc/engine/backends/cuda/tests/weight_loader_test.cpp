#include "execution_fixture.h"
#include "weight_loader_cases.h"

#include <iostream>
#include <string_view>

int main(int argc, char** argv) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count == 0)
        return 77;
    try {
        if (argc > 1) {
            if (std::string_view(argv[1]) != "--row-correction-check")
                throw std::runtime_error("invalid weight loader test option");
            check_gguf_row_correction(argc, argv);
            return 0;
        }
        tyloi::cuda::test::weight_loader_cases::run();
        TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        std::cout << "PASS: dense and linear loading preserve dtype, placement, outputs and validation\n";
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
