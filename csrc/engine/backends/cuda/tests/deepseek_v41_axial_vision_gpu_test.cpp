#include "deepseek_v41_vision_fixture.h"
#include <cmath>
#include "engine/backends/cuda/executor/executor.h"
#include "engine/models/deepseek_v41/axial_patch_encoder.h"
#include "engine/models/source/model.h"
#include "engine/ops/ops.h"
#include "engine/residency.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/weights/loader.h"

#include <cuda_runtime.h>

#include <cstdint>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

tyloi::tensor::DenseTensor encode(const tyloi::cuda::axial_patch_vision::Encoder& encoder, tyloi::Residency& weights,
                                  const tyloi::cuda::axial_patch_vision::Config& config, tyloi::tensor::Tensor patches,
                                  int height, int width) {
    const auto expected_rows =
        tyloi::models::axial_patch_vision::aligned_grid(height, width, static_cast<int>(config.downsample_ratio))
            .count();
    auto steps = encoder.encode(std::move(patches), height, width);
    tyloi::weights::Loan loan(weights);
    tyloi::tensor::Tensor encoded;
    while (auto step = steps.next()) {
        if (step.workspace) {
            const auto work = *step.workspace;
            if (work.bytes)
                loan.begin(work.bytes);
            else
                loan.finish(*work.output);
        } else if (step.value)
            encoded = std::move(*step.value);
    }
    if (!encoded)
        throw std::runtime_error("axial vision produced no output");
    auto host = encoded.dense().to(tyloi::tensor::kFloat32).to(tyloi::tensor::Device{tyloi::tensor::kCPU}).contiguous();
    if (host.dim() != 2 || host.size(0) != expected_rows || host.size(1) != config.output_hidden) {
        throw std::runtime_error("axial vision output geometry mismatch");
    }
    return host;
}

void test_grids(tyloi::Residency& weights, tyloi::tensor::Device device) {
    const auto source = tyloi::tests::axial_vision::fixture();
    const auto loader = tyloi::weights::Loader(*source, weights, {}, {.target = device});
    const tyloi::cuda::axial_patch_vision::Config config{8, 1, 1, 12, 2, 3, 16};
    const auto encoder = tyloi::cuda::axial_patch_vision::Encoder::load(loader, config);
    const auto options = tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kFloat32).device(device);
    const auto grid = encode(encoder, weights, config, tyloi::ops::zeros({16, 3, 2, 2}, options), 4, 4);
    const auto full = encode(encoder, weights, config, tyloi::ops::zeros({9, 12}, options), 3, 3);
    const auto corner = encode(encoder, weights, config, tyloi::ops::zeros({1, 12}, options), 1, 1);
    // Constant patch embeddings give the same result for the same padding pattern.
    for (int i = 0; i < config.output_hidden; ++i) {
        const auto a = full.data_ptr<float>()[i];
        const auto b = corner.data_ptr<float>()[i];
        const auto* rows = grid.data_ptr<float>();
        if (!(a > b && std::abs(a - rows[i]) < .003f && std::abs(b - rows[3 * config.output_hidden + i]) < .003f))
            throw std::runtime_error("axial vision padding changed between grid sizes");
    }
    try {
        encode(encoder, weights, config, tyloi::ops::zeros({16, 2, 2, 3}, options), 4, 4);
        throw std::logic_error("axial vision accepted channels-last patch data");
    } catch (const std::invalid_argument&) {
    }
}

} // namespace

int main() try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || devices == 0) {
        return 77;
    }
    const tyloi::tensor::Device device{tyloi::tensor::kCUDA, 0};
    tyloi::cuda::Executor execution({}, device.index);
    auto scope = execution.enter();
    tyloi::Residency weights;
    test_grids(weights, device);
    return 0;
} catch (const std::exception& error) {
    std::cerr << "DeepSeek-V4.1 axial vision test failed: " << error.what() << '\n';
    return 1;
}
