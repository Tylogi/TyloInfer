#include "gguf_projection_cases.h"

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/projection/dense.h"
#include "engine/ops/ops.h"

#include <cmath>
#include <cstring>
#include <exception>
#include <iostream>
#include <stdexcept>

namespace tyloi::cuda::test {

void verify_dense_projection_contract() {
    const auto require = [](bool condition, const char* message) {
        if (!condition)
            throw std::runtime_error(message);
    };
    const auto project = [](const tensor::DenseTensor& input, const tensor::DenseTensor& weight) {
        return tyloi::ops::linear(input, tensor::Tensor(weight)).dense();
    };
    const tensor::Device device(tensor::kCUDA, mfq_current_cuda_device());
    int cases = 0, graphs = 0;
    for (int tokens : {1, 2, 3, 4, 5, 6, 7, 8, 9, 12, 15, 16, 17, 24, 31, 32})
        for (int rows : {3, 23, 96})
            for (int width : {127, 768, 5120})
                for (int offset : {0, 1}) {
                    auto xh = cuda::empty({tokens * width + offset},
                                          tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kFloat32));
                    auto wh = cuda::empty({rows * width + offset}, xh.options());
                    for (std::int64_t i = 0; i < xh.numel(); ++i)
                        xh.data_ptr<float>()[i] = std::sin(float(i) * .173f) * 2.f;
                    for (std::int64_t i = 0; i < wh.numel(); ++i)
                        wh.data_ptr<float>()[i] = std::cos(float(i) * .31f) * .73f;
                    const auto xs = xh.to(device), ws = wh.to(device);
                    auto input = xs.narrow(0, offset, tokens * width).reshape({tokens, width});
                    const auto weight = ws.narrow(0, offset, rows * width).reshape({rows, width});
                    const auto actual = project(input, weight).cpu();
                    const auto fused = try_dense_f32_projection_cuda(input, weight);
                    require(rows != 3 || fused.defined(), "small F32 projection omitted a supported token window");
                    if (fused.defined()) {
                        const auto expected = fused.cpu();
                        require(!std::memcmp(actual.data_ptr(), expected.data_ptr(), actual.nbytes()),
                                "public projection missed the available short F32 operator");
                    }
                    for (int token = 0; token < tokens; ++token)
                        for (int row = 0; row < rows; ++row) {
                            double sum = 0, magnitude = 0;
                            for (int column = 0; column < width; ++column) {
                                const double term = double(xh.data_ptr<float>()[offset + token * width + column]) *
                                                    wh.data_ptr<float>()[offset + row * width + column];
                                sum += term;
                                magnitude += std::abs(term);
                            }
                            const auto value = actual.data_ptr<float>()[token * rows + row];
                            require(std::isfinite(value) && std::abs(value - sum) <= 1e-5 + 1e-6 * magnitude,
                                    "small F32 projection differs from double reference");
                        }
                    for (int token = 0; fused.defined() && token < tokens; ++token) {
                        const auto single = project(input.narrow(0, token, 1), weight).cpu();
                        require(
                            !std::memcmp(single.data_ptr(), actual.data_ptr<float>() + token * rows, single.nbytes()),
                            "short F32 window changed singleton accumulation");
                    }
                    if ((tokens == 3 || tokens == 8 || tokens == 15 || tokens == 32) && rows == 3 && width == 768 &&
                        offset == 0) {
                        DecodeWindow graph(mfq_current_cuda_stream());
                        tensor::DenseTensor output;
                        auto capture = graph.begin_capture();
                        while (capture->next()) {
                            bool warm;
                            try {
                                output = project(input, weight);
                                warm = capture->finish();
                            } catch (...) {
                                if (!capture->retry(std::current_exception()))
                                    throw;
                                warm = true;
                            }
                            if (warm) {
                                capture->pause();
                                output = {};
                                capture->resume();
                            }
                        }
                        capture->complete();
                        capture.reset();
                        require(graph.valid() && graph.can_enqueue_device_only(),
                                "dense projection lost device Graph execution");
                        const auto original = input.clone();
                        for (float scale : {.3f, .8f, 1.1f}) {
                            input.copy_(original * scale);
                            graph.run();
                            const auto replay = output.cpu();
                            for (int token = 0; token < tokens; ++token) {
                                const auto expected = project(input.narrow(0, token, 1), weight).cpu();
                                require(!std::memcmp(expected.data_ptr(), replay.data_ptr<float>() + token * rows,
                                                     expected.nbytes()),
                                        "F32 Graph differs from changed singleton inputs");
                            }
                            ++graphs;
                        }
                    }
                    ++cases;
                }
    std::cout << "F32 projection: " << cases << " cases, " << graphs << " changing Graph replays passed\n";
}

} // namespace tyloi::cuda::test
