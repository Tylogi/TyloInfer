#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/kernels/moe/raw.h"
#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

int main() try {
    using namespace tyloi;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    cuda::Executor executor({}, 0);
    auto execution = executor.enter();
    const auto cpu = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    const tyloi::tensor::Device device(tyloi::tensor::kCUDA, 0);
    int cases = 0;
    for (const auto dtype : {tyloi::tensor::kFloat32, tyloi::tensor::kFloat16, tyloi::tensor::kBFloat16})
        for (const int rows : {1, 2, 5, 9})
            for (const int experts : {17, 32, 33, 65, 129, 256, 511, 512})
                for (const int requested : {1, 8, 32})
                    for (const int mode : {0, 1, 2})
                        for (const int data : {0, 1, 2}) {
                            const int count = std::min(requested, experts);
                            auto host = cuda::empty({rows, experts}, cpu);
                            for (int i = 0; i < rows * experts; ++i)
                                host.data_ptr<float>()[i] = data == 2 ? (i % experts == 0 ? 0.f : -1000.f)
                                                            : data    ? float((i % 7) - 3)
                                                                      : float(std::sin(i * .137) * 9.);
                            host.data_ptr<float>()[experts - 1] = NAN;
                            auto input = host.to(device, dtype);
                            auto ids = cuda::empty({rows, count}, input.options().dtype(tyloi::tensor::kInt32));
                            auto weights = cuda::empty({rows, count}, input.options().dtype(tyloi::tensor::kFloat32));
                            auto reference_ids = cuda::empty_like(ids);
                            auto reference_weights = cuda::empty_like(weights);
                            using namespace cuda::moe_raw;
                            const auto numeric = dtype == tyloi::tensor::kFloat16    ? cuda::NumericType::f16
                                                 : dtype == tyloi::tensor::kBFloat16 ? cuda::NumericType::bf16
                                                                                     : cuda::NumericType::f32;
                            Router route{input.data_ptr(),
                                         nullptr,
                                         reference_ids.data_ptr<int32_t>(),
                                         reference_weights.data_ptr<float>(),
                                         rows,
                                         experts,
                                         0,
                                         count,
                                         false,
                                         false,
                                         mode == 1,
                                         mode == 2,
                                         1e-20f,
                                         .75f,
                                         numeric,
                                         RouterKernel::generic};
                            topk(route, cuda::current_stream(0).stream());
                            route.ids = ids.data_ptr<int32_t>();
                            route.weights = weights.data_ptr<float>();
                            route.kernel = RouterKernel::cached;
                            topk(route, cuda::current_stream(0).stream());
                            const auto actual_ids = ids.cpu(), expected_ids = reference_ids.cpu();
                            if (std::memcmp(actual_ids.data_ptr(), expected_ids.data_ptr(), actual_ids.nbytes()))
                                throw std::runtime_error("register router changed selected experts or tie ordering");
                            const auto actual = weights.cpu(), expected = reference_weights.cpu();
                            for (int i = 0; i < rows * count; ++i) {
                                const float a = actual.data_ptr<float>()[i], b = expected.data_ptr<float>()[i];
                                if (!(std::abs(a - b) <= 2e-6f || (std::isnan(a) && std::isnan(b))))
                                    throw std::runtime_error("register router changed probability normalization");
                            }
                            ++cases;
                        }
    std::cout << "Register router vs generic reference PASS cases=" << cases << '\n';
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
