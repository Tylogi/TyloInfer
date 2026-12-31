#include "gguf_runtime_cases.h"
#include "gguf_storage_fixture.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/kernels/projection/gguf/input.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include <cstring>
#include <iostream>

namespace gguf_input_test {
void check() {

    using namespace tyloi::cuda::gguf;
    const auto device = mfq_current_cuda_device();
    const auto stream = mfq_get_current_cuda_stream(device).stream();
    int can_map = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device));
    int cases = 0;
    for (int rows : {1, 2, 4, 32})
        for (int columns : {32, 96, 288})
            for (auto dtype : {tyloi::tensor::kFloat32, tyloi::tensor::kFloat16, tyloi::tensor::kBFloat16})
                for (int layout = 0; layout < 4; ++layout) {
                    const auto options =
                        tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
                    const auto height = layout == 2 ? columns : layout == 3 ? 1 : rows;
                    const auto width = layout == 2 ? rows + 3 : layout == 1 ? 2 * columns + 3 : columns;
                    auto base = ::tyloi::cuda::empty({height, width}, options);
                    for (std::int64_t i = 0; i < base.numel(); ++i)
                        base.data_ptr<float>()[i] = i % 67 == 0 ? 0.f : 17.f * std::sin(float(i) * .071f);
                    base = base.to(dtype).to(tyloi::tensor::Device(tyloi::tensor::kCUDA, device));
                    auto source = layout == 3   ? base.expand({rows, columns})
                                  : layout == 2 ? base.transpose(0, 1).narrow(0, 1, rows)
                                  : layout == 1 ? base.slice(1, 1, 2 * columns + 1, 2)
                                                : base;
                    const auto canonical = source.to(tyloi::tensor::kFloat32).contiguous();
                    const auto bytes = rows * q8_row_bytes(columns);
                    auto reference =
                        ::tyloi::cuda::empty({std::int64_t(bytes)}, source.options().dtype(tyloi::tensor::kUInt8));
                    auto actual = ::tyloi::cuda::empty({std::int64_t(bytes + 32)}, reference.options());
                    quantize_input(canonical.data_ptr<float>(), rows, columns, reference.data_ptr(), stream);
                    const auto type = dtype == tyloi::tensor::kFloat16    ? InputType::Float16
                                      : dtype == tyloi::tensor::kBFloat16 ? InputType::BFloat16
                                                                          : InputType::Float32;
                    for (int publish = 0; publish <= (can_map ? 3 : 0); ++publish) {
                        std::unique_ptr<tyloi::cuda::HostBuffer> cpu;
                        void* mapped = nullptr;
                        if (publish % 2) {
                            cpu = std::make_unique<tyloi::cuda::HostBuffer>(rows * columns * sizeof(float) + 32, true);
                            std::memset(cpu->data(), 0xa5, cpu->size());
                            TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, cpu->data(), 0));
                        }
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(actual.data_ptr(), 0xa5, actual.nbytes(), stream));
                        std::unique_ptr<tyloi::cuda::HostBuffer> route_host;
                        tyloi::tensor::DenseTensor ids_host, ids;
                        if (publish >= 2) {
                            ids_host = ::tyloi::cuda::empty({rows, 3}, options.dtype(tyloi::tensor::kInt64));
                            for (int i = 0; i < rows * 3; ++i)
                                ids_host.data_ptr<std::int64_t>()[i] = i % 2 ? -i : (std::int64_t(1) << 39) + i;
                            ids = ids_host.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, device));
                            route_host = std::make_unique<tyloi::cuda::HostBuffer>(128 + ids_host.nbytes() + 32, true);
                            std::memset(route_host->data(), 0xa5, route_host->size());
                            *static_cast<std::uint32_t*>(route_host->data()) = 0;
                            void* route_mapped = nullptr;
                            TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&route_mapped, route_host->data(), 0));
                            prepare_moe_input(source.data_ptr(), type, rows, columns, source.stride(0),
                                              source.stride(1), actual.data_ptr<std::uint8_t>() + 16,
                                              static_cast<float*>(mapped), stream);
                            tyloi::cuda::moe_publish_routes(
                                nullptr, reinterpret_cast<const std::int32_t*>(ids.data_ptr()), nullptr,
                                reinterpret_cast<std::int32_t*>(static_cast<std::uint8_t*>(route_mapped) + 128),
                                static_cast<std::uint32_t*>(route_mapped), 0, rows * 3 * 2, stream);
                        } else
                            prepare_moe_input(source.data_ptr(), type, rows, columns, source.stride(0),
                                              source.stride(1), actual.data_ptr<std::uint8_t>() + 16,
                                              static_cast<float*>(mapped), stream);
                        const auto host = actual.cpu(), expected = reference.cpu();
                        if (std::memcmp(host.data_ptr<std::uint8_t>() + 16, expected.data_ptr(), bytes))
                            throw std::runtime_error("GGUF fused input changed Q8 activation bytes");
                        for (int i = 0; i < 16; ++i)
                            if (host.data_ptr<std::uint8_t>()[i] != 0xa5 ||
                                host.data_ptr<std::uint8_t>()[bytes + 16 + i] != 0xa5)
                                throw std::runtime_error("GGUF fused input wrote outside activation packet");
                        if (publish % 2) {
                            const auto expected_cpu = canonical.cpu();
                            if (std::memcmp(cpu->data(), expected_cpu.data_ptr(), expected_cpu.nbytes()))
                                throw std::runtime_error("GGUF fused input changed CPU activations");
                            const auto* tail = static_cast<const std::uint8_t*>(cpu->data()) + expected_cpu.nbytes();
                            for (int i = 0; i < 32; ++i)
                                if (tail[i] != 0xa5)
                                    throw std::runtime_error("GGUF fused input wrote outside CPU packet");
                        }
                        if (publish >= 2) {
                            const auto* packet = static_cast<const std::uint8_t*>(route_host->data());
                            if (*reinterpret_cast<const std::uint32_t*>(packet) != 1 ||
                                std::memcmp(packet + 128, ids_host.data_ptr(), ids_host.nbytes()))
                                throw std::runtime_error("GGUF fused input route publication changed IDs/ready flag");
                            for (std::size_t i = 4; i < 128; ++i)
                                if (packet[i] != 0xa5)
                                    throw std::runtime_error("GGUF fused input route header guard changed");
                            for (std::size_t i = 128 + ids_host.nbytes(); i < route_host->size(); ++i)
                                if (packet[i] != 0xa5)
                                    throw std::runtime_error("GGUF fused input wrote outside route packet");
                        }
                        ++cases;
                    }
                }
    std::cout << "GGUF direct/strided FP32/FP16/BF16 input Q8/CPU bytes/tails PASS cases=" << cases << '\n';
}
} // namespace gguf_input_test
