#include "gguf_runtime_cases.h"
#include "engine/backends/cuda/kernels/projection/gguf/input.h"
#include "engine/backends/cuda/ops/gguf/rotation.h"
#include "engine/backends/cuda/kernels/hadamard/transform.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include <stdexcept>

namespace gguf_rotation_test {
void check() {

    namespace gg = tyloi::cuda::gguf;
    const auto stream = mfq_current_cuda_stream();
    int can_map = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(
        cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, mfq_current_cuda_device()));
    int cases = 0;
    for (int rows : {1, 4, 17})
        for (int columns : {32, 96, 128, 640})
            for (int block : {1, 2, 4, 8, 16, 32, 64, 128}) {
                if (columns % block)
                    continue;
                for (auto dtype : {tyloi::tensor::kFloat16, tyloi::tensor::kFloat32, tyloi::tensor::kBFloat16})
                    for (int view = 0; view < 2; ++view)
                        for (bool identity : {false, true}) {
                            auto host =
                                ::tyloi::cuda::empty({rows, 2 * columns + 1}, tyloi::tensor::TensorOptions()
                                                                                  .device(tyloi::tensor::kCPU)
                                                                                  .dtype(tyloi::tensor::kFloat32));
                            for (int64_t i = 0; i < host.numel(); ++i)
                                host.data_ptr<float>()[i] = i % 43 == 0 ? 0 : std::sin(float(i) * .071f) * 17.f;
                            auto backing = host.to(dtype).to(tyloi::tensor::kCUDA);
                            auto input = view ? backing.slice(1, 1, 2 * columns + 1, 2) : backing.narrow(1, 0, columns);
                            tyloi::encoding::GgmlInputRotation rotation;
                            rotation.block = block;
                            if (!identity) {
                                rotation.signs_cpu.resize(columns);
                                auto signs =
                                    ::tyloi::cuda::empty({columns}, host.options().dtype(tyloi::tensor::kInt8));
                                for (int k = 0; k < columns; ++k)
                                    signs.data_ptr<int8_t>()[k] = rotation.signs_cpu[k] = (k * 17 + k / 7) % 3 ? -1 : 1;
                                rotation.signs_device = signs.to(tyloi::tensor::kCUDA);
                            }
                            const auto values =
                                tyloi::cuda::gguf::apply_rotation(rotation, input).to(tyloi::tensor::kFloat32);
                            const auto bytes = int64_t(rows * gg::q8_row_bytes(columns));
                            auto reference =
                                ::tyloi::cuda::empty({bytes}, backing.options().dtype(tyloi::tensor::kUInt8));
                            auto actual = ::tyloi::cuda::empty({bytes + 32}, reference.options());
                            gg::quantize_input(values.data_ptr<float>(), rows, columns, reference.data_ptr(), stream);
                            const auto expected = reference.cpu(), expected_values = values.cpu();
                            for (int publish = 0; publish <= (can_map ? 1 : 0); ++publish) {
                                std::unique_ptr<tyloi::cuda::HostBuffer> host_output;
                                void* mapped = nullptr;
                                if (publish) {
                                    host_output = std::make_unique<tyloi::cuda::HostBuffer>(
                                        rows * columns * sizeof(float) + 32, true);
                                    std::memset(host_output->data(), 0xa5, host_output->size());
                                    TYLOINFER_NATIVE_CUDA_CHECK(
                                        cudaHostGetDevicePointer(&mapped, host_output->data(), 0));
                                }
                                TYLOINFER_NATIVE_CUDA_CHECK(
                                    cudaMemsetAsync(actual.data_ptr(), 0xa5, actual.nbytes(), stream));
                                const auto type = dtype == tyloi::tensor::kFloat16    ? gg::InputType::Float16
                                                  : dtype == tyloi::tensor::kBFloat16 ? gg::InputType::BFloat16
                                                                                      : gg::InputType::Float32;
                                if (!gg::try_prepare_rotated_moe_input(
                                        input.data_ptr(), type, rows, columns, input.stride(0), input.stride(1),
                                        identity ? nullptr : rotation.signs_device.data_ptr<int8_t>(), block,
                                        actual.data_ptr<uint8_t>() + 16, static_cast<float*>(mapped), stream))
                                    throw std::runtime_error("Register Hadamard/Q8 was not dispatched");
                                const auto result = actual.cpu();
                                if (std::memcmp(result.data_ptr<uint8_t>() + 16, expected.data_ptr(), bytes))
                                    throw std::runtime_error("Fused Hadamard changed native Q8 bytes");
                                for (int j = 0; j < 16; ++j)
                                    if (result.data_ptr<uint8_t>()[j] != 0xa5 ||
                                        result.data_ptr<uint8_t>()[bytes + 16 + j] != 0xa5)
                                        throw std::runtime_error("Fused Hadamard overwrote output guards");
                                if (publish) {
                                    if (std::memcmp(host_output->data(), expected_values.data_ptr(),
                                                    rows * columns * sizeof(float)))
                                        throw std::runtime_error(
                                            "Fused Hadamard CPU input differs from staged precision");
                                    const auto* guard = static_cast<const uint8_t*>(host_output->data()) +
                                                        rows * columns * sizeof(float);
                                    for (int j = 0; j < 32; ++j)
                                        if (guard[j] != 0xa5)
                                            throw std::runtime_error("Fused Hadamard overwrote mapped CPU guards");
                                }
                                ++cases;
                            }
                            if (dtype == tyloi::tensor::kBFloat16 || view)
                                continue;
                            const auto gate = host.narrow(1, 0, columns).contiguous().to(tyloi::tensor::kCUDA),
                                       up = (gate * -.25f).contiguous();
                            for (float limit : {0.f, 1.3f}) {
                                auto hidden = ::tyloi::cuda::empty({rows, columns}, gate.options().dtype(dtype));
                                gg::materialize_moe_hidden(gate.data_ptr<float>(), up.data_ptr<float>(), rows, columns,
                                                           dtype == tyloi::tensor::kFloat16, limit, hidden.data_ptr(),
                                                           stream);
                                const auto transformed =
                                    tyloi::cuda::gguf::apply_rotation(rotation, hidden).to(tyloi::tensor::kFloat32);
                                gg::quantize_input(transformed.data_ptr<float>(), rows, columns, reference.data_ptr(),
                                                   stream);
                                if (!gg::try_quantize_rotated_moe_hidden(
                                        gate.data_ptr<float>(), up.data_ptr<float>(), rows, columns,
                                        dtype == tyloi::tensor::kFloat16, limit,
                                        identity ? nullptr : rotation.signs_device.data_ptr<int8_t>(), block,
                                        actual.data_ptr(), stream))
                                    throw std::runtime_error("Fused SwiGLU/Hadamard/Q8 was not dispatched");
                                const auto a = actual.cpu(), b = reference.cpu();
                                if (std::memcmp(a.data_ptr(), b.data_ptr(), bytes))
                                    throw std::runtime_error("Fused SwiGLU/Hadamard changed hidden Q8 bytes");
                                ++cases;
                            }
                        }
            }
    std::printf("Fused Hadamard/Q8 and SwiGLU/Hadamard/Q8 blocks1..128, strided inputs, CPU publication and guards "
                "cases=%d PASS\n",
                cases);
    std::fflush(stdout);
}
} // namespace gguf_rotation_test
