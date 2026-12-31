#include "gguf_runtime_cases.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/experts/shared_gate.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <memory>
#include <stdexcept>

namespace gguf_routed_reduce_test {

void run_fused_expert_reduce() {
    int can_map = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(
        cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, mfq_current_cuda_device()));
    for (int tokens : {1, 2, 4})
        for (int routes : {1, 3, 10, 33})
            for (int columns : {7, 257, 640})
                for (bool half : {false, true}) {
                    const auto options =
                        tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
                    auto host = ::tyloi::cuda::empty({tokens, routes, columns}, options),
                         weights = ::tyloi::cuda::empty({tokens, routes}, options);
                    for (int i = 0; i < host.numel(); ++i)
                        host.data_ptr<float>()[i] = 5.f * std::sin(float(i) * .17f);
                    for (int i = 0; i < weights.numel(); ++i)
                        weights.data_ptr<float>()[i] = .1f * std::cos(float(i) * .3f);
                    const auto pairs = host.to(tyloi::tensor::kCUDA), coefficients = weights.to(tyloi::tensor::kCUDA);
                    const auto dtype = half ? tyloi::tensor::kFloat16 : tyloi::tensor::kFloat32;
                    auto actual = ::tyloi::cuda::empty({tokens, columns}, pairs.options().dtype(dtype));
                    for (int cpu = 0; cpu <= (can_map ? 1 : 0); ++cpu) {
                        std::unique_ptr<tyloi::cuda::HostBuffer> buffer;
                        void* mapped = nullptr;
                        const int words = (routes + 31) / 32;
                        const auto values_offset =
                            (64 + tokens * words * sizeof(std::uint32_t) + 127) & ~std::size_t(127);
                        if (cpu) {
                            buffer = std::make_unique<tyloi::cuda::HostBuffer>(values_offset + host.nbytes(), true);
                            TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, buffer->data(), 0));
                            auto* mask =
                                reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(buffer->data()) + 64);
                            std::fill_n(mask, tokens * words, 0u);
                            auto* values =
                                reinterpret_cast<float*>(static_cast<std::uint8_t*>(buffer->data()) + values_offset);
                            for (int slot = 0; slot < tokens * routes; ++slot) {
                                const auto route = slot % routes;
                                const bool host_slot = slot % 3 == 0 || route == routes - 1;
                                if (host_slot)
                                    mask[(slot / routes) * words + route / 32] |= std::uint32_t{1} << (route % 32);
                                for (int col = 0; col < columns; ++col) {
                                    const auto at = slot * columns + col;
                                    values[at] = -2.f * host.data_ptr<float>()[at] + .1f;
                                    if (host_slot)
                                        host.data_ptr<float>()[at] = values[at];
                                }
                            }
                            *static_cast<std::uint32_t*>(buffer->data()) = 1;
                        }
                        const auto* base = static_cast<const std::uint8_t*>(mapped);
                        tyloi::cuda::gguf::reduce_moe_output(
                            pairs.data_ptr<float>(), coefficients.data_ptr<float>(), tokens, routes, columns, half,
                            actual.data_ptr(), cpu ? reinterpret_cast<const float*>(base + values_offset) : nullptr,
                            cpu ? reinterpret_cast<const std::uint32_t*>(base + 64) : nullptr,
                            cpu ? reinterpret_cast<const std::uint32_t*>(base) : nullptr, mfq_current_cuda_stream());
                        const auto expected =
                            moe_weighted_reduce_cuda(host.to(dtype).to(tyloi::tensor::kCUDA), coefficients);
                        if ((actual.to(tyloi::tensor::kFloat32) - expected.to(tyloi::tensor::kFloat32))
                                .abs()
                                .max()
                                .item<float>() != 0)
                            throw std::runtime_error(
                                "fused GGUF expert reduction changed FP16 rounding, CPU slots or output tails");
                        if (half) {
                            auto shared_host = ::tyloi::cuda::empty({tokens, columns}, options);
                            for (int i = 0; i < tokens * columns; ++i)
                                shared_host.data_ptr<float>()[i] = .03125f * std::sin(float(i) * .13f);
                            const auto shared = shared_host.to(tyloi::tensor::kCUDA);
                            auto combined = ::tyloi::cuda::empty_like(shared);
                            // The preceding original reducer already joined the CPU flag.
                            tyloi::cuda::gguf::reduce_moe_output_shared_f32(
                                pairs.data_ptr<float>(), coefficients.data_ptr<float>(), tokens, routes, columns,
                                combined.data_ptr<float>(), shared.data_ptr<float>(),
                                cpu ? reinterpret_cast<const float*>(base + values_offset) : nullptr,
                                cpu ? reinterpret_cast<const std::uint32_t*>(base + 64) : nullptr,
                                mfq_current_cuda_stream());
                            const auto original = (actual.to(tyloi::tensor::kFloat32) + shared).cpu(),
                                       fused = combined.cpu();
                            if (std::memcmp(original.data_ptr(), fused.data_ptr(), original.nbytes()))
                                throw std::runtime_error(
                                    "F32 shared reduction changed routed rounding, CPU masks or tail bytes");
                            const auto input = shared.to(tyloi::tensor::kFloat16);
                            const auto scalar =
                                host.reshape({tokens * routes, columns}).narrow(0, 0, 1).to(tyloi::tensor::kCUDA);
                            for (const auto& expert : {input, shared}) {
                                const auto scaled = try_shared_gate_multiply_cuda(input, scalar, expert);
                                if (!scaled)
                                    throw std::runtime_error("missing shared gate reference");
                                const auto reference = (actual.to(tyloi::tensor::kFloat32) + *scaled).cpu();
                                reduce_gated_experts_cuda(
                                    input, scalar, expert, pairs, coefficients, combined,
                                    cpu ? reinterpret_cast<const float*>(base + values_offset) : nullptr,
                                    cpu ? reinterpret_cast<const std::uint32_t*>(base + 64) : nullptr);
                                const auto reduced = combined.cpu();
                                if (std::memcmp(reference.data_ptr(), reduced.data_ptr(), reference.nbytes()))
                                    throw std::runtime_error(
                                        "gated expert reduction differs from separate gate and sum");
                            }
                        }
                    }
                }

    using namespace tyloi;
    constexpr float half_ulp_at_one = 1.f / 2048.f;
    const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32);
    auto pairs_host = cuda::empty({1, 2, 2}, options);
    const float pair_values[]{1.f, 1.f + 2 * half_ulp_at_one, half_ulp_at_one, 0.f};
    std::copy_n(pair_values, 4, pairs_host.data_ptr<float>());
    auto shared_host = cuda::empty({1, 2}, options);
    shared_host.data_ptr<float>()[0] = -1.f;
    shared_host.data_ptr<float>()[1] = half_ulp_at_one;
    const auto pairs = pairs_host.to(tyloi::tensor::kCUDA);
    const auto weights = cuda::full({1, 2}, 1.f, pairs.options());
    const auto shared = shared_host.to(tyloi::tensor::kFloat16).to(tyloi::tensor::kCUDA);
    auto actual = cuda::empty({1, 2}, shared.options());
    const auto stream = mfq_current_cuda_stream();
    cuda::gguf::reduce_moe_output(pairs.data_ptr<float>(), weights.data_ptr<float>(), 1, 2, 2, true, actual.data_ptr(),
                                  nullptr, nullptr, nullptr, stream, nullptr, shared.data_ptr());
    const auto result = actual.cpu().to(tyloi::tensor::kFloat32);
    // Column zero cancels only when the routed midpoint rounds before adding.
    // Column one reaches its midpoint after adding and rounds to the even value above it.
    if (result.data_ptr<float>()[0] != 0.f || result.data_ptr<float>()[1] != 1.f + 4 * half_ulp_at_one)
        throw std::runtime_error("fused GGUF shared output changed FP16 rounding order");
    auto combined = cuda::empty({1, 2}, pairs.options());
    const auto shared_f32 = shared_host.to(tyloi::tensor::kCUDA);
    cuda::gguf::reduce_moe_output_shared_f32(pairs.data_ptr<float>(), weights.data_ptr<float>(), 1, 2, 2,
                                             combined.data_ptr<float>(), shared_f32.data_ptr<float>(), nullptr, nullptr,
                                             stream);
    const auto promoted = combined.cpu();
    if (promoted.data_ptr<float>()[0] != 0.f || promoted.data_ptr<float>()[1] != 1.f + 3 * half_ulp_at_one)
        throw std::runtime_error("F32 shared reduction removed routed midpoint rounding or added output rounding");
}
} // namespace gguf_routed_reduce_test
