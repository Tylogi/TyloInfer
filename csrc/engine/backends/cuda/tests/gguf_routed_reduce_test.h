#pragma once
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>

namespace gguf_routed_reduce_test {

inline void run_fused_expert_reduce() {
    int can_map=0;TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&can_map,cudaDevAttrCanMapHostMemory,0));
    for(int tokens:{1,2,4})for(int routes:{1,3,10,33})for(int columns:{7,257,640})for(bool half:{false,true}) {
        const auto options=::tyloi::TensorOptions().device(::tyloi::kCPU).dtype(::tyloi::kFloat32);
        auto host=::tyloi::cuda::empty({tokens,routes,columns},options),weights=::tyloi::cuda::empty({tokens,routes},options);
        for(int i=0;i<host.numel();++i)host.data_ptr<float>()[i]=5.f*std::sin(float(i)*.17f);
        for(int i=0;i<weights.numel();++i)weights.data_ptr<float>()[i]=.1f*std::cos(float(i)*.3f);
        const auto pairs=host.to(::tyloi::kCUDA),coefficients=weights.to(::tyloi::kCUDA);
        const auto dtype=half?::tyloi::kFloat16: ::tyloi::kFloat32;
        auto actual=::tyloi::cuda::empty({tokens,columns},pairs.options().dtype(dtype));
        for(int cpu=0;cpu<=(can_map?1:0);++cpu) {
            std::unique_ptr<tyloi::cuda::HostBuffer> buffer;void* mapped=nullptr;
            const int words = (routes + 31) / 32;
            const auto values_offset = (64 + tokens * words * sizeof(std::uint32_t) + 127) & ~std::size_t(127);
            if (cpu) {
                buffer = std::make_unique<tyloi::cuda::HostBuffer>(values_offset + host.nbytes(), true);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, buffer->data(), 0));
                auto* mask = reinterpret_cast<std::uint32_t*>(static_cast<std::uint8_t*>(buffer->data()) + 64);
                std::fill_n(mask, tokens * words, 0u);
                auto* values = reinterpret_cast<float*>(static_cast<std::uint8_t*>(buffer->data()) + values_offset);
                for (int slot = 0; slot < tokens * routes; ++slot) {
                    const auto route = slot % routes;
                    const bool host_slot = slot % 3 == 0 || route == routes - 1;
                    if (host_slot) mask[(slot / routes) * words + route / 32] |= std::uint32_t{1} << (route % 32);
                    for (int col = 0; col < columns; ++col) {
                        const auto at = slot * columns + col;
                        values[at] = -2.f * host.data_ptr<float>()[at] + .1f;
                        if (host_slot) host.data_ptr<float>()[at] = values[at];
                    }
                }
                *static_cast<std::uint32_t*>(buffer->data()) = 1;
            }
            const auto* base=static_cast<const std::uint8_t*>(mapped);
            tyloi::cuda::gguf::reduce_moe_output(pairs.data_ptr<float>(),coefficients.data_ptr<float>(),tokens,routes,columns,
                half,actual.data_ptr(),cpu?reinterpret_cast<const float*>(base+values_offset):nullptr,
                cpu?reinterpret_cast<const std::uint32_t*>(base+64):nullptr,cpu?reinterpret_cast<const std::uint32_t*>(base):nullptr,
                mfq_current_cuda_stream());
            const auto expected=moe_weighted_reduce_cuda(host.to(dtype).to(::tyloi::kCUDA),coefficients);
            if ((actual.to(::tyloi::kFloat32)-expected.to(::tyloi::kFloat32)).abs().max().item<float>() != 0)
                throw std::runtime_error("fused GGUF expert reduction changed FP16 rounding, CPU slots or output tails");
        }
    }
}
} // namespace gguf_routed_reduce_test
