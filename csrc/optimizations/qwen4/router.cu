#include "dependent.cuh"
#include "engine/backends/cuda/kernels/warp_sums.cuh"
#include "plugins/cuda/qwen4/router.h"
#include <cuda_fp16.h>
#include <type_traits>
#include "engine/backends/cuda/kernels/kernel_dispatch_trace.h"

namespace tyloi::optimizations::qwen4 {
namespace {
template <int Tokens, bool Packed, class Input>
__global__ void project_router(const Input* input, __half* prepared, const float* weight, float* output,
                               std::int64_t experts, std::int64_t width) {
    cuda::dependent_release();
    constexpr int Warps = 8;
    constexpr int Outputs = 1;
    __shared__ float partial[Outputs][Tokens][Warps];
    const auto expert = std::int64_t(blockIdx.x) * Outputs;
    float4 first_weight[Outputs]{};
    if constexpr (Packed) {
#pragma unroll
        for (int r = 0; r < Outputs; ++r)
            if (expert + r < experts && threadIdx.x < width / 4)
                first_weight[r] = reinterpret_cast<const float4*>(weight + (expert + r) * width)[threadIdx.x];
    }
    cuda::dependent_wait();
    float sums[Outputs][Tokens]{};
    // Keep the generic F32 projection's per-thread FMA and reduction order.
    // Convert half values in registers and share each weight across queries.
    if constexpr (Packed) {
        for (std::int64_t i = threadIdx.x; i < width / 4; i += Warps * 32) {
            float4 w[Outputs]{};
#pragma unroll
            for (int r = 0; r < Outputs; ++r)
                if (expert + r < experts)
                    w[r] = i == threadIdx.x ? first_weight[r]
                                            : reinterpret_cast<const float4*>(weight + (expert + r) * width)[i];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                __half2 first, second;
                if constexpr (std::is_same_v<Input, __half>) {
                    const auto bits = reinterpret_cast<const uint2*>(input + t * width)[i];
                    first = *reinterpret_cast<const __half2*>(&bits.x);
                    second = *reinterpret_cast<const __half2*>(&bits.y);
                } else {
                    const auto raw = reinterpret_cast<const float4*>(input + t * width)[i];
                    first = __floats2half2_rn(raw.x, raw.y);
                    second = __floats2half2_rn(raw.z, raw.w);
                    if (blockIdx.x == 0)
                        reinterpret_cast<uint2*>(prepared + t * width)[i] = make_uint2(
                            *reinterpret_cast<const unsigned*>(&first), *reinterpret_cast<const unsigned*>(&second));
                }
                const auto a = __half22float2(first);
                const auto b = __half22float2(second);
#pragma unroll
                for (int r = 0; r < Outputs; ++r) {
                    sums[r][t] = fmaf(w[r].x, a.x, sums[r][t]);
                    sums[r][t] = fmaf(w[r].y, a.y, sums[r][t]);
                    sums[r][t] = fmaf(w[r].z, b.x, sums[r][t]);
                    sums[r][t] = fmaf(w[r].w, b.y, sums[r][t]);
                }
            }
        }
    } else {
        for (std::int64_t k = threadIdx.x; k < width; k += Warps * 32) {
            float w[Outputs]{};
#pragma unroll
            for (int r = 0; r < Outputs; ++r)
                if (expert + r < experts)
                    w[r] = weight[(expert + r) * width + k];
#pragma unroll
            for (int t = 0; t < Tokens; ++t) {
                const __half rounded = __float2half_rn(float(input[t * width + k]));
                const float x = __half2float(rounded);
                if constexpr (!std::is_same_v<Input, __half>)
                    if (blockIdx.x == 0)
                        prepared[t * width + k] = rounded;
#pragma unroll
                for (int r = 0; r < Outputs; ++r)
                    sums[r][t] = fmaf(w[r], x, sums[r][t]);
            }
        }
    }
    // Divide tokens among lanes as the butterfly narrows, keeping the
    // same pairwise summation order for every token.
    constexpr int Capacity = cuda::warp_sums::capacity(Tokens);
    const int lane = int(threadIdx.x) & 31;
    const int token = cuda::warp_sums::index<Capacity>(lane);
#pragma unroll
    for (int r = 0; r < Outputs; ++r) {
        float values[Capacity]{};
#pragma unroll
        for (int t = 0; t < Tokens; ++t)
            values[t] = sums[r][t];
        const float sum = cuda::warp_sums::reduce<Capacity>(values, lane);
        if (token < Tokens && lane == cuda::warp_sums::owner<Capacity>(token))
            partial[r][token][threadIdx.x / 32] = sum;
    }
    __syncthreads();
    // Each group of eight lanes finishes one token's cross-warp sum.
    const int t = int(threadIdx.x) / Warps, part = lane % Warps;
    if (int(threadIdx.x) / 32 * (32 / Warps) < Tokens) {
#pragma unroll
        for (int r = 0; r < Outputs; ++r) {
            const float value = t < Tokens ? partial[r][t][part] : 0.f;
            const float sum = cuda::warp_sums::plain<Warps / 2, Warps>(value);
            if (!part && t < Tokens && expert + r < experts)
                output[t * experts + expert + r] = sum;
        }
    }
}
} // namespace

void router_projection_cuda(const void* input, bool half_input, void* prepared_input, const float* weight,
                            float* output, int tokens, std::int64_t experts, std::int64_t width, cudaStream_t stream) {
    const bool packed = width % 4 == 0 && reinterpret_cast<std::uintptr_t>(weight) % 16 == 0 &&
                        reinterpret_cast<std::uintptr_t>(input) % (half_input ? 8 : 16) == 0;
    const void* kernel = nullptr;
    const auto launch = [&]<int M>() {
        const auto typed = [&]<class Input>() {
            const auto function = packed ? project_router<M, true, Input> : project_router<M, false, Input>;
            constexpr int Outputs = 1;
            launch_dependent(function, unsigned((experts + Outputs - 1) / Outputs), 256, 0, stream,
                             static_cast<const Input*>(input), static_cast<__half*>(prepared_input), weight, output,
                             experts, width);
            kernel = reinterpret_cast<const void*>(function);
        };
        if (half_input)
            typed.template operator()<__half>();
        else
            typed.template operator()<float>();
    };
#define ROUTE_CASE(M)                                                                                                  \
    case M:                                                                                                            \
        launch.template operator()<M>();                                                                               \
        break
    switch (tokens) {
        ROUTE_CASE(1);
        ROUTE_CASE(2);
        ROUTE_CASE(3);
        ROUTE_CASE(4);
        ROUTE_CASE(5);
        ROUTE_CASE(6);
        ROUTE_CASE(7);
        ROUTE_CASE(8);
    }
#undef ROUTE_CASE
    if (tyloi::cuda::dispatch_trace::enabled())
        tyloi::cuda::dispatch_trace::record(stream, "qwen4_package_router", kernel,
                                            "M=" + std::to_string(tokens) + " experts=" + std::to_string(experts) +
                                                " width=" + std::to_string(width) +
                                                " prepare_half=" + std::to_string(!half_input));
}
} // namespace tyloi::optimizations::qwen4
