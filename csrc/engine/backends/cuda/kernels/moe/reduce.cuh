#pragma once

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <type_traits>

namespace tyloi::cuda::moe_reduce_detail {

template <typename Scalar> __device__ __forceinline__ float widen(Scalar value) {
    if constexpr (std::is_same_v<Scalar, half>)
        return __half2float(value);
    else if constexpr (std::is_same_v<Scalar, __nv_bfloat16>)
        return __bfloat162float(value);
    else
        return value;
}

template <typename Scalar> __device__ __forceinline__ Scalar round(float value) {
    if constexpr (std::is_same_v<Scalar, half>)
        return __float2half_rn(value);
    else if constexpr (std::is_same_v<Scalar, __nv_bfloat16>)
        return __float2bfloat16_rn(value);
    else
        return value;
}

template <typename Pair, typename Output, bool SeparateProducts, bool HostPairs, bool MultiWordMask>
__device__ __forceinline__ float sum_routes(const Pair* pairs, const float* weights, std::int64_t token,
                                            std::int64_t column, std::int64_t routes, std::int64_t columns,
                                            const volatile float* cpu_values, const std::uint32_t* cpu_masks) {
    const auto words = (routes - 1) / 32 + 1;
    std::uint32_t cpu_mask = 0;
    if constexpr (HostPairs)
        if (cpu_masks)
            cpu_mask = cpu_masks[token * words];
    float sum = 0.f;
    for (std::int64_t route = 0; route < routes; ++route) {
        bool from_cpu = false;
        if constexpr (HostPairs) {
            if constexpr (MultiWordMask)
                if (cpu_masks && route && !(route & 31))
                    cpu_mask = cpu_masks[token * words + route / 32];
            from_cpu = (cpu_mask & 1u) != 0;
            cpu_mask >>= 1;
        }
        const auto slot = token * routes + route;
        const auto index = slot * columns + column;
        if constexpr (SeparateProducts) {
            const auto value = from_cpu ? widen(round<Pair>(cpu_values[index])) : widen(__ldg(pairs + index));
            sum = __fadd_rn(sum, __fmul_rn(__ldg(weights + slot), value));
        } else {
            float value = from_cpu ? cpu_values[index] : pairs[index];
            if constexpr (std::is_same_v<Output, half>)
                value = widen(round<half>(value));
            sum += weights[slot] * value;
        }
    }
    return sum;
}

template <bool Half, bool MultiWordMask>
__global__ void reduce_float_pairs(const float* pairs, const float* weights, std::int64_t tokens, std::int64_t routes,
                                   std::int64_t columns, void* output, const volatile float* cpu_values,
                                   const std::uint32_t* cpu_masks, const half* shared) {
    using Output = std::conditional_t<Half, half, float>;
    for (auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < tokens * columns;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        auto value = round<Output>(sum_routes<float, Output, false, true, MultiWordMask>(
            pairs, weights, i / columns, i % columns, routes, columns, cpu_values, cpu_masks));
        if constexpr (Half)
            if (shared)
                value = round<half>(widen(value) + widen(shared[i]));
        static_cast<Output*>(output)[i] = value;
    }
}

// The routed branch still rounds every expert and the final sum to F16.
// A shared F32 branch promotes that rounded result before addition; retaining
// this boundary removes the materialized F16 -> F32 copy without changing it.
template <bool MultiWordMask>
__global__ void reduce_half_pairs_shared_float(const float* pairs, const float* weights, std::int64_t tokens,
                                               std::int64_t routes, std::int64_t columns, float* output,
                                               const volatile float* cpu_values, const std::uint32_t* cpu_masks,
                                               const float* shared) {
    for (auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < tokens * columns;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        const half routed = round<half>(sum_routes<float, half, false, true, MultiWordMask>(
            pairs, weights, i / columns, i % columns, routes, columns, cpu_values, cpu_masks));
        output[i] = __fadd_rn(widen(routed), shared[i]);
    }
}

template <typename Scalar, bool HostPairs, bool MultiWordMask = false>
__global__ void reduce_rounded_pairs(const Scalar* pairs, const float* weights, Scalar* output, int routes, int columns,
                                     const volatile float* cpu_values, const std::uint32_t* cpu_masks) {
    const auto token = blockIdx.y;
    const auto column = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (column >= columns)
        return;
    output[std::int64_t(token) * columns + column] =
        round<Scalar>(sum_routes<Scalar, Scalar, true, HostPairs, MultiWordMask>(pairs, weights, token, column, routes,
                                                                                 columns, cpu_values, cpu_masks));
}

} // namespace tyloi::cuda::moe_reduce_detail
