#pragma once
#include <cuda_runtime.h>
#include <math_constants.h>
#include <cstdint>

namespace tyloi::cuda::dflash2::selector {
__device__ inline float warp_sum(float value) {
    for (int offset = 16; offset; offset >>= 1)
        value += __shfl_xor_sync(0xffffffffu, value, offset);
    return value;
}

__device__ inline float candidate_score(std::uint64_t packed, std::int64_t previous, const std::uint16_t* predecessor,
                                        const std::uint16_t* successor, const float* hidden, std::int64_t index,
                                        int rank, int lane) {
    float edge = 0.f;
    for (int d = lane; d < rank; d += 32)
        edge += (__uint_as_float(std::uint32_t(predecessor[previous * rank + d]) << 16) * hidden[d]) *
                __uint_as_float(std::uint32_t(successor[index * rank + d]) << 16);
    return __uint_as_float(std::uint32_t(packed >> 32)) + warp_sum(edge);
}

} // namespace tyloi::cuda::dflash2::selector
