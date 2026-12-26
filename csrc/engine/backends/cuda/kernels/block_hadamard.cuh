#pragma once
#include <cuda_runtime.h>

namespace tyloi::cuda::hadamard {

__device__ __forceinline__ float finish_eight_warps(const float* scratch, int d) {
    float values[8];
#pragma unroll
    for (int warp = 0; warp < 8; ++warp)
        values[warp] = scratch[(d & 31) + 32 * warp];
#pragma unroll
    for (int span = 1; span < 8; span *= 2) {
#pragma unroll
        for (int group = 0; group < 8 / (2 * span); ++group) {
            const float a = values[2 * group], b = values[2 * group + 1];
            values[group] = (d & (32 * span)) ? a - b : a + b;
        }
    }
    return values[0];
}

// One FP32 coordinate per thread in a Width-thread block. Scratch contains
// Width floats and must not be reused before a subsequent block barrier.
template <int Width> __device__ __forceinline__ float transform(float value, float* scratch) {
    static_assert(Width >= 32 && Width <= 1024 && !(Width & (Width - 1)));
    const int d = threadIdx.x;
#pragma unroll
    for (int stride = 1; stride < 32; stride *= 2) {
        const float other = __shfl_xor_sync(0xffffffffu, value, stride);
        value = (d & stride) ? other - value : value + other;
    }
    if constexpr (Width == 256) {
        // Eight warp values fit in registers. Preserve every FP32 butterfly
        // while replacing three shared-memory exchanges with one publication.
        scratch[d] = value;
        __syncthreads();
        return finish_eight_warps(scratch, d);
    } else {
        // Wider blocks retain the lower-register shared-memory transform.
        for (int stride = 32; stride < Width; stride *= 2) {
            scratch[d] = value;
            __syncthreads();
            const float other = scratch[d ^ stride];
            value = (d & stride) ? other - value : value + other;
            __syncthreads();
        }
        return value;
    }
}

// Multiple rows share each block barrier. Scratch contains Rows * Width
// floats and follows the same reuse rule as the scalar transform.
template <int Width, int Rows> __device__ __forceinline__ void transform(float (&values)[Rows], float* scratch) {
    static_assert(Width >= 32 && Width <= 1024 && !(Width & (Width - 1)) && Rows > 0);
    const int d = threadIdx.x;
#pragma unroll
    for (int stride = 1; stride < 32; stride *= 2) {
#pragma unroll
        for (int row = 0; row < Rows; ++row) {
            const float other = __shfl_xor_sync(0xffffffffu, values[row], stride);
            values[row] = (d & stride) ? other - values[row] : values[row] + other;
        }
    }
    if constexpr (Width == 256) {
#pragma unroll
        for (int row = 0; row < Rows; ++row)
            scratch[row * Width + d] = values[row];
        __syncthreads();
#pragma unroll
        for (int row = 0; row < Rows; ++row)
            values[row] = finish_eight_warps(scratch + row * Width, d);
    } else {
        for (int stride = 32; stride < Width; stride *= 2) {
#pragma unroll
            for (int row = 0; row < Rows; ++row)
                scratch[row * Width + d] = values[row];
            __syncthreads();
#pragma unroll
            for (int row = 0; row < Rows; ++row) {
                const float other = scratch[row * Width + (d ^ stride)];
                values[row] = (d & stride) ? other - values[row] : values[row] + other;
            }
            __syncthreads();
        }
    }
}

} // namespace tyloi::cuda::hadamard
