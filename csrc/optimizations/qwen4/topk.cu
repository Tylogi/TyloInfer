#include "dependent.cuh"
// Private Qwen4 softmax routing. Original per-lane sum order, selected-weight
// normalization and lower-ID tie resolution are retained.
#include "plugins/cuda/qwen4/topk.h"
#include "engine/backends/cuda/kernels/kernel_dispatch_trace.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <math_constants.h>
#include <cfloat>
#include <cmath>
#include <string>
namespace tyloi::optimizations::qwen4 {
namespace {
template <int Count = 32> __device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = Count / 2; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return __shfl_sync(0xffffffffu, value, 0);
}

__device__ __forceinline__ float warp_max(float value) {
#if __CUDA_ARCH__ >= 800
    const int bits = __float_as_int(value);
    const int ordered = bits < 0 ? bits ^ 0x7fffffff : bits;
    const int winner = __reduce_max_sync(0xffffffffu, ordered);
    return __int_as_float(winner < 0 ? winner ^ 0x7fffffff : winner);
#else
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return __shfl_sync(0xffffffffu, value, 0);
#endif
}

template <typename scalar_t> __device__ __forceinline__ float load_float(const scalar_t* ptr, int index) {
    return static_cast<float>(ptr[index]);
}

template <> __device__ __forceinline__ float load_float<__half>(const __half* ptr, int index) {
    return __half2float(*reinterpret_cast<const __half*>(ptr + index));
}

// 256-expert, top-8, unbiased softmax routing. Keep MFQ's original
// per-lane summation and shuffle-down normalization order.
template <typename scalar_t, typename Id = int32_t>
__global__ void __launch_bounds__(32) topk256_kernel(const scalar_t* __restrict__ logits, Id* __restrict__ ids,
                                                     float* __restrict__ weights, float floor, float scale) {
    cuda::dependent_wait();
    cuda::dependent_release();
    const int lane = threadIdx.x;
    logits += size_t(blockIdx.x) * 256;
    ids += size_t(blockIdx.x) * 8;
    weights += size_t(blockIdx.x) * 8;
    float values[8];
    float maximum = -CUDART_INF_F;
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        float raw = load_float(logits, lane + slot * 32);
        values[slot] = isnan(raw) ? -FLT_MAX : raw;
        maximum = fmaxf(maximum, values[slot]);
    }
    maximum = warp_max(maximum);
    float sum = 0.0f;
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        values[slot] = expf(values[slot] - maximum);
        sum += values[slot];
    }
    sum = warp_sum(sum);
    // An infinite maximum makes every normalized score NaN. The shared
    // router resolves this tie by ID and propagates the NaN weights.
    if (isnan(sum)) {
        if (lane < 8) {
            ids[lane] = lane;
            weights[lane] = sum;
        }
        return;
    }
    // Probabilities in [0,1] use 30 bits. The two spare bits order pairs
    // of slots, and adding one reserves zero for entries already selected.
    unsigned even[4], odd[4];
#pragma unroll
    for (int pair = 0; pair < 4; ++pair) {
        even[pair] = (__float_as_uint(values[2 * pair] / sum) << 2) + (4 - pair);
        odd[pair] = (__float_as_uint(values[2 * pair + 1] / sum) << 2) + (4 - pair);
    }
    float selected = 0.f;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        const unsigned a = max(max(even[0], even[1]), max(even[2], even[3]));
        const unsigned b = max(max(odd[0], odd[1]), max(odd[2], odd[3]));
        const unsigned value = max(a, b);
        int low = lane + (a < b ? 32 : 0);
#if __CUDA_ARCH__ >= 800
        const unsigned best = __reduce_max_sync(0xffffffffu, value);
        low = __reduce_min_sync(0xffffffffu, value == best ? low : 64);
#else
        unsigned best = value;
#pragma unroll
        for (int offset = 16; offset; offset >>= 1) {
            const unsigned peer = __shfl_xor_sync(0xffffffffu, best, offset);
            const int id = __shfl_xor_sync(0xffffffffu, low, offset);
            if (peer > best || (peer == best && id < low))
                low = id;
            best = max(best, peer);
        }
#endif
        const int expert = int((0u - best) & 3u) * 64 + low;
        if (lane == rank) {
            selected = __uint_as_float((best - 1u) >> 2);
            ids[rank] = expert;
        }
#pragma unroll
        for (int pair = 0; pair < 4; ++pair) {
            if (expert == pair * 64 + lane)
                even[pair] = 0;
            if (expert == pair * 64 + lane + 32)
                odd[pair] = 0;
        }
    }
    const float denominator = fmaxf(warp_sum<8>(selected), floor);
    if (lane < 8)
        weights[lane] = (selected / denominator) * scale;
}

} // namespace
template <typename Id>
static bool select_rows(const void* logits, bool half_input, Id* ids, float* weights, int rows, float scale,
                        cudaStream_t stream) {
    if (!logits || !ids || !weights || rows < 1 || !std::isfinite(scale))
        return false;
    if (half_input)
        launch_dependent(topk256_kernel<__half, Id>, rows, 32, 0, stream, static_cast<const __half*>(logits), ids,
                         weights, 1e-20f, scale);
    else
        launch_dependent(topk256_kernel<float, Id>, rows, 32, 0, stream, static_cast<const float*>(logits), ids,
                         weights, 1e-20f, scale);
    if (cuda::dispatch_trace::enabled()) {
        const void* kernel = half_input ? reinterpret_cast<const void*>(topk256_kernel<__half, Id>)
                                        : reinterpret_cast<const void*>(topk256_kernel<float, Id>);
        cuda::dispatch_trace::record(stream, "qwen4_package_topk", kernel,
                                     "rows=" + std::to_string(rows) + " id_bytes=" + std::to_string(sizeof(Id)));
    }
    return true;
}
bool topk256_rows_cuda(const void* logits, bool half_input, int32_t* ids, float* weights, int rows, float scale,
                       cudaStream_t stream) {
    return select_rows(logits, half_input, ids, weights, rows, scale, stream);
}
bool topk256_cuda(const void* logits, bool half_input, int32_t* ids, float* weights, float scale, cudaStream_t stream) {
    return select_rows(logits, half_input, ids, weights, 1, scale, stream);
}
bool topk256_wide_cuda(const void* logits, bool half_input, int64_t* ids, float* weights, float scale,
                       cudaStream_t stream) {
    return select_rows(logits, half_input, ids, weights, 1, scale, stream);
}

} // namespace tyloi::optimizations::qwen4
