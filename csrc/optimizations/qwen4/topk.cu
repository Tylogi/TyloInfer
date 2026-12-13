#include "dependent.cuh"
// Private Qwen4 softmax routing. Original per-lane sum order, selected-weight
// normalization and lower-ID tie resolution are retained.
#include "topk.h"
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>
#include <math_constants.h>
#include <cfloat>
#include <climits>
#include <cmath>
namespace tyloi::optimizations::qwen4 {
namespace {
template<int Count=32>
__device__ __forceinline__ float warp_sum(float value) {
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

template <typename scalar_t>
__device__ __forceinline__ float load_float(const scalar_t * ptr, int index) {
    return static_cast<float>(ptr[index]);
}

template <>
__device__ __forceinline__ float load_float<__half>(const __half * ptr, int index) {
    return __half2float(*reinterpret_cast<const __half *>(ptr + index));
}

template <>
__device__ __forceinline__ float load_float<__nv_bfloat16>(const __nv_bfloat16 * ptr, int index) {
    return __bfloat162float(static_cast<__nv_bfloat16>(ptr[index]));
}


#include <math_constants.h>
// 256-expert, top-8, unbiased softmax routing. Keep MFQ's original
// per-lane summation and shuffle-down normalization order.
template <typename scalar_t, bool Sorted, bool Redux=false, typename Id=int32_t>
__global__ void __launch_bounds__(32) topk256_kernel(
        const scalar_t* __restrict__ logits, Id* __restrict__ ids,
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
    int expert_ids[8];
#pragma unroll
    for (int slot = 0; slot < 8; ++slot) {
        values[slot] /= sum;
        expert_ids[slot] = lane + slot * 32;
    }
    if constexpr (Sorted) {
        // Fully unrolled register sorting network: no dynamically indexed
        // register array, shared-memory traffic, or block barriers.
#pragma unroll
        for (int width = 2; width <= 8; width <<= 1) {
#pragma unroll
            for (int stride = width >> 1; stride; stride >>= 1) {
#pragma unroll
                for (int slot = 0; slot < 8; ++slot) {
                    const int peer = slot ^ stride;
                    if (peer > slot) {
                        const bool first = values[slot] > values[peer] ||
                            (values[slot] == values[peer] && expert_ids[slot] < expert_ids[peer]);
                        if (((slot & width) == 0) ? !first : first) {
                            const float v = values[slot]; values[slot] = values[peer]; values[peer] = v;
                            const int e = expert_ids[slot]; expert_ids[slot] = expert_ids[peer]; expert_ids[peer] = e;
                        }
                    }
                }
            }
        }
    }
    float selected = 0.0f;
#pragma unroll 1
    for (int rank = 0; rank < 8; ++rank) {
        float best = -CUDART_INF_F;
        int expert = INT_MAX;
        if constexpr (Sorted) { best = values[0]; expert = expert_ids[0]; }
        else {
#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                const int id = lane + slot * 32;
                if (values[slot] > best || (values[slot] == best && id < expert)) {
                    best = values[slot]; expert = id;
                }
            }
        }
#if __CUDA_ARCH__ >= 800
        if constexpr (Redux) {
            // Softmax weights are nonnegative; -infinity is the only
            // negative sentinel. Signed float-flip preserves their order.
            const int bits = __float_as_int(best);
            const int ordered = bits < 0 ? bits ^ 0x7fffffff : bits;
            const int winner = __reduce_max_sync(0xffffffffu, ordered);
            expert = __reduce_min_sync(0xffffffffu, ordered == winner ? expert : INT_MAX);
            best = __int_as_float(winner < 0 ? winner ^ 0x7fffffff : winner);
        } else
#endif
        {
#pragma unroll
            for (int offset = 16; offset; offset >>= 1) {
                const float other = __shfl_down_sync(0xffffffffu, best, offset);
                const int other_id = __shfl_down_sync(0xffffffffu, expert, offset);
                if (other > best || (other == best && other_id < expert)) { best = other; expert = other_id; }
            }
            best = __shfl_sync(0xffffffffu, best, 0);
            expert = __shfl_sync(0xffffffffu, expert, 0);
        }
        if (lane == rank) { selected = best; ids[rank] = expert; }
        if constexpr (Sorted) {
            if (expert != INT_MAX && lane == (expert & 31)) {
#pragma unroll
                for (int slot = 0; slot < 7; ++slot) {
                    values[slot] = values[slot + 1]; expert_ids[slot] = expert_ids[slot + 1];
                }
                values[7] = -CUDART_INF_F; expert_ids[7] = INT_MAX;
            }
        } else {
#pragma unroll
            for (int slot = 0; slot < 8; ++slot) {
                if (expert == lane + slot * 32) values[slot] = -CUDART_INF_F;
            }
        }
    }
    const float denominator = fmaxf(warp_sum<8>(selected), floor);
    if (lane < 8) weights[lane] = (selected / denominator) * scale;
}

}
bool topk256_cuda(const void* logits, bool half_input, int32_t* ids, float* weights, float scale, cudaStream_t stream) {
    if(!logits || !ids || !weights || !std::isfinite(scale))return false;
    if(half_input)launch_dependent(topk256_kernel<__half,true,true>,1,32,0,stream,static_cast<const __half*>(logits),ids,weights,1e-20f,scale);
    else launch_dependent(topk256_kernel<float,true,true>,1,32,0,stream,static_cast<const float*>(logits),ids,weights,1e-20f,scale);
    return true;
}
bool topk256_wide_cuda(const void* logits,bool half_input,int64_t* ids,float* weights,float scale,cudaStream_t stream) {
    if(!logits || !ids || !weights || !std::isfinite(scale))return false;
    if(half_input)launch_dependent(topk256_kernel<__half,true,true,int64_t>,1,32,0,stream,static_cast<const __half*>(logits),ids,weights,1e-20f,scale);
    else launch_dependent(topk256_kernel<float,true,true,int64_t>,1,32,0,stream,static_cast<const float*>(logits),ids,weights,1e-20f,scale);
    return true;
}

}
