
// GPU-resident MoE routing and legacy symmetric NINT8-0 kernels.
//
// The execution layout follows llama.cpp's CUDA mul_mat_id path:
//   * route ids are token-major [tokens, routes]
//   * large batches are compacted by expert into ids_dst/expert_bounds
//   * results are scattered back to token-major [tokens, routes, out]
//
// MFQ can avoid duplicating the activation during compaction. Shared expert
// inputs use [tokens, K], while routed/down-projection inputs use
// [tokens, routes, K]. ids_dst identifies either source row directly.
// Canonical NINT routed projection reuses nint_matmul_kernel from
// nint_matmul.cu; q/k metadata does not create an MFE-specific compute kernel.

#include <math_constants.h>
#include <cuda_fp16.h>
#include <cuda_bf16.h>

#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <cfloat>
#include <climits>
#include <cmath>
#include <cstdlib>
#include <cstdint>
#include <stdexcept>
#include <string>
#include <type_traits>
#include <vector>

#include "cache_transfer.h"
#include "raw.h"
#include "reduce.cuh"
#include "../copy_bytes.cuh"
#include "../elementwise/glu.cuh"

namespace {

constexpr int kWarpSize = 32;
[[maybe_unused]] constexpr int kRowsPerBlock = 4;
[[maybe_unused]] constexpr int kRouteTile = 8;

__global__ void moe_cache_scatter_kernel(const std::uint8_t* staging, std::int64_t descriptor_offset,
                                         int transfer_count) {
    const int transfer = static_cast<int>(blockIdx.x);
    if (transfer >= transfer_count)
        return;
    const auto* descriptors = reinterpret_cast<const tyloi::MoeCacheScatterDescriptor*>(staging + descriptor_offset);
    const auto item = descriptors[transfer];
    auto* destination = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(item.destination));
    const auto* source = staging + item.source_offset;
    const std::uint64_t nbytes = item.nbytes;
    if ((((reinterpret_cast<std::uintptr_t>(destination) | reinterpret_cast<std::uintptr_t>(source) |
           static_cast<std::uintptr_t>(nbytes)) &
          15u) == 0u)) {
        auto* output = reinterpret_cast<uint4*>(destination);
        const auto* input = reinterpret_cast<const uint4*>(source);
        const std::uint64_t count = nbytes / sizeof(uint4);
        for (std::uint64_t index = threadIdx.x; index < count; index += blockDim.x) {
            output[index] = input[index];
        }
        return;
    }
    for (std::uint64_t index = threadIdx.x; index < nbytes; index += blockDim.x) {
        destination[index] = source[index];
    }
}

__global__ void moe_cache_mapped_gather_kernel(const tyloi::MoeCacheMappedCopyDescriptor* descriptors,
                                               int transfer_count) {
    const int transfer = static_cast<int>(blockIdx.y);
    if (transfer >= transfer_count)
        return;
    const auto item = descriptors[transfer];
    auto* destination = reinterpret_cast<std::uint8_t*>(static_cast<std::uintptr_t>(item.destination));
    const auto* source = reinterpret_cast<const std::uint8_t*>(static_cast<std::uintptr_t>(item.source));
    const std::uint64_t nbytes = item.nbytes;
    const std::uint64_t worker = static_cast<std::uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const std::uint64_t workers = static_cast<std::uint64_t>(gridDim.x) * blockDim.x;
    tyloi::cuda::copy_bytes(destination, source, nbytes, worker, workers);
}

__device__ __forceinline__ float warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return __shfl_sync(0xffffffffu, value, 0);
}

__device__ __forceinline__ float warp_max(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value = fmaxf(value, __shfl_down_sync(0xffffffffu, value, offset));
    }
    return __shfl_sync(0xffffffffu, value, 0);
}

template <typename scalar_t> __device__ __forceinline__ float load_float(const scalar_t* ptr, int index) {
    return static_cast<float>(ptr[index]);
}

template <> __device__ __forceinline__ float load_float<__half>(const __half* ptr, int index) {
    return __half2float(*reinterpret_cast<const __half*>(ptr + index));
}

template <> __device__ __forceinline__ float load_float<__nv_bfloat16>(const __nv_bfloat16* ptr, int index) {
    return __bfloat162float(static_cast<__nv_bfloat16>(ptr[index]));
}

template <typename scalar_t> __device__ __forceinline__ scalar_t store_float(float value) {
    return static_cast<scalar_t>(value);
}

template <> __device__ __forceinline__ __half store_float<__half>(float value) { return __float2half_rn(value); }

template <> __device__ __forceinline__ __nv_bfloat16 store_float<__nv_bfloat16>(float value) {
    return __float2bfloat16_rn(value);
}

__device__ __forceinline__ float moe_sqrt_softplus(float value) {
    const float softplus = value > 20.0f ? value : log1pf(expf(value));
    return sqrtf(softplus);
}

#include "topk512.cuh"

template <typename scalar_t>
__global__ void __launch_bounds__(128)
    moe_topk_kernel(const scalar_t* __restrict__ logits, const float* __restrict__ bias, int32_t* __restrict__ ids,
                    float* __restrict__ weights, int rows, int experts, int bias_stride, int top_k, bool use_sigmoid,
                    bool use_sqrt_softplus, bool normalize, bool delayed_softmax, float norm_floor, float scale) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows) {
        return;
    }

    const scalar_t* row_logits = logits + static_cast<size_t>(row) * experts;
    if (bias)
        bias += static_cast<size_t>(row) * bias_stride;
    float softmax_max = -CUDART_INF_F;
    if (!use_sigmoid && !use_sqrt_softplus && !delayed_softmax) {
        for (int expert = lane; expert < experts; expert += kWarpSize) {
            float value = load_float(row_logits, expert);
            value = isnan(value) ? -FLT_MAX : value;
            softmax_max = fmaxf(softmax_max, value);
        }
        softmax_max = warp_max(softmax_max);
    }

    float softmax_sum = 1.0f;
    if (!use_sigmoid && !use_sqrt_softplus && !delayed_softmax) {
        softmax_sum = 0.0f;
        for (int expert = lane; expert < experts; expert += kWarpSize) {
            float value = load_float(row_logits, expert);
            value = isnan(value) ? -FLT_MAX : value;
            softmax_sum += expf(value - softmax_max);
        }
        softmax_sum = warp_sum(softmax_sum);
    }

    // The generic fallback also serves Nemotron's top-22/512 routing.
    int selected[32];
#pragma unroll
    for (int i = 0; i < 32; ++i) {
        selected[i] = -1;
    }

    for (int rank = 0; rank < top_k; ++rank) {
        float best_score = -CUDART_INF_F;
        float best_weight = -CUDART_INF_F;
        int best_expert = INT_MAX;

        for (int expert = lane; expert < experts; expert += kWarpSize) {
            bool already_selected = false;
#pragma unroll
            for (int previous = 0; previous < 32; ++previous) {
                if (previous < rank && selected[previous] == expert) {
                    already_selected = true;
                }
            }
            if (already_selected) {
                continue;
            }

            float raw = load_float(row_logits, expert);
            raw = isnan(raw) ? -FLT_MAX : raw;
            float weight;
            if (delayed_softmax) {
                weight = raw;
            } else if (use_sigmoid) {
                weight = 1.0f / (1.0f + expf(-raw));
            } else if (use_sqrt_softplus) {
                weight = moe_sqrt_softplus(raw);
            } else {
                weight = expf(raw - softmax_max) / softmax_sum;
            }
            const float score = weight + (bias == nullptr ? 0.0f : bias[expert]);
            if (score > best_score || (score == best_score && expert < best_expert)) {
                best_score = score;
                best_weight = weight;
                best_expert = expert;
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_score = __shfl_down_sync(0xffffffffu, best_score, offset);
            const float other_weight = __shfl_down_sync(0xffffffffu, best_weight, offset);
            const int other_expert = __shfl_down_sync(0xffffffffu, best_expert, offset);
            if (other_score > best_score || (other_score == best_score && other_expert < best_expert)) {
                best_score = other_score;
                best_weight = other_weight;
                best_expert = other_expert;
            }
        }
        best_weight = __shfl_sync(0xffffffffu, best_weight, 0);
        best_expert = __shfl_sync(0xffffffffu, best_expert, 0);
        selected[rank] = best_expert;
        if (lane == 0) {
            ids[static_cast<size_t>(row) * top_k + rank] = best_expert;
            weights[static_cast<size_t>(row) * top_k + rank] = best_weight;
        }
    }

    __syncwarp();
    float value = lane < top_k ? weights[static_cast<size_t>(row) * top_k + lane] : 0.0f;
    if (delayed_softmax) {
        float selected_max = lane < top_k ? value : -CUDART_INF_F;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            selected_max = fmaxf(selected_max, __shfl_down_sync(0xffffffffu, selected_max, offset));
        }
        selected_max = __shfl_sync(0xffffffffu, selected_max, 0);
        if (lane < top_k) {
            value = expf(value - selected_max);
        } else {
            value = 0.0f;
        }
        const float denom = warp_sum(value);
        if (lane < top_k) {
            value /= denom;
        }
    } else if (normalize) {
        float denom = warp_sum(value);
        denom = fmaxf(denom, norm_floor);
        if (lane < top_k) {
            value /= denom;
        }
    }
    if (lane < top_k) {
        weights[static_cast<size_t>(row) * top_k + lane] = value * scale;
    }
}

template <typename scalar_t, int Slots, bool Delayed>
__global__ void __launch_bounds__(128)
    moe_topk_softmax_register_kernel(const scalar_t* __restrict__ logits, int32_t* __restrict__ ids,
                                     float* __restrict__ weights, int rows, int experts, int top_k, bool normalize,
                                     float norm_floor, float scale) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows)
        return;
    float values[Slots];
    unsigned active = 0;
    float maximum = -CUDART_INF_F;
#pragma unroll
    for (int slot = 0; slot < Slots; ++slot) {
        const int expert = lane + slot * kWarpSize;
        float value = expert < experts ? load_float(logits + size_t(row) * experts, expert) : -CUDART_INF_F;
        value = isnan(value) ? -FLT_MAX : value;
        values[slot] = value;
        if (expert < experts) {
            active |= 1u << slot;
            maximum = fmaxf(maximum, value);
        }
    }
    if constexpr (!Delayed) {
        maximum = warp_max(maximum);
        float sum = 0.f;
#pragma unroll
        for (int slot = 0; slot < Slots; ++slot) {
            values[slot] = (active & (1u << slot)) ? expf(values[slot] - maximum) : 0.f;
            sum += values[slot];
        }
        sum = warp_sum(sum);
#pragma unroll
        for (int slot = 0; slot < Slots; ++slot)
            values[slot] /= sum;
    }
    float selected = 0.f;
    if constexpr (!Delayed && Slots > 1) {
        // Positive probability bits and inverse expert IDs form an exact
        // ordering key, including equal scores and underflowed zeros.
        unsigned long long keys[Slots];
#pragma unroll
        for (int slot = 0; slot < Slots; ++slot)
            keys[slot] = (active & (1u << slot))
                             ? (static_cast<unsigned long long>(__float_as_uint(values[slot]) + 1u) << 32) |
                                   (0xffffffffu - static_cast<unsigned>(lane + kWarpSize * slot))
                             : 0;
        // Amortize the register sort across repeated selections. Small top-k
        // requests retain the cheaper unsorted scan.
        const bool sorted = top_k >= 8;
        if (sorted) {
#pragma unroll
            for (int width = 2; width <= Slots; width <<= 1) {
#pragma unroll
                for (int stride = width / 2; stride; stride >>= 1) {
#pragma unroll
                    for (int slot = 0; slot < Slots; ++slot) {
                        const int peer = slot ^ stride;
                        if (peer > slot) {
                            const auto a = keys[slot], b = keys[peer];
                            const auto high = a > b ? a : b, low = a > b ? b : a;
                            keys[slot] = (slot & width) ? low : high;
                            keys[peer] = (slot & width) ? high : low;
                        }
                    }
                }
            }
        }
        for (int rank = 0; rank < top_k; ++rank) {
            auto best = keys[0];
            if (!sorted) {
#pragma unroll
                for (int slot = 1; slot < Slots; ++slot)
                    best = keys[slot] > best ? keys[slot] : best;
            }
            const auto hi = static_cast<unsigned>(best >> 32), lo = static_cast<unsigned>(best);
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            const auto max_hi = __reduce_max_sync(0xffffffffu, hi);
            const auto max_lo = __reduce_max_sync(0xffffffffu, hi == max_hi ? lo : 0u);
#else
            unsigned max_hi = hi, max_lo = lo;
#pragma unroll
            for (int offset = 16; offset; offset >>= 1) {
                const auto h = __shfl_xor_sync(0xffffffffu, max_hi, offset);
                const auto l = __shfl_xor_sync(0xffffffffu, max_lo, offset);
                if (h > max_hi || (h == max_hi && l > max_lo)) {
                    max_hi = h;
                    max_lo = l;
                }
            }
#endif
            const auto winner = (static_cast<unsigned long long>(max_hi) << 32) | max_lo;
            if (sorted) {
                if (keys[0] == winner) {
#pragma unroll
                    for (int slot = 0; slot < Slots - 1; ++slot)
                        keys[slot] = keys[slot + 1];
                    keys[Slots - 1] = 0;
                }
            } else {
#pragma unroll
                for (int slot = 0; slot < Slots; ++slot)
                    if (keys[slot] == winner)
                        keys[slot] = 0;
            }
            if (lane == rank) {
                ids[size_t(row) * top_k + rank] = int(0xffffffffu - max_lo);
                selected = __uint_as_float(max_hi - 1u);
            }
        }
    } else {
        for (int rank = 0; rank < top_k; ++rank) {
            float best = -CUDART_INF_F;
            int best_id = INT_MAX;
#pragma unroll
            for (int slot = 0; slot < Slots; ++slot) {
                const int expert = lane + slot * kWarpSize;
                if ((active & (1u << slot)) && (values[slot] > best || (values[slot] == best && expert < best_id))) {
                    best = values[slot];
                    best_id = expert;
                }
            }
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 800
            if constexpr (!Delayed) {
                // Softmax weights are nonnegative, so their bits preserve ordering.
                // Native warp reductions require SM80; older targets retain shuffles.
                const unsigned local_bits = best >= 0.f ? __float_as_uint(best) : 0u;
                const unsigned best_bits = __reduce_max_sync(0xffffffffu, local_bits);
                best_id = __reduce_min_sync(0xffffffffu, local_bits == best_bits ? best_id : INT_MAX);
                best = best_id == INT_MAX ? -CUDART_INF_F : __uint_as_float(best_bits);
            } else
#endif
            {
#pragma unroll
                for (int offset = 16; offset; offset >>= 1) {
                    const float other = __shfl_xor_sync(0xffffffffu, best, offset);
                    const int other_id = __shfl_xor_sync(0xffffffffu, best_id, offset);
                    if (other > best || (other == best && other_id < best_id)) {
                        best = other;
                        best_id = other_id;
                    }
                }
            }
            if (best_id < experts && (best_id & 31) == lane)
                active &= ~(1u << (best_id >> 5));
            if (lane == rank) {
                ids[size_t(row) * top_k + rank] = best_id;
                selected = best;
            }
        }
    }
    if constexpr (Delayed) {
        const float selected_max = warp_max(lane < top_k ? selected : -CUDART_INF_F);
        selected = lane < top_k ? expf(selected - selected_max) : 0.f;
        selected /= warp_sum(selected);
    } else if (normalize) {
        selected /= fmaxf(warp_sum(selected), norm_floor);
    }
    if (lane < top_k)
        weights[size_t(row) * top_k + lane] = selected * scale;
}

template <typename scalar_t>
__global__ void __launch_bounds__(128)
    moe_topk_cached_kernel(const scalar_t* __restrict__ logits, const float* __restrict__ bias,
                           int32_t* __restrict__ ids, float* __restrict__ weights, int rows, int experts,
                           int bias_stride, int top_k, bool use_sigmoid, bool use_sqrt_softplus, bool normalize,
                           bool delayed_softmax, float norm_floor, float scale) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows) {
        return;
    }

    const scalar_t* row_logits = logits + static_cast<size_t>(row) * experts;
    if (bias)
        bias += static_cast<size_t>(row) * bias_stride;
    float softmax_max = -CUDART_INF_F;
    if (!use_sigmoid && !use_sqrt_softplus && !delayed_softmax) {
        for (int expert = lane; expert < experts; expert += kWarpSize) {
            float value = load_float(row_logits, expert);
            value = isnan(value) ? -FLT_MAX : value;
            softmax_max = fmaxf(softmax_max, value);
        }
        softmax_max = warp_max(softmax_max);
    }

    float softmax_sum = 1.0f;
    if (!use_sigmoid && !use_sqrt_softplus && !delayed_softmax) {
        softmax_sum = 0.0f;
        for (int expert = lane; expert < experts; expert += kWarpSize) {
            float value = load_float(row_logits, expert);
            value = isnan(value) ? -FLT_MAX : value;
            softmax_sum += expf(value - softmax_max);
        }
        softmax_sum = warp_sum(softmax_sum);
    }

    // Every lane owns at most sixteen experts. Constant slot indexes keep
    // their original activated weights in registers; the mask removes chosen
    // experts without a dynamically indexed selected-ID array.
    float cached_weights[16];
    unsigned int selected_mask = 0;
#pragma unroll
    for (int slot = 0; slot < 16; ++slot) {
        const int expert = lane + slot * kWarpSize;
        float weight = 0.0f;
        if (expert < experts) {
            float raw = load_float(row_logits, expert);
            raw = isnan(raw) ? -FLT_MAX : raw;
            if (delayed_softmax) {
                weight = raw;
            } else if (use_sigmoid) {
                weight = 1.0f / (1.0f + expf(-raw));
            } else if (use_sqrt_softplus) {
                weight = moe_sqrt_softplus(raw);
            } else {
                weight = expf(raw - softmax_max) / softmax_sum;
            }
        }
        cached_weights[slot] = weight;
    }

    for (int rank = 0; rank < top_k; ++rank) {
        float best_score = -CUDART_INF_F;
        float best_weight = -CUDART_INF_F;
        int best_expert = INT_MAX;

#pragma unroll
        for (int slot = 0; slot < 16; ++slot) {
            const int expert = lane + slot * kWarpSize;
            if (expert >= experts || (selected_mask & (1u << slot))) {
                continue;
            }
            const float weight = cached_weights[slot];
            const float score = weight + (bias == nullptr ? 0.0f : bias[expert]);
            if (score > best_score || (score == best_score && expert < best_expert)) {
                best_score = score;
                best_weight = weight;
                best_expert = expert;
            }
        }

#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            const float other_score = __shfl_down_sync(0xffffffffu, best_score, offset);
            const float other_weight = __shfl_down_sync(0xffffffffu, best_weight, offset);
            const int other_expert = __shfl_down_sync(0xffffffffu, best_expert, offset);
            if (other_score > best_score || (other_score == best_score && other_expert < best_expert)) {
                best_score = other_score;
                best_weight = other_weight;
                best_expert = other_expert;
            }
        }
        best_weight = __shfl_sync(0xffffffffu, best_weight, 0);
        best_expert = __shfl_sync(0xffffffffu, best_expert, 0);
        if (best_expert >= 0 && best_expert < experts && (best_expert & 31) == lane) {
            selected_mask |= 1u << (best_expert >> 5);
        }
        if (lane == 0) {
            ids[static_cast<size_t>(row) * top_k + rank] = best_expert;
            weights[static_cast<size_t>(row) * top_k + rank] = best_weight;
        }
    }

    __syncwarp();
    float value = lane < top_k ? weights[static_cast<size_t>(row) * top_k + lane] : 0.0f;
    if (delayed_softmax) {
        float selected_max = lane < top_k ? value : -CUDART_INF_F;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            selected_max = fmaxf(selected_max, __shfl_down_sync(0xffffffffu, selected_max, offset));
        }
        selected_max = __shfl_sync(0xffffffffu, selected_max, 0);
        if (lane < top_k) {
            value = expf(value - selected_max);
        } else {
            value = 0.0f;
        }
        const float denom = warp_sum(value);
        if (lane < top_k) {
            value /= denom;
        }
    } else if (normalize) {
        float denom = warp_sum(value);
        denom = fmaxf(denom, norm_floor);
        if (lane < top_k) {
            value /= denom;
        }
    }
    if (lane < top_k) {
        weights[static_cast<size_t>(row) * top_k + lane] = value * scale;
    }
}

__device__ __forceinline__ bool moe_score_before(float lhs_score, int lhs_expert, float rhs_score, int rhs_expert) {
    return lhs_score > rhs_score || (lhs_score == rhs_score && lhs_expert < rhs_expert);
}

__global__ void __launch_bounds__(32)
    moe_topk_1x128_8_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights) {
    const int lane = threadIdx.x;
    float values[4];
#pragma unroll
    for (int item = 0; item < 4; ++item) {
        float value = logits[lane + item * 32];
        values[item] = isnan(value) ? -FLT_MAX : value;
    }

    float selected = 0.0f;
#pragma unroll
    for (int rank = 0; rank < 8; ++rank) {
        float best = values[0];
        int best_expert = lane;
#pragma unroll
        for (int item = 1; item < 4; ++item) {
            const int expert = lane + item * 32;
            if (moe_score_before(values[item], expert, best, best_expert)) {
                best = values[item];
                best_expert = expert;
            }
        }
#pragma unroll
        for (int mask = 16; mask > 0; mask >>= 1) {
            const float other = __shfl_xor_sync(0xffffffffu, best, mask);
            const int other_expert = __shfl_xor_sync(0xffffffffu, best_expert, mask);
            if (moe_score_before(other, other_expert, best, best_expert)) {
                best = other;
                best_expert = other_expert;
            }
        }
        if (lane == (best_expert & 31)) {
            values[best_expert >> 5] = -CUDART_INF_F;
        }
        if (lane == rank) {
            selected = best;
            ids[rank] = best_expert;
        }
    }

    float selected_max = lane < 8 ? selected : -CUDART_INF_F;
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        selected_max = fmaxf(selected_max, __shfl_down_sync(0xffffffffu, selected_max, offset));
    }
    selected_max = __shfl_sync(0xffffffffu, selected_max, 0);
    const float value = lane < 8 ? expf(selected - selected_max) : 0.0f;
    const float denom = warp_sum(value);
    if (lane < 8)
        weights[lane] = value / denom;
}

__global__ void __launch_bounds__(256)
    moe_topk_1x256_8_kernel(const float* __restrict__ logits, int32_t* __restrict__ ids, float* __restrict__ weights) {
    __shared__ float scores[256];
    __shared__ int experts[256];
    const int tid = threadIdx.x;
    float score = logits[tid];
    score = isnan(score) ? -FLT_MAX : score;
    scores[tid] = score;
    experts[tid] = tid;
    __syncthreads();

#pragma unroll
    for (int width = 2; width <= 256; width <<= 1) {
#pragma unroll
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            const int other = tid ^ stride;
            if (other > tid) {
                const float lhs_score = scores[tid];
                const int lhs_expert = experts[tid];
                const float rhs_score = scores[other];
                const int rhs_expert = experts[other];
                const bool descending = (tid & width) == 0;
                const bool lhs_before = moe_score_before(lhs_score, lhs_expert, rhs_score, rhs_expert);
                const bool do_swap = descending ? !lhs_before : lhs_before;
                if (do_swap) {
                    scores[tid] = rhs_score;
                    experts[tid] = rhs_expert;
                    scores[other] = lhs_score;
                    experts[other] = lhs_expert;
                }
            }
            __syncthreads();
        }
    }

    if (tid < 32) {
        float value = tid < 8 ? scores[tid] : 0.0f;
        float selected_max = tid < 8 ? value : -CUDART_INF_F;
#pragma unroll
        for (int offset = 16; offset > 0; offset >>= 1) {
            selected_max = fmaxf(selected_max, __shfl_down_sync(0xffffffffu, selected_max, offset));
        }
        selected_max = __shfl_sync(0xffffffffu, selected_max, 0);
        value = tid < 8 ? expf(value - selected_max) : 0.0f;
        const float denom = warp_sum(value);
        if (tid < 8) {
            ids[tid] = experts[tid];
            weights[tid] = value / denom;
        }
    }
}

__global__ void __launch_bounds__(256)
    moe_topk_1x256_6_sqrtsoftplus_kernel(const float* __restrict__ logits, const float* __restrict__ bias,
                                         int32_t* __restrict__ ids, float* __restrict__ weights, float norm_floor,
                                         float scale) {
    __shared__ float scores[256];
    __shared__ float route_weights[256];
    __shared__ int experts[256];
    const int tid = threadIdx.x;
    float raw = logits[tid];
    raw = isnan(raw) ? -FLT_MAX : raw;
    const float weight = moe_sqrt_softplus(raw);
    route_weights[tid] = weight;
    scores[tid] = weight + (bias == nullptr ? 0.0f : bias[tid]);
    experts[tid] = tid;
    __syncthreads();

#pragma unroll
    for (int width = 2; width <= 256; width <<= 1) {
#pragma unroll
        for (int stride = width >> 1; stride > 0; stride >>= 1) {
            const int other = tid ^ stride;
            if (other > tid) {
                const float lhs_score = scores[tid];
                const int lhs_expert = experts[tid];
                const float rhs_score = scores[other];
                const int rhs_expert = experts[other];
                const bool descending = (tid & width) == 0;
                const bool lhs_before = moe_score_before(lhs_score, lhs_expert, rhs_score, rhs_expert);
                const bool do_swap = descending ? !lhs_before : lhs_before;
                if (do_swap) {
                    scores[tid] = rhs_score;
                    experts[tid] = rhs_expert;
                    scores[other] = lhs_score;
                    experts[other] = lhs_expert;
                }
            }
            __syncthreads();
        }
    }

    if (tid < 32) {
        const int expert = tid < 6 ? experts[tid] : 0;
        float value = tid < 6 ? route_weights[expert] : 0.0f;
        float denom = warp_sum(value);
        denom = fmaxf(denom, norm_floor);
        if (tid < 6) {
            ids[tid] = expert;
            weights[tid] = value / denom * scale;
        }
    }
}

template <typename scalar_t>
__global__ void __launch_bounds__(128)
    moe_sqrtsoftplus_weights_kernel(const scalar_t* __restrict__ logits, const int32_t* __restrict__ ids,
                                    float* __restrict__ weights, int rows, int experts, int top_k, float norm_floor,
                                    float scale) {
    const int row = blockIdx.x * blockDim.y + threadIdx.y;
    const int lane = threadIdx.x;
    if (row >= rows) {
        return;
    }

    float value = 0.0f;
    if (lane < top_k) {
        const int expert = ids[static_cast<size_t>(row) * top_k + lane];
        if (static_cast<unsigned int>(expert) < static_cast<unsigned int>(experts)) {
            float raw = load_float(logits + static_cast<size_t>(row) * experts, expert);
            raw = isnan(raw) ? -FLT_MAX : raw;
            value = moe_sqrt_softplus(raw);
        }
    }
    float denom = warp_sum(value);
    denom = fmaxf(denom, norm_floor);
    if (lane < top_k) {
        weights[static_cast<size_t>(row) * top_k + lane] = value / denom * scale;
    }
}

__global__ void count_experts_kernel(const int32_t* __restrict__ ids, int32_t* __restrict__ counts, int pairs,
                                     int experts) {
    for (int pair = blockIdx.x * blockDim.x + threadIdx.x; pair < pairs; pair += blockDim.x * gridDim.x) {
        const int expert = ids[pair];
        if (static_cast<unsigned int>(expert) < static_cast<unsigned int>(experts)) {
            atomicAdd(counts + expert, 1);
        }
    }
}

__global__ void scan_expert_counts_kernel(const int32_t* __restrict__ counts, int32_t* __restrict__ cursors,
                                          int32_t* __restrict__ expert_bounds, int32_t* __restrict__ tile_bounds,
                                          int32_t* __restrict__ secondary_tile_bounds,
                                          int32_t* __restrict__ tertiary_tile_bounds, int experts, int tile_m,
                                          int secondary_tile_m, int tertiary_tile_m) {
    if (blockIdx.x != 0 || threadIdx.x != 0) {
        return;
    }
    int pair_offset = 0;
    int tile_offset = 0;
    int secondary_tile_offset = 0;
    int tertiary_tile_offset = 0;
    expert_bounds[0] = 0;
    tile_bounds[0] = 0;
    if (secondary_tile_bounds != nullptr) {
        secondary_tile_bounds[0] = 0;
    }
    if (tertiary_tile_bounds != nullptr) {
        tertiary_tile_bounds[0] = 0;
    }
    for (int expert = 0; expert < experts; ++expert) {
        const int count = counts[expert];
        const int tiles = (count + tile_m - 1) / tile_m;
        cursors[expert] = 0;
        pair_offset += count;
        tile_offset += tiles;
        expert_bounds[expert + 1] = pair_offset;
        tile_bounds[expert + 1] = tile_offset;
        if (secondary_tile_bounds != nullptr) {
            secondary_tile_offset += (count + secondary_tile_m - 1) / secondary_tile_m;
            secondary_tile_bounds[expert + 1] = secondary_tile_offset;
        }
        if (tertiary_tile_bounds != nullptr) {
            tertiary_tile_offset += (count + tertiary_tile_m - 1) / tertiary_tile_m;
            tertiary_tile_bounds[expert + 1] = tertiary_tile_offset;
        }
    }
}

__global__ void fill_tile_experts_kernel(const int32_t* __restrict__ tile_bounds, int32_t* __restrict__ tile_experts,
                                         const int32_t* __restrict__ secondary_tile_bounds,
                                         int32_t* __restrict__ secondary_tile_experts,
                                         const int32_t* __restrict__ tertiary_tile_bounds,
                                         int32_t* __restrict__ tertiary_tile_experts, int experts) {
    for (int expert = blockIdx.x * blockDim.x + threadIdx.x; expert < experts; expert += blockDim.x * gridDim.x) {
        for (int tile = tile_bounds[expert]; tile < tile_bounds[expert + 1]; ++tile) {
            tile_experts[tile] = expert;
        }
        if (secondary_tile_bounds != nullptr) {
            for (int tile = secondary_tile_bounds[expert]; tile < secondary_tile_bounds[expert + 1]; ++tile) {
                secondary_tile_experts[tile] = expert;
            }
        }
        if (tertiary_tile_bounds != nullptr) {
            for (int tile = tertiary_tile_bounds[expert]; tile < tertiary_tile_bounds[expert + 1]; ++tile) {
                tertiary_tile_experts[tile] = expert;
            }
        }
    }
}

__global__ void scatter_routes_kernel(const int32_t* __restrict__ ids, const int32_t* __restrict__ expert_bounds,
                                      int32_t* __restrict__ cursors, int32_t* __restrict__ ids_dst, int pairs,
                                      int experts) {
    for (int pair = blockIdx.x * blockDim.x + threadIdx.x; pair < pairs; pair += blockDim.x * gridDim.x) {
        const int expert = ids[pair];
        if (static_cast<unsigned int>(expert) >= static_cast<unsigned int>(experts)) {
            continue;
        }
        const int compact = expert_bounds[expert] + atomicAdd(cursors + expert, 1);
        ids_dst[compact] = pair;
    }
}

template <typename scalar_t>
__global__ void merge_host_pairs_kernel(scalar_t* pairs, const float* host, const std::uint32_t* masks, int tokens,
                                        int routes, int width) {
    const std::size_t total = std::size_t(tokens) * routes * width;
    const std::size_t words = (std::size_t(routes) + 31) / 32;
    for (std::size_t index = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += std::size_t(blockDim.x) * gridDim.x) {
        const auto pair = index / width;
        const auto slot = pair % routes;
        if (masks[(pair / routes) * words + slot / 32] & (std::uint32_t{1} << (slot % 32)))
            pairs[index] = store_float<scalar_t>(host[index]);
    }
}

template <typename scalar_t>
__global__ void moe_weighted_reduce_kernel(const scalar_t* __restrict__ pair_output, const float* __restrict__ weights,
                                           scalar_t* __restrict__ output, int tokens, int routes, int width) {
    const size_t total = static_cast<size_t>(tokens) * width;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const int token = static_cast<int>(index / width);
        const int column = static_cast<int>(index - static_cast<size_t>(token) * width);
        float value = 0.0f;
        for (int route = 0; route < routes; ++route) {
            const size_t pair = static_cast<size_t>(token) * routes + route;
            value += weights[pair] * load_float(pair_output, static_cast<int>(pair * width + column));
        }
        output[index] = store_float<scalar_t>(value);
    }
}

template <bool GELU>
__global__ void moe_glu_split_kernel(const __half* __restrict__ gate_up, __half* __restrict__ output, int rows,
                                     int width) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * width;
    if (index >= total) {
        return;
    }
    const int row = static_cast<int>(index / width);
    const int column = static_cast<int>(index - static_cast<int64_t>(row) * width);
    const int64_t base = static_cast<int64_t>(row) * (2 * width);
    const float gate = __half2float(gate_up[base + column]);
    const float up = __half2float(gate_up[base + width + column]);
    output[index] = __float2half_rn(mfq_glu<GELU>(gate, up));
}

__global__ void moe_sigmoid_table_kernel(__half* output) {
    const unsigned bits = blockIdx.x * blockDim.x + threadIdx.x;
    if (bits >= 65536)
        return;
    const float value = __half2float(__ushort_as_half(static_cast<unsigned short>(bits)));
    output[bits] = __float2half_rn(1.0f / (1.0f + ::expf(-value)));
    output[65536 + bits] = __float2half_rn(static_cast<float>(1.0 / (1.0 + ::exp(-static_cast<double>(value)))));
}

__global__ void moe_swiglu_rounded_kernel(const __half* gate, const __half* up, const __half* sigmoid_table,
                                          __half* output, int64_t count) {
    const int64_t index = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= count)
        return;
    const __half raw_gate = gate[index];
    const float value = __half2float(raw_gate);
    const __half rounded_sigmoid = sigmoid_table[__half_as_ushort(raw_gate)];
    const __half activated = __float2half_rn(value * __half2float(rounded_sigmoid));
    output[index] = __float2half_rn(__half2float(activated) * __half2float(up[index]));
}

__global__ void moe_add_shared_gate_kernel(const __half* __restrict__ routed, const __half* __restrict__ shared,
                                           const float* __restrict__ gate_logits, __half* __restrict__ output, int rows,
                                           int width) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const int64_t total = static_cast<int64_t>(rows) * width;
    if (index >= total) {
        return;
    }
    const int row = static_cast<int>(index / width);
    const float gate = 1.0f / (1.0f + expf(-gate_logits[row]));
    const float value = __half2float(routed[index]) + gate * __half2float(shared[index]);
    output[index] = __float2half_rn(value);
}

__global__ void moe_weighted_reduce_shared_gate_kernel(const __half* __restrict__ pair_output,
                                                       const float* __restrict__ weights,
                                                       const __half* __restrict__ shared,
                                                       const float* __restrict__ gate_logits,
                                                       __half* __restrict__ output, int tokens, int routes, int width) {
    const size_t total = static_cast<size_t>(tokens) * width;
    for (size_t index = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < total;
         index += static_cast<size_t>(blockDim.x) * gridDim.x) {
        const int token = static_cast<int>(index / width);
        const int column = static_cast<int>(index - static_cast<size_t>(token) * width);
        float routed = 0.0f;
        for (int route = 0; route < routes; ++route) {
            const size_t pair = static_cast<size_t>(token) * routes + route;
            routed += weights[pair] * __half2float(pair_output[pair * width + column]);
        }
        routed = __half2float(__float2half_rn(routed));
        const float gate = 1.0f / (1.0f + expf(-gate_logits[token]));
        output[index] = __float2half_rn(routed + gate * __half2float(shared[index]));
    }
}

} // namespace

void tyloi::moe_cache_scatter_cuda(const std::uint8_t* staging, std::int64_t descriptor_offset, int transfer_count,
                                   cudaStream_t stream) {
    if (!staging)
        throw std::runtime_error("MoE cache staging pointer is null");
    if (descriptor_offset < 0)
        throw std::runtime_error("MoE cache descriptor offset must be non-negative");
    if (transfer_count <= 0)
        throw std::runtime_error("MoE cache scatter requires at least one transfer");
    moe_cache_scatter_kernel<<<transfer_count, 256, 0, stream>>>(staging, descriptor_offset, transfer_count);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("MoE cache scatter: ") + cudaGetErrorString(error));
}

void tyloi::moe_cache_mapped_gather_cuda(const MoeCacheMappedCopyDescriptor* descriptors, int transfer_count,
                                         int blocks_per_transfer, cudaStream_t stream) {
    if (!descriptors)
        throw std::runtime_error("MoE cache mapped-copy descriptor pointer is null");
    if (transfer_count <= 0)
        throw std::runtime_error("MoE cache mapped gather requires at least one transfer");
    if (blocks_per_transfer < 1 || blocks_per_transfer > 128)
        throw std::runtime_error("MoE cache mapped gather blocks must be in [1, 128]");
    const dim3 grid(static_cast<unsigned int>(blocks_per_transfer), static_cast<unsigned int>(transfer_count));
    moe_cache_mapped_gather_kernel<<<grid, 256, 0, stream>>>(descriptors, transfer_count);
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("MoE cache gather: ") + cudaGetErrorString(error));
}

__global__ void moe_apply_expert_scale_kernel(float* __restrict__ weights, const int32_t* __restrict__ ids,
                                              const float* __restrict__ scales, int total) {
    for (int index = blockIdx.x * blockDim.x + threadIdx.x; index < total; index += blockDim.x * gridDim.x) {
        weights[index] *= scales[ids[index]];
    }
}

namespace tyloi::cuda::moe_raw {
namespace {
template <class T> void general_topk(const Router& a, cudaStream_t stream) {
    const dim3 block(32, 4);
    const int grid = (a.rows + 3) / 4;
    if (a.kernel == RouterKernel::fixed_512) {
        topk512_specialized_kernel<T, true, true>
            <<<a.rows, 32, 0, stream>>>(static_cast<const T*>(a.logits), a.ids, a.weights, a.norm_floor, a.scale);
    } else if (a.kernel == RouterKernel::cached && a.experts <= 512 && !a.bias && !a.sigmoid && !a.sqrt_softplus) {
        const dim3 softmax_block(32, std::min(a.rows, 4));
        const auto launch = [&](auto slots, auto delayed) {
            moe_topk_softmax_register_kernel<T, decltype(slots)::value, decltype(delayed)::value>
                <<<grid, softmax_block, 0, stream>>>(static_cast<const T*>(a.logits), a.ids, a.weights, a.rows,
                                                     a.experts, a.top_k, a.normalize, a.norm_floor, a.scale);
        };
        const auto select = [&](auto delayed) {
            if (a.experts <= 32)
                launch(std::integral_constant<int, 1>{}, delayed);
            else if (a.experts <= 64)
                launch(std::integral_constant<int, 2>{}, delayed);
            else if (a.experts <= 128)
                launch(std::integral_constant<int, 4>{}, delayed);
            else if (a.experts <= 256)
                launch(std::integral_constant<int, 8>{}, delayed);
            else
                launch(std::integral_constant<int, 16>{}, delayed);
        };
        if (a.delayed_softmax)
            select(std::true_type{});
        else
            select(std::false_type{});
    } else if (a.kernel == RouterKernel::cached) {
        moe_topk_cached_kernel<T><<<grid, block, 0, stream>>>(
            static_cast<const T*>(a.logits), a.bias, a.ids, a.weights, a.rows, a.experts, a.bias_stride, a.top_k,
            a.sigmoid, a.sqrt_softplus, a.normalize, a.delayed_softmax, a.norm_floor, a.scale);
    } else {
        moe_topk_kernel<T><<<grid, block, 0, stream>>>(
            static_cast<const T*>(a.logits), a.bias, a.ids, a.weights, a.rows, a.experts, a.bias_stride, a.top_k,
            a.sigmoid, a.sqrt_softplus, a.normalize, a.delayed_softmax, a.norm_floor, a.scale);
    }
}
} // namespace

void topk(const Router& a, cudaStream_t stream) {
    if (a.kernel == RouterKernel::fixed_128)
        moe_topk_1x128_8_kernel<<<1, 32, 0, stream>>>(static_cast<const float*>(a.logits), a.ids, a.weights);
    else if (a.kernel == RouterKernel::fixed_256)
        moe_topk_1x256_8_kernel<<<1, 256, 0, stream>>>(static_cast<const float*>(a.logits), a.ids, a.weights);
    else if (a.kernel == RouterKernel::fixed_sqrt_256)
        moe_topk_1x256_6_sqrtsoftplus_kernel<<<1, 256, 0, stream>>>(static_cast<const float*>(a.logits), a.bias, a.ids,
                                                                    a.weights, a.norm_floor, a.scale);
    else if (a.type == NumericType::f16)
        general_topk<__half>(a, stream);
    else if (a.type == NumericType::bf16)
        general_topk<__nv_bfloat16>(a, stream);
    else
        general_topk<float>(a, stream);
}

void sqrt_weights(const void* logits, const int32_t* ids, float* weights, int rows, int experts, int top_k, float floor,
                  float scale, NumericType type, cudaStream_t stream) {
    const dim3 block(32, 4);
    const int grid = (rows + 3) / 4;
    if (type == NumericType::f16)
        moe_sqrtsoftplus_weights_kernel<__half><<<grid, block, 0, stream>>>(
            static_cast<const __half*>(logits), ids, weights, rows, experts, top_k, floor, scale);
    else if (type == NumericType::bf16)
        moe_sqrtsoftplus_weights_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits), ids, weights, rows, experts, top_k, floor, scale);
    else
        moe_sqrtsoftplus_weights_kernel<float><<<grid, block, 0, stream>>>(static_cast<const float*>(logits), ids,
                                                                           weights, rows, experts, top_k, floor, scale);
}

void build_map(const RouteMap& a, cudaStream_t stream) {
    const auto error = cudaMemsetAsync(a.counts, 0, a.experts * sizeof(int32_t), stream);
    if (error != cudaSuccess)
        throw std::runtime_error(std::string("MoE map memset: ") + cudaGetErrorString(error));
    const int grid = std::min((a.pairs + 255) / 256, 65535);
    count_experts_kernel<<<grid, 256, 0, stream>>>(a.ids, a.counts, a.pairs, a.experts);
    scan_expert_counts_kernel<<<1, 1, 0, stream>>>(a.counts, a.cursors, a.expert_bounds, a.tile_bounds,
                                                   a.secondary_bounds, a.tertiary_bounds, a.experts, a.tile,
                                                   a.secondary_tile, a.tertiary_tile);
    fill_tile_experts_kernel<<<(a.experts + 255) / 256, 256, 0, stream>>>(
        a.tile_bounds, a.tile_experts, a.secondary_bounds, a.secondary_experts, a.tertiary_bounds, a.tertiary_experts,
        a.experts);
    scatter_routes_kernel<<<grid, 256, 0, stream>>>(a.ids, a.expert_bounds, a.cursors, a.ids_dst, a.pairs, a.experts);
}

void merge_host_pairs(void* pairs, const float* host, const std::uint32_t* masks, int tokens, int routes, int width,
                      NumericType type, cudaStream_t stream) {
    const auto total = std::uint64_t(tokens) * routes * width;
    const auto grid = unsigned(std::min<std::uint64_t>((total + 255) / 256, 65535));
    if (!grid)
        return;
    if (type == NumericType::f16)
        merge_host_pairs_kernel<<<grid, 256, 0, stream>>>(static_cast<__half*>(pairs), host, masks, tokens, routes,
                                                          width);
    else
        merge_host_pairs_kernel<<<grid, 256, 0, stream>>>(static_cast<float*>(pairs), host, masks, tokens, routes,
                                                          width);
}

void reduce(const void* input, const float* weights, void* output, int tokens, int routes, int width, NumericType type,
            cudaStream_t stream) {
    const int grid = static_cast<int>((static_cast<int64_t>(tokens) * width + 255) / 256);
    if (type == NumericType::f16)
        moe_weighted_reduce_kernel<__half><<<grid, 256, 0, stream>>>(
            static_cast<const __half*>(input), weights, static_cast<__half*>(output), tokens, routes, width);
    else if (type == NumericType::bf16)
        moe_weighted_reduce_kernel<__nv_bfloat16>
            <<<grid, 256, 0, stream>>>(static_cast<const __nv_bfloat16*>(input), weights,
                                       static_cast<__nv_bfloat16*>(output), tokens, routes, width);
    else
        moe_weighted_reduce_kernel<float><<<grid, 256, 0, stream>>>(static_cast<const float*>(input), weights,
                                                                    static_cast<float*>(output), tokens, routes, width);
}

void reduce_rounded_pairs(const void* input, const float* weights, void* output, int tokens, int routes, int width,
                          NumericType type, cudaStream_t stream, const float* host_values,
                          const std::uint32_t* host_masks) {
    if (!input || !weights || !output || input == output || weights == output || tokens < 1 || tokens > 65535 ||
        routes < 1 || width < 1 || (host_values == nullptr) != (host_masks == nullptr) ||
        (type != NumericType::f16 && type != NumericType::bf16 && type != NumericType::f32))
        throw std::invalid_argument("invalid rounded routed reduction geometry");
    const auto scalar_bytes = type == NumericType::f32 ? sizeof(float) : sizeof(half);
    const auto max_elements = std::min<std::uint64_t>(INT64_MAX, SIZE_MAX / scalar_bytes);
    if (std::uint64_t(tokens) > max_elements / std::uint64_t(routes) / std::uint64_t(width))
        throw std::invalid_argument("rounded routed reduction size overflows");
    const dim3 grid((std::size_t(width) + 255) / 256, tokens);
    const auto launch = [&]<typename Scalar>() {
        const auto run = [&]<bool HostPairs, bool MultiWordMask = false>() {
            moe_reduce_detail::reduce_rounded_pairs<Scalar, HostPairs, MultiWordMask>
                <<<grid, 256, 0, stream>>>(static_cast<const Scalar*>(input), weights, static_cast<Scalar*>(output),
                                           routes, width, host_values, host_masks);
        };
        if (!host_masks)
            run.template operator()<false>();
        else if (routes > 32)
            run.template operator()<true, true>();
        else
            run.template operator()<true>();
    };
    if (type == NumericType::f16)
        launch.template operator()<half>();
    else if (type == NumericType::bf16)
        launch.template operator()<__nv_bfloat16>();
    else
        launch.template operator()<float>();
}
void glu(const void* input, void* output, int rows, int width, bool gelu, cudaStream_t stream) {
    const int grid = static_cast<int>((static_cast<int64_t>(rows) * width + 255) / 256);
    if (gelu)
        moe_glu_split_kernel<true>
            <<<grid, 256, 0, stream>>>(static_cast<const __half*>(input), static_cast<__half*>(output), rows, width);
    else
        moe_glu_split_kernel<false>
            <<<grid, 256, 0, stream>>>(static_cast<const __half*>(input), static_cast<__half*>(output), rows, width);
}
void sigmoid_table(void* output, cudaStream_t stream) {
    moe_sigmoid_table_kernel<<<256, 256, 0, stream>>>(static_cast<__half*>(output));
}
void rounded(const void* gate, const void* up, const void* table, void* output, int64_t count, bool double_table,
             cudaStream_t stream) {
    const auto* selected = static_cast<const __half*>(table) + (double_table ? 65536 : 0);
    moe_swiglu_rounded_kernel<<<static_cast<unsigned>((count + 255) / 256), 256, 0, stream>>>(
        static_cast<const __half*>(gate), static_cast<const __half*>(up), selected, static_cast<__half*>(output),
        count);
}
void expert_scale(float* weights, const int32_t* ids, const float* scales, int count, cudaStream_t stream) {
    moe_apply_expert_scale_kernel<<<static_cast<int>((int64_t(count) + 255) / 256), 256, 0, stream>>>(weights, ids,
                                                                                                      scales, count);
}
void add_shared(const void* routed, const void* shared, const float* gate, void* output, int rows, int width,
                cudaStream_t stream) {
    const int grid = static_cast<int>((static_cast<int64_t>(rows) * width + 255) / 256);
    moe_add_shared_gate_kernel<<<grid, 256, 0, stream>>>(static_cast<const __half*>(routed),
                                                         static_cast<const __half*>(shared), gate,
                                                         static_cast<__half*>(output), rows, width);
}
void reduce_shared(const void* pair, const float* weights, const void* shared, const float* gate, void* output,
                   int tokens, int routes, int width, cudaStream_t stream) {
    const int grid = static_cast<int>((static_cast<int64_t>(tokens) * width + 255) / 256);
    moe_weighted_reduce_shared_gate_kernel<<<grid, 256, 0, stream>>>(
        static_cast<const __half*>(pair), weights, static_cast<const __half*>(shared), gate,
        static_cast<__half*>(output), tokens, routes, width);
}
} // namespace tyloi::cuda::moe_raw
