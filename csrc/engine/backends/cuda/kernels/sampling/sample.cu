#include "raw.h"
// GPU logits sampling helpers.
// Greedy uses a parallel block reduction. Stochastic full-softmax keeps logits on GPU;
// random uniforms are passed as a small GPU tensor.

#include <cuda_runtime.h>
#include <math_constants.h>
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include "engine/backends/cuda/kernels/kernel_dispatch_trace.h"
#include <cub/block/block_radix_sort.cuh>
#include <float.h>
#include <climits>
#include <cstdlib>
#include <cstdint>
#include <utility>
#include <algorithm>
#include <string>
#include <type_traits>
#include <cuda/atomic>

constexpr int SAMPLE_BD = tyloi::cuda::sampling_raw::block_size;
constexpr int SAMPLE_MAX_TOP_K = 1024;
constexpr int SAMPLE_RADIX_MAX_TOP_K = tyloi::cuda::sampling_raw::radix_max_top_k;

template <bool Pair>
__global__ void sample_publish_packets(const int64_t* packets, int64_t* mapped, int64_t count, const int64_t* second,
                                       int64_t* second_mapped, int64_t second_count) {
    const auto total = count + (Pair ? second_count : 0);
    for (auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < total; i += int64_t(gridDim.x) * blockDim.x) {
        const auto slot = Pair && i >= count ? i - count : i;
        const auto* source = Pair && i >= count ? second : packets;
        auto* destination = Pair && i >= count ? second_mapped : mapped;
        ::cuda::atomic_ref<int64_t, ::cuda::thread_scope_system> published(destination[slot]);
        published.store(source[slot], ::cuda::std::memory_order_release);
    }
}

__global__ void sample_export_greedy_ids(const int64_t* packets, int64_t* ids, int32_t* mapped, int64_t count) {
    for (auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count; i += int64_t(gridDim.x) * blockDim.x) {
        const auto token = int32_t(uint32_t(packets[i]));
        ids[i] = int64_t(token);
        if (mapped) {
            ::cuda::atomic_ref<int32_t, ::cuda::thread_scope_system> published(mapped[i]);
            published.store(token, ::cuda::std::memory_order_release);
        }
    }
}

struct alignas(16) SampleProbabilityStats {
    float maximum, mass;
    int index, padding;
};
static_assert(sizeof(SampleProbabilityStats) == 2 * sizeof(int64_t));
__device__ __forceinline__ SampleProbabilityStats sample_probability_empty() {
    return {-CUDART_INF_F, 0.f, INT_MAX, 0};
}
template <bool Probability = true>
__device__ __forceinline__ SampleProbabilityStats sample_probability_merge(SampleProbabilityStats a,
                                                                           SampleProbabilityStats b) {
    if (a.mass == 0.f)
        return b;
    if (b.mass == 0.f)
        return a;
    const float maximum = fmaxf(a.maximum, b.maximum);
    const int index = a.maximum > b.maximum ? a.index : b.maximum > a.maximum ? b.index : min(a.index, b.index);
    if constexpr (!Probability)
        return {maximum, 1.f, index, 0};
    const float left = a.maximum == maximum ? 1.f : __expf(a.maximum - maximum);
    const float right = b.maximum == maximum ? 1.f : __expf(b.maximum - maximum);
    return {maximum, a.mass * left + b.mass * right, index, 0};
}
template <bool Probability = true>
__device__ __forceinline__ SampleProbabilityStats sample_probability_warp(SampleProbabilityStats value) {
    const int lane = threadIdx.x % 32;
    for (int step = 16; step; step >>= 1) {
        SampleProbabilityStats next{__shfl_down_sync(0xffffffffu, value.maximum, step),
                                    __shfl_down_sync(0xffffffffu, value.mass, step),
                                    __shfl_down_sync(0xffffffffu, value.index, step), 0};
        if (lane + step < 32)
            value = sample_probability_merge<Probability>(value, next);
    }
    return value;
}
template <bool Probability = true>
__device__ __forceinline__ SampleProbabilityStats sample_probability_block(SampleProbabilityStats value) {
    __shared__ SampleProbabilityStats partial[SAMPLE_BD / 32];
    value = sample_probability_warp<Probability>(value);
    if (threadIdx.x % 32 == 0)
        partial[threadIdx.x / 32] = value;
    __syncthreads();
    if (threadIdx.x < 32) {
        value = threadIdx.x < SAMPLE_BD / 32 ? partial[threadIdx.x] : sample_probability_empty();
        value = sample_probability_warp<Probability>(value);
    }
    return value;
}
template <typename T, bool Probability>
__device__ void sample_probability_chunks_body(const T* logits, SampleProbabilityStats* partial, int vocabulary,
                                               int chunks) {
    const int row = int(blockIdx.x) / chunks, chunk = int(blockIdx.x) % chunks;
    SampleProbabilityStats value = sample_probability_empty();
    const int begin = chunk * 4096, end = begin + min(4096, vocabulary - begin);
    for (int64_t token = int64_t(begin) + threadIdx.x; token < end; token += SAMPLE_BD) {
        const float score = float(logits[int64_t(row) * vocabulary + token]);
        if (!isnan(score) && score != -CUDART_INF_F)
            value = sample_probability_merge<Probability>(value, {score, 1.f, int(token), 0});
    }
    value = sample_probability_block<Probability>(value);
    if (!threadIdx.x)
        partial[int64_t(row) * chunks + chunk] = value;
}
template <typename T>
__global__ void sample_probability_chunks(const T* logits, SampleProbabilityStats* partial, int vocabulary, int chunks,
                                          const volatile int32_t* probability_enabled) {
    if (!probability_enabled || *probability_enabled)
        sample_probability_chunks_body<T, true>(logits, partial, vocabulary, chunks);
    else
        sample_probability_chunks_body<T, false>(logits, partial, vocabulary, chunks);
}
template <bool Probability>
__device__ void sample_probability_finish_body(const SampleProbabilityStats* partial, int chunks, int64_t* output) {
    SampleProbabilityStats value = sample_probability_empty();
    for (int i = threadIdx.x; i < chunks; i += SAMPLE_BD)
        value = sample_probability_merge<Probability>(value, partial[int64_t(blockIdx.x) * chunks + i]);
    value = sample_probability_block<Probability>(value);
    if (!threadIdx.x) {
        const float probability = Probability ? (value.mass > 0.f ? 1.f / value.mass : 0.f) : -1.f;
        const int token = value.index == INT_MAX ? 0 : value.index;
        output[blockIdx.x] = int64_t((uint64_t(__float_as_uint(probability)) << 32) | uint32_t(token));
    }
}
__global__ void sample_probability_finish(const SampleProbabilityStats* partial, int chunks, int64_t* output,
                                          const volatile int32_t* probability_enabled) {
    if (!probability_enabled || *probability_enabled)
        sample_probability_finish_body<true>(partial, chunks, output);
    else
        sample_probability_finish_body<false>(partial, chunks, output);
}

__device__ __forceinline__ uint64_t sample_make_sort_key(float value, int index) {
    if (isnan(value))
        value = -FLT_MAX;
    if (value == 0.0f)
        value = 0.0f;
    const uint32_t raw = __float_as_uint(value);
    const uint32_t ordered = raw ^ ((raw & 0x80000000u) ? 0xffffffffu : 0x80000000u);
    return ((uint64_t)ordered << 32) | (uint64_t)(0xffffffffu - (uint32_t)index);
}

__device__ __forceinline__ float sample_sort_key_value(uint64_t key) {
    const uint32_t ordered = (uint32_t)(key >> 32);
    const uint32_t raw = ordered ^ ((ordered & 0x80000000u) ? 0x80000000u : 0xffffffffu);
    return __uint_as_float(raw);
}

template <typename scalar_t>
__global__ void sample_top_k_radix_stage1_kernel(const scalar_t* __restrict__ logits, float* __restrict__ out_vals,
                                                 int* __restrict__ out_idxs, int V, int top_k, float temperature) {
    using BlockSort = cub::BlockRadixSort<uint64_t, SAMPLE_BD, 1, int>;
    __shared__ typename BlockSort::TempStorage sort_storage;
    const int i = blockIdx.x * SAMPLE_BD + threadIdx.x;
    const int index = i < V ? i : INT_MAX;
    const float value = i < V ? float(logits[i]) / temperature : -FLT_MAX;
    uint64_t keys[1] = {i < V ? sample_make_sort_key(value, index) : 0};
    int sorted_indices[1] = {index};
    BlockSort(sort_storage).SortDescending(keys, sorted_indices);
    if (threadIdx.x < top_k) {
        const int out = blockIdx.x * top_k + threadIdx.x;
        out_vals[out] = sorted_indices[0] == INT_MAX ? -FLT_MAX : sample_sort_key_value(keys[0]);
        out_idxs[out] = sorted_indices[0];
    }
}

__global__ void sample_top_k_radix_reduce_kernel(const float* __restrict__ in_vals, const int* __restrict__ in_idxs,
                                                 float* __restrict__ out_vals, int* __restrict__ out_idxs, int count,
                                                 int top_k) {
    using BlockSort = cub::BlockRadixSort<uint64_t, SAMPLE_BD, 1, int>;
    __shared__ typename BlockSort::TempStorage sort_storage;
    const int i = blockIdx.x * SAMPLE_BD + threadIdx.x;
    const int index = i < count ? in_idxs[i] : INT_MAX;
    const float value = i < count ? in_vals[i] : -FLT_MAX;
    uint64_t keys[1] = {i < count && index != INT_MAX ? sample_make_sort_key(value, index) : 0};
    int sorted_indices[1] = {index};
    BlockSort(sort_storage).SortDescending(keys, sorted_indices);
    if (threadIdx.x < top_k) {
        const int out = blockIdx.x * top_k + threadIdx.x;
        out_vals[out] = sorted_indices[0] == INT_MAX ? -FLT_MAX : sample_sort_key_value(keys[0]);
        out_idxs[out] = sorted_indices[0];
    }
}

__global__ void sample_top_k_radix_finish_kernel(const float* __restrict__ in_vals, const int* __restrict__ in_idxs,
                                                 const float* __restrict__ random, int64_t* __restrict__ out, int count,
                                                 int top_k, float top_p) {
    using BlockSort = cub::BlockRadixSort<uint64_t, SAMPLE_BD, 1, int>;
    __shared__ typename BlockSort::TempStorage sort_storage;
    __shared__ float top_vals[SAMPLE_RADIX_MAX_TOP_K];
    __shared__ int top_idxs[SAMPLE_RADIX_MAX_TOP_K];
    const int i = threadIdx.x;
    const int index = i < count ? in_idxs[i] : INT_MAX;
    const float value = i < count ? in_vals[i] : -FLT_MAX;
    uint64_t keys[1] = {i < count && index != INT_MAX ? sample_make_sort_key(value, index) : 0};
    int sorted_indices[1] = {index};
    BlockSort(sort_storage).SortDescending(keys, sorted_indices);
    if (threadIdx.x < top_k) {
        top_vals[threadIdx.x] = sample_sort_key_value(keys[0]);
        top_idxs[threadIdx.x] = sorted_indices[0];
    }
    __syncthreads();
    if (threadIdx.x != 0)
        return;

    const float max_v = top_vals[0];
    auto* probs = top_vals;
    float sum = 0.0f;
    for (int j = 0; j < top_k; ++j) {
        probs[j] = expf(top_vals[j] - max_v);
        sum += probs[j];
    }
    int keep = top_k;
    float keep_sum = sum;
    if (top_p > 0.0f && top_p < 1.0f) {
        const float cutoff = top_p * sum;
        float cumulative = 0.0f;
        for (int j = 0; j < top_k; ++j) {
            cumulative += probs[j];
            if (cumulative >= cutoff) {
                keep = j + 1;
                keep_sum = cumulative;
                break;
            }
        }
    }
    const float u = fminf(fmaxf(random[0], 0.0f), 0.99999994f);
    const float target = u * keep_sum;
    float cumulative = 0.0f;
    int chosen = top_idxs[keep - 1];
    for (int j = 0; j < keep; ++j) {
        cumulative += probs[j];
        if (cumulative >= target) {
            chosen = top_idxs[j];
            break;
        }
    }
    out[0] = chosen;
}

#include "radix_keys.cuh"

__global__ void sample_token_counts_add_kernel(int32_t* __restrict__ counts, const int64_t* __restrict__ tokens,
                                               int64_t n, int vocab_size) {
    int64_t i = (int64_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    int64_t token = tokens[i];
    if (token >= 0 && token < vocab_size)
        atomicAdd(counts + token, 1);
}

template <typename scalar_t>
__global__ void sample_apply_penalties_kernel(scalar_t* __restrict__ logits, const int32_t* __restrict__ counts,
                                              int vocab_size, float presence_penalty, float frequency_penalty,
                                              float repetition_penalty) {
    int token = blockIdx.x * blockDim.x + threadIdx.x;
    if (token >= vocab_size)
        return;
    int count = counts[token];
    if (count == 0)
        return;
    float value = (float)logits[token];
    if (repetition_penalty != 1.0f) {
        value = value < 0.0f ? value * repetition_penalty : value / repetition_penalty;
    }
    value -= presence_penalty + frequency_penalty * count;
    logits[token] = (scalar_t)value;
}

template <typename scalar_t> __device__ inline float sample_load(const scalar_t* p, size_t i) { return (float)p[i]; }

__device__ __forceinline__ void sample_argmax_update(float other_value, int other_index, float& best_value,
                                                     int& best_index) {
    if (other_index != INT_MAX &&
        (other_value > best_value || (other_value == best_value && other_index < best_index))) {
        best_value = other_value;
        best_index = other_index;
    }
}

__device__ __forceinline__ void sample_argmax_warp_reduce(float& best_value, int& best_index) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        const float other_value = __shfl_down_sync(0xffffffffU, best_value, offset);
        const int other_index = __shfl_down_sync(0xffffffffU, best_index, offset);
        sample_argmax_update(other_value, other_index, best_value, best_index);
    }
}

__device__ __forceinline__ float2 sample_pair_to_float2(half2 value) { return __half22float2(value); }

__device__ __forceinline__ float2 sample_pair_to_float2(__nv_bfloat162 value) { return __bfloat1622float2(value); }

__device__ __forceinline__ void sample_argmax_block_finish(float best_value, int best_index, int64_t* out, int row,
                                                           float* out_values = nullptr) {
    constexpr int warps = SAMPLE_BD / 32;
    __shared__ float warp_values[warps];
    __shared__ int warp_indices[warps];
    const int lane = threadIdx.x & 31;
    const int warp = threadIdx.x >> 5;
    sample_argmax_warp_reduce(best_value, best_index);
    if (lane == 0) {
        warp_values[warp] = best_value;
        warp_indices[warp] = best_index;
    }
    __syncthreads();
    if (warp == 0) {
        best_value = lane < warps ? warp_values[lane] : -FLT_MAX;
        best_index = lane < warps ? warp_indices[lane] : INT_MAX;
        sample_argmax_warp_reduce(best_value, best_index);
        if (lane == 0) {
            out[row] = best_index == INT_MAX ? 0 : best_index;
            if (out_values)
                out_values[row] = best_value;
        }
    }
}

template <typename scalar_t>
__global__ void sample_greedy_kernel(const scalar_t* __restrict__ logits, int64_t* __restrict__ out, int B, int V) {
    int row = blockIdx.x;
    float best = -FLT_MAX;
    int best_i = 0;
    for (int i = threadIdx.x; i < V; i += SAMPLE_BD) {
        float v = sample_load(logits, (size_t)row * V + i);
        if (v > best || (v == best && i < best_i)) {
            best = v;
            best_i = i;
        }
    }
    sample_argmax_block_finish(best, best_i, out, row);
}

template <typename pair_t>
__global__ void sample_greedy_pair_kernel(const pair_t* __restrict__ logits, int64_t* __restrict__ out, int V) {
    const int row = blockIdx.x;
    const int pairs = V / 2;
    const auto* row_logits = logits + (size_t)row * pairs;
    float best = -FLT_MAX;
    // Match the scalar kernel's fallback for rows that contain no value
    // greater than -FLT_MAX (for example, NaN followed by only -inf).
    int best_i = 0;
    for (int pair = threadIdx.x; pair < pairs; pair += SAMPLE_BD) {
        const float2 values = sample_pair_to_float2(row_logits[pair]);
        sample_argmax_update(values.x, pair * 2, best, best_i);
        sample_argmax_update(values.y, pair * 2 + 1, best, best_i);
    }
    sample_argmax_block_finish(best, best_i, out, row);
}

constexpr int SAMPLE_GREEDY_CHUNK = 4096;

template <typename scalar_t>
__global__ void sample_greedy_chunks_kernel(const scalar_t* __restrict__ logits, float* __restrict__ values,
                                            int64_t* __restrict__ indices, int V, int chunks) {
    const int row = blockIdx.y;
    const int begin = blockIdx.x * SAMPLE_GREEDY_CHUNK;
    const int end = min(begin + SAMPLE_GREEDY_CHUNK, V);
    float best = -FLT_MAX;
    int best_i = 0;
    for (int i = begin + threadIdx.x; i < end; i += SAMPLE_BD)
        sample_argmax_update(sample_load(logits, (size_t)row * V + i), i, best, best_i);
    sample_argmax_block_finish(best, best_i, indices, row * chunks + blockIdx.x, values);
}

template <typename pair_t>
__global__ void sample_greedy_pair_chunks_kernel(const pair_t* __restrict__ logits, float* __restrict__ values,
                                                 int64_t* __restrict__ indices, int V, int chunks) {
    const int row = blockIdx.y;
    const int begin = blockIdx.x * (SAMPLE_GREEDY_CHUNK / 2);
    const int end = min(begin + SAMPLE_GREEDY_CHUNK / 2, V / 2);
    float best = -FLT_MAX;
    int best_i = 0;
    for (int pair = begin + threadIdx.x; pair < end; pair += SAMPLE_BD) {
        const float2 v = sample_pair_to_float2(logits[(size_t)row * (V / 2) + pair]);
        sample_argmax_update(v.x, pair * 2, best, best_i);
        sample_argmax_update(v.y, pair * 2 + 1, best, best_i);
    }
    sample_argmax_block_finish(best, best_i, indices, row * chunks + blockIdx.x, values);
}

__global__ void sample_greedy_chunks_finish_kernel(const float* __restrict__ values,
                                                   const int64_t* __restrict__ indices, int64_t* __restrict__ out,
                                                   int chunks) {
    const int row = blockIdx.x;
    float best = -FLT_MAX;
    int best_i = 0;
    for (int chunk = threadIdx.x; chunk < chunks; chunk += SAMPLE_BD) {
        const int offset = row * chunks + chunk;
        sample_argmax_update(values[offset], (int)indices[offset], best, best_i);
    }
    sample_argmax_block_finish(best, best_i, out, row);
}

template <typename scalar_t>
__global__ void sample_softmax_kernel(const scalar_t* __restrict__ logits, const float* __restrict__ random,
                                      int64_t* __restrict__ out, int B, int V, float temperature) {
    int row = blockIdx.x;
    __shared__ double red[SAMPLE_BD];
    __shared__ float row_max;
    float local_max = -FLT_MAX;
    for (int i = threadIdx.x; i < V; i += SAMPLE_BD) {
        float v = sample_load(logits, (size_t)row * V + i);
        local_max = fmaxf(local_max, v);
    }
    red[threadIdx.x] = local_max;
    __syncthreads();
    for (int stride = SAMPLE_BD / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            red[threadIdx.x] = fmax(red[threadIdx.x], red[threadIdx.x + stride]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        row_max = red[0];
    }
    __syncthreads();

    double local_sum = 0.0;
    for (int i = threadIdx.x; i < V; i += SAMPLE_BD) {
        float v = sample_load(logits, (size_t)row * V + i);
        local_sum += expf((v - row_max) / temperature);
    }
    red[threadIdx.x] = local_sum;
    __syncthreads();
    for (int stride = SAMPLE_BD / 2; stride > 0; stride >>= 1) {
        if (threadIdx.x < stride) {
            red[threadIdx.x] += red[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        // The tail of a large vocabulary can contain thousands of positive
        // masses below one FP32 ulp of the partial sum.
        const float u = fminf(fmaxf(random[row], 0.0f), 0.99999994f);
        const double target = double(u) * red[0];
        double cdf = 0.0;
        int chosen = 0;
        for (int i = 0; i < V; ++i) {
            const float v = sample_load(logits, (size_t)row * V + i);
            const float mass = expf((v - row_max) / temperature);
            if (!(mass > 0.0f))
                continue;
            chosen = i;
            cdf += mass;
            if (cdf > target)
                break;
        }
        out[row] = chosen;
    }
}

template <typename scalar_t>
__global__ void sample_top_k_top_p_kernel(const scalar_t* __restrict__ logits, const float* __restrict__ random,
                                          int64_t* __restrict__ out, int B, int V, float temperature, int top_k,
                                          float top_p) {
    int row = blockIdx.x;
    __shared__ float top_vals[SAMPLE_MAX_TOP_K];
    __shared__ int top_idx[SAMPLE_MAX_TOP_K];
    __shared__ float reduce_vals[SAMPLE_BD];
    __shared__ int reduce_idxs[SAMPLE_BD];

    if (top_k <= 64) {
        for (int rank = 0; rank < top_k; ++rank) {
            float best = -FLT_MAX;
            int best_i = V;
            for (int i = threadIdx.x; i < V; i += SAMPLE_BD) {
                bool selected = false;
                for (int j = 0; j < rank; ++j) {
                    selected = selected || top_idx[j] == i;
                }
                if (selected)
                    continue;
                float v = sample_load(logits, (size_t)row * V + i) / temperature;
                if (v > best || (v == best && i < best_i)) {
                    best = v;
                    best_i = i;
                }
            }
            reduce_vals[threadIdx.x] = best;
            reduce_idxs[threadIdx.x] = best_i;
            __syncthreads();
            for (int stride = SAMPLE_BD / 2; stride > 0; stride >>= 1) {
                if (threadIdx.x < stride) {
                    float other = reduce_vals[threadIdx.x + stride];
                    int other_i = reduce_idxs[threadIdx.x + stride];
                    if (other > reduce_vals[threadIdx.x] ||
                        (other == reduce_vals[threadIdx.x] && other_i < reduce_idxs[threadIdx.x])) {
                        reduce_vals[threadIdx.x] = other;
                        reduce_idxs[threadIdx.x] = other_i;
                    }
                }
                __syncthreads();
            }
            if (threadIdx.x == 0) {
                top_vals[rank] = reduce_vals[0];
                top_idx[rank] = reduce_idxs[0];
            }
            __syncthreads();
        }
    } else {
        if (threadIdx.x == 0) {
            for (int j = 0; j < top_k; ++j) {
                top_vals[j] = -FLT_MAX;
                top_idx[j] = 0;
            }
            for (int i = 0; i < V; ++i) {
                float v = sample_load(logits, (size_t)row * V + i) / temperature;
                if (v < top_vals[top_k - 1] || (v == top_vals[top_k - 1] && i > top_idx[top_k - 1]))
                    continue;
                int pos = top_k - 1;
                while (pos > 0 && (v > top_vals[pos - 1] || (v == top_vals[pos - 1] && i < top_idx[pos - 1]))) {
                    top_vals[pos] = top_vals[pos - 1];
                    top_idx[pos] = top_idx[pos - 1];
                    --pos;
                }
                top_vals[pos] = v;
                top_idx[pos] = i;
            }
        }
        __syncthreads();
    }
    if (threadIdx.x != 0)
        return;
    float max_v = top_vals[0];
    // Selection is complete; reuse its shared values for probabilities. A
    // 1024-float thread-local array grows the context's device stack backing
    // even though only thread zero samples, costing hundreds of MiB on Ampere.
    float* probs = top_vals;
    float sum = 0.0f;
    for (int j = 0; j < top_k; ++j) {
        probs[j] = expf(top_vals[j] - max_v);
        sum += probs[j];
    }
    int keep = top_k;
    float keep_sum = sum;
    if (top_p > 0.0f && top_p < 1.0f) {
        float cutoff = top_p * sum;
        float c = 0.0f;
        for (int j = 0; j < top_k; ++j) {
            c += probs[j];
            if (c >= cutoff) {
                keep = j + 1;
                keep_sum = c;
                break;
            }
        }
    }
    float u = fminf(fmaxf(random[row], 0.0f), 0.99999994f);
    float target = u * keep_sum;
    float cdf = 0.0f;
    int chosen = top_idx[keep - 1];
    for (int j = 0; j < keep; ++j) {
        cdf += probs[j];
        if (cdf >= target) {
            chosen = top_idx[j];
            break;
        }
    }
    out[row] = chosen;
}

namespace tyloi::cuda::sampling_raw {
template <class T>
void greedy_t(const void* x, int64_t* out, float* values, int64_t* indices, int B, int V, cudaStream_t stream) {
    const bool aligned = (reinterpret_cast<uintptr_t>(x) & (alignof(half2) - 1)) == 0;
    if (V >= 16384 && B <= 65535) {
        const int chunks = (V + SAMPLE_GREEDY_CHUNK - 1) / SAMPLE_GREEDY_CHUNK;
        const dim3 grid(chunks, B);
        if constexpr (std::is_same_v<T, __half>) {
            if (!(V & 1) && aligned)
                sample_greedy_pair_chunks_kernel<half2>
                    <<<grid, SAMPLE_BD, 0, stream>>>(static_cast<const half2*>(x), values, indices, V, chunks);
            else
                sample_greedy_chunks_kernel<T>
                    <<<grid, SAMPLE_BD, 0, stream>>>(static_cast<const T*>(x), values, indices, V, chunks);
        } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
            if (!(V & 1) && aligned)
                sample_greedy_pair_chunks_kernel<__nv_bfloat162>
                    <<<grid, SAMPLE_BD, 0, stream>>>(static_cast<const __nv_bfloat162*>(x), values, indices, V, chunks);
            else
                sample_greedy_chunks_kernel<T>
                    <<<grid, SAMPLE_BD, 0, stream>>>(static_cast<const T*>(x), values, indices, V, chunks);
        } else
            sample_greedy_chunks_kernel<T>
                <<<grid, SAMPLE_BD, 0, stream>>>(static_cast<const T*>(x), values, indices, V, chunks);
        sample_greedy_chunks_finish_kernel<<<B, SAMPLE_BD, 0, stream>>>(values, indices, out, chunks);
    } else if constexpr (std::is_same_v<T, __half>) {
        if (!(V & 1) && aligned)
            sample_greedy_pair_kernel<half2><<<B, SAMPLE_BD, 0, stream>>>(static_cast<const half2*>(x), out, V);
        else
            sample_greedy_kernel<T><<<B, SAMPLE_BD, 0, stream>>>(static_cast<const T*>(x), out, B, V);
    } else if constexpr (std::is_same_v<T, __nv_bfloat16>) {
        if (!(V & 1) && aligned)
            sample_greedy_pair_kernel<__nv_bfloat162>
                <<<B, SAMPLE_BD, 0, stream>>>(static_cast<const __nv_bfloat162*>(x), out, V);
        else
            sample_greedy_kernel<T><<<B, SAMPLE_BD, 0, stream>>>(static_cast<const T*>(x), out, B, V);
    } else
        sample_greedy_kernel<T><<<B, SAMPLE_BD, 0, stream>>>(static_cast<const T*>(x), out, B, V);
}
template <class T>
void softmax_t(const void* x, const float* random, int64_t* out, int B, int V, float t, cudaStream_t s) {
    sample_softmax_kernel<T><<<B, SAMPLE_BD, 0, s>>>(static_cast<const T*>(x), random, out, B, V, t);
}
template <class T, bool Conditional>
void compact_t(const void* x, int64_t* out, int64_t* a, int64_t* b, int B, int V, int k,
               const volatile int32_t* enabled, cudaStream_t s) {
    const int items = V <= 8192 ? 1 : V <= 65536 ? 4 : 8;
    const int blocks = (V + SAMPLE_BD * items - 1) / (SAMPLE_BD * items);
    auto* first = reinterpret_cast<uint64_t*>(a);
    auto* second = reinterpret_cast<uint64_t*>(b);
    if (items == 8)
        sample_radix_keys_first<T, 8, true, Conditional>
            <<<dim3(blocks, B), SAMPLE_BD, 0, s>>>(static_cast<const T*>(x), first, V, k, enabled);
    else if (items == 4)
        sample_radix_keys_first<T, 4, true, Conditional>
            <<<dim3(blocks, B), SAMPLE_BD, 0, s>>>(static_cast<const T*>(x), first, V, k, enabled);
    else
        sample_radix_keys_first<T, 1, true, Conditional>
            <<<dim3(blocks, B), SAMPLE_BD, 0, s>>>(static_cast<const T*>(x), first, V, k, enabled);
    int count = blocks * k;
    while (count > SAMPLE_BD) {
        count = sample_reduce_key_stage<true, Conditional>(first, second, count, B, k, s, enabled);
        std::swap(first, second);
    }
    sample_radix_compact_finish<T, true, Conditional><<<dim3(1, B), SAMPLE_BD, 0, s>>>(
        first, static_cast<const T*>(x), reinterpret_cast<uint64_t*>(out), count, V, k, enabled);
}
template <class T>
void topk_t(const void* x, const float* random, int64_t* out, void* a, void* b, void* c, void* d, int B, int V, int k,
            float t, float p, bool radix, bool keys, int items, bool bitonic, cudaStream_t s) {
    if (!radix) {
        sample_top_k_top_p_kernel<T><<<B, SAMPLE_BD, 0, s>>>(static_cast<const T*>(x), random, out, B, V, t, k, p);
        return;
    }
    if (keys) {
        const int blocks = (V + SAMPLE_BD * items - 1) / (SAMPLE_BD * items);
        auto* first = static_cast<uint64_t*>(a);
        auto* second = static_cast<uint64_t*>(b);
        if (items == 8)
            sample_radix_keys_first<T, 8>
                <<<dim3(blocks, B), SAMPLE_BD, 0, s>>>(static_cast<const T*>(x), first, V, k, nullptr, t);
        else if (items == 4)
            sample_radix_keys_first<T, 4>
                <<<dim3(blocks, B), SAMPLE_BD, 0, s>>>(static_cast<const T*>(x), first, V, k, nullptr, t);
        else
            sample_radix_keys_first<T, 1>
                <<<dim3(blocks, B), SAMPLE_BD, 0, s>>>(static_cast<const T*>(x), first, V, k, nullptr, t);
        int count = blocks * k;
        while (count > SAMPLE_BD) {
            count = bitonic ? sample_reduce_key_stage<true>(first, second, count, B, k, s)
                            : sample_reduce_key_stage<false>(first, second, count, B, k, s);
            std::swap(first, second);
        }
        if (bitonic)
            sample_radix_keys_finish<true><<<dim3(1, B), SAMPLE_BD, 0, s>>>(first, random, out, count, k, p);
        else
            sample_radix_keys_finish<false><<<dim3(1, B), SAMPLE_BD, 0, s>>>(first, random, out, count, k, p);
        return;
    }
    const int blocks = (V + SAMPLE_BD - 1) / SAMPLE_BD;
    auto* va = static_cast<float*>(a);
    auto* ia = static_cast<int*>(b);
    auto* vb = static_cast<float*>(c);
    auto* ib = static_cast<int*>(d);
    sample_top_k_radix_stage1_kernel<T><<<blocks, SAMPLE_BD, 0, s>>>(static_cast<const T*>(x), va, ia, V, k, t);
    int count = blocks * k;
    bool first = true;
    while (count > SAMPLE_BD) {
        const int next = (count + SAMPLE_BD - 1) / SAMPLE_BD;
        if (first)
            sample_top_k_radix_reduce_kernel<<<next, SAMPLE_BD, 0, s>>>(va, ia, vb, ib, count, k);
        else
            sample_top_k_radix_reduce_kernel<<<next, SAMPLE_BD, 0, s>>>(vb, ib, va, ia, count, k);
        count = next * k;
        first = !first;
    }
    sample_top_k_radix_finish_kernel<<<1, SAMPLE_BD, 0, s>>>(first ? va : vb, first ? ia : ib, random, out, count, k,
                                                             p);
}
template <class T> void penalties_t(void* x, const int32_t* counts, int V, float p, float f, float r, cudaStream_t s) {
    sample_apply_penalties_kernel<T><<<(V + 255) / 256, 256, 0, s>>>(static_cast<T*>(x), counts, V, p, f, r);
}

void greedy(const void* x, int64_t* out, float* values, int64_t* ids, int B, int V, NumericType type, cudaStream_t s) {
    if (type == NumericType::f16)
        greedy_t<__half>(x, out, values, ids, B, V, s);
    else if (type == NumericType::bf16)
        greedy_t<__nv_bfloat16>(x, out, values, ids, B, V, s);
    else
        greedy_t<float>(x, out, values, ids, B, V, s);
}
void softmax(const void* x, const float* r, int64_t* out, int B, int V, float t, NumericType type, cudaStream_t s) {
    if (type == NumericType::f16)
        softmax_t<__half>(x, r, out, B, V, t, s);
    else if (type == NumericType::bf16)
        softmax_t<__nv_bfloat16>(x, r, out, B, V, t, s);
    else
        softmax_t<float>(x, r, out, B, V, t, s);
}
void compact(const void* x, int64_t* out, int64_t* a, int64_t* b, int B, int V, int k, const volatile int32_t* enabled,
             NumericType type, cudaStream_t s) {
    const auto call = [&]<class T>() {
        if (enabled)
            compact_t<T, true>(x, out, a, b, B, V, k, enabled, s);
        else
            compact_t<T, false>(x, out, a, b, B, V, k, nullptr, s);
    };
    if (type == NumericType::f16)
        call.template operator()<__half>();
    else if (type == NumericType::bf16)
        call.template operator()<__nv_bfloat16>();
    else
        call.template operator()<float>();
}
void topk(const void* x, const float* r, int64_t* out, void* a, void* b, void* c, void* d, int B, int V, int k, float t,
          float p, bool radix, bool keys, int items, bool bitonic, NumericType type, cudaStream_t s) {
    const auto call = [&]<class T>() {
        topk_t<T>(x, r, out, a, b, c, d, B, V, k, t, p, radix, keys, items, bitonic, s);
    };
    if (type == NumericType::f16)
        call.template operator()<__half>();
    else if (type == NumericType::bf16)
        call.template operator()<__nv_bfloat16>();
    else
        call.template operator()<float>();
}
void counts(int32_t* c, const int64_t* tokens, int64_t n, int V, cudaStream_t s) {
    sample_token_counts_add_kernel<<<int((n + 255) / 256), 256, 0, s>>>(c, tokens, n, V);
}
void penalties(void* x, const int32_t* c, int V, float p, float f, float r, NumericType type, cudaStream_t s) {
    if (type == NumericType::f16)
        penalties_t<__half>(x, c, V, p, f, r, s);
    else if (type == NumericType::bf16)
        penalties_t<__nv_bfloat16>(x, c, V, p, f, r, s);
    else
        penalties_t<float>(x, c, V, p, f, r, s);
}
void publish_packets(const int64_t* packets, int64_t* mapped, int64_t count, cudaStream_t stream) {
    publish_packets(packets, mapped, count, stream, nullptr, nullptr, 0);
}
void publish_packets(const int64_t* packets, int64_t* mapped, int64_t count, cudaStream_t stream, const int64_t* second,
                     int64_t* second_mapped, int64_t second_count) {
    const auto total = count + second_count;
    const int threads = total <= 32 ? 32 : 128;
    const auto blocks = unsigned(std::min<int64_t>(65535, (total - 1) / threads + 1));
    const auto launch = [&]<bool Pair>() {
        const auto kernel = sample_publish_packets<Pair>;
        kernel<<<blocks, threads, 0, stream>>>(packets, mapped, count, second, second_mapped, second_count);
        if (dispatch_trace::enabled())
            dispatch_trace::record(stream, "sample_publish_packets", reinterpret_cast<const void*>(kernel),
                                   "words=" + std::to_string(total) + " packets=" + std::to_string(Pair ? 2 : 1));
    };
    if (second_count)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}
void export_greedy_ids(const int64_t* packets, int64_t* ids, int32_t* mapped, int64_t count, cudaStream_t stream) {
    const int threads = count <= 32 ? 32 : 256;
    const auto blocks = unsigned(std::min<int64_t>(65535, (count + threads - 1) / threads));
    sample_export_greedy_ids<<<blocks, threads, 0, stream>>>(packets, ids, mapped, count);
}
void greedy_probability(const void* logits, int64_t* partial, int64_t* output, int batch, int vocabulary, int chunks,
                        const volatile int32_t* enabled, NumericType type, cudaStream_t stream) {
    auto* stats = reinterpret_cast<SampleProbabilityStats*>(partial);
    if (type == NumericType::f16)
        sample_probability_chunks<__half><<<batch * chunks, SAMPLE_BD, 0, stream>>>(static_cast<const __half*>(logits),
                                                                                    stats, vocabulary, chunks, enabled);
    else if (type == NumericType::bf16)
        sample_probability_chunks<__nv_bfloat16><<<batch * chunks, SAMPLE_BD, 0, stream>>>(
            static_cast<const __nv_bfloat16*>(logits), stats, vocabulary, chunks, enabled);
    else
        sample_probability_chunks<float><<<batch * chunks, SAMPLE_BD, 0, stream>>>(static_cast<const float*>(logits),
                                                                                   stats, vocabulary, chunks, enabled);
    sample_probability_finish<<<batch, SAMPLE_BD, 0, stream>>>(stats, chunks, output, enabled);
}

} // namespace tyloi::cuda::sampling_raw
