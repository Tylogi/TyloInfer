#include <stdexcept>
#include <string>
#include <math_constants.h>
#include <cuda_fp16.h>
#include "backend.h"
#include <cuda_runtime.h>
#include <mma.h>

#include <algorithm>
#include <climits>
#include <cmath>

#include "sparse_mma_raw.h"
#include "selected.h"

namespace {

constexpr int kMlaDq = 576;
constexpr int kMlaDv = 512;
constexpr int kMlaHeads = 64;
constexpr int kIndexerHeads = 32;
constexpr int kIndexerDim = 128;
constexpr int kIndexerKeysPerTile = 64;

template <typename T> __device__ __forceinline__ float glm_load(T value) { return static_cast<float>(value); }

template <> __device__ __forceinline__ float glm_load<half>(half value) { return __half2float(value); }

template <typename T> __device__ __forceinline__ T glm_store(float value) { return static_cast<T>(value); }

template <> __device__ __forceinline__ half glm_store<half>(float value) { return __float2half_rn(value); }

template <typename T>
__global__ void glm_interleaved_rope_kernel(const T* __restrict__ x, const int64_t* __restrict__ positions,
                                            const float* __restrict__ cos, const float* __restrict__ sin,
                                            T* __restrict__ out, int B, int H, int Tn, int D, int rotary_dim,
                                            int table_stride) {
    const int pair = blockIdx.x * blockDim.x + threadIdx.x;
    const int pairs = B * H * Tn * (D / 2);
    if (pair >= pairs)
        return;

    int tmp = pair;
    const int p = tmp % (D / 2);
    tmp /= D / 2;
    const int token = tmp % Tn;
    const int64_t position = positions[token];
    const int base = pair * 2;
    const float x0 = glm_load(x[base]);
    const float x1 = glm_load(x[base + 1]);
    if (2 * p < rotary_dim) {
        const float c = cos[position * table_stride + p];
        const float s = sin[position * table_stride + p];
        out[base] = glm_store<T>(x0 * c - x1 * s);
        out[base + 1] = glm_store<T>(x1 * c + x0 * s);
    } else {
        out[base] = glm_store<T>(x0);
        out[base + 1] = glm_store<T>(x1);
    }
}

__device__ __forceinline__ float glm_warp_sum(float value) {
#pragma unroll
    for (int offset = 16; offset > 0; offset >>= 1) {
        value += __shfl_down_sync(0xffffffffu, value, offset);
    }
    return value;
}

template <typename T>
__global__ void dsv4_tail_rope_kernel(const T* x, const int64_t* positions, const float* cosine, const float* sine,
                                      T* output, int64_t pairs, int heads, int tokens, int width, int rotary_dim,
                                      int table_stride, int64_t batch_stride, int64_t head_stride, int64_t token_stride,
                                      bool batched_positions) {
    for (int64_t pair = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; pair < pairs;
         pair += int64_t(gridDim.x) * blockDim.x) {
        const int column = int(pair % (width / 2)) * 2;
        auto row = pair / (width / 2);
        const int token = int(row % tokens);
        row /= tokens;
        const int head = int(row % heads), batch = int(row / heads);
        const auto source =
            int64_t(batch) * batch_stride + int64_t(head) * head_stride + int64_t(token) * token_stride + column;
        const float a = glm_load(x[source]), b = glm_load(x[source + 1]);
        if (column >= width - rotary_dim) {
            const auto position = positions[(batched_positions ? int64_t(batch) * tokens : 0) + token];
            const auto index = position * table_stride + (column - width + rotary_dim) / 2;
            const float c = cosine[index], s = sine[index];
            output[pair * 2] = glm_store<T>(a * c - b * s);
            output[pair * 2 + 1] = glm_store<T>(b * c + a * s);
        } else {
            output[pair * 2] = glm_store<T>(a);
            output[pair * 2 + 1] = glm_store<T>(b);
        }
    }
}

__global__ void glm_indexer_layer_norm_kernel(const half* __restrict__ x, const float* __restrict__ weight,
                                              const float* __restrict__ bias, half* __restrict__ out, int rows,
                                              float eps) {
    constexpr int D = kIndexerDim;
    __shared__ float warp_sum[4];
    __shared__ float warp_sq_sum[4];
    __shared__ float mean;
    __shared__ float inv_std;

    const int row = blockIdx.x;
    const int d = threadIdx.x;
    if (row >= rows || d >= D)
        return;
    const float value = __half2float(x[static_cast<int64_t>(row) * D + d]);
    float sum = glm_warp_sum(value);
    float sq_sum = glm_warp_sum(value * value);
    const int lane = d & 31;
    const int warp = d >> 5;
    if (lane == 0) {
        warp_sum[warp] = sum;
        warp_sq_sum[warp] = sq_sum;
    }
    __syncthreads();
    if (warp == 0) {
        sum = lane < 4 ? warp_sum[lane] : 0.0f;
        sq_sum = lane < 4 ? warp_sq_sum[lane] : 0.0f;
        sum = glm_warp_sum(sum);
        sq_sum = glm_warp_sum(sq_sum);
        if (lane == 0) {
            mean = sum / static_cast<float>(D);
            const float variance = fmaxf(sq_sum / static_cast<float>(D) - mean * mean, 0.0f);
            inv_std = rsqrtf(variance + eps);
        }
    }
    __syncthreads();
    out[static_cast<int64_t>(row) * D + d] = __float2half_rn((value - mean) * inv_std * weight[d] + bias[d]);
}

__global__ void glm_cache_write_kernel(half* __restrict__ cache, const half* __restrict__ values,
                                       const int64_t* __restrict__ positions, int B, int Tn, int max_seq, int D) {
    const int64_t total = static_cast<int64_t>(B) * Tn * D;
    for (int64_t linear = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < total;
         linear += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        const int d = linear % D;
        const int row = linear / D;
        const int token = row % Tn;
        const int batch = row / Tn;
        const int64_t position = positions[token];
        if (position >= 0 && position < max_seq) {
            cache[(static_cast<int64_t>(batch) * max_seq + position) * D + d] = values[linear];
        }
    }
}

// One block computes 32 index heads by 64 keys. Eight warps map exactly to
// the 2x4 WMMA output tiles; the head-weighted ReLU reduction stays on chip.
__global__ void glm_indexer_scores_kernel(const half* __restrict__ q, const half* __restrict__ k,
                                          const float* __restrict__ weights, float* __restrict__ out, int B, int M,
                                          int K, int k_stride, int query_offset, const int64_t* __restrict__ seq_lens,
                                          float score_scale, float weight_scale) {
#if __CUDA_ARCH__ >= 700
    using namespace nvcuda;
    __shared__ half q_tile[kIndexerHeads][kIndexerDim];
    __shared__ half k_tile[kIndexerKeysPerTile][kIndexerDim];
    __shared__ float score_tile[kIndexerHeads][kIndexerKeysPerTile];

    const int query = blockIdx.y;
    const int batch = blockIdx.z;
    const int key_base = blockIdx.x * kIndexerKeysPerTile;
    const int tid = threadIdx.y * 32 + threadIdx.x;

    const half* q_row = q + (static_cast<int64_t>(batch) * M + query) * kIndexerHeads * kIndexerDim;
    for (int i = tid; i < kIndexerHeads * kIndexerDim; i += 256) {
        reinterpret_cast<half*>(q_tile)[i] = q_row[i];
    }
    for (int i = tid; i < kIndexerKeysPerTile * kIndexerDim; i += 256) {
        const int key_local = i / kIndexerDim;
        const int dim = i - key_local * kIndexerDim;
        const int key = key_base + key_local;
        reinterpret_cast<half*>(k_tile)[i] =
            key < K ? k[(static_cast<int64_t>(batch) * k_stride + key) * kIndexerDim + dim] : __float2half(0.0f);
    }
    __syncthreads();

    const int warp = threadIdx.y;
    const int head_base = (warp / 4) * 16;
    const int key_local_base = (warp % 4) * 16;
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> acc;
    wmma::fill_fragment(acc, 0.0f);
#pragma unroll
    for (int d = 0; d < kIndexerDim; d += 16) {
        wmma::load_matrix_sync(a, &q_tile[head_base][d], kIndexerDim);
        wmma::load_matrix_sync(b, &k_tile[key_local_base][d], kIndexerDim);
        wmma::mma_sync(acc, a, b, acc);
    }
    wmma::store_matrix_sync(&score_tile[head_base][key_local_base], acc, kIndexerKeysPerTile, wmma::mem_row_major);
    __syncthreads();

    if (tid < kIndexerKeysPerTile) {
        const int key = key_base + tid;
        if (key < K) {
            float sum = 0.0f;
#pragma unroll
            for (int head = 0; head < kIndexerHeads; ++head) {
                const float dot = score_tile[head][tid] * score_scale;
                sum += fmaxf(dot, 0.0f) * weights[(static_cast<int64_t>(batch) * M + query) * kIndexerHeads + head];
            }
            const int visible_k = seq_lens == nullptr ? K : min(K, static_cast<int>(seq_lens[batch]));
            const int absolute_query = seq_lens == nullptr ? query_offset + query : visible_k - M + query;
            out[(static_cast<int64_t>(batch) * M + query) * K + key] =
                key < visible_k && key <= absolute_query ? sum * weight_scale : -CUDART_INF_F;
        }
    }
#else
    (void)q;
    (void)k;
    (void)weights;
    (void)out;
    (void)B;
    (void)M;
    (void)K;
    (void)k_stride;
    (void)query_offset;
    (void)seq_lens;
    (void)score_scale;
    (void)weight_scale;
#endif
}

} // namespace

tyloi::tensor::DenseTensor glm_interleaved_rope_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor positions,
                                                     tyloi::tensor::DenseTensor cos, tyloi::tensor::DenseTensor sin,
                                                     int64_t rotary_dim) {
    if (!(x.is_cuda() && x.is_contiguous() && x.dim() == 4))
        throw std::runtime_error("glm_interleaved_rope: x must be contiguous CUDA [B,H,T,D]");
    if (!((x.scalar_type() == tyloi::tensor::kFloat16 || x.scalar_type() == tyloi::tensor::kFloat32) &&
          positions.is_cuda() && positions.is_contiguous() && positions.scalar_type() == tyloi::tensor::kInt64 &&
          cos.is_cuda() && sin.is_cuda() && cos.is_contiguous() && sin.is_contiguous() &&
          cos.scalar_type() == tyloi::tensor::kFloat32 && sin.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("glm_interleaved_rope: unsupported dtype or placement");
    if (!(x.size(3) % 2 == 0 && rotary_dim > 0 && rotary_dim <= x.size(3) && rotary_dim % 2 == 0 &&
          positions.numel() == x.size(2) && cos.dim() == 2 && sin.sizes() == cos.sizes() &&
          cos.size(1) >= rotary_dim / 2))
        throw std::runtime_error("glm_interleaved_rope: shape mismatch");
    auto out = ::tyloi::cuda::empty_like(x);
    const int pairs = static_cast<int>(x.numel() / 2);
    const int blocks = std::min(65535, (pairs + 255) / 256);
    auto stream = mfq_current_cuda_stream();
    if (x.scalar_type() == tyloi::tensor::kFloat16) {
        glm_interleaved_rope_kernel<<<blocks, 256, 0, stream>>>(
            reinterpret_cast<const half*>(x.data_ptr<mfq_half>()), positions.data_ptr<int64_t>(), cos.data_ptr<float>(),
            sin.data_ptr<float>(), reinterpret_cast<half*>(out.data_ptr<mfq_half>()), static_cast<int>(x.size(0)),
            static_cast<int>(x.size(1)), static_cast<int>(x.size(2)), static_cast<int>(x.size(3)),
            static_cast<int>(rotary_dim), static_cast<int>(cos.size(1)));
    } else {
        glm_interleaved_rope_kernel<<<blocks, 256, 0, stream>>>(
            x.data_ptr<float>(), positions.data_ptr<int64_t>(), cos.data_ptr<float>(), sin.data_ptr<float>(),
            out.data_ptr<float>(), static_cast<int>(x.size(0)), static_cast<int>(x.size(1)),
            static_cast<int>(x.size(2)), static_cast<int>(x.size(3)), static_cast<int>(rotary_dim),
            static_cast<int>(cos.size(1)));
    }
    const cudaError_t status = cudaGetLastError();
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("glm_interleaved_rope launch failed: ") + cudaGetErrorString(status));
    return out;
}

tyloi::tensor::DenseTensor dsv4_tail_rope_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor positions,
                                               tyloi::tensor::DenseTensor cosine, tyloi::tensor::DenseTensor sine,
                                               int64_t rotary_dim) {
    if (!(x.is_cuda() && x.dim() == 4 && x.stride(3) == 1 && x.numel() > 0 &&
          (x.scalar_type() == tyloi::tensor::kFloat16 || x.scalar_type() == tyloi::tensor::kFloat32) &&
          positions.device() == x.device() && positions.scalar_type() == tyloi::tensor::kInt64 &&
          positions.is_contiguous() &&
          (positions.numel() == x.size(2) ||
           (positions.dim() == 2 && positions.size(0) == x.size(0) && positions.size(1) == x.size(2))) &&
          cosine.device() == x.device() && sine.device() == x.device() &&
          cosine.scalar_type() == tyloi::tensor::kFloat32 && sine.scalar_type() == tyloi::tensor::kFloat32 &&
          cosine.is_contiguous() && sine.is_contiguous() && cosine.dim() == 2 && sine.sizes() == cosine.sizes() &&
          x.size(3) % 2 == 0 && rotary_dim > 0 && rotary_dim <= x.size(3) && rotary_dim % 2 == 0 &&
          cosine.size(1) >= rotary_dim / 2))
        throw std::runtime_error("DeepSeek tail RoPE geometry or dtype mismatch");
    auto output = ::tyloi::cuda::empty(x.sizes(), x.options());
    const auto pairs = x.numel() / 2;
    const auto blocks = unsigned(std::min<int64_t>(65535, (pairs + 255) / 256));
#define TYLOINFER_TAIL_ROPE(TYPE, PTR)                                                                                 \
    dsv4_tail_rope_kernel<TYPE><<<blocks, 256, 0, mfq_current_cuda_stream()>>>(                                        \
        reinterpret_cast<const TYPE*>(x.data_ptr<PTR>()), positions.data_ptr<int64_t>(), cosine.data_ptr<float>(),     \
        sine.data_ptr<float>(), reinterpret_cast<TYPE*>(output.data_ptr<PTR>()), pairs, int(x.size(1)),                \
        int(x.size(2)), int(x.size(3)), int(rotary_dim), int(cosine.size(1)), x.stride(0), x.stride(1), x.stride(2),   \
        positions.numel() != x.size(2))
    if (x.scalar_type() == tyloi::tensor::kFloat16) {
        TYLOINFER_TAIL_ROPE(half, mfq_half);
    } else {
        TYLOINFER_TAIL_ROPE(float, float);
    }
#undef TYLOINFER_TAIL_ROPE
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return output;
}

tyloi::tensor::DenseTensor glm_dsa_indexer_layer_norm_cuda(tyloi::tensor::DenseTensor x,
                                                           tyloi::tensor::DenseTensor weight,
                                                           tyloi::tensor::DenseTensor bias, double eps) {
    if (!(x.is_cuda() && x.is_contiguous() && x.scalar_type() == tyloi::tensor::kFloat16 && weight.is_cuda() &&
          weight.is_contiguous() && weight.scalar_type() == tyloi::tensor::kFloat32 && bias.is_cuda() &&
          bias.is_contiguous() && bias.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("glm_indexer_layer_norm: tensors must be contiguous CUDA f16/f32/f32");
    if (!(x.dim() >= 1 && x.size(-1) == kIndexerDim && weight.numel() == kIndexerDim && bias.numel() == kIndexerDim))
        throw std::runtime_error("glm_indexer_layer_norm: shape mismatch");
    const int64_t rows64 = x.numel() / kIndexerDim;
    if (!(rows64 > 0 && rows64 <= INT_MAX))
        throw std::runtime_error("glm_indexer_layer_norm: invalid row count");
    auto out = ::tyloi::cuda::empty_like(x);
    glm_indexer_layer_norm_kernel<<<static_cast<int>(rows64), kIndexerDim, 0, mfq_current_cuda_stream()>>>(
        reinterpret_cast<const half*>(x.data_ptr<mfq_half>()), weight.data_ptr<float>(), bias.data_ptr<float>(),
        reinterpret_cast<half*>(out.data_ptr<mfq_half>()), static_cast<int>(rows64), static_cast<float>(eps));
    const cudaError_t status = cudaGetLastError();
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("glm_indexer_layer_norm launch failed: ") + cudaGetErrorString(status));
    return out;
}

tyloi::tensor::DenseTensor glm_dsa_cache_write_cuda(tyloi::tensor::DenseTensor cache, tyloi::tensor::DenseTensor values,
                                                    tyloi::tensor::DenseTensor positions) {
    if (!(cache.is_cuda() && cache.is_contiguous() && cache.scalar_type() == tyloi::tensor::kFloat16 &&
          values.is_cuda() && values.is_contiguous() && values.scalar_type() == tyloi::tensor::kFloat16 &&
          positions.is_cuda() && positions.is_contiguous() && positions.scalar_type() == tyloi::tensor::kInt64))
        throw std::runtime_error("glm_cache_write: tensors must be contiguous CUDA f16/f16/i64");
    if (!(cache.dim() == 3 && values.dim() == 3 && cache.size(0) == values.size(0) && cache.size(2) == values.size(2) &&
          positions.numel() == values.size(1)))
        throw std::runtime_error("glm_cache_write: shape mismatch");
    const int64_t total = values.numel();
    const int blocks = std::min<int64_t>(65535, (total + 255) / 256);
    glm_cache_write_kernel<<<blocks, 256, 0, mfq_current_cuda_stream()>>>(
        reinterpret_cast<half*>(cache.data_ptr<mfq_half>()), reinterpret_cast<const half*>(values.data_ptr<mfq_half>()),
        positions.data_ptr<int64_t>(), static_cast<int>(values.size(0)), static_cast<int>(values.size(1)),
        static_cast<int>(cache.size(1)), static_cast<int>(values.size(2)));
    const cudaError_t status = cudaGetLastError();
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("glm_cache_write launch failed: ") + cudaGetErrorString(status));
    return cache;
}

tyloi::tensor::DenseTensor glm_dsa_indexer_scores_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                       tyloi::tensor::DenseTensor weights, int64_t query_offset,
                                                       int64_t logical_k) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat16 && k.is_cuda() &&
          k.is_contiguous() && k.scalar_type() == tyloi::tensor::kFloat16 && weights.is_cuda() &&
          weights.is_contiguous() && weights.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("glm_indexer_scores: tensors must be contiguous CUDA f16/f16/f32");
    if (!(q.dim() == 4 && k.dim() == 3 && weights.dim() == 3 && q.size(2) == kIndexerHeads &&
          q.size(3) == kIndexerDim && k.size(0) == q.size(0) && k.size(2) == kIndexerDim &&
          weights.size(0) == q.size(0) && weights.size(1) == q.size(1) && weights.size(2) == kIndexerHeads))
        throw std::runtime_error("glm_indexer_scores: shape mismatch");
    const int B = static_cast<int>(q.size(0));
    const int M = static_cast<int>(q.size(1));
    const int k_stride = static_cast<int>(k.size(1));
    const int K = logical_k < 0 ? k_stride : static_cast<int>(logical_k);
    if (!(K > 0 && K <= k_stride))
        throw std::runtime_error("glm_indexer_scores: invalid logical K");
    if (!(query_offset >= 0 && query_offset + M <= K))
        throw std::runtime_error("glm_indexer_scores: invalid causal query offset");
    auto out = ::tyloi::cuda::empty({B, M, K}, weights.options());
    const dim3 grid((K + kIndexerKeysPerTile - 1) / kIndexerKeysPerTile, M, B);
    glm_indexer_scores_kernel<<<grid, dim3(32, 8, 1), 0, mfq_current_cuda_stream()>>>(
        reinterpret_cast<const half*>(q.data_ptr<mfq_half>()), reinterpret_cast<const half*>(k.data_ptr<mfq_half>()),
        weights.data_ptr<float>(), out.data_ptr<float>(), B, M, K, k_stride, static_cast<int>(query_offset), nullptr,
        1.0f / std::sqrt(128.0f), 1.0f / std::sqrt(32.0f));
    const cudaError_t status = cudaGetLastError();
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("glm_indexer_scores launch failed: ") + cudaGetErrorString(status));
    return out;
}

tyloi::tensor::DenseTensor glm_dsa_indexer_scores_decode_cuda(tyloi::tensor::DenseTensor q,
                                                              tyloi::tensor::DenseTensor k,
                                                              tyloi::tensor::DenseTensor weights,
                                                              tyloi::tensor::DenseTensor seq_len, int64_t planned_k) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat16 && k.is_cuda() &&
          k.is_contiguous() && k.scalar_type() == tyloi::tensor::kFloat16 && weights.is_cuda() &&
          weights.is_contiguous() && weights.scalar_type() == tyloi::tensor::kFloat32 && seq_len.is_cuda() &&
          seq_len.is_contiguous() && seq_len.scalar_type() == tyloi::tensor::kInt64))
        throw std::runtime_error("glm_indexer_scores_decode: unsupported dtype or placement");
    if (!(q.dim() == 4 && q.size(1) == 1 && q.size(2) == kIndexerHeads && q.size(3) == kIndexerDim && k.dim() == 3 &&
          k.size(0) == q.size(0) && k.size(2) == kIndexerDim && weights.dim() == 3 && weights.size(0) == q.size(0) &&
          weights.size(1) == 1 && weights.size(2) == kIndexerHeads && seq_len.numel() == q.size(0) && planned_k > 0 &&
          planned_k <= k.size(1)))
        throw std::runtime_error("glm_indexer_scores_decode: shape mismatch");
    const int B = static_cast<int>(q.size(0));
    const int K = static_cast<int>(planned_k);
    const int k_stride = static_cast<int>(k.size(1));
    auto out = ::tyloi::cuda::empty({B, 1, K}, weights.options());
    const dim3 grid((K + kIndexerKeysPerTile - 1) / kIndexerKeysPerTile, 1, B);
    glm_indexer_scores_kernel<<<grid, dim3(32, 8, 1), 0, mfq_current_cuda_stream()>>>(
        reinterpret_cast<const half*>(q.data_ptr<mfq_half>()), reinterpret_cast<const half*>(k.data_ptr<mfq_half>()),
        weights.data_ptr<float>(), out.data_ptr<float>(), B, 1, K, k_stride, 0, seq_len.data_ptr<int64_t>(),
        1.0f / std::sqrt(128.0f), 1.0f / std::sqrt(32.0f));
    const cudaError_t status = cudaGetLastError();
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("glm_indexer_scores_decode launch failed: ") + cudaGetErrorString(status));
    return out;
}

tyloi::tensor::DenseTensor attention_glm_mla_sparse_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor kv,
                                                         tyloi::tensor::DenseTensor indices,
                                                         tyloi::tensor::DenseTensor meta, double scale) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat32 && kv.is_cuda() &&
          kv.is_contiguous() && kv.scalar_type() == tyloi::tensor::kFloat16 && indices.is_cuda() &&
          indices.is_contiguous() && indices.scalar_type() == tyloi::tensor::kInt32 && meta.is_cuda() &&
          meta.is_contiguous() && meta.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("glm_sparse_mla: tensors must be contiguous CUDA f32/f16/i32/f32");
    if (!(q.dim() == 4 && q.size(1) == kMlaHeads && q.size(3) == kMlaDq && kv.dim() == 3 && kv.size(0) == q.size(0) &&
          kv.size(2) == kMlaDq && indices.dim() == 3 && indices.size(0) == q.size(0) && indices.size(1) == q.size(2) &&
          indices.size(2) > 0 && indices.size(2) % 32 == 0))
        throw std::runtime_error("glm_sparse_mla: shape mismatch");
    if (!(q.size(0) <= INT_MAX && q.size(2) <= INT_MAX && kv.size(1) <= INT_MAX && indices.size(2) <= INT_MAX))
        throw std::runtime_error("glm_sparse_mla: attention dimensions exceed 32-bit indexing");
    if (!(kv.device() == q.device() && indices.device() == q.device() && meta.device() == q.device()))
        throw std::runtime_error("glm_sparse_mla: tensors must share one CUDA device");
    const MfqCudaGuard guard(q.device());
    namespace mma = tyloi::cuda::sparse_mma_raw;
    const int batch = static_cast<int>(q.size(0));
    const int tokens = static_cast<int>(q.size(2));
    const auto plan = mma::plan(batch, tokens, kMlaHeads, 1, static_cast<int>(kv.size(1)),
                                static_cast<int>(indices.size(2)), kMlaDq, kMlaDv, false);
    if (!(static_cast<size_t>(meta.numel()) >= plan.workspace_bytes / sizeof(float)))
        throw std::runtime_error("glm_sparse_mla: meta workspace too small");
    auto output = ::tyloi::cuda::empty({batch, tokens, kMlaHeads, kMlaDv}, q.options().dtype(tyloi::tensor::kFloat32));
    const int64_t strides[] = {q.stride(0), q.stride(1), q.stride(2), q.stride(3)};
    mma::launch(plan, q.data_ptr(), kv.data_ptr(), kv.data_ptr(), indices.data_ptr<int32_t>(), nullptr, nullptr,
                nullptr, strides, false, true, false, 0, {}, static_cast<float>(scale), output.data_ptr<float>(),
                meta.data_ptr(), static_cast<size_t>(meta.numel()) * sizeof(float), false, mfq_current_cuda_stream());
    return output;
}

tyloi::tensor::DenseTensor attention_mla_latent_selected_cuda(const tyloi::tensor::DenseTensor& q,
                                                              const tyloi::tensor::DenseTensor& kv,
                                                              const tyloi::tensor::DenseTensor& indices,
                                                              const tyloi::tensor::DenseTensor& sinks, double scale) {
    namespace mma = tyloi::cuda::sparse_mma_raw;
    TYLOINFER_RUNTIME_CHECK(
        q.is_cuda() && kv.is_cuda() && q.device() == kv.device() && q.dim() == 4 && q.size(0) > 0 &&
            q.size(0) <= INT_MAX && q.size(1) > 0 && q.size(1) <= INT_MAX && q.size(2) > 0 && q.size(2) <= INT_MAX &&
            q.size(3) == kMlaDq &&
            (q.scalar_type() == tyloi::tensor::kFloat32 || q.scalar_type() == tyloi::tensor::kFloat16) &&
            kv.is_contiguous() && kv.scalar_type() == tyloi::tensor::kFloat16 && kv.dim() == 3 &&
            kv.size(0) == q.size(0) && kv.size(1) > 0 && kv.size(1) <= INT_MAX && kv.size(2) == kMlaDq &&
            indices.device() == q.device() && indices.dim() == 3 && indices.size(0) == q.size(0) &&
            indices.size(1) == q.size(2) && std::isfinite(scale),
        "invalid latent MLA selected operands");
    TYLOINFER_RUNTIME_CHECK(!sinks.defined() ||
                                (sinks.device() == q.device() && sinks.is_contiguous() &&
                                 sinks.scalar_type() == tyloi::tensor::kFloat32 && sinks.numel() == q.size(1)),
                            "invalid latent MLA sinks");
    const MfqCudaGuard guard(q.device());
    const auto tile = mma::selection_alignment(kMlaDq, kMlaDv, q.get_device());
    auto [safe, mask] = mfq_selected_attention::prepare_indices(indices, kv.size(1), tile);
    const auto plan = mma::plan(int(q.size(0)), int(q.size(2)), int(q.size(1)), 1, int(kv.size(1)), int(safe.size(2)),
                                kMlaDq, kMlaDv, false);
    auto output = ::tyloi::cuda::empty({q.size(0), q.size(2), q.size(1), int64_t(kMlaDv)},
                                       q.options().dtype(tyloi::tensor::kFloat32));
    auto workspace = ::tyloi::cuda::empty({int64_t(plan.workspace_bytes)}, q.options().dtype(tyloi::tensor::kUInt8));
    const int64_t strides[] = {q.stride(0), q.stride(1), q.stride(2), q.stride(3)};
    mma::launch(plan, q.data_ptr(), kv.data_ptr(), kv.data_ptr(), safe.data_ptr<int32_t>(), mask.data_ptr(),
                sinks.defined() ? sinks.data_ptr<float>() : nullptr, nullptr, strides,
                q.scalar_type() == tyloi::tensor::kFloat16, q.is_contiguous(), false, 0, {}, float(scale),
                output.data_ptr<float>(), workspace.data_ptr(), plan.workspace_bytes, false, mfq_current_cuda_stream());
    return output;
}

namespace {
__global__ void expand_mla_indices(const int32_t* groups, const int64_t* positions, int32_t* output, int batch,
                                   int tokens, int selected, int group_size, int window, int cache_capacity,
                                   int live_width, int padded_width, bool packed_positions, bool keep_tail) {
    const auto end = int64_t(batch) * tokens * padded_width;
    for (auto at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x; at < end; at += int64_t(gridDim.x) * blockDim.x) {
        const auto query = at / padded_width;
        const int column = int(at % padded_width);
        const int64_t position = positions[packed_positions ? query : query % tokens];
        int64_t key = -1;
        if (position >= 0 && column < live_width) {
            if (!groups)
                key = position + 1 - min(int64_t(window), position + 1) + column;
            else if (column < selected * group_size) {
                const int group = groups[query * selected + column / group_size];
                const int64_t last_group = position / group_size;
                if (group >= 0 &&
                    (keep_tail ? group < last_group : group <= (position + 1 - group_size) / group_size) &&
                    int64_t(group) * group_size + group_size - 1 <= position)
                    key = int64_t(group) * group_size + column % group_size;
            } else
                key = position - position % group_size + (column - selected * group_size);
        }
        output[at] =
            key >= 0 && key <= position && key <= INT_MAX ? int32_t(cache_capacity ? key % cache_capacity : key) : -1;
    }
}
} // namespace

tyloi::tensor::DenseTensor mla_group_token_indices_cuda(const tyloi::tensor::DenseTensor& groups,
                                                        const tyloi::tensor::DenseTensor& positions, int64_t batch,
                                                        int64_t tokens, int64_t group_size, int64_t window,
                                                        int64_t cache_capacity, bool keep_tail) {

    TYLOINFER_RUNTIME_CHECK(batch > 0 && batch <= INT_MAX && tokens > 0 && tokens <= INT_MAX && positions.is_cuda() &&
                                positions.is_contiguous() && positions.scalar_type() == tyloi::tensor::kInt64 &&
                                ((positions.dim() == 1 && positions.size(0) == tokens) ||
                                 (positions.dim() == 2 && positions.size(0) == batch && positions.size(1) == tokens)) &&
                                group_size > 0 && group_size <= INT_MAX && window >= 0 && window <= INT_MAX &&
                                cache_capacity >= 0 && cache_capacity <= INT_MAX,
                            "invalid latent MLA query geometry");
    int64_t selected = 0;
    if (groups.defined()) {
        TYLOINFER_RUNTIME_CHECK(groups.device() == positions.device() && groups.is_contiguous() &&
                                    groups.scalar_type() == tyloi::tensor::kInt32 && groups.dim() == 3 &&
                                    groups.size(0) == batch && groups.size(1) == tokens && groups.size(2) > 0 &&
                                    groups.size(2) <= INT_MAX / group_size,
                                "invalid latent MLA group selection");
        selected = groups.size(2);
    }
    const auto live = groups.defined() ? (selected + int64_t(keep_tail)) * group_size : window;
    TYLOINFER_RUNTIME_CHECK(live > 0 && live <= INT_MAX - 255 && (!cache_capacity || !groups.defined()),
                            "invalid latent MLA selection width or ring");
    const auto alignment = tyloi::cuda::sparse_mma_raw::selection_alignment(kMlaDq, kMlaDv, positions.get_device());
    const auto padded = (live + alignment - 1) / alignment * alignment;
    auto indices = ::tyloi::cuda::empty({batch, tokens, padded}, positions.options().dtype(tyloi::tensor::kInt32));
    constexpr int threads = 256;
    const int blocks = int(std::min<int64_t>((indices.numel() - 1) / threads + 1, 65535));
    expand_mla_indices<<<blocks, threads, 0, mfq_current_cuda_stream()>>>(
        groups.defined() ? groups.data_ptr<int32_t>() : nullptr, positions.data_ptr<int64_t>(),
        indices.data_ptr<int32_t>(), int(batch), int(tokens), int(selected), int(group_size), int(window),
        int(cache_capacity), int(live), int(padded), positions.dim() == 2, keep_tail);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
    return indices;
}
