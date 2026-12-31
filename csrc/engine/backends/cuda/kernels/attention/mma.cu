#include <stdexcept>
#include <string>
#include <type_traits>
#include <math_constants.h>
#include <cuda_fp16.h>
#include "engine/backends/cuda/native/tensor/backend.h"
#include <cuda_runtime.h>
#include <algorithm>
#include <climits>
#include <unordered_set>
#include <atomic>
#include <cstdio>
#include <cstdlib>
#include "../attention_mma_verify.h"
#include "engine/backends/cuda/ops/attention/launch.h"

#define TYLOINFER_FATTN_KERNEL_ONLY
#include "mma_f16.cuh"

__global__ void minicpm_flash128_q_cast_kernel(const __nv_bfloat16* source, float* destination, int64_t elements) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        destination[index] = __bfloat162float(source[index]);
    }
}

__global__ void minicpm_flash128_kv_cast_kernel(const __nv_bfloat16* key_source, const __nv_bfloat16* value_source,
                                                half* key_destination, half* value_destination, int64_t elements) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        key_destination[index] = __float2half_rn(__bfloat162float(key_source[index]));
        value_destination[index] = __float2half_rn(__bfloat162float(value_source[index]));
    }
}

__global__ void minicpm_flash128_output_cast_kernel(const float* source, __nv_bfloat16* destination, int64_t elements) {
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += static_cast<int64_t>(gridDim.x) * blockDim.x) {
        destination[index] = __float2bfloat16_rn(source[index]);
    }
}

static int minicpm_flash128_cast_blocks(int64_t elements) { return std::min<int64_t>(65535, (elements + 255) / 256); }

tyloi::tensor::DenseTensor minicpm_flash128_q_cast_cuda(tyloi::tensor::DenseTensor q) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kBFloat16 && q.numel() > 0))
        throw std::runtime_error("MiniCPM Flash128 Q cast requires contiguous CUDA BF16");
    auto output = ::tyloi::cuda::empty(q.sizes(), q.options().dtype(tyloi::tensor::kFloat32));
    minicpm_flash128_q_cast_kernel<<<minicpm_flash128_cast_blocks(q.numel()), 256, 0, mfq_current_cuda_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(q.data_ptr<mfq_bfloat16>()), output.data_ptr<float>(), q.numel());
    const auto status = cudaGetLastError();
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("MiniCPM Flash128 Q cast launch failed: ") + cudaGetErrorString(status));
    return output;
}

std::vector<tyloi::tensor::DenseTensor> minicpm_flash128_kv_cast_cuda(tyloi::tensor::DenseTensor k,
                                                                      tyloi::tensor::DenseTensor v) {
    if (!(k.is_cuda() && k.is_contiguous() && k.scalar_type() == tyloi::tensor::kBFloat16 && v.is_cuda() &&
          v.is_contiguous() && v.scalar_type() == tyloi::tensor::kBFloat16 && k.sizes() == v.sizes() && k.numel() > 0))
        throw std::runtime_error("MiniCPM Flash128 KV cast requires matching contiguous CUDA BF16");
    auto key = ::tyloi::cuda::empty(k.sizes(), k.options().dtype(tyloi::tensor::kFloat16));
    auto value = ::tyloi::cuda::empty(v.sizes(), v.options().dtype(tyloi::tensor::kFloat16));
    minicpm_flash128_kv_cast_kernel<<<minicpm_flash128_cast_blocks(k.numel()), 256, 0, mfq_current_cuda_stream()>>>(
        reinterpret_cast<const __nv_bfloat16*>(k.data_ptr<mfq_bfloat16>()),
        reinterpret_cast<const __nv_bfloat16*>(v.data_ptr<mfq_bfloat16>()),
        reinterpret_cast<half*>(key.data_ptr<mfq_half>()), reinterpret_cast<half*>(value.data_ptr<mfq_half>()),
        k.numel());
    const auto status = cudaGetLastError();
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("MiniCPM Flash128 KV cast launch failed: ") + cudaGetErrorString(status));
    return {key, value};
}

tyloi::tensor::DenseTensor minicpm_flash128_output_cast_cuda(tyloi::tensor::DenseTensor input) {
    if (!(input.is_cuda() && input.is_contiguous() && input.scalar_type() == tyloi::tensor::kFloat32 &&
          input.numel() > 0))
        throw std::runtime_error("MiniCPM Flash128 output cast requires contiguous CUDA F32");
    auto output = ::tyloi::cuda::empty(input.sizes(), input.options().dtype(tyloi::tensor::kBFloat16));
    minicpm_flash128_output_cast_kernel<<<minicpm_flash128_cast_blocks(input.numel()), 256, 0,
                                          mfq_current_cuda_stream()>>>(
        input.data_ptr<float>(), reinterpret_cast<__nv_bfloat16*>(output.data_ptr<mfq_bfloat16>()), input.numel());
    const auto status = cudaGetLastError();
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("MiniCPM Flash128 output cast launch failed: ") +
                                 cudaGetErrorString(status));
    return output;
}

__global__ void mfq_causal_kv_range_kernel(int* kv_range, int B, int T, int tiles, int query_tile, int kv_tile,
                                           int window) {
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < B * tiles; i += gridDim.x * blockDim.x) {
        int tile = i % tiles;
        int query_start = tile * query_tile;
        int visible = min(T, (tile + 1) * query_tile);
        // Store the exact lower bound for the first query in this tile. The
        // MMA kernel advances it once per query row, avoiding a materialized
        // T x T mask while retaining exact causal/window semantics.
        kv_range[2 * i + 0] = window > 0 ? query_start - window + 1 : -T;
        kv_range[2 * i + 1] = ((visible + kv_tile - 1) / kv_tile) * kv_tile;
    }
}

__global__ void mfq_decode_mask_kernel(half* mask, int* kv_max, const int64_t* seq_len, int B, int mask_stride,
                                       int kv_tile) {
    const size_t total = (size_t)B * mask_stride;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < total; i += (size_t)gridDim.x * blockDim.x) {
        const int batch = (int)(i / mask_stride);
        const int length = max(0, min(mask_stride, (int)seq_len[batch]));
        const int key = (int)(i % mask_stride);
        mask[i] = key < length ? __float2half(0.0f) : __float2half(-CUDART_INF_F);
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < B; i += gridDim.x * blockDim.x) {
        const int length = max(0, min(mask_stride, (int)seq_len[i]));
        kv_max[i] = ((length + kv_tile - 1) / kv_tile) * kv_tile;
    }
}

__global__ void mfq_glm_mla_mask_kernel(half* mask, int* kv_max, int B, int M, int logical_k, int query_offset,
                                        int mask_stride, int query_tiles, int query_tile, int kv_tile) {
    const size_t total = static_cast<size_t>(M) * mask_stride;
    for (size_t i = static_cast<size_t>(blockIdx.x) * blockDim.x + threadIdx.x; i < total;
         i += static_cast<size_t>(gridDim.x) * blockDim.x) {
        const int query = static_cast<int>(i / mask_stride);
        const int key = static_cast<int>(i - static_cast<size_t>(query) * mask_stride);
        const bool visible = key < logical_k && key <= query_offset + query;
        mask[i] = visible ? __float2half(0.0f) : __float2half(-CUDART_INF_F);
    }
    for (int i = blockIdx.x * blockDim.x + threadIdx.x; i < B * query_tiles; i += gridDim.x * blockDim.x) {
        const int tile = i % query_tiles;
        const int visible = min(logical_k, query_offset + (tile + 1) * query_tile);
        kv_max[i] = ((visible + kv_tile - 1) / kv_tile) * kv_tile;
    }
}

struct MfqAttentionMmaCache {
    int B = 0;
    int T = 0;
    int query_tile = 0;
    int kv_tile = 0;
    tyloi::tensor::DenseTensor kv_range;
};

static MfqAttentionMmaCache& mfq_attention_mma_cache(int B, int T, int query_tile, int kv_tile) {
    static MfqAttentionMmaCache cache;
    if (cache.B != B || cache.T != T || cache.query_tile != query_tile || cache.kv_tile != kv_tile) {
        auto cuda = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA);
        const int tiles = (T + query_tile - 1) / query_tile;
        cache.kv_range = ::tyloi::cuda::empty({B, tiles, 2}, cuda.dtype(tyloi::tensor::kInt32));
        const int blocks = std::min(65535, std::max(1, (B * tiles + 255) / 256));
        mfq_causal_kv_range_kernel<<<blocks, 256, 0, mfq_current_cuda_stream()>>>(cache.kv_range.data_ptr<int>(), B, T,
                                                                                  tiles, query_tile, kv_tile, 0);
        cache.B = B;
        cache.T = T;
        cache.query_tile = query_tile;
        cache.kv_tile = kv_tile;
    }
    return cache;
}

static MfqAttentionMmaCache& mfq_attention_mma_swa_cache(int B, int T, int window, int query_tile, int kv_tile) {
    static MfqAttentionMmaCache cache;
    static int cache_window = 0;
    if (cache.B != B || cache.T != T || cache_window != window || cache.query_tile != query_tile ||
        cache.kv_tile != kv_tile) {
        auto cuda = tyloi::tensor::TensorOptions().device(tyloi::tensor::kCUDA);
        const int tiles = (T + query_tile - 1) / query_tile;
        cache.kv_range = ::tyloi::cuda::empty({B, tiles, 2}, cuda.dtype(tyloi::tensor::kInt32));
        const int blocks = std::min(65535, std::max(1, (B * tiles + 255) / 256));
        mfq_causal_kv_range_kernel<<<blocks, 256, 0, mfq_current_cuda_stream()>>>(cache.kv_range.data_ptr<int>(), B, T,
                                                                                  tiles, query_tile, kv_tile, window);
        cache.B = B;
        cache.T = T;
        cache.query_tile = query_tile;
        cache.kv_tile = kv_tile;
        cache_window = window;
    }
    return cache;
}

template <int DKQ, int DV, int ncols1, int ncols2, bool Prefix = false, bool Noncausal = false>
static tyloi::tensor::DenseTensor mfq_attention_mma_launch(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                           tyloi::tensor::DenseTensor v, double scale, bool sliding,
                                                           int window) {
    constexpr int ncols = ncols1 * ncols2;
    const int B = (int)q.size(0);
    const int Hq = (int)q.size(1);
    const int T = (int)q.size(2);
    const int D = (int)q.size(3);
    const int Hk = (int)k.size(1);
    const int K = Prefix || Noncausal ? static_cast<int>(k.size(2)) : T;

    int device = 0;
    cudaDeviceProp properties{};
    if (!(cudaGetDevice(&device) == cudaSuccess))
        throw std::runtime_error("mfq_attention_mma256: cudaGetDevice failed");
    if (!(cudaGetDeviceProperties(&properties, device) == cudaSuccess))
        throw std::runtime_error("mfq_attention_mma256: cudaGetDeviceProperties failed");
    const int cc = properties.major * 100 + properties.minor * 10;
    const int nthreads = ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols, cc);
    const int nwarps = nthreads / 32;
    const int nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols, cc);
    const int nbatch_K2 = ggml_cuda_fattn_mma_get_nbatch_K2(DKQ, DV, ncols, cc);
    const int nbatch_V2 = ggml_cuda_fattn_mma_get_nbatch_V2(DKQ, DV, ncols, cc);
    const int nbatch_combine = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ, DV, ncols, cc);
    const int nstages = ggml_cuda_fattn_mma_get_nstages(DKQ, DV, ncols1, ncols2, cc);
    const bool q_in_reg = ggml_cuda_fattn_mma_get_Q_in_reg(DKQ, DV, ncols, cc);
    const int cols_per_warp = std::min(ncols, get_cols_per_warp(cc));
    const int stride_k = ggml_cuda_fattn_smem_swizzle::tile_stride(nbatch_K2, cc);
    const int stride_v = ggml_cuda_fattn_smem_swizzle::tile_stride(nbatch_V2, cc);
    const size_t shared_kv_1 = nbatch_fa * std::max(stride_k, stride_v) * sizeof(half2);
    const size_t shared_kv_2 = nbatch_fa * (stride_k + stride_v) * sizeof(half2);
    const size_t shared_q = ncols * (DKQ / 2 + 4) * sizeof(half2);
    const size_t shared_mask = ncols1 * (nbatch_fa / 2 + 4) * sizeof(half2);
    const size_t shared_combine = nwarps * cols_per_warp * (nbatch_combine + 4) * sizeof(half2);
    const size_t shared_kv = nstages <= 1 ? shared_kv_1 : shared_kv_2;
    const size_t shared_total = std::max(shared_combine, q_in_reg ? std::max(shared_q, shared_kv + shared_mask)
                                                                  : shared_q + shared_kv + shared_mask);

    const auto bounds = [&] {
        if constexpr (Noncausal)
            return tyloi::tensor::DenseTensor{};
        if constexpr (Prefix)
            return ::tyloi::cuda::full({B}, K, q.options().dtype(tyloi::tensor::kInt64));
        return sliding ? mfq_attention_mma_swa_cache(B, T, window, ncols1, nbatch_fa).kv_range
                       : mfq_attention_mma_cache(B, T, ncols1, nbatch_fa).kv_range;
    }();
    auto out = ::tyloi::cuda::empty({B, T, Hq, DV}, q.options());
    using Bound = std::conditional_t<Prefix, std::int64_t, int>;
    const auto kernel = flash_attn_ext_f16 < DKQ, DV, ncols1, ncols2, false, false, !Prefix && !Noncausal, Prefix > ;
    static thread_local int configured_device = -1;
    if (configured_device != device) {
        const auto status =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shared_total);
        if (!(status == cudaSuccess))
            throw std::runtime_error(std::string("mfq_attention_mma256: cudaFuncSetAttribute failed: ") +
                                     cudaGetErrorString(status));
        configured_device = device;
    }

    const int iter_j = (T + ncols1 - 1) / ncols1;
    const int iter_z_gqa = (Hq / Hk + ncols2 - 1) / ncols2;
    const int ntiles_dst = iter_j * iter_z_gqa * Hk * B;
    const uint3 ne01 = init_fastdiv_values(T);
    const uint32_t n_head_log2 = 1u << (uint32_t)floorf(log2f((float)Hq));
    const dim3 block(32, nwarps, 1);
    const char* mask_pointer = nullptr;
    kernel<<<ntiles_dst, block, shared_total, mfq_current_cuda_stream()>>>(
        reinterpret_cast<const char*>(q.data_ptr<float>()), reinterpret_cast<const char*>(k.data_ptr<mfq_half>()),
        reinterpret_cast<const char*>(v.data_ptr<mfq_half>()), mask_pointer, nullptr,
        bounds.defined() ? reinterpret_cast<const Bound*>(bounds.data_ptr()) : nullptr,
        static_cast<float*>(out.data_ptr()), nullptr, (float)scale, 0.0f, 1.0f, 1.0f, n_head_log2, 0.0f, D, ne01, Hq, B,
        D * (int)sizeof(float), T * D * (int)sizeof(float), Hq * T * D * (int)sizeof(float), D, K, Hk, B,
        D * (int)sizeof(half), K * D * (int)sizeof(half), (int64_t)Hk * K * D * (int)sizeof(half),
        D * (int)sizeof(half), K * D * (int)sizeof(half), (int64_t)Hk * K * D * (int)sizeof(half), T, 1, 1, 0, 0, 0);
    const auto status = cudaGetLastError();
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("mfq_attention_mma256 launch failed: ") + cudaGetErrorString(status));
    return out;
}

tyloi::tensor::DenseTensor attention_mma_bidirectional_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                            tyloi::tensor::DenseTensor v, double scale) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat32 && k.is_cuda() &&
          k.is_contiguous() && k.scalar_type() == tyloi::tensor::kFloat16 && v.is_cuda() && v.is_contiguous() &&
          v.scalar_type() == tyloi::tensor::kFloat16 && q.dim() == 4 && k.dim() == 4 && v.sizes() == k.sizes() &&
          q.device() == k.device() && q.device() == v.device() && q.size(0) == k.size(0) && q.size(3) == k.size(3) &&
          q.size(0) > 0 && q.size(1) > 0 && k.size(1) > 0 && q.size(1) % k.size(1) == 0 && q.size(2) > 0 &&
          k.size(2) > 0))
        throw std::invalid_argument("invalid bidirectional MMA attention geometry");
    switch (q.size(3)) {
    case 64:
        return mfq_attention_mma_launch<64, 64, 32, 1, false, true>(q, k, v, scale, false, 0);
    case 80:
        return mfq_attention_mma_launch<80, 80, 32, 1, false, true>(q, k, v, scale, false, 0);
    case 96:
        return mfq_attention_mma_launch<96, 96, 32, 1, false, true>(q, k, v, scale, false, 0);
    case 112:
        return mfq_attention_mma_launch<112, 112, 32, 1, false, true>(q, k, v, scale, false, 0);
    case 128:
        return mfq_attention_mma_launch<128, 128, 32, 1, false, true>(q, k, v, scale, false, 0);
    case 256:
        return mfq_attention_mma_launch<256, 256, 32, 1, false, true>(q, k, v, scale, false, 0);
    default:
        throw std::invalid_argument("unsupported bidirectional MMA attention width");
    }
}

tyloi::tensor::DenseTensor mfq_attention_mma256_prefix_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                            tyloi::tensor::DenseTensor v, double scale) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat32 && k.is_cuda() &&
          k.is_contiguous() && k.scalar_type() == tyloi::tensor::kFloat16 && v.is_cuda() && v.is_contiguous() &&
          v.scalar_type() == tyloi::tensor::kFloat16 && q.dim() == 4 && k.dim() == 4 && v.sizes() == k.sizes() &&
          q.device() == k.device() && q.device() == v.device() && q.size(0) == k.size(0) && q.size(3) == 256 &&
          k.size(3) == 256 && k.size(1) > 0 && q.size(1) % k.size(1) == 0 && q.size(2) > 0 && k.size(2) >= q.size(2)))
        throw std::invalid_argument("invalid causal prefix MMA attention geometry");
    const auto ratio = q.size(1) / k.size(1);
    if (k.size(2) % FATTN_KQ_STRIDE == 0) {
        if (ratio == 4)
            return mfq_attention_mma_launch<256, 256, 16, 4, true>(q, k, v, scale, false, 0);
        if (ratio == 8)
            return mfq_attention_mma_launch<256, 256, 8, 8, true>(q, k, v, scale, false, 0);
    }
    return mfq_attention_mma_launch<256, 256, 32, 1, true>(q, k, v, scale, false, 0);
}

tyloi::tensor::DenseTensor mfq_attention_mma256_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                     tyloi::tensor::DenseTensor v, double scale) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("mfq_attention_mma256: q must be contiguous CUDA f32");
    if (!(k.is_cuda() && k.is_contiguous() && k.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("mfq_attention_mma256: k must be contiguous CUDA f16");
    if (!(v.is_cuda() && v.is_contiguous() && v.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("mfq_attention_mma256: v must be contiguous CUDA f16");
    if (!(q.dim() == 4 && k.dim() == 4 && v.dim() == 4))
        throw std::runtime_error("mfq_attention_mma256: rank must be 4");
    const int B = (int)q.size(0);
    const int Hq = (int)q.size(1);
    const int T = (int)q.size(2);
    const int D = (int)q.size(3);
    const int Hk = (int)k.size(1);
    if (!(D == 256 && k.size(3) == D && v.size(3) == D))
        throw std::runtime_error("mfq_attention_mma256: head_dim must be 256");
    const int gqa_ratio = Hk > 0 ? Hq / Hk : 0;
    if (!(Hk > 0 && Hq % Hk == 0 && gqa_ratio > 0 && k.size(0) == B && v.size(0) == B && k.size(2) == T &&
          v.size(2) == T && v.size(1) == Hk))
        throw std::runtime_error("mfq_attention_mma256: requires self-attention with an integral GQA ratio");
    // A single head column covers every integral GQA ratio, including tails.
    // Keep 32 MMA columns: this body is compiled for Volta, Turing and newer;
    // the bundled Turing implementation omits tiles wider than 32 columns.
    if (gqa_ratio != 4 && gqa_ratio != 8)
        return mfq_attention_mma_launch<256, 256, 32, 1>(q, k, v, scale, false, 0);
    if (T % FATTN_KQ_STRIDE == 0) {
        return gqa_ratio == 8 ? mfq_attention_mma_launch<256, 256, 8, 8>(q, k, v, scale, false, 0)
                              : mfq_attention_mma_launch<256, 256, 16, 4>(q, k, v, scale, false, 0);
    }
    if (T <= 8)
        return mfq_attention_mma_launch<256, 256, 8, 1>(q, k, v, scale, false, 0);
    if (T <= 16)
        return mfq_attention_mma_launch<256, 256, 16, 1>(q, k, v, scale, false, 0);
    if (T <= 32)
        return mfq_attention_mma_launch<256, 256, 32, 1>(q, k, v, scale, false, 0);
    return mfq_attention_mma_launch<256, 256, 64, 1>(q, k, v, scale, false, 0);
}

tyloi::tensor::DenseTensor mfq_attention_mma128_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                     tyloi::tensor::DenseTensor v, double scale) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("mfq_attention_mma128: q must be contiguous CUDA f32");
    if (!(k.is_cuda() && k.is_contiguous() && k.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("mfq_attention_mma128: k must be contiguous CUDA f16");
    if (!(v.is_cuda() && v.is_contiguous() && v.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("mfq_attention_mma128: v must be contiguous CUDA f16");
    if (!(q.dim() == 4 && k.dim() == 4 && v.dim() == 4))
        throw std::runtime_error("mfq_attention_mma128: rank must be 4");
    const int B = static_cast<int>(q.size(0));
    const int Hq = static_cast<int>(q.size(1));
    const int T = static_cast<int>(q.size(2));
    const int D = static_cast<int>(q.size(3));
    const int Hk = static_cast<int>(k.size(1));
    if (!(D == 128 && k.size(3) == D && v.size(3) == D))
        throw std::runtime_error("mfq_attention_mma128: head_dim must be 128");
    const int gqa_ratio = Hk > 0 ? Hq / Hk : 0;
    if (!(Hk > 0 && Hq % Hk == 0 && (gqa_ratio == 4 || gqa_ratio == 8) && k.size(0) == B && v.size(0) == B &&
          k.size(2) == T && v.size(2) == T && v.size(1) == Hk))
        throw std::runtime_error("mfq_attention_mma128: requires self-attention with GQA ratio 4 or 8");
    if (T % FATTN_KQ_STRIDE == 0) {
        return gqa_ratio == 8 ? mfq_attention_mma_launch<128, 128, 8, 8>(q, k, v, scale, false, 0)
                              : mfq_attention_mma_launch<128, 128, 16, 4>(q, k, v, scale, false, 0);
    }
    if (T <= 8) {
        return mfq_attention_mma_launch<128, 128, 8, 1>(q, k, v, scale, false, 0);
    }
    if (T <= 16) {
        return mfq_attention_mma_launch<128, 128, 16, 1>(q, k, v, scale, false, 0);
    }
    if (T <= 32) {
        return mfq_attention_mma_launch<128, 128, 32, 1>(q, k, v, scale, false, 0);
    }
    return mfq_attention_mma_launch<128, 128, 64, 1>(q, k, v, scale, false, 0);
}

tyloi::tensor::DenseTensor mfq_attention_mma512_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                     tyloi::tensor::DenseTensor v, double scale) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("mfq_attention_mma512: q must be contiguous CUDA f32");
    if (!(k.is_cuda() && k.is_contiguous() && k.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("mfq_attention_mma512: k must be contiguous CUDA f16");
    if (!(v.is_cuda() && v.is_contiguous() && v.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("mfq_attention_mma512: v must be contiguous CUDA f16");
    if (!(q.dim() == 4 && k.dim() == 4 && v.dim() == 4))
        throw std::runtime_error("mfq_attention_mma512: rank must be 4");
    const int B = (int)q.size(0);
    const int Hq = (int)q.size(1);
    const int T = (int)q.size(2);
    const int D = (int)q.size(3);
    const int Hk = (int)k.size(1);
    if (!(D == 512 && k.size(3) == D && v.size(3) == D))
        throw std::runtime_error("mfq_attention_mma512: head_dim must be 512");
    if (!(Hq == 8 * Hk && k.size(0) == B && v.size(0) == B && k.size(2) == T && v.size(2) == T && v.size(1) == Hk))
        throw std::runtime_error("mfq_attention_mma512: requires self-attention with GQA ratio 8");
    if (!(T % FATTN_KQ_STRIDE == 0))
        throw std::runtime_error("mfq_attention_mma512: GQA path requires K length aligned to 64");
    return mfq_attention_mma_launch<512, 512, 8, 8>(q, k, v, scale, false, 0);
}

tyloi::tensor::DenseTensor attention_glm_mla576_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor kv,
                                                     double scale) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("glm_mla576: q must be contiguous CUDA f32");
    if (!(kv.is_cuda() && kv.is_contiguous() && kv.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("glm_mla576: kv must be contiguous CUDA f16");
    if (!(q.dim() == 4 && kv.dim() == 4))
        throw std::runtime_error("glm_mla576: expected q[B,64,T,576], kv[B,1,T,576]");
    const int B = (int)q.size(0);
    const int T = (int)q.size(2);
    if (!(q.size(1) == 64 && q.size(3) == 576 && kv.size(0) == B && kv.size(1) == 1 && kv.size(2) == T &&
          kv.size(3) == 576))
        throw std::runtime_error("glm_mla576: unsupported shape");
    if (T == 1) {
        return mfq_attention_mma_launch<576, 512, 1, 16>(q, kv, kv, scale, false, 0);
    }
    if (T == 2) {
        return mfq_attention_mma_launch<576, 512, 2, 16>(q, kv, kv, scale, false, 0);
    }
    return mfq_attention_mma_launch<576, 512, 4, 16>(q, kv, kv, scale, false, 0);
}

template <int ncols1>
static tyloi::tensor::DenseTensor
attention_glm_mla576_cached_impl(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor kv_cache, int64_t logical_len,
                                 tyloi::tensor::DenseTensor mask, tyloi::tensor::DenseTensor kv_max,
                                 tyloi::tensor::DenseTensor meta, double scale) {
    constexpr int DKQ = 576;
    constexpr int DV = 512;
    constexpr int ncols2 = 16;
    constexpr int ncols = ncols1 * ncols2;
    const int B = static_cast<int>(q.size(0));
    const int M = static_cast<int>(q.size(2));
    const int max_seq = static_cast<int>(kv_cache.size(2));
    const int query_offset = static_cast<int>(logical_len) - M;

    int device = 0;
    cudaDeviceProp properties{};
    if (!(cudaGetDevice(&device) == cudaSuccess))
        throw std::runtime_error("glm_mla576_cached: cudaGetDevice failed");
    if (!(cudaGetDeviceProperties(&properties, device) == cudaSuccess))
        throw std::runtime_error("glm_mla576_cached: cudaGetDeviceProperties failed");
    const int cc = properties.major * 100 + properties.minor * 10;
    const int nthreads = ggml_cuda_fattn_mma_get_nthreads(DKQ, DV, ncols, cc);
    const int nwarps = nthreads / 32;
    const int nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ, DV, ncols, cc);
    const int nbatch_K2 = ggml_cuda_fattn_mma_get_nbatch_K2(DKQ, DV, ncols, cc);
    const int nbatch_V2 = ggml_cuda_fattn_mma_get_nbatch_V2(DKQ, DV, ncols, cc);
    const int nbatch_combine = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ, DV, ncols, cc);
    const int nstages = ggml_cuda_fattn_mma_get_nstages(DKQ, DV, ncols1, ncols2, cc);
    const bool q_in_reg = ggml_cuda_fattn_mma_get_Q_in_reg(DKQ, DV, ncols, cc);
    const int cols_per_warp = std::min(ncols, get_cols_per_warp(cc));
    const int stride_k = ggml_cuda_fattn_smem_swizzle::tile_stride(nbatch_K2, cc);
    const int stride_v = ggml_cuda_fattn_smem_swizzle::tile_stride(nbatch_V2, cc);
    const size_t shared_kv_1 = static_cast<size_t>(nbatch_fa) * std::max(stride_k, stride_v) * sizeof(half2);
    const size_t shared_kv_2 = static_cast<size_t>(nbatch_fa) * (stride_k + stride_v) * sizeof(half2);
    const size_t shared_q = static_cast<size_t>(ncols) * (DKQ / 2 + 4) * sizeof(half2);
    const size_t shared_mask = static_cast<size_t>(ncols1) * (nbatch_fa / 2 + 4) * sizeof(half2);
    const size_t shared_combine = static_cast<size_t>(nwarps) * cols_per_warp * (nbatch_combine + 4) * sizeof(half2);
    const size_t shared_kv = nstages <= 1 ? shared_kv_1 : shared_kv_2;
    const size_t shmem = std::max(shared_combine, q_in_reg ? std::max(shared_q, shared_kv + shared_mask)
                                                           : shared_q + shared_kv + shared_mask);

    using Kernel = decltype(&flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, true>);
    Kernel kernel = flash_attn_ext_f16<DKQ, DV, ncols1, ncols2, false, true>;
    static bool shmem_set[32] = {};
    if (!(device >= 0 && device < 32))
        throw std::runtime_error("glm_mla576_cached: unsupported CUDA device index");
    if (!shmem_set[device]) {
        const cudaError_t status =
            cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, static_cast<int>(shmem));
        if (!(status == cudaSuccess))
            throw std::runtime_error(std::string("glm_mla576_cached: shared-memory attribute failed: ") +
                                     cudaGetErrorString(status));
        shmem_set[device] = true;
    }

    const int iter_j = (M + ncols1 - 1) / ncols1;
    constexpr int iter_z_gqa = 64 / ncols2;
    const int ntiles_dst = B * iter_j * iter_z_gqa;
    const int ntiles_kv = (static_cast<int>(logical_len) + nbatch_fa - 1) / nbatch_fa;
    int max_blocks_per_sm = 0;
    cudaError_t status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel, nthreads, shmem);
    if (!(status == cudaSuccess && max_blocks_per_sm > 0))
        throw std::runtime_error(std::string("glm_mla576_cached: occupancy query failed: ") +
                                 cudaGetErrorString(status));
    const int resident_blocks = max_blocks_per_sm * properties.multiProcessorCount;
    const int raw_blocks = std::min(resident_blocks, ntiles_dst * ntiles_kv);
    const int rounded_blocks = std::max(ntiles_dst, (raw_blocks / ntiles_dst) * ntiles_dst);
    const int blocks_per_tile = rounded_blocks / ntiles_dst;
    const size_t meta_float2 = static_cast<size_t>(rounded_blocks) * ncols * (2 + DV / 2);
    const int mask_stride = ((static_cast<int>(logical_len) + nbatch_fa - 1) / nbatch_fa) * nbatch_fa;
    if (!(mask.dim() == 2 && mask.size(0) >= M && mask.size(1) >= mask_stride && kv_max.numel() >= B * iter_j &&
          (blocks_per_tile == 1 || static_cast<size_t>(meta.numel()) >= 2 * meta_float2)))
        throw std::runtime_error("glm_mla576_cached: workspace too small");

    auto stream = mfq_current_cuda_stream();
    const int prep_blocks = std::min(65535, std::max(1, (M * mask_stride + 255) / 256));
    mfq_glm_mla_mask_kernel<<<prep_blocks, 256, 0, stream>>>(
        reinterpret_cast<half*>(mask.data_ptr<mfq_half>()), kv_max.data_ptr<int>(), B, M, static_cast<int>(logical_len),
        query_offset, static_cast<int>(mask.size(1)), iter_j, ncols1, nbatch_fa);

    auto out = ::tyloi::cuda::empty({B, M, 64, DV}, q.options());
    const uint3 ne01 = init_fastdiv_values(M);
    kernel<<<rounded_blocks, dim3(32, nwarps, 1), shmem, stream>>>(
        reinterpret_cast<const char*>(q.data_ptr<float>()),
        reinterpret_cast<const char*>(kv_cache.data_ptr<mfq_half>()),
        reinterpret_cast<const char*>(kv_cache.data_ptr<mfq_half>()),
        reinterpret_cast<const char*>(mask.data_ptr<mfq_half>()), nullptr, kv_max.data_ptr<int>(),
        static_cast<float*>(out.data_ptr()), reinterpret_cast<float2*>(meta.data_ptr<float>()),
        static_cast<float>(scale), 0.0f, 1.0f, 1.0f, 64, 0.0f, DKQ, ne01, 64, B, DKQ * static_cast<int>(sizeof(float)),
        M * DKQ * static_cast<int>(sizeof(float)), static_cast<int64_t>(64) * M * DKQ * sizeof(float), DKQ,
        static_cast<int>(logical_len), 1, B, DKQ * static_cast<int>(sizeof(half)),
        max_seq * DKQ * static_cast<int>(sizeof(half)), static_cast<int64_t>(max_seq) * DKQ * sizeof(half),
        DKQ * static_cast<int>(sizeof(half)), max_seq * DKQ * static_cast<int>(sizeof(half)),
        static_cast<int64_t>(max_seq) * DKQ * sizeof(half), M, 1, 1,
        static_cast<int>(mask.size(1)) * static_cast<int>(sizeof(half)),
        M * static_cast<int>(mask.size(1)) * static_cast<int>(sizeof(half)),
        static_cast<int64_t>(M) * mask.size(1) * sizeof(half));
    status = cudaGetLastError();
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("glm_mla576_cached launch failed: ") + cudaGetErrorString(status));

    if (blocks_per_tile > 1) {
        const uint3 fd0 = init_fastdiv_values(iter_j * iter_z_gqa);
        const uint3 fd1 = init_fastdiv_values(iter_j * iter_z_gqa);
        const uint3 fd2 = init_fastdiv_values(iter_j);
        flash_attn_stream_k_fixup_uniform<DV, ncols1, ncols2><<<dim3(ntiles_dst, ncols1, ncols2), DV, 0, stream>>>(
            static_cast<float*>(out.data_ptr()), reinterpret_cast<const float2*>(meta.data_ptr<float>()), M, 64, 1,
            rounded_blocks, 64, blocks_per_tile, fd0, fd1, fd2);
        status = cudaGetLastError();
        if (!(status == cudaSuccess))
            throw std::runtime_error(std::string("glm_mla576_cached fixup failed: ") + cudaGetErrorString(status));
    }
    return out;
}

tyloi::tensor::DenseTensor attention_glm_mla576_cached_cuda(tyloi::tensor::DenseTensor q,
                                                            tyloi::tensor::DenseTensor kv_cache, int64_t logical_len,
                                                            tyloi::tensor::DenseTensor mask,
                                                            tyloi::tensor::DenseTensor kv_max,
                                                            tyloi::tensor::DenseTensor meta, double scale) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat32 && kv_cache.is_cuda() &&
          kv_cache.is_contiguous() && kv_cache.scalar_type() == tyloi::tensor::kFloat16 && mask.is_cuda() &&
          mask.is_contiguous() && mask.scalar_type() == tyloi::tensor::kFloat16 && kv_max.is_cuda() &&
          kv_max.is_contiguous() && kv_max.scalar_type() == tyloi::tensor::kInt32 && meta.is_cuda() &&
          meta.is_contiguous() && meta.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("glm_mla576_cached: unsupported dtype or placement");
    if (!(q.dim() == 4 && q.size(1) == 64 && q.size(3) == 576 && kv_cache.dim() == 4 && kv_cache.size(0) == q.size(0) &&
          kv_cache.size(1) == 1 && kv_cache.size(3) == 576 && logical_len >= q.size(2) &&
          logical_len <= kv_cache.size(2)))
        throw std::runtime_error("glm_mla576_cached: shape mismatch");
    const int M = static_cast<int>(q.size(2));
    if (M == 1) {
        return attention_glm_mla576_cached_impl<1>(q, kv_cache, logical_len, mask, kv_max, meta, scale);
    }
    if (M == 2) {
        return attention_glm_mla576_cached_impl<2>(q, kv_cache, logical_len, mask, kv_max, meta, scale);
    }
    return attention_glm_mla576_cached_impl<4>(q, kv_cache, logical_len, mask, kv_max, meta, scale);
}

tyloi::tensor::DenseTensor mfq_attention_mma256_swa_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                         tyloi::tensor::DenseTensor v, double scale, int64_t window) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("mfq_attention_mma256_swa: q must be contiguous CUDA f32");
    if (!(k.is_cuda() && k.is_contiguous() && k.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("mfq_attention_mma256_swa: k must be contiguous CUDA f16");
    if (!(v.is_cuda() && v.is_contiguous() && v.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("mfq_attention_mma256_swa: v must be contiguous CUDA f16");
    if (!(q.dim() == 4 && k.dim() == 4 && v.dim() == 4))
        throw std::runtime_error("mfq_attention_mma256_swa: rank must be 4");
    const int B = (int)q.size(0);
    const int Hq = (int)q.size(1);
    const int T = (int)q.size(2);
    const int D = (int)q.size(3);
    const int Hk = (int)k.size(1);
    if (!(D == 256 && k.size(3) == D && v.size(3) == D))
        throw std::runtime_error("mfq_attention_mma256_swa: head_dim must be 256");
    if (!(Hq == 2 * Hk && k.size(0) == B && v.size(0) == B && k.size(2) == T && v.size(2) == T && v.size(1) == Hk))
        throw std::runtime_error("mfq_attention_mma256_swa: requires self-attention with GQA ratio 2");
    if (!(window > 0 && window <= INT_MAX))
        throw std::runtime_error("mfq_attention_mma256_swa: invalid window");

    if (T % FATTN_KQ_STRIDE == 0) {
        return mfq_attention_mma_launch<256, 256, 32, 2>(q, k, v, scale, true, (int)window);
    }
    if (T <= 8)
        return mfq_attention_mma_launch<256, 256, 8, 1>(q, k, v, scale, true, (int)window);
    if (T <= 16)
        return mfq_attention_mma_launch<256, 256, 16, 1>(q, k, v, scale, true, (int)window);
    if (T <= 32)
        return mfq_attention_mma_launch<256, 256, 32, 1>(q, k, v, scale, true, (int)window);
    return mfq_attention_mma_launch<256, 256, 64, 1>(q, k, v, scale, true, (int)window);
}

template <int DKQ_EXPECTED, int DV_EXPECTED, int NCOLS1, int NCOLS2, bool V_IS_K_VIEW = false,
          bool OwnedWorkspace = false>
static tyloi::tensor::DenseTensor
mfq_attention_mma_decode_impl(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache,
                              tyloi::tensor::DenseTensor v_cache, tyloi::tensor::DenseTensor seq_len, double scale,
                              int64_t planned_len, tyloi::tensor::DenseTensor mask, tyloi::tensor::DenseTensor kv_max,
                              tyloi::tensor::DenseTensor meta) {
    if (!(q.is_cuda() && q.is_contiguous() && q.scalar_type() == tyloi::tensor::kFloat32))
        throw std::runtime_error("mfq_attention_mma_decode: q must be contiguous CUDA f32");
    if (!(k_cache.is_cuda() && k_cache.is_contiguous() && k_cache.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("mfq_attention_mma_decode: k cache must be contiguous CUDA f16");
    if (!(v_cache.is_cuda() && v_cache.is_contiguous() && v_cache.scalar_type() == tyloi::tensor::kFloat16))
        throw std::runtime_error("mfq_attention_mma_decode: v cache must be contiguous CUDA f16");
    if (!(seq_len.is_cuda() && seq_len.is_contiguous() && seq_len.scalar_type() == tyloi::tensor::kInt64))
        throw std::runtime_error("mfq_attention_mma_decode: seq_len must be contiguous CUDA int64[B]");
    if constexpr (!OwnedWorkspace) {
        if (!(mask.is_cuda() && mask.is_contiguous() && mask.scalar_type() == tyloi::tensor::kFloat16 &&
              mask.dim() == 2))
            throw std::runtime_error("mfq_attention_mma_decode: mask must be contiguous CUDA f16[B, stride]");
        if (!(kv_max.is_cuda() && kv_max.is_contiguous() && kv_max.scalar_type() == tyloi::tensor::kInt32))
            throw std::runtime_error("mfq_attention_mma_decode: kv_max must be contiguous CUDA int32[B]");
        if (!(meta.is_cuda() && meta.is_contiguous() && meta.scalar_type() == tyloi::tensor::kFloat32))
            throw std::runtime_error("mfq_attention_mma_decode: meta must be contiguous CUDA f32");
    }
    if (!(q.dim() == 4 && (OwnedWorkspace ? (q.size(2) >= 1 && q.size(2) <= 8) : q.size(2) == 1) &&
          k_cache.dim() == 4 && v_cache.dim() == 4))
        throw std::runtime_error("mfq_attention_mma_decode: expected q[B,Hq,1,D], cache[B,Hk,max_seq,D]");

    const int B = (int)q.size(0);
    const int Hq = (int)q.size(1);
    const int T = (int)q.size(2);
    const int D = (int)q.size(3);
    const int Hk = (int)k_cache.size(1);
    const int max_seq = (int)k_cache.size(2);
    if (!(seq_len.numel() == B))
        throw std::runtime_error("mfq_attention_mma_decode: seq_len must contain one value per batch row");
    if (!(D == DKQ_EXPECTED && k_cache.size(3) == DKQ_EXPECTED &&
          v_cache.size(3) == (V_IS_K_VIEW ? DKQ_EXPECTED : DV_EXPECTED)))
        throw std::runtime_error("mfq_attention_mma_decode: unexpected head_dim");
    // The MMA query loader, output writer and stream-K fixup all mask
    // the final GQA tile. A group need not fill or divide NCOLS2.
    if (!(Hk > 0 && Hq > 0 && Hq % Hk == 0 && k_cache.size(0) == B && v_cache.size(0) == B && v_cache.size(1) == Hk &&
          v_cache.size(2) == max_seq))
        throw std::runtime_error("mfq_attention_mma_decode: unsupported GQA ratio");
    if (!(planned_len >= 1 && planned_len <= max_seq))
        throw std::runtime_error("mfq_attention_mma_decode: planned_len is outside cache capacity");
    const int mask_stride = OwnedWorkspace ? 0 : (int)mask.size(1);
    if constexpr (!OwnedWorkspace) {
        if (!(mask.size(0) == B && mask_stride >= planned_len && kv_max.numel() >= B))
            throw std::runtime_error("mfq_attention_mma_decode: workspace shape mismatch");
    }

    constexpr int ncols1 = NCOLS1;
    constexpr int ncols2 = NCOLS2;
    constexpr int ncols = ncols1 * ncols2;
    int device = 0;
    cudaDeviceProp properties{};
    auto status = cudaGetDevice(&device);
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("mfq_attention_mma_decode: cudaGetDevice failed: ") +
                                 cudaGetErrorString(status));
    status = cudaGetDeviceProperties(&properties, device);
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("mfq_attention_mma_decode: cudaGetDeviceProperties failed: ") +
                                 cudaGetErrorString(status));
    const int cc = properties.major * 100 + properties.minor * 10;
    const int nthreads = ggml_cuda_fattn_mma_get_nthreads(DKQ_EXPECTED, DV_EXPECTED, ncols, cc);
    const int nwarps = nthreads / 32;
    const int nbatch_fa = ggml_cuda_fattn_mma_get_nbatch_fa(DKQ_EXPECTED, DV_EXPECTED, ncols, cc);
    const int nbatch_K2 = ggml_cuda_fattn_mma_get_nbatch_K2(DKQ_EXPECTED, DV_EXPECTED, ncols, cc);
    const int nbatch_V2 = ggml_cuda_fattn_mma_get_nbatch_V2(DKQ_EXPECTED, DV_EXPECTED, ncols, cc);
    const int nbatch_combine = ggml_cuda_fattn_mma_get_nbatch_combine(DKQ_EXPECTED, DV_EXPECTED, ncols, cc);
    const int nstages = ggml_cuda_fattn_mma_get_nstages(DKQ_EXPECTED, DV_EXPECTED, ncols1, ncols2, cc);
    const bool q_in_reg = ggml_cuda_fattn_mma_get_Q_in_reg(DKQ_EXPECTED, DV_EXPECTED, ncols, cc);
    const int cols_per_warp = std::min(ncols, get_cols_per_warp(cc));
    const int stride_k = ggml_cuda_fattn_smem_swizzle::tile_stride(nbatch_K2, cc);
    const int stride_v = ggml_cuda_fattn_smem_swizzle::tile_stride(nbatch_V2, cc);
    const size_t shared_kv_1 = nbatch_fa * std::max(stride_k, stride_v) * sizeof(half2);
    const size_t shared_kv_2 = nbatch_fa * (stride_k + stride_v) * sizeof(half2);
    const size_t shared_q = ncols * (DKQ_EXPECTED / 2 + 4) * sizeof(half2);
    const size_t shared_mask = ncols1 * (nbatch_fa / 2 + 4) * sizeof(half2);
    const size_t shared_combine = nwarps * cols_per_warp * (nbatch_combine + 4) * sizeof(half2);
    const size_t shared_kv = nstages <= 1 ? shared_kv_1 : shared_kv_2;
    const size_t shmem = std::max(shared_combine, q_in_reg ? std::max(shared_q, shared_kv + shared_mask)
                                                           : shared_q + shared_kv + shared_mask);

    constexpr bool logical_prefix = OwnedWorkspace || ncols1 == 1;
    using Kernel = decltype(&flash_attn_ext_f16<DKQ_EXPECTED, DV_EXPECTED, ncols1, ncols2, false, V_IS_K_VIEW, false,
                                                logical_prefix>);
    Kernel kernel =
        flash_attn_ext_f16<DKQ_EXPECTED, DV_EXPECTED, ncols1, ncols2, false, V_IS_K_VIEW, false, logical_prefix>;
    if constexpr (OwnedWorkspace) {
        int limit = 0;
        cudaDeviceGetAttribute(&limit, cudaDevAttrMaxSharedMemoryPerBlockOptin, device);
        cudaFuncAttributes attributes{};
        if (cudaFuncGetAttributes(&attributes, kernel) != cudaSuccess ||
            shmem + attributes.sharedSizeBytes > std::size_t(limit) ||
            (attributes.ptxVersion < 70 && !(attributes.ptxVersion == 0 && attributes.binaryVersion >= 70)))
            return {};
    }
    static thread_local std::unordered_set<int> shmem_set;
    if (!shmem_set.contains(device)) {
        status = cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, (int)shmem);
        if constexpr (OwnedWorkspace)
            if (status != cudaSuccess)
                return {};
        if (!(status == cudaSuccess))
            throw std::runtime_error(std::string("mfq_attention_mma_decode: cudaFuncSetAttribute failed: ") +
                                     cudaGetErrorString(status));
        shmem_set.insert(device);
    }

    const int gqa_ratio = Hq / Hk;
    const int iter_z_gqa = (gqa_ratio + ncols2 - 1) / ncols2;
    const int ntiles_dst = B * Hk * iter_z_gqa;
    const int ntiles_kv = ((int)planned_len + nbatch_fa - 1) / nbatch_fa;
    int max_blocks_per_sm = 0;
    status = cudaOccupancyMaxActiveBlocksPerMultiprocessor(&max_blocks_per_sm, kernel, 32 * nwarps, shmem);
    if constexpr (OwnedWorkspace)
        if (status != cudaSuccess || max_blocks_per_sm <= 0)
            return {};
    if (!(status == cudaSuccess && max_blocks_per_sm > 0))
        throw std::runtime_error(std::string("mfq_attention_mma_decode: occupancy query failed: ") +
                                 cudaGetErrorString(status));
    const int resident_blocks = max_blocks_per_sm * properties.multiProcessorCount;
    const int tile_waves = (ntiles_dst + resident_blocks - 1) / resident_blocks;
    const int tile_efficiency = 100 * ntiles_dst / (resident_blocks * tile_waves);
    bool stream_k = tile_efficiency < 75;
    int raw_blocks = stream_k ? std::min(resident_blocks, ntiles_dst * ntiles_kv) : ntiles_dst;
    if (stream_k) {
        // Filling every resident block slot makes the serial fixup
        // unnecessarily expensive for decode. One block per active SM is
        // sufficient until each block owns a long run of KV tiles.
        constexpr int max_kv_tiles_per_reduced_block = 32;
        const int sm_fill_blocks = (3 * properties.multiProcessorCount + 3) / 4;
        const int sm_fill_blocks_per_tile = (sm_fill_blocks + ntiles_dst - 1) / ntiles_dst;
        const int resident_blocks_per_tile = std::max(1, resident_blocks / ntiles_dst);
        const bool reduced_grid_has_enough_work = ntiles_kv <= sm_fill_blocks_per_tile * max_kv_tiles_per_reduced_block;
        const int target_blocks_per_tile = std::min(
            ntiles_kv, reduced_grid_has_enough_work ? std::min(resident_blocks_per_tile, sm_fill_blocks_per_tile)
                                                    : resident_blocks_per_tile);
        raw_blocks = ntiles_dst * target_blocks_per_tile;
    }
    // Callers can retain a workspace planned with a larger KV tile. Split-K
    // changes only the partitioning: bound its grid by the actual supplied
    // storage, then distribute every KV tile over the remaining blocks.
    if constexpr (!OwnedWorkspace) {
        const int64_t workspace_blocks = meta.numel() / (int64_t(2) * ncols * (2 + DV_EXPECTED / 2));
        if (!(workspace_blocks >= ntiles_dst))
            throw std::runtime_error("mfq_attention_mma_decode: meta workspace too small");
        raw_blocks = int(std::min<int64_t>(raw_blocks, workspace_blocks));
    }
    // Keep each query tile's K partition independent of the token window.
    // Extra causal queries add output tiles, with the same per-tile arithmetic.
    const int query_tiles = (T + ncols1 - 1) / ncols1;
    const int base_blocks = std::max(ntiles_dst, (raw_blocks / ntiles_dst) * ntiles_dst);
    const int blocks_per_tile = base_blocks / ntiles_dst;
    const int rounded_blocks = base_blocks * query_tiles;
    const int destination_tiles = ntiles_dst * query_tiles;
    const size_t meta_float2 = (size_t)rounded_blocks * ncols * (2 + DV_EXPECTED / 2);
    if constexpr (OwnedWorkspace) {
        // Scalar callers already own a persistent stream-K workspace. Keep it
        // when compatible; verification windows may acquire their graph pool
        // workspace. Capacity follows this launch, never a device/model label.
        if (!meta.defined() || meta.device() != q.device() || !meta.is_contiguous() ||
            meta.scalar_type() != tyloi::tensor::kFloat32 || static_cast<size_t>(meta.numel()) < 2 * meta_float2)
            meta = ::tyloi::cuda::empty({int64_t(2 * meta_float2)}, q.options());
    } else {
        if (!((size_t)meta.numel() >= 2 * meta_float2))
            throw std::runtime_error("mfq_attention_mma_decode: meta workspace too small");
    }

    auto stream = mfq_current_cuda_stream();
    if constexpr (!logical_prefix) {
        const int prep_blocks = std::min(65535, std::max(1, (B * mask_stride + 255) / 256));
        mfq_decode_mask_kernel<<<prep_blocks, 256, 0, stream>>>(reinterpret_cast<half*>(mask.data_ptr<mfq_half>()),
                                                                kv_max.data_ptr<int>(), seq_len.data_ptr<int64_t>(), B,
                                                                mask_stride, nbatch_fa);
    }

    auto out = ::tyloi::cuda::empty({B, T, Hq, DV_EXPECTED}, q.options());
    const uint3 ne01 = init_fastdiv_values(T);
    const uint32_t n_head_log2 = 1u << (uint32_t)floorf(log2f((float)Hq));
    kernel<<<rounded_blocks, dim3(32, nwarps, 1), shmem, stream>>>(
        reinterpret_cast<const char*>(q.data_ptr<float>()), reinterpret_cast<const char*>(k_cache.data_ptr<mfq_half>()),
        reinterpret_cast<const char*>(v_cache.data_ptr<mfq_half>()),
        logical_prefix ? nullptr : reinterpret_cast<const char*>(mask.data_ptr<mfq_half>()), nullptr,
        [&] {
            if constexpr (logical_prefix)
                return seq_len.data_ptr<int64_t>();
            else
                return kv_max.data_ptr<int>();
        }(),
        static_cast<float*>(out.data_ptr()), reinterpret_cast<float2*>(meta.data_ptr<float>()), (float)scale, 0.0f,
        1.0f, 1.0f, n_head_log2, 0.0f, DKQ_EXPECTED, ne01, Hq, B, DKQ_EXPECTED * (int)sizeof(float),
        T * DKQ_EXPECTED * (int)sizeof(float), Hq * T * DKQ_EXPECTED * (int)sizeof(float), DKQ_EXPECTED,
        (int)planned_len, Hk, B, DKQ_EXPECTED * (int)sizeof(half), max_seq * DKQ_EXPECTED * (int)sizeof(half),
        (int64_t)Hk * max_seq * DKQ_EXPECTED * (int)sizeof(half), DKQ_EXPECTED * (int)sizeof(half),
        max_seq * DKQ_EXPECTED * (int)sizeof(half), (int64_t)Hk * max_seq * DKQ_EXPECTED * (int)sizeof(half), 1, 1, B,
        mask_stride * (int)sizeof(half), mask_stride * (int)sizeof(half), (int64_t)mask_stride * (int)sizeof(half));
    status = cudaGetLastError();
    if (!(status == cudaSuccess))
        throw std::runtime_error(std::string("mfq_attention_mma_decode launch failed: ") + cudaGetErrorString(status));

    if (blocks_per_tile > 1) {
        const uint3 fd0 = init_fastdiv_values(Hk * iter_z_gqa * query_tiles);
        const uint3 fd1 = init_fastdiv_values(iter_z_gqa * query_tiles);
        const uint3 fd2 = init_fastdiv_values(query_tiles);
        flash_attn_stream_k_fixup_uniform<DV_EXPECTED, ncols1, ncols2>
            <<<dim3(destination_tiles, ncols1, ncols2), DV_EXPECTED, 0, stream>>>(
                static_cast<float*>(out.data_ptr()), reinterpret_cast<const float2*>(meta.data_ptr<float>()), T, Hq, Hk,
                rounded_blocks, gqa_ratio, blocks_per_tile, fd0, fd1, fd2);
        status = cudaGetLastError();
        if (!(status == cudaSuccess))
            throw std::runtime_error(std::string("mfq_attention_mma_decode fixup launch failed: ") +
                                     cudaGetErrorString(status));
    }
    return out;
}

tyloi::tensor::DenseTensor
mfq_attention_mma256_decode_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache,
                                 tyloi::tensor::DenseTensor v_cache, tyloi::tensor::DenseTensor seq_len, double scale,
                                 int64_t planned_len, tyloi::tensor::DenseTensor mask,
                                 tyloi::tensor::DenseTensor kv_max, tyloi::tensor::DenseTensor meta) {
    auto result = mfq_attention_mma_decode_impl<256, 256, 4, 8, false, true>(q, k_cache, v_cache, seq_len, scale,
                                                                             planned_len, mask, kv_max, meta);
    if (result.defined())
        return result;
    // No compiled FP16 MMA body or insufficient actual CTA resources.
    // The generic cache operator supports the same causal query window.
    return attention_cache_swa_planned_cuda(q, k_cache, v_cache, seq_len, scale, k_cache.size(2), planned_len);
}

tyloi::tensor::DenseTensor
mfq_attention_mma512_decode_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache,
                                 tyloi::tensor::DenseTensor v_cache, tyloi::tensor::DenseTensor seq_len, double scale,
                                 int64_t planned_len, tyloi::tensor::DenseTensor mask,
                                 tyloi::tensor::DenseTensor kv_max, tyloi::tensor::DenseTensor meta) {
    auto result = mfq_attention_mma_decode_impl<512, 512, 4, 8, false, true>(q, k_cache, v_cache, seq_len, scale,
                                                                             planned_len, mask, kv_max, meta);
    if (result.defined())
        return result;
    // No compiled FP16 MMA body or insufficient actual CTA resources.
    // The generic cache operator supports the same causal query window.
    return attention_cache_swa_planned_cuda(q, k_cache, v_cache, seq_len, scale, k_cache.size(2), planned_len);
}

tyloi::tensor::DenseTensor attention_glm_mla576_decode_cuda(tyloi::tensor::DenseTensor q,
                                                            tyloi::tensor::DenseTensor kv_cache,
                                                            tyloi::tensor::DenseTensor seq_len, double scale,
                                                            int64_t planned_len, tyloi::tensor::DenseTensor mask,
                                                            tyloi::tensor::DenseTensor kv_max,
                                                            tyloi::tensor::DenseTensor meta) {
    return mfq_attention_mma_decode_impl<576, 512, 1, 16, true>(q, kv_cache, kv_cache, seq_len, scale, planned_len,
                                                                mask, kv_max, meta);
}

tyloi::tensor::DenseTensor
mfq_attention_mma256_swa_decode_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k_cache,
                                     tyloi::tensor::DenseTensor v_cache, tyloi::tensor::DenseTensor seq_len,
                                     double scale, int64_t planned_len, tyloi::tensor::DenseTensor mask,
                                     tyloi::tensor::DenseTensor kv_max, tyloi::tensor::DenseTensor meta) {
    return mfq_attention_mma_decode_impl<256, 256, 4, 2>(q, k_cache, v_cache, seq_len, scale, planned_len, mask, kv_max,
                                                         meta);
}

tyloi::tensor::DenseTensor try_attention_mma_verify_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor k,
                                                         tyloi::tensor::DenseTensor v,
                                                         tyloi::tensor::DenseTensor lengths, double scale,
                                                         int64_t planned_length) {

    if (!q.is_cuda() || !k.is_cuda() || !v.is_cuda() || q.dim() != 4 || k.dim() != 4 || v.dim() != 4 || q.size(2) < 2 ||
        q.size(2) > 8 || k.scalar_type() != tyloi::tensor::kFloat16 || v.scalar_type() != tyloi::tensor::kFloat16 ||
        (q.scalar_type() != tyloi::tensor::kFloat16 && q.scalar_type() != tyloi::tensor::kFloat32))
        return {};
    int major = 0;
    cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, q.get_device());
    if (major < 7)
        return {}; // FP16 MMA instructions require Volta or newer.
    q = q.to(tyloi::tensor::kFloat32).contiguous();
    const auto width = [&]<int D>() {
        const auto launch = [&]<int Count>() {
            return mfq_attention_mma_decode_impl<D, D, Count, 8, false, true>(q, k, v, lengths, scale, planned_length,
                                                                              {}, {}, {});
        };
        // Four queries and eight GQA columns use the common 32-column MMA
        // body. The tile remains the same across singleton/verification calls.
        return launch.template operator()<4>();
    };
    tyloi::tensor::DenseTensor result;
    switch (q.size(3)) {
    case 64:
        result = width.template operator()<64>();
        break;
    case 128:
        result = width.template operator()<128>();
        break;
    case 256:
        result = width.template operator()<256>();
        break;
    case 512:
        result = width.template operator()<512>();
        break;
    default:
        return {};
    }
    return result;
}
