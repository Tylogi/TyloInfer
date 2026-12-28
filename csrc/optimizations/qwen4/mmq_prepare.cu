// Derived from the vendored llama.cpp MMQ quantizer (MIT). Preserve its
// float arithmetic, packet layouts and 128-block guard; only fuse row scaling.
#include "plugins/cuda/qwen4/mmq_prepare.h"
#include "engine/backends/cuda/kernels/ggml/quantize.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/prefill/scale.cuh"
#include <cmath>
namespace tyloi::optimizations::qwen4 {
namespace {
template <mmq_q8_1_ds_layout Layout, int Threads>
__global__ void scaled_mmq_kernel(const float* input, void* raw, int32_t* exponents, int rows, int columns,
                                  int padded) {
    auto* output = static_cast<block_q8_1_mmq*>(raw);
    if (blockIdx.x == rows * 1) {
        auto* guard = reinterpret_cast<uint32_t*>(output + int64_t(rows) * (padded / QK8_1_MMQ));
        for (int i = threadIdx.x; i < 128 * sizeof(block_q8_1_mmq) / sizeof(uint32_t); i += blockDim.x)
            guard[i] = 0;
        return;
    }
    const int row = blockIdx.x / 1, part = blockIdx.x % 1, lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float maxima[Threads / 32];
    float maximum = 0;
    for (int k = threadIdx.x; k < columns; k += blockDim.x)
        maximum = fmaxf(maximum, fabsf(input[int64_t(row) * columns + k]));
    for (int offset = 16; offset; offset >>= 1)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
    if (!lane)
        maxima[warp] = maximum;
    __syncthreads();
    if (!warp) {
        maximum = lane < Threads / 32 ? maxima[lane] : 0.f;
        for (int offset = 16; offset; offset >>= 1)
            maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, offset));
        if (!lane) {
            const int exponent = maximum > 0 && isfinite(maximum) ? max(-126, min(122, ilogbf(maximum) - 5)) : 0;
            if (part == 0)
                exponents[row] = exponent;
            maxima[0] = prefill_ldexp(1.f, -exponent);
        }
    }
    __syncthreads();
    const float inverse = maxima[0];
    constexpr int vals_per_scale = Layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 64 : 32;
    constexpr int vals_per_sum = Layout == MMQ_Q8_1_DS_LAYOUT_D2S6 ? 16 : 32;
    for (int i0 = (threadIdx.x + part * blockDim.x) * 4; i0 < padded; i0 += blockDim.x * 4 * 1) {
        float4 xi = make_float4(0, 0, 0, 0);
        if (i0 < columns) {
            const auto v = reinterpret_cast<const float4*>(input + int64_t(row) * columns)[i0 / 4];
            xi = make_float4(__fmul_rn(v.x, inverse), __fmul_rn(v.y, inverse), __fmul_rn(v.z, inverse),
                             __fmul_rn(v.w, inverse));
        }
        float amax = fabsf(xi.x);
        amax = fmaxf(amax, fabsf(xi.y));
        amax = fmaxf(amax, fabsf(xi.z));
        amax = fmaxf(amax, fabsf(xi.w));
#pragma unroll
        for (int offset = vals_per_scale / 8; offset > 0; offset >>= 1)
            amax = fmaxf(amax, __shfl_xor_sync(0xffffffffu, amax, offset, 32));
        float sum = 0;
        if constexpr (Layout != MMQ_Q8_1_DS_LAYOUT_D4) {
            sum = xi.x + xi.y + xi.z + xi.w;
#pragma unroll
            for (int offset = vals_per_sum / 8; offset > 0; offset >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, offset, 32);
        }
        const float d_inv = 127.f / amax;
        char4 q;
        q.x = roundf(xi.x * d_inv);
        q.y = roundf(xi.y * d_inv);
        q.z = roundf(xi.z * d_inv);
        q.w = roundf(xi.w * d_inv);
        const float d = 1.f / d_inv;
        auto& block = output[int64_t(i0 / QK8_1_MMQ) * rows + row];
        const int iqs = i0 % QK8_1_MMQ;
        reinterpret_cast<char4*>(block.qs)[iqs / 4] = q;
        if constexpr (Layout == MMQ_Q8_1_DS_LAYOUT_D2S6) {
            if (iqs % 16 == 0 && iqs < 96) {
                block.d2s6[2 + iqs / 16] = sum;
                if (iqs % 64 == 0)
                    block.d2s6[iqs / 64] = d;
            }
        } else if (iqs % 32 == 0) {
            if constexpr (Layout == MMQ_Q8_1_DS_LAYOUT_DS4)
                block.ds4[iqs / 32] = make_half2(d, sum);
            else
                block.d4[iqs / 32] = d;
        }
    }
}
template <int Threads>
void launch(const float* input, void* packet, int32_t* exponents, int layout, int rows, int columns,
            cudaStream_t stream) {
    const int padded = (columns + 511) / 512 * 512;
    switch (layout) {
    case MMQ_Q8_1_DS_LAYOUT_D4:
        scaled_mmq_kernel<MMQ_Q8_1_DS_LAYOUT_D4, Threads>
            <<<rows + 1, Threads, 0, stream>>>(input, packet, exponents, rows, columns, padded);
        break;
    case MMQ_Q8_1_DS_LAYOUT_DS4:
        scaled_mmq_kernel<MMQ_Q8_1_DS_LAYOUT_DS4, Threads>
            <<<rows + 1, Threads, 0, stream>>>(input, packet, exponents, rows, columns, padded);
        break;
    case MMQ_Q8_1_DS_LAYOUT_D2S6:
        scaled_mmq_kernel<MMQ_Q8_1_DS_LAYOUT_D2S6, Threads>
            <<<rows + 1, Threads, 0, stream>>>(input, packet, exponents, rows, columns, padded);
        break;
    }
}
} // namespace
bool mmq_scaled_cuda(const float* input, void* packet, int32_t* exponents, int layout, int64_t rows, int64_t columns,
                     cudaStream_t stream) {
    if (!input || !packet || !exponents || layout < 0 || layout > 2 || rows < 9 || rows > 512 ||
        (columns != 256 && columns != 2048 && columns != 4096 && columns != 8192) ||
        reinterpret_cast<uintptr_t>(input) % 16)
        return false;
    if (columns >= 2048)
        launch<1024>(input, packet, exponents, layout, int(rows), int(columns), stream);
    else
        launch<256>(input, packet, exponents, layout, int(rows), int(columns), stream);
    return true;
}
} // namespace tyloi::optimizations::qwen4
