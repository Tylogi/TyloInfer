#include "plugins/cuda/qwen4/prefill.h"
#include "engine/backends/cuda/kernels/kernel_dispatch_trace.h"
#include <cuda_fp16.h>

namespace tyloi::optimizations::qwen4 {
namespace {
// Match the frozen pedantic cuBLAS path: sequential FP32 FMA in K128
// segments, then add those segments in ascending order. Spatial tiling
// changes occupancy only. Decoded FP16 weights are widened exactly.
// A 16-row by 8-token thread grid gives each thread an 8x8 register tile:
// sixteen shared loads feed sixty-four independent FMAs. The K16 staging
// depth and bounded unrolling limit staging overhead, with the same K128
// segment boundaries and final ordered reduction as the prior package.
template <int R, int T, int Depth = 16, int Threads = 128, int Lanes = 16>
__global__ void tiled_partials(const __half* a, const float* b, float* p, int n, int m, int k) {
    __shared__ float sa[Depth][R + 1], sb[Depth][T + 1];
    const int tid = threadIdx.x, rr = tid % Lanes, tt = tid / Lanes;
    float sum[T / (Threads / Lanes)][R / Lanes] = {};
#pragma unroll
    for (int stage = 0; stage < 128; stage += Depth) {
        const int start = int(blockIdx.z) * 128 + stage;
        for (int i = tid; i < R * Depth; i += Threads) {
            int row = int(blockIdx.x) * R + i / Depth, c = i % Depth;
            sa[c][i / Depth] = row < n ? __half2float(a[size_t(row) * k + start + c]) : 0.f;
        }
        for (int i = tid; i < T * Depth; i += Threads) {
            int t = int(blockIdx.y) * T + i / Depth, c = i % Depth;
            sb[c][i / Depth] = t < m ? b[size_t(t) * k + start + c] : 0.f;
        }
        __syncthreads();
#pragma unroll 8
        for (int c = 0; c < Depth; ++c) {
#pragma unroll
            for (int t = 0; t < T / (Threads / Lanes); ++t) {
                const float v = sb[c][tt + t * (Threads / Lanes)];
#pragma unroll
                for (int r = 0; r < R / Lanes; ++r)
                    sum[t][r] = __fmaf_rn(sa[c][rr + r * Lanes], v, sum[t][r]);
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int t = 0; t < T / (Threads / Lanes); ++t) {
        int token = int(blockIdx.y) * T + tt + t * (Threads / Lanes);
#pragma unroll
        for (int r = 0; r < R / Lanes; ++r) {
            int row = int(blockIdx.x) * R + rr + r * Lanes;
            if (row < n && token < m)
                p[(size_t(blockIdx.z) * m + token) * n + row] = sum[t][r];
        }
    }
}
__global__ void ordered_sum(const float* p, float* y, int n, int count, int rows, int output_stride) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    float sum = 0;
    for (int j = 0; j < count; ++j)
        sum = __fadd_rn(sum, p[size_t(j) * n + i]);
    y[size_t(i / rows) * output_stride + i % rows] = sum;
}
} // namespace

bool tq_prefill_f32_cuda(const void* decoded_half, const float* input, float* partial, float* output, int rows,
                         int columns, int tokens, int output_stride, cudaStream_t stream) {
    if (tokens != 128 || (columns != 2048 && columns != 4096 && columns != 8192) || rows < 1 || rows > 8192 ||
        rows % ((8 << 20) / (columns * 4)) || output_stride < rows || !decoded_half || !input || !partial || !output ||
        partial == output || input == output || decoded_half == output || decoded_half == partial || input == partial)
        return false;
    tiled_partials<128, 64, 16, 128, 16><<<dim3((rows + 127) / 128, 2, columns / 128), 128, 0, stream>>>(
        static_cast<const __half*>(decoded_half), input, partial, rows, tokens, columns);
    ordered_sum<<<(rows * tokens + 255) / 256, 256, 0, stream>>>(partial, output, rows * tokens, columns / 128, rows,
                                                                 output_stride);
    if (cuda::dispatch_trace::enabled())
        cuda::dispatch_trace::record(
            stream, "qwen4_package_tq_prefill_f32", reinterpret_cast<const void*>(tiled_partials<128, 64, 16, 128, 16>),
            "M=128 N=" + std::to_string(rows) + " K=" + std::to_string(columns) + " split=128 ordered=1");
    return true;
}
} // namespace tyloi::optimizations::qwen4
