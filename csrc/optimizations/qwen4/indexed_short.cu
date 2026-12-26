#include "plugins/cuda/qwen4/indexed.h"
#define TRELLIS_FIXED_BOOK 1
#define TRELLIS_NORMALIZED_WINDOW 1
#define TRELLIS_PAIR_BOOK 1
#include "engine/backends/cuda/kernels/projection/tq/decode.cuh"
#include "plugins/cuda/trellis.h"
#include "engine/backends/cuda/kernels/kernel_dispatch_trace.h"
#include <algorithm>
#include <cmath>
namespace tyloi::optimizations::qwen4 {
static_assert(sizeof(TrellisIndexedProjectionJob) == 200 && alignof(TrellisIndexedProjectionJob) == 8);
static_assert(offsetof(TrellisIndexedProjectionJob, second) == 64 &&
              offsetof(TrellisIndexedProjectionJob, input_offsets) == 128 &&
              offsetof(TrellisIndexedProjectionJob, output_offsets) == 160 &&
              offsetof(TrellisIndexedProjectionJob, count) == 192);
namespace {
// Preserve the Core SIMT reduction, Gaussian book, four K512 subtotals,
// final anchor and Gate/Up FP16 boundaries. Only complete aligned views enter.
template <int T> struct ShortConsumer {
    uint32_t packed[T][8];
    float sum[T][2]{};
    TqColumnScalePairs<16> scales;
    __device__ __forceinline__ void operator()(int j, float a, float b) {
        const auto scale = scales.pair(j);
        a = __fmul_rn(a, __half2float(__ushort_as_half(uint16_t(scale))));
        b = __fmul_rn(b, __half2float(__ushort_as_half(uint16_t(scale >> 16))));
#pragma unroll
        for (int t = 0; t < T; ++t) {
            auto p = packed[t][j / 2];
            sum[t][0] = __fmaf_rn(a, __half2float(__ushort_as_half(uint16_t(p))), sum[t][0]);
            sum[t][1] = __fmaf_rn(b, __half2float(__ushort_as_half(uint16_t(p >> 16))), sum[t][1]);
        }
    }
};
template <int T, int Bits, int Width>
__device__ __forceinline__ void short_dot(TrellisProjectionView m, uint64_t d, int row, const uint16_t* input,
                                          const int64_t* offsets, int count, float (&value)[T]) {
#pragma unroll 1
    for (int tile = 0; tile < Width / 512; ++tile) {
        const int col = tile * 512 + (threadIdx.x & 31) * 16;
        ShortConsumer<T> consumer{};
        consumer.scales.source = static_cast<const half*>(m.scales) + col;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (t < count) {
                const auto* p = input + offsets[t] + col;
                const auto lo = __ldg(reinterpret_cast<const uint4*>(p)),
                           hi = __ldg(reinterpret_cast<const uint4*>(p + 8));
                consumer.packed[t][0] = lo.x;
                consumer.packed[t][1] = lo.y;
                consumer.packed[t][2] = lo.z;
                consumer.packed[t][3] = lo.w;
                consumer.packed[t][4] = hi.x;
                consumer.packed[t][5] = hi.y;
                consumer.packed[t][6] = hi.z;
                consumer.packed[t][7] = hi.w;
            }
        }
        visit_values<16, true, true, Bits, ShortConsumer<T>, true>(m.words, d, m.scales,
                                                                   static_cast<const half*>(m.relative), nullptr,
                                                                   nullptr, row, col, Width, m.gslog, consumer);
#pragma unroll
        for (int t = 0; t < T; ++t)
            value[t] = __fmaf_rn(1.f, consumer.sum[t][0] + consumer.sum[t][1], value[t]);
    }
    const auto anchor = __half2float(__ushort_as_half(uint16_t(d >> 40)));
#pragma unroll
    for (int t = 0; t < T; ++t)
        value[t] = __fmul_rn(anchor, value[t]);
}
template <bool Pair, int T, int Warps>
__global__ __launch_bounds__(Warps * 32) void fast_short(const TrellisIndexedProjectionJob* jobs, const uint16_t* input,
                                                         uint16_t* output, float limit) {
    const auto& job = jobs[blockIdx.y];
    if (!job.count)
        return;
    const int warp = threadIdx.x / 32, role = Pair ? (warp & 1) : 0, slot = Pair ? warp / 2 : warp;
    constexpr int R = Pair ? Warps / 2 : Warps, Width = Pair ? 2048 : 512;
    const int row = blockIdx.x * R + slot;
    auto m = role ? job.second : job.weight;
    float value[T]{};
    const auto d = __ldg(m.descriptors + row);
#define D(B)                                                                                                           \
    case B - 1:                                                                                                        \
        short_dot<T, B, Width>(m, d, row, input, job.input_offsets, job.count, value);                                 \
        break
    switch ((d >> 32) & 7) {
        D(1);
        D(2);
        D(3);
        D(4);
        D(5);
        D(6);
        D(7);
        D(8);
    }
#undef D
    __shared__ float joined[R][T][2];
#pragma unroll
    for (int t = 0; t < T; ++t) {
#pragma unroll
        for (int step = 16; step; step /= 2)
            value[t] += __shfl_down_sync(0xffffffff, value[t], step);
        if ((threadIdx.x & 31) == 0) {
            if (m.bias)
                value[t] += __ldg(m.bias + row);
            if constexpr (Pair)
                joined[slot][t][role] = __half2float(__float2half_rn(value[t]));
            else if (t < job.count)
                output[job.output_offsets[t] + row] = __half_as_ushort(__float2half_rn(value[t]));
        }
    }
    if constexpr (Pair) {
        __syncthreads();
        if (!role && (threadIdx.x & 31) == 0) {
#pragma unroll
            for (int t = 0; t < T; ++t)
                if (t < job.count) {
                    float g = joined[slot][t][0], u = joined[slot][t][1];
                    if (limit > 0) {
                        g = fminf(g, limit);
                        u = fmaxf(-limit, fminf(u, limit));
                    }
                    output[job.output_offsets[t] + row] = __half_as_ushort(__float2half_rn(u * (g / (1.f + expf(-g)))));
                }
        }
    }
}

template <bool Pair, int T>
void launch_short(const TrellisIndexedProjectionJob* jobs, const uint16_t* input, uint16_t* output, int count,
                  float limit, cudaStream_t stream) {
    constexpr int W = Pair && T <= 2 ? 8 : 4;
    constexpr int R = Pair ? W / 2 : W;
    for (std::int64_t first = 0; first < count; first += 65535) {
        const int size = int(std::min<std::int64_t>(65535, count - first));
        fast_short<Pair, T, W>
            <<<dim3((Pair ? 512 : 2048) / R, size), W * 32, 0, stream>>>(jobs + first, input, output, limit);
    }
    if (cuda::dispatch_trace::enabled())
        cuda::dispatch_trace::record(stream, Pair ? "qwen4_tq_indexed_gate_up" : "qwen4_tq_indexed_short_down",
                                     reinterpret_cast<const void*>(fast_short<Pair, T, W>),
                                     "tile=" + std::to_string(T) + " jobs=" + std::to_string(count) +
                                         " ordered_simt=1");
}
} // namespace
bool tq_indexed_short_cuda(const void* host_jobs, const void* device_jobs, std::uint32_t job_size, const void* input,
                           void* output, int count, int rows, int tile, bool pair, float limit, cudaStream_t stream) {
    if (!host_jobs || !device_jobs || !input || !output || input == output ||
        job_size != sizeof(TrellisIndexedProjectionJob) || count < 1 || rows != (pair ? 512 : 2048) || tile < 1 ||
        tile > 4 || !std::isfinite(limit) || limit < 0 || (reinterpret_cast<std::uintptr_t>(input) & 15))
        return false;
    const auto valid = [&](const TrellisProjectionView& m) {
        const int width = pair ? 2048 : 512;
        return m.words && m.descriptors && m.scales && m.columns && !m.column_offset && m.rows == rows &&
               m.stored_columns == width && m.input_columns == width;
    };
    const auto* jobs = static_cast<const TrellisIndexedProjectionJob*>(host_jobs);
    for (int i = 0; i < count; ++i) {
        const auto& j = jobs[i];
        if (j.count < 0 || j.count > tile)
            return false;
        if (!j.count)
            continue;
        if (!valid(j.weight) || (pair && !valid(j.second)))
            return false;
        for (int t = 0; t < j.count; ++t)
            if (j.input_offsets[t] < 0 || (j.input_offsets[t] & 7) || j.output_offsets[t] < 0)
                return false;
    }
    const auto* device = static_cast<const TrellisIndexedProjectionJob*>(device_jobs);
    const auto* x = static_cast<const uint16_t*>(input);
    auto* y = static_cast<uint16_t*>(output);
#define TILE(T)                                                                                                        \
    case T:                                                                                                            \
        if (pair)                                                                                                      \
            launch_short<true, T>(device, x, y, count, limit, stream);                                                 \
        else                                                                                                           \
            launch_short<false, T>(device, x, y, count, limit, stream);                                                \
        break
    switch (tile) {
        TILE(1);
        TILE(2);
        TILE(3);
        TILE(4);
    }
#undef TILE
    return true;
}
} // namespace tyloi::optimizations::qwen4
