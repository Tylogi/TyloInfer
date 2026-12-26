#include "dependent.cuh"
// Qwen4 exact arithmetic: unchanged BF16/F16 rounding and reduction order.
#include "plugins/cuda/qwen4/tail.h"
#include "engine/backends/cuda/kernels/ffn/residual/bf16_activation.cuh"
#include <cuda_bf16.h>
namespace tyloi::optimizations::qwen4 {
namespace {
template <int Replicas, bool Vector, int Threads, bool Pairs, bool Double, bool HalfGate = false, bool Multiply = false>
__global__ void gate_replicated(const __half* input, const __nv_bfloat16* weight, __nv_bfloat16* dot,
                                std::conditional_t<HalfGate, __half, __nv_bfloat16>* gate, int64_t width,
                                const __half* expert = nullptr, int64_t output_width = 0) {
    cuda::dependent_release();
    cuda::dependent_wait();
    static_assert(!Multiply || HalfGate);
    using Acc = std::conditional_t<Double, double, float>;
    __shared__ Acc partial[Threads / 32];
    __shared__ __half scale;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const auto* x = input + 0;
    Acc sum = 0;
    if constexpr (Pairs) {
        for (int64_t i = threadIdx.x * 2; i < width; i += Threads * 2) {
            const float a = __bfloat162float(__float2bfloat16_rn(__half2float(x[i])));
            if constexpr (Double)
                sum += Acc(a) * Acc(__bfloat162float(weight[i]));
            else
                sum = __fmaf_rn(__bfloat162float(weight[i]), a, sum);
            if (i + 1 < width) {
                const float b = __bfloat162float(__float2bfloat16_rn(__half2float(x[i + 1])));
                if constexpr (Double)
                    sum += Acc(b) * Acc(__bfloat162float(weight[i + 1]));
                else
                    sum = __fmaf_rn(__bfloat162float(weight[i + 1]), b, sum);
            }
        }
    } else {
        for (int64_t i = threadIdx.x; i < width; i += Threads) {
            const float a = __bfloat162float(__float2bfloat16_rn(__half2float(x[i])));
            if constexpr (Double)
                sum += Acc(a) * Acc(__bfloat162float(weight[i]));
            else
                sum = __fmaf_rn(__bfloat162float(weight[i]), a, sum);
        }
    }
#pragma unroll
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0)
        partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < Threads / 32 ? partial[lane] : Acc(0);
#pragma unroll
        for (int offset = 16; offset; offset /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        if (lane == 0) {
            const auto rounded = __float2bfloat16_rn(float(sum));
            if (dot)
                dot[0] = rounded;
            if constexpr (HalfGate) {
                // dense_projection returns the BF16 dot through FP16 before
                // sigmoid. Preserve that boundary and its FP16 result.
                const float projected = __half2float(__float2half_rn(__bfloat162float(rounded)));
                const auto sigmoid = __float2half_rn(1.f / (1.f + expf(-projected)));
                if constexpr (Multiply)
                    scale = sigmoid;
                else
                    gate[0] = sigmoid;
            } else
                gate[0] = __float2bfloat16_rn(1.f / (1.f + expf(-__bfloat162float(rounded))));
        }
    }
    if constexpr (Multiply) {
        __syncthreads();
        for (int64_t i = (blockIdx.x * Threads + threadIdx.x) * 2; i < output_width; i += Replicas * Threads * 2)
            reinterpret_cast<__half2*>(gate)[i / 2] =
                __hmul2(__half2half2(scale), reinterpret_cast<const __half2*>(expert)[i / 2]);
    }
}
template <int Factor, bool Cached>
__global__ __launch_bounds__(128) void down_static(const float* __restrict__ input, const uint16_t* __restrict__ weight,
                                                   float* __restrict__ output, const uint16_t* __restrict__ injection,
                                                   float* __restrict__ gates) {
    cuda::dependent_release();
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32, row = blockIdx.x;
    const auto* matrix = (row < 256 ? weight + size_t(row) * 8192 : injection + size_t(row - 256) * 8192);
    const uint2 first_weight = Cached ? __ldg(reinterpret_cast<const uint2*>(matrix + tid * 4))
                                      : *reinterpret_cast<const uint2*>(matrix + tid * 4);
    cuda::dependent_wait();
    float sum = 0;
#pragma unroll(Factor)
    for (int k = 0; k < 16; ++k) {
        const int c = tid * 4 + k * 512;
        const uint2 w = k == 0 ? first_weight
                               : (Cached ? __ldg(reinterpret_cast<const uint2*>(matrix + c))
                                         : *reinterpret_cast<const uint2*>(matrix + c));
        const float4 x =
            Cached ? __ldg(reinterpret_cast<const float4*>(input + c)) : *reinterpret_cast<const float4*>(input + c);
        sum = tyloi::cuda::detail::gr_dense_dot4(
            sum,
            make_float4(__uint_as_float(w.x << 16), __uint_as_float(w.x & 0xffff0000u), __uint_as_float(w.y << 16),
                        __uint_as_float(w.y & 0xffff0000u)),
            x);
    }
#pragma unroll
    for (int d = 16; d; d >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, d);
    __shared__ float partial[4];
    if (!lane)
        partial[warp] = sum;
    __syncthreads();
    if (!tid) {
        sum = (partial[0] + partial[2]) + (partial[1] + partial[3]);
        (row < 256 ? output : gates)[row < 256 ? row : row - 256] =
            tyloi::cuda::detail::gr_activate(sum, 4, row >= 256);
    }
}

template <int Rows, class Normalized, int Warps>
__global__ void __launch_bounds__(32 * Warps)
    gr_up_static(const float* input, const Normalized* normalized, const uint16_t* weight, float* output, int rank,
                 int hidden, int streams) {
    cuda::dependent_release();
    cuda::dependent_wait();
    rank = 256;
    hidden = 2048;
    streams = 4;
    // One warp owns a coordinate, with four 8-lane groups evaluating four
    // streams concurrently. Eight BF16 values per lane give contiguous 128B
    // transactions within each group; every loaded weight serves all tokens.
    const int column = blockIdx.x * Warps + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (column >= hidden)
        return;
    const int group = lane / 8, part = lane % 8;
    float result[Rows]{};
    for (int base = 0; base < streams; base += 4) {
        const int stream = base + group;
        const int row = stream * hidden + column;
        float sums[Rows]{};
        if (stream < streams) {
            if (rank % 8 == 0 && reinterpret_cast<std::uintptr_t>(input) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(weight) % 16 == 0)
#pragma unroll
                for (int begin = part * 8; begin < rank; begin += 64) {
                    const uint4 packed = *reinterpret_cast<const uint4*>(weight + size_t(row) * rank + begin);
                    const float4 w0 =
                        make_float4(__uint_as_float(packed.x << 16), __uint_as_float(packed.x & 0xffff0000u),
                                    __uint_as_float(packed.y << 16), __uint_as_float(packed.y & 0xffff0000u));
                    const float4 w1 =
                        make_float4(__uint_as_float(packed.z << 16), __uint_as_float(packed.z & 0xffff0000u),
                                    __uint_as_float(packed.w << 16), __uint_as_float(packed.w & 0xffff0000u));
#pragma unroll
                    for (int m = 0; m < Rows; ++m) {
                        sums[m] = tyloi::cuda::detail::gr_dense_dot4(
                            sums[m], w0, tyloi::cuda::detail::gr_dense_input4(input + size_t(m) * rank + begin));
                        sums[m] = tyloi::cuda::detail::gr_dense_dot4(
                            sums[m], w1, tyloi::cuda::detail::gr_dense_input4(input + size_t(m) * rank + begin + 4));
                    }
                }
            else
                for (int k = part; k < rank; k += 8) {
                    const float w = __uint_as_float(uint32_t(weight[size_t(row) * rank + k]) << 16);
#pragma unroll
                    for (int m = 0; m < Rows; ++m)
                        sums[m] = fmaf(w, input[size_t(m) * rank + k], sums[m]);
                }
        }
#pragma unroll
        for (int m = 0; m < Rows; ++m) {
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1)
                sums[m] += __shfl_down_sync(0xffffffffu, sums[m], offset, 8);
            float product = 0;
            if (part == 0 && stream < streams)
                product =
                    __fmul_rn(1.f / (1.f + expf(-sums[m])), float(normalized[size_t(m) * hidden * streams + row]));
// Every lane participates in each shuffle, including inactive
// stream groups. Add in stream order as the ordinary mix does.
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float value = __shfl_sync(0xffffffffu, product, s * 8);
                if (lane == 0 && base + s < streams)
                    result[m] = __fadd_rn(result[m], value);
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < Rows; ++m)
            output[size_t(m) * hidden + column] = result[m] / float(streams);
    }
}

} // namespace
bool tq_gr_down_cuda(const float* input, const void* down, const void* injection, float* output, float* gates,
                     cudaStream_t stream) {
    if (!input || !down || !injection || !output || !gates || reinterpret_cast<uintptr_t>(input) % 16 ||
        (reinterpret_cast<uintptr_t>(down) | reinterpret_cast<uintptr_t>(injection)) % 8)
        return false;
    launch_dependent(down_static<16, false>, 260, 128, 0, stream, input, static_cast<const uint16_t*>(down), output,
                     static_cast<const uint16_t*>(injection), gates);
    return true;
}
bool tq_shared_gate_cuda(const void* input, const void* weight, const void* expert, void* output, cudaStream_t stream) {
    if (!input || !weight || !expert || !output)
        return false;
    if ((reinterpret_cast<uintptr_t>(expert) | reinterpret_cast<uintptr_t>(output)) % 4)
        return false;
    launch_dependent(gate_replicated<8, true, 128, true, false, true, true>, 8, 128, 0, stream,
                     static_cast<const __half*>(input), static_cast<const __nv_bfloat16*>(weight), nullptr,
                     static_cast<__half*>(output), 2048, static_cast<const __half*>(expert), 2048);
    return true;
}
bool tq_gr_up_cuda(const float* input, const float* normalized, const void* weight, float* output,
                   cudaStream_t stream) {
    if (!input || !normalized || !weight || !output)
        return false;
    launch_dependent(gr_up_static<1, float, 16>, 128, 512, 0, stream, input, normalized,
                     static_cast<const uint16_t*>(weight), output, 256, 2048, 4);
    return true;
}
} // namespace tyloi::optimizations::qwen4
