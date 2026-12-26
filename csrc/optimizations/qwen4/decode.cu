#include "dependent.cuh"
#include "geometry.h"
// Qwen4-only singleton column-scaled projection. The procedural book and
// Q8 preparation below retain Core q8_tokens.cuh arithmetic at 9e58a435.
// Static shape/bit dispatch removes dynamic geometry from the dot loop;
// partials are accumulated in the original K-tile order.
#include "plugins/cuda/qwen4/decode.h"
#include "plugins/cuda/trellis.h"
#include "engine/backends/cuda/kernels/projection/tq/compact.cuh"
#include <cuda_fp16.h>
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/kernels/parameter.h"
namespace tyloi::optimizations::qwen4 {
namespace {
inline constexpr float TQ_Q8_BOOK_INVERSE = 0.00676727294921875f;
inline constexpr float TQ_Q8_BOOK_CENTER = -0.0018157958984375f;

template <int Bits, class Consumer>
__device__ __forceinline__ void q8_integer_book(TrellisProjectionView m, uint64_t d, int col, Consumer& consumer) {
    constexpr int V = 16, Step = V * Bits, Align = Step & -Step;
    constexpr int MaxShift = Align < 32 ? 32 - Align : 0;
    constexpr int Words = (MaxShift + (V - 1) * Bits + 16 + 31) / 32;
    constexpr int Normalized = ((V - 1) * Bits + 16 + 31) / 32;
    const int minimum = (15 - (col / 16) % 16) * Step, first = minimum / 32;

    uint32_t chunks[Words], normalized[Normalized];
#pragma unroll
    for (int j = 0; j < Words; ++j) {
        int at = first + j;
        if (at >= 8 * Bits)
            at -= 8 * Bits;
        chunks[j] = tq_ring_word(m.words, d, m.stored_columns, col, Bits, at);
    }
#pragma unroll
    for (int j = 0; j < Normalized; ++j)
        normalized[j] = __funnelshift_r(chunks[j], j + 1 < Words ? chunks[j + 1] : 0, minimum & 31);
#pragma unroll
    for (int j = 0; j < V; j += 2) {
        int centered[2];
#pragma unroll
        for (int pair = 0; pair < 2; ++pair) {
            constexpr uint32_t Multiplier = 0x83dcd12du;
            const int pos = (15 - j - pair) * Bits, index = pos / 32;
            const uint32_t state =
                __funnelshift_r(normalized[index], index + 1 < Normalized ? normalized[index + 1] : 0, pos & 31) &
                65535;
            centered[pair] = int(__dp4a(state * Multiplier, 0x01010101u, 0u)) - 510;
        }
        consumer(j, centered[0], centered[1]);
    }
}
template <int T> struct Q8DotConsumer {
    uint32_t input[T][4];
    int dot[T]{};
    __device__ __forceinline__ void operator()(int j, int qa, int qb) {
        const uint32_t pair = uint32_t(uint16_t(qa)) | (uint32_t(uint16_t(qb)) << 16);
#pragma unroll
        for (int t = 0; t < T; ++t) {
            if (!(j & 2))
                asm("dp2a.lo.s32.s32 %0, %1, %2, %0;" : "+r"(dot[t]) : "r"(pair), "r"(input[t][j / 4]));
            else
                asm("dp2a.hi.s32.s32 %0, %1, %2, %0;" : "+r"(dot[t]) : "r"(pair), "r"(input[t][j / 4]));
        }
    }
};
template <int T, int Bits, bool ColumnScaled = false>
__device__ __forceinline__ void q8_tile_terms(TrellisProjectionView m, uint64_t d, int row, const uint32_t* input,
                                              int col, float (&terms)[T], float& scale) {
    const int tile = col / 512, group = (col % 512) / 16;
    constexpr int tile_groups = 32;
    const auto* block = input + size_t(tile) * 32 * T * 6;
    Q8DotConsumer<T> consumer;
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const auto v = __ldg(reinterpret_cast<const uint4*>(block + (size_t(t) * tile_groups + group) * 4));
        consumer.input[t][0] = v.x;
        consumer.input[t][1] = v.y;
        consumer.input[t][2] = v.z;
        consumer.input[t][3] = v.w;
    }
    q8_integer_book<Bits>(m, d, col, consumer);
    scale = __half2float(__ushort_as_half(uint16_t(d >> 40)));
    if constexpr (!ColumnScaled)
        if (!m.columns) {
            const size_t ng = (size_t(m.stored_columns) + (1 << m.gslog) - 1) >> m.gslog;
            const size_t index = size_t(row) * ng + (col >> m.gslog);
            const uint8_t code = __ldg(static_cast<const uint8_t*>(m.scales) + (index >> 1));
            scale *= __half2float(__ldg(static_cast<const half*>(m.relative) + ((code >> ((index & 1) * 4)) & 15)));
        }
#pragma unroll
    for (int t = 0; t < T; ++t) {
        const auto coefficients =
            __ldg(reinterpret_cast<const float2*>(block + 4 * T * tile_groups) + size_t(t) * tile_groups + group);
        terms[t] = __fmaf_rn(coefficients.x, float(consumer.dot[t]), coefficients.y);
    }
}

template <int DT, bool Parallel>
__global__ void q8_prepare(TrellisProjectionView plain, const TrellisProjectionJob* jobs, const float* x,
                           uint32_t* output, int tokens, int stride, int qcolumns, int groups) {
    cuda::dependent_release();
    cuda::dependent_wait();
    auto m = plain;
    if constexpr (Parallel) {
        if (blockIdx.y < unsigned(groups)) {
            m = jobs[blockIdx.y].weight;
            if (!m.columns)
                return;
        }
    }
    const int lane = threadIdx.x & 31;
    const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t group = index / 16;
    const int element = int(index % 16);
    const int token = int(group / (qcolumns / 16)), col = (group % (qcolumns / 16)) * 16 + element;
    float value = 0.f;
    if (token < tokens && col < m.input_columns) {
        const auto input = x + size_t(token) * stride + (Parallel ? 0 : size_t(blockIdx.y) * m.input_columns) + col;
        value = __ldg(input);
        if (m.columns)
            value *= __half2float(__ldg(static_cast<const half*>(m.scales) + col));
    }
    float peak = fabsf(value);
#pragma unroll
    for (int delta = 8; delta; delta /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, delta, 16));
    const float scale = peak > 0.f ? peak / 127.f : 1.f;
    int q = __float2int_rn(value / scale);
    q = max(-127, min(127, q));
    int sum = q;
#pragma unroll
    for (int delta = 8; delta; delta /= 2)
        sum += __shfl_xor_sync(0xffffffff, sum, delta, 16);
    const uint32_t byte = uint32_t(uint8_t(q));
    const uint32_t packed = byte | (__shfl_down_sync(0xffffffff, byte, 1) << 8) |
                            (__shfl_down_sync(0xffffffff, byte, 2) << 16) |
                            (__shfl_down_sync(0xffffffff, byte, 3) << 24);
    if (token < tokens) {
        const uint64_t slot_words = uint64_t(tokens) * (qcolumns / 16) * 6;
        const int tile = col / 512, local = (col % 512) / 16;
        constexpr int tile_groups = 32;
        const uint64_t base = uint64_t(blockIdx.y) * slot_words + uint64_t(tile) * 32 * tokens * 6;
        const int at = token * tile_groups + local;
        if (!(lane & 3))
            output[base + uint64_t(at) * 4 + element / 4] = packed;
        if (!element) {
            auto* coefficients = reinterpret_cast<float*>(output + base + 4 * tokens * tile_groups + uint64_t(at) * 2);
            coefficients[0] = scale * TQ_Q8_BOOK_INVERSE;
            coefficients[1] = float(sum) * TQ_Q8_BOOK_CENTER * scale;
        }
    }
}
template <int Bits, int Width, int Warps>
__device__ __forceinline__ void static_body(TrellisProjectionView m, uint64_t d, const uint32_t* input, float* output) {
    constexpr int Tiles = Width / 512;
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32, row = blockIdx.x;
    m.input_columns = Width;
    m.stored_columns = Width;
    m.column_offset = 0;
    m.columns = 1;
    const float anchor = __half2float(__ushort_as_half(uint16_t(d >> 40)));
    __shared__ float partial[Tiles][32];
#pragma unroll
    for (int tile = warp; tile < Tiles; tile += Warps) {
        float terms[1], scale;
        q8_tile_terms<1, Bits, true>(m, d, row, input, tile * 512 + lane * 16, terms, scale);
        partial[tile][lane] = terms[0];
    }
    __syncthreads();
    if (warp == 0) {
        float result = 0;
#pragma unroll
        for (int tile = 0; tile < Tiles; ++tile)
            result = __fmaf_rn(anchor, partial[tile][lane], result);
#pragma unroll
        for (int d = 16; d; d >>= 1)
            result += __shfl_down_sync(0xffffffffu, result, d);
        if (!lane) {
            if (m.bias)
                result += __ldg(m.bias + row);
            output[row] = result;
        }
    }
}
template <int Width, int Warps>
__global__ __launch_bounds__(32 * Warps) void static_projection(TrellisProjectionView m, const uint32_t* input,
                                                                float* output) {
    cuda::dependent_release();
    const auto d = __ldg(m.descriptors + blockIdx.x);
    cuda::dependent_wait();
#define S(B)                                                                                                           \
    case B - 1:                                                                                                        \
        static_body<B, Width, Warps>(m, d, input, output);                                                             \
        break
    switch ((d >> 32) & 7) {
        S(1);
        S(2);
        S(3);
        S(4);
        S(5);
        S(6);
        S(7);
        S(8);
    }
#undef S
}

struct WidePlan {
    TrellisProjectionView views[8];
    int offsets[8], ends[8];
    int count;
};
__global__ void wide_prepare(TYLOINFER_CUDA_GRID_CONSTANT const WidePlan plan, const float* x, uint32_t* output) {
    cuda::dependent_release();
    cuda::dependent_wait();
    const auto m = plan.views[blockIdx.y];
    constexpr int tokens = 1, stride = 2048, qcolumns = 2048;
    const int lane = threadIdx.x & 31;
    const uint64_t index = uint64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t group = index / 16;
    const int element = int(index % 16);
    const int token = int(group / (qcolumns / 16)), col = (group % (qcolumns / 16)) * 16 + element;
    float value = 0.f;
    if (token < tokens && col < m.input_columns) {
        const auto input = x + size_t(token) * stride + 0 + col;
        value = __ldg(input);
        if (m.columns)
            value *= __half2float(__ldg(static_cast<const half*>(m.scales) + col));
    }
    float peak = fabsf(value);
#pragma unroll
    for (int delta = 8; delta; delta /= 2)
        peak = fmaxf(peak, __shfl_xor_sync(0xffffffff, peak, delta, 16));
    const float scale = peak > 0.f ? peak / 127.f : 1.f;
    int q = __float2int_rn(value / scale);
    q = max(-127, min(127, q));
    int sum = q;
#pragma unroll
    for (int delta = 8; delta; delta /= 2)
        sum += __shfl_xor_sync(0xffffffff, sum, delta, 16);
    const uint32_t byte = uint32_t(uint8_t(q));
    const uint32_t packed = byte | (__shfl_down_sync(0xffffffff, byte, 1) << 8) |
                            (__shfl_down_sync(0xffffffff, byte, 2) << 16) |
                            (__shfl_down_sync(0xffffffff, byte, 3) << 24);
    if (token < tokens) {
        const uint64_t slot_words = uint64_t(tokens) * (qcolumns / 16) * 6;
        const int tile = col / 512, local = (col % 512) / 16;
        constexpr int tile_groups = 32;
        const uint64_t base = uint64_t(blockIdx.y) * slot_words + uint64_t(tile) * 32 * tokens * 6;
        const int at = token * tile_groups + local;
        if (!(lane & 3))
            output[base + uint64_t(at) * 4 + element / 4] = packed;
        if (!element) {
            auto* coefficients = reinterpret_cast<float*>(output + base + 4 * tokens * tile_groups + uint64_t(at) * 2);
            coefficients[0] = scale * TQ_Q8_BOOK_INVERSE;
            coefficients[1] = float(sum) * TQ_Q8_BOOK_CENTER * scale;
        }
    }
}
template <int Bits, int Width>
__device__ __forceinline__ void static_row_body(TrellisProjectionView m, uint64_t d, const uint32_t* input,
                                                float* output, int row) {
    constexpr int Tiles = Width / 512;
    const int lane = threadIdx.x % 32;
    m.input_columns = Width;
    m.stored_columns = Width;
    m.column_offset = 0;
    m.columns = 1;
    const float anchor = __half2float(__ushort_as_half(uint16_t(d >> 40)));
    float terms[Tiles];
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile) {
        float v[1], scale;
        q8_tile_terms<1, Bits, true>(m, d, row, input, tile * 512 + lane * 16, v, scale);
        terms[tile] = v[0];
    }
    float result = 0;
#pragma unroll
    for (int tile = 0; tile < Tiles; ++tile)
        result = __fmaf_rn(anchor, terms[tile], result);
#pragma unroll
    for (int d = 16; d; d >>= 1)
        result += __shfl_down_sync(0xffffffffu, result, d);
    if (!lane) {
        if (m.bias)
            result += __ldg(m.bias + row);
        output[row] = result;
    }
}
template <int Width>
__global__ __launch_bounds__(128) void row_projection(TrellisProjectionView m, const uint32_t* input, float* output) {
    cuda::dependent_release();
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    const auto d = row < m.rows ? __ldg(m.descriptors + row) : 0;
    cuda::dependent_wait();
    if (row >= m.rows)
        return;
#define R(B)                                                                                                           \
    case B - 1:                                                                                                        \
        static_row_body<B, Width>(m, d, input, output, row);                                                           \
        break
    switch ((d >> 32) & 7) {
        R(1);
        R(2);
        R(3);
        R(4);
        R(5);
        R(6);
        R(7);
        R(8);
    }
#undef R
}
__global__ __launch_bounds__(128) void wide_projection(TYLOINFER_CUDA_GRID_CONSTANT const WidePlan plan,
                                                       const uint32_t* input, float* output) {
    cuda::dependent_release();
    cuda::dependent_wait();
    int index = 0;
    while (index < plan.count && blockIdx.x >= unsigned(plan.ends[index]))
        ++index;
    if (index >= plan.count)
        return;
    const auto m = plan.views[index];
    const int row = (blockIdx.x - (index ? plan.ends[index - 1] : 0)) * 4 + threadIdx.x / 32;
    if (row >= m.rows)
        return;
    const auto d = __ldg(m.descriptors + row);
    const auto* x = input + index * (2048 / 16 * 6);
    auto* y = output + plan.offsets[index];
#define W(B)                                                                                                           \
    case B - 1:                                                                                                        \
        static_row_body<B, 2048>(m, d, x, y, row);                                                                     \
        break
    switch ((d >> 32) & 7) {
        W(1);
        W(2);
        W(3);
        W(4);
        W(5);
        W(6);
        W(7);
        W(8);
    }
#undef W
}

} // namespace
bool tq_decode_f32_cuda(const std::uint32_t* words, const std::uint64_t* descriptors, const void* scales,
                        const float* bias, int rows, int columns, const float* input, std::uint32_t* scratch,
                        float* output, cudaStream_t stream) {
    if (!words || !descriptors || !scales || !input || !scratch || !output || !scratch_words(rows, columns, 1) ||
        input == output)
        return false;
    TrellisProjectionView m{words, descriptors, scales, nullptr, bias, rows, columns, columns, 4, 1};
    launch_dependent(q8_prepare<2, false>, (columns + 255) / 256, 256, 0, stream, m, nullptr, input, scratch, 1,
                     columns, columns, 1);
    const auto* option = tyloi::cuda::env_lookup("TYLOINFER_QWEN4_TQ_DECODE_ROWS");
    if (!option || option[0] != '0') {
        if (columns == 4096)
            launch_dependent(row_projection<4096>, (rows + 3) / 4, 128, 0, stream, m, scratch, output);
        else
            launch_dependent(row_projection<8192>, (rows + 3) / 4, 128, 0, stream, m, scratch, output);
    } else {
        if (columns == 4096)
            launch_dependent(static_projection<4096, 4>, rows, 128, 0, stream, m, scratch, output);
        else
            launch_dependent(static_projection<8192, 8>, rows, 256, 0, stream, m, scratch, output);
    }
    return true;
}
bool tq_wide_cuda(const void* host_views, int count, const float* input, uint32_t* scratch, float* output,
                  cudaStream_t stream) {
    if (!host_views || count < 2 || count > 8 || !input || !scratch || !output || input == output)
        return false;
    WidePlan plan{};
    plan.count = count;
    int rows = 0, blocks = 0;
    const auto* views = static_cast<const TrellisProjectionView*>(host_views);
    for (int i = 0; i < count; ++i) {
        const auto& m = views[i];
        if (!m.words || !m.descriptors || !m.scales || !m.columns || m.column_offset ||
            m.stored_columns != m.input_columns || !scratch_words(m.rows, m.input_columns, count))
            return false;
        plan.views[i] = m;
        plan.offsets[i] = rows;
        rows += m.rows;
        blocks += (m.rows + 3) / 4;
        plan.ends[i] = blocks;
    }
    launch_dependent(wide_prepare, dim3(8, count), 256, 0, stream, plan, input, scratch);
    launch_dependent(wide_projection, blocks, 128, 0, stream, plan, scratch, output);
    return true;
}
} // namespace tyloi::optimizations::qwen4
