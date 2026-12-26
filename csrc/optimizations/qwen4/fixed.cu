#include "dependent.cuh"
// Private Qwen4 static-geometry specialization of the Core TQ dot helpers
// and fixed resident arithmetic at 9e58a435. Core retains ownership, route
// scheduling, ready fences and allocations. FP16 stage boundaries and ordered
// eight-route FP32 reduction are unchanged.
#include "plugins/cuda/qwen4/fixed.h"
#define TRELLIS_FIXED_BOOK 1
#define TRELLIS_NORMALIZED_WINDOW 1
#define TRELLIS_PAIR_BOOK 1
#include "engine/backends/cuda/kernels/projection/tq/decode.cuh"
#include "plugins/cuda/trellis.h"

#include <cuda_bf16.h>
#include <cublas_v2.h>
#include <type_traits>
#include <cmath>
#include <algorithm>

namespace tyloi::optimizations::qwen4 {
namespace {
template <int DT> using Scalar = std::conditional_t<DT == 2, float, uint16_t>;

template <int DT> __device__ __forceinline__ float scalar_float(Scalar<DT> value) {
    if constexpr (DT == 2)
        return value;
    else if constexpr (DT == 1)
        return __bfloat162float(__ushort_as_bfloat16(value));
    else
        return __half2float(__ushort_as_half(value));
}

template <int DT> __device__ __forceinline__ Scalar<DT> scalar_round(float value) {
    if constexpr (DT == 2)
        return value;
    else if constexpr (DT == 1)
        return __bfloat16_as_ushort(__float2bfloat16_rn(value));
    else
        return __half_as_ushort(__float2half_rn(value));
}

template <int DT, int V, bool Columns = false, bool ChunkedActivation = false> struct DotValues {
    const Scalar<DT>* x;
    int logical;
    TqColumnScalePairs<V> columns;
    std::conditional_t<ChunkedActivation, uint4, uint32_t[V / 2]> packed_x;
    float sums[2];

    __device__ __forceinline__ uint32_t activation_pair(int j) {
        if constexpr (!ChunkedActivation)
            return packed_x[j / 2];
        else {
            // Consume one 128-bit group before loading the next group.
            const int first = j & ~7;
            if (first + 8 <= logical && (reinterpret_cast<uintptr_t>(x) & 15) == 0) {
                if (j == first)
                    packed_x = __ldg(reinterpret_cast<const uint4*>(x + first));
                switch ((j & 7) / 2) {
                case 0:
                    return packed_x.x;
                case 1:
                    return packed_x.y;
                case 2:
                    return packed_x.z;
                default:
                    return packed_x.w;
                }
            }
            const uint32_t lo = j < logical ? __ldg(x + j) : 0;
            const uint32_t hi = j + 1 < logical ? __ldg(x + j + 1) : 0;
            return lo | (hi << 16);
        }
    }

    __device__ __forceinline__ void operator()(int j, float a, float b) {
        if constexpr (Columns) {
            const uint32_t packed = columns.pair(j);
            a = __fmul_rn(a, __half2float(__ushort_as_half(uint16_t(packed))));
            b = __fmul_rn(b, __half2float(__ushort_as_half(uint16_t(packed >> 16))));
        }
        if constexpr (DT == 2) {
            if (j < logical)
                sums[j % 2] = __fmaf_rn(a, __ldg(x + j), sums[j % 2]);
            if (j + 1 < logical)
                sums[(j + 1) % 2] = __fmaf_rn(b, __ldg(x + j + 1), sums[(j + 1) % 2]);
        } else {
            const uint32_t packed = activation_pair(j);
            sums[j % 2] = __fmaf_rn(a, scalar_float<DT>(uint16_t(packed)), sums[j % 2]);
            sums[(j + 1) % 2] = __fmaf_rn(b, scalar_float<DT>(uint16_t(packed >> 16)), sums[(j + 1) % 2]);
        }
    }
};

// Retain the FP16 Gaussian book. Apply the shared row/group scale after a
// small FP32 dot, avoiding per-weight FP16 rounding. BF16/FP32 keep the
// reconstruction path below to preserve their existing rounding behavior.
template <int DT, int W, bool C, int Bits, int V>
__device__ __forceinline__ float factored_range(TrellisProjectionView m, uint64_t d, int row, const Scalar<DT>* x,
                                                int begin, int end) {
    const int tid = threadIdx.x % (W * 32);
    constexpr bool chunked_activation = DT == 0 && W == 1 && V == 16;
    using Consumer = DotValues<DT, V, C, chunked_activation>;
    float acc = 0;
    for (int col = begin + tid * V; col < end; col += W * 32 * V) {
        Consumer consumer{};
        consumer.x = x + col;
        consumer.logical = m.input_columns - col;
        if constexpr (DT != 2 && !chunked_activation) {
#pragma unroll
            for (int j = 0; j < V / 2; ++j)
                consumer.packed_x[j] = 0;
            if (col + V <= m.input_columns && (reinterpret_cast<uintptr_t>(x) & (V == 4 ? 7 : 15)) == 0) {
                if constexpr (V == 4) {
                    const uint2 a = __ldg(reinterpret_cast<const uint2*>(x + col));
                    consumer.packed_x[0] = a.x;
                    consumer.packed_x[1] = a.y;
                }
#pragma unroll
                for (int j = 0; j < V / 8; ++j) {
                    const uint4 a = __ldg(reinterpret_cast<const uint4*>(x + col + 8 * j));
                    consumer.packed_x[4 * j] = a.x;
                    consumer.packed_x[4 * j + 1] = a.y;
                    consumer.packed_x[4 * j + 2] = a.z;
                    consumer.packed_x[4 * j + 3] = a.w;
                }
            } else {
#pragma unroll
                for (int j = 0; j < V; ++j)
                    if (col + j < m.input_columns)
                        consumer.packed_x[j / 2] |= uint32_t(__ldg(x + col + j)) << ((j & 1) * 16);
            }
        }

        if constexpr (C)
            consumer.columns.source = static_cast<const half*>(m.scales) + col;
        visit_values<V, true, C, Bits, Consumer, true>(m.words, d, m.scales, static_cast<const half*>(m.relative),
                                                       nullptr, nullptr, row, col, m.stored_columns, m.gslog, consumer);
        const float partial = consumer.sums[0] + consumer.sums[1];
        float scale = 1.f;
        if constexpr (!C) {
            const int group = row * ((m.stored_columns + (1 << m.gslog) - 1) >> m.gslog) + (col >> m.gslog);
            const uint8_t selector = __ldg(static_cast<const uint8_t*>(m.scales) + (group >> 1));
            scale = __half2float(__ldg(static_cast<const half*>(m.relative) + ((selector >> ((group & 1) * 4)) & 15)));
        }
        acc = __fmaf_rn(scale, partial, acc);
    }
    return __fmul_rn(__half2float(__ushort_as_half(uint16_t(d >> 40))), acc);
}

template <int DT, int W, bool C, int Bits, int V>
__device__ __forceinline__ float projection_range(TrellisProjectionView m, uint64_t d, int row, const Scalar<DT>* x,
                                                  int begin, int end) {
    if constexpr (DT == 0)
        return factored_range<DT, W, C, Bits, V>(m, d, row, x, begin, end);
    const int tid = threadIdx.x % (W * 32);
    DotValues<DT, V> consumer{};
    for (int col = begin + tid * V; col < end; col += W * 32 * V) {
        consumer.x = x + col;
        consumer.logical = m.input_columns - col;
        if constexpr (DT != 2) {
#pragma unroll
            for (int j = 0; j < V / 2; ++j)
                consumer.packed_x[j] = 0;
            if (col + V <= m.input_columns && (reinterpret_cast<uintptr_t>(x) & (V == 4 ? 7 : 15)) == 0) {
                if constexpr (V == 4) {
                    const uint2 a = __ldg(reinterpret_cast<const uint2*>(x + col));
                    consumer.packed_x[0] = a.x;
                    consumer.packed_x[1] = a.y;
                }
#pragma unroll
                for (int j = 0; j < V / 8; ++j) {
                    const uint4 a = __ldg(reinterpret_cast<const uint4*>(x + col + 8 * j));
                    consumer.packed_x[4 * j] = a.x;
                    consumer.packed_x[4 * j + 1] = a.y;
                    consumer.packed_x[4 * j + 2] = a.z;
                    consumer.packed_x[4 * j + 3] = a.w;
                }
            } else {
#pragma unroll
                for (int j = 0; j < V; ++j)
                    if (col + j < m.input_columns)
                        consumer.packed_x[j / 2] |= uint32_t(__ldg(x + col + j)) << ((j & 1) * 16);
            }
        }
        visit_values<V, true, C, Bits>(m.words, d, m.scales, static_cast<const half*>(m.relative), nullptr, nullptr,
                                       row, col, m.stored_columns, m.gslog, consumer);
    }
    return consumer.sums[0] + consumer.sums[1];
}

template <int DT, int W, bool C, bool Tail>
__device__ __forceinline__ float width_dispatch(TrellisProjectionView m, int row, const Scalar<DT>* x) {
    const uint64_t d = __ldg(m.descriptors + row);
    constexpr int TILE = W * 32 * 16;
    const int tail = Tail ? m.input_columns % TILE : 0;
    const bool compact = Tail && tail > 0 && tail <= W * 32 * 4;
    const int prefix = compact ? m.input_columns - tail : m.input_columns;
    float value = 0;
// Keep the row precision for the compact tail as well as the full vectors.
// Both partial dots and their final addition retain the same FP32 order.
#define GB(K)                                                                                                          \
    case K - 1:                                                                                                        \
        value = projection_range<DT, W, C, K, 16>(m, d, row, x, 0, prefix);                                            \
        if constexpr (Tail) {                                                                                          \
            if (compact)                                                                                               \
                value += projection_range<DT, W, C, K, 4>(m, d, row, x, prefix, m.input_columns);                      \
        }                                                                                                              \
        break
    switch ((d >> 32) & 7) {
        GB(1);
        GB(2);
        GB(3);
        GB(4);
        GB(5);
        GB(6);
        GB(7);
        GB(8);
    }
#undef GB
    return value;
}

template <int DT, int W, bool Tail>
__device__ __forceinline__ float matrix_dot(TrellisProjectionView m, int row, const Scalar<DT>* x) {
    if (m.columns)
        return width_dispatch<DT, W, true, Tail>(m, row, x);
    return width_dispatch<DT, W, false, Tail>(m, row, x);
}

// Decode one compressed row and reuse each Gaussian pair across a token tile.
template <int T, int V, bool Columns> struct MultiDotConsumer {
    uint32_t packed[T][V / 2];
    float sum[T][2];
    TqColumnScalePairs<V> scales;
    __device__ __forceinline__ void operator()(int j, float a, float b) {
        if constexpr (Columns) {
            const uint32_t value = scales.pair(j);
            a = __fmul_rn(a, __half2float(__ushort_as_half(value)));
            b = __fmul_rn(b, __half2float(__ushort_as_half(value >> 16)));
        }
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const uint32_t value = packed[t][j / 2];
            sum[t][0] = __fmaf_rn(a, __half2float(__ushort_as_half(value)), sum[t][0]);
            sum[t][1] = __fmaf_rn(b, __half2float(__ushort_as_half(value >> 16)), sum[t][1]);
        }
    }
};

template <int T, int Bits, bool Columns, bool Indexed = false, int V = 16>
__device__ __forceinline__ void multi_row(TrellisProjectionView m, int row, const uint16_t* x, int first, int tokens,
                                          int xs, float (&value)[T], const int64_t* offsets = nullptr) {
    const uint64_t d = __ldg(m.descriptors + row);
    const int lane = threadIdx.x & 31;
#pragma unroll
    for (int t = 0; t < T; ++t)
        value[t] = 0;
    for (int col = lane * V; col < m.input_columns; col += 32 * V) {
        MultiDotConsumer<T, V, Columns> consumer{};
        if constexpr (Columns)
            consumer.scales.source = static_cast<const half*>(m.scales) + col;
#pragma unroll
        for (int t = 0; t < T; ++t) {
            const auto* source = x + (Indexed ? offsets[t] : std::size_t(first + t) * xs) + col;
            if (first + t < tokens && col + V <= m.input_columns &&
                (reinterpret_cast<uintptr_t>(source) & (V == 4 ? 7 : 15)) == 0) {
                if constexpr (V == 4) {
                    const uint2 a = __ldg(reinterpret_cast<const uint2*>(source));
                    consumer.packed[t][0] = a.x;
                    consumer.packed[t][1] = a.y;
                } else {
                    const uint4 a = __ldg(reinterpret_cast<const uint4*>(source));
                    consumer.packed[t][0] = a.x;
                    consumer.packed[t][1] = a.y;
                    consumer.packed[t][2] = a.z;
                    consumer.packed[t][3] = a.w;
                    if constexpr (V == 16) {
                        const uint4 b = __ldg(reinterpret_cast<const uint4*>(source + 8));
                        consumer.packed[t][4] = b.x;
                        consumer.packed[t][5] = b.y;
                        consumer.packed[t][6] = b.z;
                        consumer.packed[t][7] = b.w;
                    }
                }
            } else {
#pragma unroll
                for (int j = 0; j < V; ++j)
                    if (first + t < tokens && col + j < m.input_columns)
                        consumer.packed[t][j / 2] |= uint32_t(__ldg(source + j)) << ((j & 1) * 16);
            }
        }
        visit_values<V, true, Columns, Bits, MultiDotConsumer<T, V, Columns>, true>(
            m.words, d, m.scales, static_cast<const half*>(m.relative), nullptr, nullptr, row, col, m.stored_columns,
            m.gslog, consumer);
        float scale = 1;
        if constexpr (!Columns) {
            const int group = row * ((m.stored_columns + (1 << m.gslog) - 1) >> m.gslog) + (col >> m.gslog);
            const uint8_t selector = __ldg(static_cast<const uint8_t*>(m.scales) + (group >> 1));
            scale = __half2float(__ldg(static_cast<const half*>(m.relative) + ((selector >> ((group & 1) * 4)) & 15)));
        }
#pragma unroll
        for (int t = 0; t < T; ++t)
            value[t] = __fmaf_rn(scale, consumer.sum[t][0] + consumer.sum[t][1], value[t]);
    }
    const float anchor = __half2float(__ushort_as_half(uint16_t(d >> 40)));
#pragma unroll
    for (int t = 0; t < T; ++t)
        value[t] = __fmul_rn(anchor, value[t]);
}

template <int T, bool Columns, bool Indexed = false, int V = 16>
__device__ __forceinline__ void multi_dispatch(TrellisProjectionView m, int row, const uint16_t* x, int first,
                                               int tokens, int xs, float (&value)[T],
                                               const int64_t* offsets = nullptr) {
    const uint64_t d = __ldg(m.descriptors + row);
#define MC(K)                                                                                                          \
    case K - 1:                                                                                                        \
        multi_row<T, K, Columns, Indexed, V>(m, row, x, first, tokens, xs, value, offsets);                            \
        return
    switch ((d >> 32) & 7) {
        MC(1);
        MC(2);
        MC(3);
        MC(4);
        MC(5);
        MC(6);
        MC(7);
        MC(8);
    }
#undef MC
}

// Qwen4-only Gate/Up: the caller admits aligned, full 2048-column FP16 inputs.
// Every FP32 term, K512 subtotal, anchor, and final rounding is unchanged.
template <bool Eager> struct StaticGuConsumer {
    const uint16_t* x;
    std::conditional_t<Eager, uint32_t[8], uint4> packed;
    TqColumnScalePairs<16> scales;
    float sums[2]{};
    __device__ __forceinline__ void load() {
        if constexpr (Eager) {
            const auto lo = __ldg(reinterpret_cast<const uint4*>(x));
            const auto hi = __ldg(reinterpret_cast<const uint4*>(x + 8));
            packed[0] = lo.x;
            packed[1] = lo.y;
            packed[2] = lo.z;
            packed[3] = lo.w;
            packed[4] = hi.x;
            packed[5] = hi.y;
            packed[6] = hi.z;
            packed[7] = hi.w;
        }
    }
    __device__ __forceinline__ void operator()(int j, float a, float b) {
        uint32_t activation = 0;
        if constexpr (Eager)
            activation = packed[j / 2];
        else {
            if (!(j & 7))
                packed = __ldg(reinterpret_cast<const uint4*>(x + j));
            switch ((j & 7) / 2) {
            case 0:
                activation = packed.x;
                break;
            case 1:
                activation = packed.y;
                break;
            case 2:
                activation = packed.z;
                break;
            default:
                activation = packed.w;
            }
        }
        const uint32_t scale = scales.pair(j);
        a = __fmul_rn(a, __half2float(__ushort_as_half(uint16_t(scale))));
        b = __fmul_rn(b, __half2float(__ushort_as_half(uint16_t(scale >> 16))));
        sums[0] = __fmaf_rn(a, __half2float(__ushort_as_half(uint16_t(activation))), sums[0]);
        sums[1] = __fmaf_rn(b, __half2float(__ushort_as_half(uint16_t(activation >> 16))), sums[1]);
    }
};
template <int Bits>
__device__ __forceinline__ float static_gu_dot(TrellisProjectionView m, uint64_t d, int row, const uint16_t* input) {
    float value = 0;
#pragma unroll 1
    for (int tile = 0; tile < 4; ++tile) {
        const int col = tile * 512 + (threadIdx.x & 31) * 16;
        using Consumer = StaticGuConsumer<true>;
        Consumer consumer{};
        consumer.x = input + col;
        consumer.scales.source = static_cast<const half*>(m.scales) + col;
        consumer.load();
        visit_values<16, true, true, Bits, Consumer, true>(m.words, d, m.scales, static_cast<const half*>(m.relative),
                                                           nullptr, nullptr, row, col, 2048, m.gslog, consumer);
        value = __fmaf_rn(1.f, consumer.sums[0] + consumer.sums[1], value);
    }
    return __fmul_rn(__half2float(__ushort_as_half(uint16_t(d >> 40))), value);
}
__device__ __forceinline__ float static_gu_dispatch(TrellisProjectionView m, int row, const uint16_t* input) {
    const auto d = __ldg(m.descriptors + row);
#define SG(B)                                                                                                          \
    case B - 1:                                                                                                        \
        return static_gu_dot<B>(m, d, row, input)
    switch ((d >> 32) & 7) {
        SG(1);
        SG(2);
        SG(3);
        SG(4);
        SG(5);
        SG(6);
        SG(7);
        SG(8);
    }
#undef SG
    return 0;
}

__device__ __noinline__ float dynamic_gu_dot(TrellisProjectionView m, int row, const uint16_t* input) {
    float value[1]{};
    if (m.columns)
        multi_dispatch<1, true>(m, row, input, 0, 1, 0, value);
    else
        multi_dispatch<1, false>(m, row, input, 0, 1, 0, value);
    return value[0];
}
__device__ __noinline__ float dynamic_down_dot(TrellisProjectionView m, int row, const uint16_t* input) {
    return matrix_dot<0, 1, true>(m, row, input);
}

// Only fixed pinned image tables use this path. Dynamic admission keeps its
// snapshot/publication fence and speculative windows keep indexed plans.
__device__ __forceinline__ bool qwen4_fixed_view_present(TrellisProjectionView m) {
    return m.words && m.descriptors && m.scales && m.relative && m.rows > 0 && m.input_columns > 0;
}
template <class Id>
__device__ __forceinline__ bool qwen4_fixed_route(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                                  const TrellisProjectionView* down, const Id* ids, int experts,
                                                  int64_t& expert) {
    expert = ids[blockIdx.y];
    return expert >= 0 && expert < experts && qwen4_fixed_view_present(gate[expert]) &&
           qwen4_fixed_view_present(up[expert]) && qwen4_fixed_view_present(down[expert]);
}

template <class Id>
// Bound register allocation for twelve resident blocks on SM120.
// The two-row ownership, FP32 order and FP16 stage boundaries are unchanged.
__global__ __launch_bounds__(128, 12) void qwen4_fixed_resident_gu(const TrellisProjectionView* gate,
                                                                   const TrellisProjectionView* up,
                                                                   const TrellisProjectionView* down, const Id* ids,
                                                                   const uint16_t* input, uint16_t* output, int rows,
                                                                   int experts, float limit) {
    cuda::dependent_release();
    cuda::dependent_wait();
    const int warp = threadIdx.x / 32, role = warp & 1, slot = warp / 2, row = blockIdx.x * 2 + slot,
              lane = threadIdx.x & 31;
    int64_t expert = 0;
    if (!qwen4_fixed_route(gate, up, down, ids, experts, expert)) {
        if (!role && !lane && row < rows)
            output[size_t(blockIdx.y) * rows + row] = 0;
        return;
    }
    const auto m = role ? up[expert] : gate[expert];
    float value[1]{};
    if (row < m.rows && row < rows) {
        if (m.columns && m.rows == 512 && m.stored_columns == 2048 && m.input_columns == 2048 && m.column_offset == 0 &&
            reinterpret_cast<uintptr_t>(input) % 16 == 0) {
            auto fixed = m;
            fixed.rows = 512;
            fixed.stored_columns = 2048;
            fixed.input_columns = 2048;
            fixed.column_offset = 0;
            value[0] = static_gu_dispatch(fixed, row, input);
        } else {
            value[0] = dynamic_gu_dot(m, row, input);
        }
    }
#pragma unroll
    for (int step = 16; step; step /= 2)
        value[0] += __shfl_down_sync(0xffffffff, value[0], step);
    __shared__ float joined[2][2];
    if (!lane) {
        if (row < m.rows && m.bias)
            value[0] += __ldg(m.bias + row);
        joined[slot][role] = __half2float(__float2half_rn(value[0]));
    }
    __syncthreads();
    if (!role && !lane && row < rows) {
        float g = joined[slot][0], u = joined[slot][1];
        if (limit > 0) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(u, limit));
        }
        output[size_t(blockIdx.y) * rows + row] = __half_as_ushort(__float2half_rn(u * (g / (1.f + expf(-g)))));
    }
}

template <class Id>
__global__ __launch_bounds__(256) void qwen4_fixed_resident_down_reduce(
    const TrellisProjectionView* gate, const TrellisProjectionView* up, const TrellisProjectionView* down,
    const Id* ids, const uint16_t* hidden, const float* weights, uint16_t* output, int width, int experts) {
    cuda::dependent_release();
    cuda::dependent_wait();
    const int row = blockIdx.x, route = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int64_t expert = ids[route];
    const bool valid = expert >= 0 && expert < experts && qwen4_fixed_view_present(gate[expert]) &&
                       qwen4_fixed_view_present(up[expert]) && qwen4_fixed_view_present(down[expert]);
    float value = 0.f;
    if (valid) {
        const auto m = down[expert];
        if (row < m.rows) {
            if (m.columns && m.rows == 2048 && m.stored_columns == 512 && m.input_columns == 512 &&
                m.column_offset == 0) {
                auto fixed = m;
                fixed.rows = 2048;
                fixed.stored_columns = 512;
                fixed.input_columns = 512;
                fixed.column_offset = 0;
                value = width_dispatch<0, 1, true, true>(fixed, row, hidden + size_t(route) * width);
            } else
                value = dynamic_down_dot(m, row, hidden + size_t(route) * width);
        }
    }
#pragma unroll
    for (int step = 16; step; step /= 2)
        value += __shfl_down_sync(0xffffffff, value, step);
    __shared__ float pairs[8];
    if (!lane) {
        if (valid && row < down[expert].rows && down[expert].bias)
            value += __ldg(down[expert].bias + row);
        pairs[route] = __half2float(__float2half_rn(value));
    }
    __syncthreads();
    if (!threadIdx.x) {
        float sum = 0.f;
#pragma unroll
        for (int r = 0; r < 8; ++r)
            sum = __fadd_rn(sum, __fmul_rn(__ldg(weights + r), pairs[r]));
        output[row] = __half_as_ushort(__float2half_rn(sum));
    }
}

} // namespace
bool tq_fixed_cuda(const void* gate, const void* up, const void* down, const void* ids, int id_bytes, const void* input,
                   const float* weights, void* hidden, void* output, int experts, float limit, cudaStream_t stream) {
    if (!gate || !up || !down || !ids || !input || !weights || !hidden || !output || (id_bytes != 4 && id_bytes != 8) ||
        experts < 1 || !std::isfinite(limit) || limit < 0)
        return false;
    const auto launch = [&]<class Id>() {
        const auto* g = static_cast<const TrellisProjectionView*>(gate);
        const auto* u = static_cast<const TrellisProjectionView*>(up);
        const auto* d = static_cast<const TrellisProjectionView*>(down);
        launch_dependent(qwen4_fixed_resident_gu<Id>, dim3(256, 8), 128, 0, stream, g, u, d,
                         static_cast<const Id*>(ids), static_cast<const uint16_t*>(input),
                         static_cast<uint16_t*>(hidden), 512, experts, limit);
        launch_dependent(qwen4_fixed_resident_down_reduce<Id>, 2048, 256, 0, stream, g, u, d,
                         static_cast<const Id*>(ids), static_cast<const uint16_t*>(hidden), weights,
                         static_cast<uint16_t*>(output), 512, experts);
    };
    if (id_bytes == 4)
        launch.template operator()<int32_t>();
    else
        launch.template operator()<int64_t>();
    return true;
}
} // namespace tyloi::optimizations::qwen4
