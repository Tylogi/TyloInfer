#pragma once
// Included inside gguf.cu's private namespace, after the row-dot helpers.
// Small by-value packets avoid allocating/copying device pointer tables.
// Arbitrarily large groups are split into packets at submission time.
constexpr int DenseGroupCapacity = 8;
struct DenseGroupEntry {
    DenseProjection projection;
    unsigned begin = 0, end = 0;
    int warps = 1;
    bool position_major = false, cooperative = false, whole_group = false;
};
struct DenseGroupPacket {
    DenseGroupEntry entries[DenseGroupCapacity];
    int count = 0;
};

template <int Format>
__device__ __forceinline__ void project_dense_group_single_entry(const DenseGroupEntry& entry, int columns,
                                                                 const block_q8_1* input, void* output,
                                                                 bool half_output, unsigned tile, float* scratch) {
    const auto& p = entry.projection;
    if constexpr (Format == GGML_TYPE_Q5_K)
        if (entry.warps == 2) {
            project_dense_reused_q8_body<Format, 2, 2>(static_cast<const uint8_t*>(p.packed), p.stride, int(p.rows),
                                                       columns, input, output, half_output, tile, scratch);
            return;
        }
    if constexpr (dense_m1_row_reuse<Format> && Format != GGML_TYPE_IQ1_S && Format != GGML_TYPE_IQ1_M)
        if (entry.warps == 3) {
            project_dense_reused_q8_body<Format, 2, 3>(static_cast<const uint8_t*>(p.packed), p.stride, int(p.rows),
                                                       columns, input, output, half_output, tile, scratch);
            return;
        }
    if constexpr (dense_m1_row_reuse<Format>)
        if (entry.warps == 4) {
            project_dense_reused_q8_body<Format, 2, 4>(static_cast<const uint8_t*>(p.packed), p.stride, int(p.rows),
                                                       columns, input, output, half_output, tile, scratch);
            return;
        }
    project_dense_single_q8_body<Format>(static_cast<const uint8_t*>(p.packed), p.stride, int(p.rows), columns, input,
                                         output, half_output, tile, scratch);
}

// M=1 keeps its row-reuse tile separate from multi-token projection state.
// IQ1 uses only sixteen shared floats to join its two K partitions.
// Bound register growth from inactive format cases in this mixed kernel.
// This is a compiler resource target, independent of device and matrix shape.
__global__ void __launch_bounds__(128, 8)
    project_dense_group_single(DenseGroupPacket packet, int columns, const block_q8_1* input, bool half_output) {
    __shared__ float scratch[16];
    int index = 0;
    while (index + 1 < packet.count && blockIdx.x >= packet.entries[index].end)
        ++index;
    const auto& entry = packet.entries[index];
    const auto& p = entry.projection;
    const auto tile = blockIdx.x - entry.begin;
    switch (p.type) {
#define TYLOINFER_GGUF_SINGLE(name)                                                                                    \
    case GGML_TYPE_##name:                                                                                             \
        project_dense_single_q8_body<GGML_TYPE_##name>(static_cast<const uint8_t*>(p.packed), p.stride, int(p.rows),   \
                                                       columns, input, p.output, half_output, tile, scratch);          \
        break;
        TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_SINGLE)
#undef TYLOINFER_GGUF_SINGLE
    default:
        break;
    }
}

// Homogeneous Q8 groups avoid the register budget and instruction footprint
// of inactive mixed-format cases. Each row retains the original Q8 fragments,
// FP32 accumulation order and output conversion.
template <int Rows = 2>
__global__ void __launch_bounds__(128)
    project_dense_group_q8_single(DenseGroupPacket packet, int columns, const block_q8_1* input, bool half_output) {
    int index = 0;
    while (index + 1 < packet.count && blockIdx.x >= packet.entries[index].end)
        ++index;
    const auto& entry = packet.entries[index];
    const auto& p = entry.projection;
    project_dense_reused_q8_body<GGML_TYPE_Q8_0, Rows>(static_cast<const uint8_t*>(p.packed), p.stride, int(p.rows),
                                                       columns, input, p.output, half_output, blockIdx.x - entry.begin);
}

// Two rows per warp increase the number of independent memory readers.
// Prefetch four immutable fragments while retaining the Q8 addition tree.
__global__ void __launch_bounds__(128)
    project_dense_group_q8_prefetched(DenseGroupPacket packet, const block_q8_1* input) {
    constexpr int Prefetch = 4, Rows = 2;
    tyloi::cuda::dependent_release();
    int index = 0;
    while (index + 1 < packet.count && blockIdx.x >= packet.entries[index].end)
        ++index;
    const auto& e = packet.entries[index];
    const auto& p = e.projection;
    using F = PreparedDot<GGML_TYPE_Q8_0>;
    const int lane = threadIdx.x, row0 = ((blockIdx.x - e.begin) * 4 + threadIdx.y) * Rows;
    typename F::Weight weights[Prefetch][Rows];
#pragma unroll
    for (int j = 0; j < Prefetch; ++j) {
        const int frag = lane + j * 32;
#pragma unroll
        for (int r = 0; r < Rows; ++r)
            weights[j][r] =
                F::load(static_cast<const unsigned char*>(p.packed) + size_t(min(row0 + r, int(p.rows) - 1)) * p.stride,
                        frag / 4, 2 * (frag % 4));
    }
    tyloi::cuda::dependent_wait();
    if (row0 >= p.rows)
        return;
    float sums[Rows]{};
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int frag = lane + j * 32;
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            const auto w = j < Prefetch ? weights[j][r]
                                        : F::load(static_cast<const unsigned char*>(p.packed) +
                                                      size_t(min(row0 + r, int(p.rows) - 1)) * p.stride,
                                                  frag / 4, 2 * (frag % 4));
            sums[r] += F::apply(w, input + frag / 4);
        }
    }
    const float sum = tyloi::cuda::warp_sums::reduce<Rows>(sums, lane);
    const int r = tyloi::cuda::warp_sums::index<Rows>(lane);
    if (lane == tyloi::cuda::warp_sums::owner<Rows>(r) && row0 + r < p.rows)
        static_cast<float*>(p.output)[row0 + r] = sum;
}

// Keep long-K cooperation outside the ordinary mixed-format instruction body.
__global__ void __launch_bounds__(128)
    project_dense_group_single_long(DenseGroupPacket packet, int columns, const block_q8_1* input, bool half_output) {
    __shared__ float scratch[16];
    int index = 0;
    while (index + 1 < packet.count && blockIdx.x >= packet.entries[index].end)
        ++index;
    const auto& entry = packet.entries[index];
    const auto& p = entry.projection;
    const auto tile = blockIdx.x - entry.begin;
    switch (p.type) {
#define TYLOINFER_GGUF_SINGLE(name)                                                                                    \
    case GGML_TYPE_##name:                                                                                             \
        project_dense_group_single_entry<GGML_TYPE_##name>(entry, columns, input, p.output, half_output, tile,         \
                                                           scratch);                                                   \
        break;
        TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_SINGLE)
#undef TYLOINFER_GGUF_SINGLE
    default:
        break;
    }
}

// Whole-Q8 groups keep the same integer dot and FP32 addition tree in both
// mixed packets and compact packets. Only the number of row groups changes.
template <int Format, int M, int BlockWarps>
__device__ __forceinline__ void project_dense_whole_group_entry(const DenseGroupEntry& entry, unsigned tile,
                                                                int columns, const block_q8_1* input, bool half_output,
                                                                float* scratch) {
    const auto& p = entry.projection;
    const auto* packed = static_cast<const uint8_t*>(p.packed);
    using Prepared =
        std::conditional_t<Format == GGML_TYPE_Q8_0 || Format == GGML_TYPE_Q3_K || Format == GGML_TYPE_IQ4_NL,
                           WholeWindowDot<Format>,
                           std::conditional_t<Format == GGML_TYPE_Q5_K, DirectQ5Group, M1PreparedDot<Format>>>;
    const auto run = [&]<int Warps>() {
        if constexpr (Format == GGML_TYPE_Q5_K)
            project_dense_streamed_q5_body<M, Warps, BlockWarps>(packed, int(p.stride), int(p.rows), columns, input,
                                                                 p.output, half_output, tile, scratch);
        else
            project_dense_cooperative_q8_body<Format, M, 2, Warps, Prepared, true, BlockWarps>(
                packed, int(p.stride), int(p.rows), columns, M, input, p.output, half_output, tile, scratch);
    };
    if constexpr (BlockWarps >= 4)
        if (entry.warps == 4) {
            run.template operator()<4>();
            return;
        }
    if constexpr (BlockWarps >= 3)
        if (entry.warps == 3) {
            run.template operator()<3>();
            return;
        }
    if constexpr (BlockWarps >= 2)
        if (entry.warps == 2) {
            run.template operator()<2>();
            return;
        }
    run.template operator()<1>();
}

template <int Format, int M>
__device__ __forceinline__ void project_dense_group_entry(const DenseGroupEntry& entry, unsigned tile, int columns,
                                                          const block_q8_1* native, const void* position_major,
                                                          void* output, bool half_output, float* scratch) {
    const auto& p = entry.projection;
    const auto* packed = static_cast<const uint8_t*>(p.packed);
    if constexpr (M == 1)
        if (!entry.cooperative) {
            project_dense_group_single_entry<Format>(entry, columns, native, output, half_output, tile, scratch);
            return;
        }
    if constexpr (Format == GGML_TYPE_IQ3_S || Format == GGML_TYPE_IQ3_XXS || Format == GGML_TYPE_IQ4_XS) {
        if (entry.position_major) {
            const auto* scales = reinterpret_cast<const float*>(static_cast<const uint8_t*>(position_major) +
                                                                int64_t(columns) * (M == 2 ? 2 : 4));
            if constexpr (Format == GGML_TYPE_IQ4_XS) {
                if (entry.warps == 2)
                    project_dense_position_major_body<Format, M, true, 2>(
                        packed, p.stride, p.rows, columns, position_major, scales, output, half_output, tile, scratch);
                else if (entry.warps == 3)
                    project_dense_position_major_body<Format, M, true, 3>(
                        packed, p.stride, p.rows, columns, position_major, scales, output, half_output, tile, scratch);
                else if (entry.warps == 4)
                    project_dense_position_major_body<Format, M, true, 4>(
                        packed, p.stride, p.rows, columns, position_major, scales, output, half_output, tile, scratch);
                else
                    project_dense_position_major_body<Format, M>(packed, p.stride, p.rows, columns, position_major,
                                                                 scales, output, half_output, tile, nullptr);
            } else
                project_dense_position_major_body<Format, M>(packed, p.stride, p.rows, columns, position_major, scales,
                                                             output, half_output, tile, nullptr);
            return;
        }
    }
    if constexpr (Format == GGML_TYPE_Q8_0 || Format == GGML_TYPE_Q3_K || Format == GGML_TYPE_IQ4_NL ||
                  Format == GGML_TYPE_Q4_K || Format == GGML_TYPE_Q5_K || Format == GGML_TYPE_Q6_K ||
                  Format == GGML_TYPE_IQ4_XS || dense_long_reduction<Format>) {
        if (entry.cooperative) {
            if constexpr (M > 1 &&
                          (Format == GGML_TYPE_Q8_0 || Format == GGML_TYPE_Q3_K || Format == GGML_TYPE_IQ4_NL ||
                           Format == GGML_TYPE_Q4_K || Format == GGML_TYPE_Q5_K || Format == GGML_TYPE_Q6_K))
                if (entry.whole_group) {
                    project_dense_whole_group_entry<Format, M, 4>(entry, tile, columns, native, half_output, scratch);
                    return;
                }
            constexpr int Outputs = M == 1 || (Format == GGML_TYPE_Q6_K && M == 2) ? 1 : 2;
            if (entry.warps == 2)
                project_dense_cooperative_q8_body<Format, M, Outputs, 2, PreparedDot<Format>,
                                                  Format == GGML_TYPE_IQ4_XS>(
                    packed, int(p.stride), int(p.rows), columns, M, native, output, half_output, tile, scratch);
            else if (entry.warps == 3)
                project_dense_cooperative_q8_body<Format, M, Outputs, 3, PreparedDot<Format>,
                                                  Format == GGML_TYPE_IQ4_XS>(
                    packed, int(p.stride), int(p.rows), columns, M, native, output, half_output, tile, scratch);
            else
                project_dense_cooperative_q8_body<Format, M, Outputs, 4, PreparedDot<Format>,
                                                  Format == GGML_TYPE_IQ4_XS>(
                    packed, int(p.stride), int(p.rows), columns, M, native, output, half_output, tile, scratch);
            return;
        }
    }
    const auto row = int64_t(tile) * 4 + threadIdx.y;
    if (row >= p.rows)
        return;
    float sums[M]{};
    q8_dot_row_partials<Format, M>(packed + row * p.stride, native, columns, threadIdx.x, M, sums);
    constexpr int Capacity = warp_sums::capacity(M);
    float values[Capacity]{};
#pragma unroll
    for (int t = 0; t < M; ++t)
        values[t] = sums[t];
    const int lane = threadIdx.x, token = warp_sums::index<Capacity>(lane);
    const float sum = warp_sums::reduce<Capacity>(values, lane);
    if (token < M && lane == warp_sums::owner<Capacity>(token))
        store_projection(output, int64_t(token) * p.rows + row, sum, half_output);
}

// Complete whole-Q8 packets need one float per output and cooperating warp.
// Other packets retain the mixed kernel and its position-major row layout.
template <int M, int BlockWarps, int FixedFormat = -1>
__global__ void __launch_bounds__(32 * BlockWarps)
    project_dense_group_whole(DenseGroupPacket packet, int columns, const block_q8_1* input, bool half_output) {
    static_assert(M >= 2 && M <= (FixedFormat == GGML_TYPE_Q8_0 ? 16 : 4) && BlockWarps >= 1 && BlockWarps <= 4);
    __shared__ float scratch[BlockWarps * warp_sums::capacity(2 * M)];
    int index = 0;
    while (index + 1 < packet.count && blockIdx.x >= packet.entries[index].end)
        ++index;
    const auto& entry = packet.entries[index];
    const unsigned tile = blockIdx.x - entry.begin;
    if constexpr (FixedFormat == GGML_TYPE_Q8_0) {
        // All Q8 members have the same reduction width. Prefetch the first
        // two immutable row fragments before consuming the activation.
        const auto& p = entry.projection;
        const auto first = std::int64_t(blockIdx.y) * M;
        auto* output =
            static_cast<std::uint8_t*>(p.output) + first * p.rows * (half_output ? sizeof(half) : sizeof(float));
        project_dense_cooperative_q8_body<FixedFormat, M, 2, BlockWarps, WholeQ8Prepared, true, BlockWarps, true>(
            static_cast<const uint8_t*>(p.packed), int(p.stride), int(p.rows), columns, M,
            input + first * (columns / 32), output, half_output, tile, scratch);
        return;
    } else if constexpr (FixedFormat >= 0) {
        project_dense_whole_group_entry<FixedFormat, M, BlockWarps>(entry, tile, columns, input, half_output, scratch);
        return;
    } else
        switch (entry.projection.type) {
#define TYLOINFER_GGUF_WHOLE_GROUP(Name)                                                                               \
    case GGML_TYPE_##Name:                                                                                             \
        project_dense_whole_group_entry<GGML_TYPE_##Name, M, BlockWarps>(entry, tile, columns, input, half_output,     \
                                                                         scratch);                                     \
        break;
            TYLOINFER_GGUF_WHOLE_GROUP(Q4_K)
            TYLOINFER_GGUF_WHOLE_GROUP(Q5_K)
            TYLOINFER_GGUF_WHOLE_GROUP(Q6_K)
            TYLOINFER_GGUF_WHOLE_GROUP(Q8_0)
            TYLOINFER_GGUF_WHOLE_GROUP(Q3_K)
            TYLOINFER_GGUF_WHOLE_GROUP(IQ4_NL)
#undef TYLOINFER_GGUF_WHOLE_GROUP
        default:
            break;
        }
}
template <int M>
__global__ void project_dense_group(DenseGroupPacket packet, int columns, const block_q8_1* native,
                                    const void* position_major, bool half_output) {
    // Share scratch across encodings instead of allocating one static array
    // per format specialization in the mixed kernel.
    __shared__ float scratch[3 * 2 * M * 32];
    int index = 0;
    while (index + 1 < packet.count && blockIdx.x >= packet.entries[index].end)
        ++index;
    const auto& entry = packet.entries[index];
    const unsigned tile = blockIdx.x - entry.begin;
    switch (entry.projection.type) {
#define TYLOINFER_GGUF_BATCH(name)                                                                                     \
    case GGML_TYPE_##name:                                                                                             \
        project_dense_group_entry<GGML_TYPE_##name, M>(entry, tile, columns, native, position_major,                   \
                                                       entry.projection.output, half_output, scratch);                 \
        break;
        TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_BATCH)
#undef TYLOINFER_GGUF_BATCH
    default:
        break;
    }
}

// Retain the four-warp dot's addition tree while staging every immutable
// fragment before the wait. Mutable activation/output is accessed afterwards.
__global__ void __launch_bounds__(128)
    project_dense_hc_q8_prefetched(DenseGroupPacket packet, const block_q8_1* input) {
    constexpr int Prefetch = 8;
    using F = PreparedDot<GGML_TYPE_Q8_0>;
    tyloi::cuda::dependent_release();
    int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const auto& entry = packet.entries[blockIdx.x >= packet.entries[0].end];
    const auto& p = entry.projection;
    const int row_id = blockIdx.x - entry.begin;
    const auto* row = static_cast<const unsigned char*>(p.packed) + size_t(row_id) * p.stride;
    typename F::Weight weights[Prefetch ? Prefetch : 1];
#pragma unroll
    for (int j = 0; j < Prefetch; ++j) {
        int f = tid + 128 * j;
        weights[j] = F::load(row, f / 4, 2 * (f % 4));
    }
    tyloi::cuda::dependent_wait();
    float sum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        int f = tid + 128 * j;
        auto w = j < Prefetch ? weights[j] : F::load(row, f / 4, 2 * (f % 4));
        sum += F::apply(w, input + f / 4);
    }
    __shared__ float partial[3][32];
    if (warp)
        partial[warp - 1][lane] = sum;
    __syncthreads();
    if (warp)
        return;
#pragma unroll
    for (int w = 0; w < 3; ++w)
        sum += partial[w][lane];
    float v[1]{sum};
    sum = tyloi::cuda::warp_sums::reduce<1>(v, lane);
    if (!lane)
        static_cast<float*>(p.output)[row_id] = sum;
}
