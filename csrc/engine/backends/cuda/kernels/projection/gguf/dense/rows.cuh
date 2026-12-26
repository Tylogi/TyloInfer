#pragma once
#include "../../../warp_sums.cuh"
#include "../../../dependent_launch.cuh"
// Cooperative row layout follows Strata native_mmvq.cu (MIT,
// ../../../third_party/strata.LICENSE). Preserve each ggml block dot; only
// FP32 reduction grouping differs from the one-warp dense implementation.
namespace tyloi::cuda::gguf {
namespace {

// Choose one K partition and addition order for every IQ4_XS packet and M.
// Four complete warps need at least 128 independent fragments. Three warps
// avoid an incomplete second iteration when they divide the fragments evenly.
inline int canonical_iq4_k_warps(std::int64_t columns) {
    const auto parts = columns / 32;
    if (parts < 128)
        return 1;
    return parts % 96 == 0 && parts % 128 != 0 ? 3 : 4;
}

// Remove only empty warps to preserve the original four-way reduction
// order, including when a long row requires multiple iterations.
constexpr int active_q8_k_warps(std::int64_t columns) {
    const auto warps = (columns / 32 + 31) / 32;
    return int(warps < 4 ? warps : 4);
}

template <typename Launch> inline void dispatch_k_warps(int warps, Launch launch) {
    if (warps == 1)
        launch.template operator()<1>();
    else if (warps == 2)
        launch.template operator()<2>();
    else if (warps == 3)
        launch.template operator()<3>();
    else
        launch.template operator()<4>();
}

// Minimize padded whole-Q8 fragments; ties expose more independent K warps.
inline int whole_q8_k_warps(std::int64_t columns) {
    const auto parts = columns / 32;
    int warps = parts <= 32 ? 1 : 2;
    auto work = ((parts + 32 * warps - 1) / (32 * warps)) * warps;
    for (int candidate = warps + 1; candidate <= 4; ++candidate) {
        const auto cost = ((parts + 32 * candidate - 1) / (32 * candidate)) * candidate;
        if (cost <= work) {
            work = cost;
            warps = candidate;
        }
    }
    return warps;
}

template <class Dot> __device__ __forceinline__ auto load_dense_m1_weight(const void* packed, int block, int part) {
    if constexpr (requires { Dot::load_streaming(packed, block, part); })
        return Dot::load_streaming(packed, block, part);
    else
        return Dot::load(packed, block, part);
}

struct M1ProjectionStore {
    __device__ __forceinline__ void operator()(void* output, int64_t row, float value, bool half_output) const {
        store_projection(output, row, value, half_output);
    }
};

// Keep a decoded activation fragment in registers across output rows.
// Cooperative variants join each warp's row partials through scratch.
template <int Format, int Rows, int Warps = 1, int BlockWarps = 4, class Store = M1ProjectionStore,
          class Prepared = M1PreparedDot<Format>>
__device__ __forceinline__ void project_dense_reused_q8_body(const std::uint8_t* packed, std::uint64_t stride, int rows,
                                                             int columns, const block_q8_1* input, void* output,
                                                             bool half_output, unsigned tile, float* scratch = nullptr,
                                                             Store store = {}) {
    using F = Prepared;
    const int warp = int(threadIdx.y), lane = int(threadIdx.x);
    static_assert(Warps > 0 && Warps <= BlockWarps);
    constexpr int ActiveWarps = BlockWarps / Warps * Warps;
    const bool active = BlockWarps % Warps == 0 || warp < ActiveWarps;
    const unsigned row0 = (tile * (BlockWarps / Warps) + unsigned(warp / Warps)) * Rows;
    if constexpr (Warps == 1)
        if (row0 >= unsigned(rows))
            return;
    // A wide row tile has several reuse sites. Clamp only its final tile's
    // read addresses once, allowing all rows to share an unpredicated inner
    // loop. Masked output stores still preserve every partial row boundary.
    const std::uint8_t* safe_rows[Rows];
    if constexpr (Rows > 2) {
#pragma unroll
        for (int r = 0; r < Rows; ++r)
            safe_rows[r] = packed + std::uint64_t(min(row0 + unsigned(r), unsigned(rows - 1))) * stride;
    }
    const auto row_weights = [&](int r) {
        if constexpr (Rows > 2)
            return safe_rows[r];
        else
            return packed + std::uint64_t(row0 + r) * stride;
    };
    float sums[Rows]{};
    const int count = columns / F::qk * F::parts;
    for (int i = (warp % Warps) * 32 + lane; active && row0 < unsigned(rows) && i < count; i += 32 * Warps) {
        const int block = i / F::parts, part = F::step * (i % F::parts);
        const auto* x = input + block * (F::qk / 32);
        if constexpr (requires { typename F::Activation; }) {
            // Decode the common activation before any row weight. Retire
            // each row's metadata immediately instead of keeping the first
            // weight alive across activation preparation and later rows.
            const auto activation = F::load_activation(x, part);
#pragma unroll
            for (int r = 0; r < Rows; ++r)
                if (Rows > 2 || row0 + r < rows) {
                    const auto* row = packed + std::uint64_t(min(row0 + unsigned(r), unsigned(rows - 1))) * stride;
                    const auto w = load_dense_m1_weight<F>(row, block, part);
                    sums[r] += F::apply_activation(w, activation);
                }
        } else if constexpr (requires {
                                 &F::apply_u;
                                 &F::input_block;
                             }) {
            const auto first = load_dense_m1_weight<F>(row_weights(0), block, part);
            int codes[8];
            const auto* activation = x + F::input_block(first);
#pragma unroll
            for (int j = 0; j < 8; ++j)
                codes[j] = get_int_b4(activation->qs, j);
            const float scale = __low2float(activation->ds);
            sums[0] += F::apply_u(first, codes, scale);
#pragma unroll
            for (int r = 1; r < Rows; ++r)
                if (Rows > 2 || row0 + r < rows) {
                    const auto w = load_dense_m1_weight<F>(row_weights(r), block, part);
                    sums[r] += F::apply_u(w, codes, scale);
                }
        } else {
            const auto first = load_dense_m1_weight<F>(row_weights(0), block, part);
            sums[0] += F::apply(first, x);
#pragma unroll
            for (int r = 1; r < Rows; ++r)
                if (Rows > 2 || row0 + r < rows) {
                    const auto w = load_dense_m1_weight<F>(row_weights(r), block, part);
                    sums[r] += F::apply(w, x);
                }
        }
    }
    // Distribute output rows across warp subgroups instead of running an
    // independent shuffle tree per row. The pairwise FP32 tree is retained.
    constexpr int Capacity = warp_sums::capacity(Rows);
    float values[Capacity]{};
#pragma unroll
    for (int r = 0; r < Rows; ++r)
        values[r] = sums[r];
    float sum = warp_sums::reduce<Capacity>(values, lane);
    const int index = warp_sums::index<Capacity>(lane);
    const bool owner = lane == warp_sums::owner<Capacity>(index);
    if constexpr (Warps == 1) {
        if (owner && index < Rows && row0 + index < unsigned(rows))
            store(output, row0 + index, sum, half_output);
    } else {
        if (active && owner && index < Rows)
            scratch[warp * Rows + index] = sum;
        __syncthreads();
        if (active && owner && index < Rows && warp % Warps == 0 && row0 + index < unsigned(rows)) {
            sum = scratch[warp * Rows + index];
#pragma unroll
            for (int w = 1; w < Warps; ++w)
                sum += scratch[(warp + w) * Rows + index];
            store(output, row0 + index, sum, half_output);
        }
    }
}

// Low-bit IQ1 rows amortize activation work over four outputs. Two warps
// divide K so the tile still produces eight rows and keeps enough CTAs.
// Short reductions retain the single-warp path instead of idle K warps.
template <int Format>
__device__ __forceinline__ void project_dense_single_q8_body(const std::uint8_t* packed, std::uint64_t stride, int rows,
                                                             int columns, const block_q8_1* input, void* output,
                                                             bool half_output, unsigned tile, float* scratch) {
    if constexpr (Format == GGML_TYPE_IQ1_S || Format == GGML_TYPE_IQ1_M) {
        if (columns / Dot<Format>::qk * Dot<Format>::parts >= 64) {
            project_dense_reused_q8_body<Format, 4, 2>(packed, stride, rows, columns, input, output, half_output, tile,
                                                       scratch);
            return;
        }
    }
    project_dense_reused_q8_body<Format, 2>(packed, stride, rows, columns, input, output, half_output, tile);
}

template <int Format, int Rows, int Warps = 1, int BlockWarps = 4>
__global__ void __launch_bounds__(32 * BlockWarps)
    project_dense_reused_q8(const std::uint8_t* packed, std::uint64_t stride, int rows, int columns,
                            const block_q8_1* input, void* output, bool half_output) {
    __shared__ float scratch[(Rows > 4 ? Rows : 4) * BlockWarps];
    if constexpr (Warps > 1 || BlockWarps != 4)
        project_dense_reused_q8_body<Format, Rows, Warps, BlockWarps>(packed, stride, rows, columns, input, output,
                                                                      half_output, blockIdx.x, scratch);
    else if constexpr (Rows == 2)
        project_dense_single_q8_body<Format>(packed, stride, rows, columns, input, output, half_output, blockIdx.x,
                                             scratch);
    else
        project_dense_reused_q8_body<Format, Rows>(packed, stride, rows, columns, input, output, half_output,
                                                   blockIdx.x);
}
// A 4096-column Q8 row has four fragments per cooperating lane. Keep these
// immutable weights in registers before waiting for its producer. The dot,
// lane sums, cross-warp sums and output rounding match the ordinary kernel.
__global__ void __launch_bounds__(128)
    project_dense_q8_prefetched(const std::uint8_t* packed, std::uint64_t stride, const block_q8_1* input, void* output,
                                bool half_output) {
    using F = PreparedDot<GGML_TYPE_Q8_0>;
    dependent_release();
    typename F::Weight weights[4];
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
    const auto* row = packed + std::uint64_t(blockIdx.x) * stride;
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        const int fragment = tid + j * 128;
        weights[j] = F::load(row, fragment / 4, 2 * (fragment % 4));
    }
    dependent_wait();
    float sum = 0.f;
#pragma unroll
    for (int j = 0; j < 4; ++j)
        sum += F::apply(weights[j], input + (tid + j * 128) / 4);
    __shared__ float partial[3][32];
    if (warp)
        partial[warp - 1][lane] = sum;
    __syncthreads();
    if (warp)
        return;
#pragma unroll
    for (int w = 0; w < 3; ++w)
        sum += partial[w][lane];
    float values[1]{sum};
    sum = warp_sums::reduce<1>(values, lane);
    if (!lane)
        store_projection(output, blockIdx.x, sum, half_output);
}

// Same four-fragment lane sums and cross-warp-first reduction as the
// accepted prefetched output kernel; amortize CTA scheduling over R rows.
template <int R>
__global__ void __launch_bounds__(128)
    project_dense_q8_rows_prefetched(const unsigned char* packed, std::uint64_t stride, const block_q8_1* input,
                                     void* output, bool half_output) {
    using F = PreparedDot<GGML_TYPE_Q8_0>;
    tyloi::cuda::dependent_release();
    typename F::Weight weights[R][4];
    const int lane = threadIdx.x, warp = threadIdx.y, tid = warp * 32 + lane;
#pragma unroll
    for (int r = 0; r < R; ++r) {
        const auto* row = packed + std::uint64_t(blockIdx.x * R + r) * stride;
#pragma unroll
        for (int j = 0; j < 4; ++j)
            weights[r][j] = F::load(row, (tid + j * 128) / 4, 2 * ((tid + j * 128) % 4));
    }
    tyloi::cuda::dependent_wait();
    float sums[R]{};
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int j = 0; j < 4; ++j)
            sums[r] += F::apply(weights[r][j], input + (tid + j * 128) / 4);
    __shared__ float partial[3][R][32];
    if (warp) {
#pragma unroll
        for (int r = 0; r < R; ++r)
            partial[warp - 1][r][lane] = sums[r];
    }
    __syncthreads();
    if (warp)
        return;
#pragma unroll
    for (int r = 0; r < R; ++r)
#pragma unroll
        for (int w = 0; w < 3; ++w)
            sums[r] += partial[w][r][lane];
    const float sum = tyloi::cuda::warp_sums::reduce<R>(sums, lane);
    const int r = tyloi::cuda::warp_sums::index<R>(lane);
    if (lane == tyloi::cuda::warp_sums::owner<R>(r))
        store_projection(output, blockIdx.x * R + r, sum, half_output);
}

template <class F>
__device__ __forceinline__ typename F::Activation window_activation(const block_q8_1* input, int columns, int token,
                                                                    int block, int part) {
    if constexpr (requires { F::load_window_activation(input, columns, token, block, part); })
        return F::load_window_activation(input, columns, token, block, part);
    else
        return F::load_activation(input + token * (columns / 32) + block * (F::qk / 32), part);
}

template <int Format, int Tokens, int OutputRows, int Warps = 4, class Prepared = PreparedDot<Format>,
          bool WarpFirst = false, int BlockWarps = Warps, bool Prefetch = false>
__device__ __forceinline__ void project_dense_cooperative_q8_body(const std::uint8_t* packed, int stride, int rows,
                                                                  int columns, int tokens, const block_q8_1* input,
                                                                  void* output, bool half_output, unsigned tile,
                                                                  float* scratch) {
    using F = Prepared;
    static_assert(BlockWarps >= Warps && (WarpFirst || BlockWarps == Warps));
    // Split packets have an exact token extent in both their data layout
    // and host dispatch. Keep that extent visible to the optimizer; a
    // capacity-only native packet still uses its runtime token count.
    if constexpr (requires { F::exact_window_tokens; }) {
        static_assert(F::exact_window_tokens == Tokens);
        tokens = F::exact_window_tokens;
    }
    constexpr int Groups = BlockWarps / Warps;
    const int block_warp = int(threadIdx.y), lane = int(threadIdx.x);
    const bool active = block_warp < Groups * Warps;
    const int group = active ? block_warp / Warps : 0, warp = Groups > 1 ? block_warp % Warps : block_warp;
    const int row0 = (int(tile) * Groups + group) * OutputRows;
    if constexpr (Groups > 1)
        scratch += group * Warps * warp_sums::capacity(OutputRows * Tokens);
    if constexpr (Prefetch) {
        static_assert(OutputRows == 2 && Format == GGML_TYPE_Q8_0 && Groups == 1 && Warps == BlockWarps);
        dependent_release();
        // A partial K tile still needs every lane to wait before reduction.
        if (warp * 32 + lane >= columns / F::qk)
            dependent_wait();
    }
    float sums[OutputRows][Tokens]{};
    // Issue the next pair of weight fragments while the current pair is in
    // use. Keep other readers at one iteration to limit register pressure.
    constexpr int KSteps = Prefetch ? 2 : 1;
#pragma unroll KSteps
    for (int i = warp * 32 + lane; active && (Groups == 1 || row0 < rows) && i < columns / F::qk * F::parts;
         i += 32 * Warps) {
        const int block = i / F::parts, part = F::step * (i % F::parts);
        if constexpr (OutputRows > 2 && WarpFirst && Format == GGML_TYPE_Q5_K && requires { typename F::Activation; }) {
// Consume each Q5 row's complete token window before preparing
// another row. Repeated activation reads stay in L1 while the
// streaming weight reader avoids competing for that cache.
#pragma unroll
            for (int r = 0; r < OutputRows; ++r) {
                const auto weight = F::load(packed + std::uint64_t(min(row0 + r, rows - 1)) * stride, block, part);
#pragma unroll
                for (int t = 0; t < Tokens; ++t)
                    if (t < tokens) {
                        const auto activation = window_activation<F>(input, columns, t, block, part);
                        sums[r][t] += F::apply_activation(weight, activation);
                    }
            }
        } else if constexpr (OutputRows > 2 && WarpFirst && requires { typename F::Activation; }) {
            // Load each weight fragment once for the complete token window.
            // A token's activation is consumed by all rows before preparing
            // the next token, keeping its live register interval short.
            typename F::Weight weights[OutputRows];
#pragma unroll
            for (int r = 0; r < OutputRows; ++r)
                weights[r] = F::load(packed + std::uint64_t(min(row0 + r, rows - 1)) * stride, block, part);
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                if (t < tokens) {
                    const auto activation = window_activation<F>(input, columns, t, block, part);
#pragma unroll
                    for (int r = 0; r < OutputRows; ++r)
                        sums[r][t] += F::apply_activation(weights[r], activation);
                }
        } else if constexpr (OutputRows == 2 && requires { typename F::Activation; }) {
            // Keep two decoded weight fragments and retire each token's
            // activation immediately. Keeping all token activations alive
            // across output rows raises register pressure at small M.
            // The second load is clamped. Prefetched pairs can run both
            // dots unconditionally and discard the padded row at the store.
            const auto first = F::load(packed + std::uint64_t(row0) * stride, block, part);
            const auto second = F::load(packed + std::uint64_t(min(row0 + 1, rows - 1)) * stride, block, part);
            if constexpr (Prefetch)
                if (i < 32 * Warps)
                    dependent_wait();
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                if (t < tokens) {
                    const auto activation = window_activation<F>(input, columns, t, block, part);
                    sums[0][t] += F::apply_activation(first, activation);
                    if (Prefetch || row0 + 1 < rows)
                        sums[1][t] += F::apply_activation(second, activation);
                }
        } else if constexpr (OutputRows > 1 && requires { typename F::Activation; }) {
            // Reuse activation words, scales and affine correction sums
            // across output rows. Keep each output's original dot/add tree.
            typename F::Activation activation[Tokens];
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                if (t < tokens)
                    activation[t] = window_activation<F>(input, columns, t, block, part);
#pragma unroll
            for (int r = 0; r < OutputRows; ++r)
                if (row0 + r < rows) {
                    const auto weight = F::load(packed + std::uint64_t(row0 + r) * stride, block, part);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t)
                        if (t < tokens)
                            sums[r][t] += F::apply_activation(weight, activation[t]);
                }
        } else {
#pragma unroll
            for (int r = 0; r < OutputRows; ++r)
                if (row0 + r < rows) {
                    const auto weight = F::load(packed + std::uint64_t(row0 + r) * stride, block, part);
#pragma unroll
                    for (int t = 0; t < Tokens; ++t)
                        if (t < tokens)
                            sums[r][t] += F::apply(weight, input + t * (columns / 32) + block * (F::qk / 32));
                }
        }
    }
    constexpr int Count = OutputRows * Tokens, Capacity = warp_sums::capacity(Count);
    if constexpr (WarpFirst) {
        static_assert(Count <= 32);
        // Reduce each warp before exchanging its partial results. This
        // needs one float per output and warp, instead of one per lane.
        float values[Capacity]{};
#pragma unroll
        for (int r = 0; r < OutputRows; ++r)
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                values[r * Tokens + t] = sums[r][t];
        const float value = warp_sums::reduce<Capacity>(values, lane);
        const int index = warp_sums::index<Capacity>(lane);
        const bool owner = lane == warp_sums::owner<Capacity>(index);
        if (active && owner && index < Count)
            scratch[warp * Capacity + index] = value;
        __syncthreads();
        if (!active || warp || !owner || index >= Count)
            return;
        float sum = scratch[index];
#pragma unroll
        for (int w = 1; w < Warps; ++w)
            sum += scratch[w * Capacity + index];
        const int row = row0 + index / Tokens, token = index % Tokens;
        if (row < rows && token < tokens)
            store_projection(output, std::int64_t(token) * rows + row, sum, half_output);
        return;
    }
    auto& partial = *reinterpret_cast<float (*)[Warps > 1 ? Warps - 1 : 1][OutputRows][Tokens][32]>(scratch);
    if (active && warp && warp < Warps) {
#pragma unroll
        for (int r = 0; r < OutputRows; ++r)
#pragma unroll
            for (int t = 0; t < Tokens; ++t)
                partial[warp - 1][r][t][lane] = sums[r][t];
    }
    __syncthreads();
    if (!active || warp)
        return;
    float values[Capacity]{};
#pragma unroll
    for (int r = 0; r < OutputRows; ++r) {
#pragma unroll
        for (int t = 0; t < Tokens; ++t) {
            float sum = sums[r][t];
#pragma unroll
            for (int w = 0; w < Warps - 1; ++w)
                sum += partial[w][r][t][lane];
            values[r * Tokens + t] = sum;
        }
    }
    const float sum = warp_sums::reduce<Capacity>(values, lane);
    const int index = warp_sums::index<Capacity>(lane), r = index / Tokens, t = index % Tokens;
    if (index < Count && row0 + r < rows && t < tokens && lane == warp_sums::owner<Capacity>(index))
        store_projection(output, t * rows + row0 + r, sum, half_output);
}
template <int Format, int Tokens, int OutputRows, int Warps = 4, class Prepared = PreparedDot<Format>,
          bool WarpFirst = false, bool Prefetch = false>
__global__ void __launch_bounds__(32 * Warps)
    project_dense_cooperative_q8(const std::uint8_t* packed, int stride, int rows, int columns, int tokens,
                                 const block_q8_1* input, void* output, bool half_output) {
    __shared__ float partial[WarpFirst ? Warps * warp_sums::capacity(OutputRows * Tokens)
                                       : (Warps > 1 ? Warps - 1 : 1) * OutputRows * Tokens * 32];
    project_dense_cooperative_q8_body<Format, Tokens, OutputRows, Warps, Prepared, WarpFirst, Warps, Prefetch>(
        packed, stride, rows, columns, tokens, input, output, half_output, blockIdx.x, partial);
}
} // namespace
} // namespace tyloi::cuda::gguf
