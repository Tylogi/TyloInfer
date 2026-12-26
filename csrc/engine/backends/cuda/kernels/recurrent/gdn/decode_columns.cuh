#pragma once

#include "update.cuh"
#include "../../reduce.cuh"

namespace tyloi::cuda::gdn_raw {

inline constexpr int decode_threads = 256;

// Each warp updates disjoint state columns. Read the first columns while
// the CTA normalizes Q and K, before the dependency on the two inverses.
template <int FixedWidth, int Tiles> struct DecodeColumns {
    static constexpr int warps = decode_threads / 32;
    static constexpr int columns = FixedWidth / (Tiles * warps);
    static constexpr int early = FixedWidth && Tiles > 1 ? 4 : 0;
    static_assert(FixedWidth % (Tiles * warps) == 0);

    const int width, rows, first, end;
    const bool transposed;
    const float* state;
    float prefetched[4][4];

    __device__ __forceinline__ DecodeColumns(const float* base, int tile, int d, bool layout)
        : width(FixedWidth ? FixedWidth : d), rows((width + 31) / 32),
          first(tile * ((width + Tiles - 1) / Tiles) + int(threadIdx.x / 32)),
          end(min(width, (tile + 1) * ((width + Tiles - 1) / Tiles))), transposed(layout), state(base) {
#pragma unroll
        for (int j = 0; j < early; ++j) {
            const int column = first + j * warps;
            if (column < end) {
#pragma unroll
                for (int row = 0; row < 4; ++row)
                    if (row < rows)
                        prefetched[j][row] = state[offset(column, row)];
            }
        }
    }

    __device__ __forceinline__ int offset(int column, int row) const {
        const int i = row * 32 + int(threadIdx.x % 32);
        return transposed ? column * width + i : i * width + column;
    }

    template <bool Snapshot>
    __device__ __forceinline__ void update(const float* query, const float* key, const float* value, float qi, float ki,
                                           float decay, float beta, float* output, float* next,
                                           float* checkpoint) const {
        const int lane = threadIdx.x % 32;
        const float scale = 1.f / sqrtf(float(width));
        float keys[4], queries[4];
#pragma unroll
        for (int row = 0; row < 4; ++row)
            if (row < rows) {
                const int i = row * 32 + lane;
                keys[row] = key[i] * ki;
                queries[row] = query[i] * qi;
            }
        const int steps = FixedWidth ? columns : (end - first + warps - 1) / warps;
#pragma unroll(early ? columns : 1)
        for (int j = 0; j < steps; ++j) {
            const int column = first + j * warps;
            float current[4];
#pragma unroll
            for (int row = 0; row < 4; ++row)
                if (row < rows)
                    current[row] = j < early ? prefetched[j][row] : state[offset(column, row)];
            float projected = 0.f;
#pragma unroll
            for (int row = 0; row < 4; ++row)
                if (row < rows)
                    projected += current[row] * keys[row];
            projected = warp_sum(projected);
            const float delta = (value[column] - decay * projected) * beta;
            float result = 0.f;
#pragma unroll
            for (int row = 0; row < 4; ++row)
                if (row < rows) {
                    const auto i = offset(column, row);
                    const float updated = mfq_gdn_update(current[row], decay, keys[row], delta);
                    result += updated * queries[row];
                    next[i] = updated;
                    if constexpr (Snapshot)
                        checkpoint[i] = updated;
                }
            result = warp_sum(result);
            if (!lane)
                output[column] = result * scale;
        }
    }
};
} // namespace tyloi::cuda::gdn_raw
