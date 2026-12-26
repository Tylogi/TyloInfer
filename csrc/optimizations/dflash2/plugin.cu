#include "plugins/dflash2.h"
#include "plugins/cuda/dflash2/selector.cuh"
#include "plugins/mtp/block_width.h"
#include <cstdio>
#include <cstring>

namespace {
using namespace tyloi::cuda::dflash2::selector;

// Keep the greedy chain on device (ExLlamaV3, LICENSES/exllamav3-MIT.txt).
// Warp zero resolves ties by vocabulary ID and normalizes the winning score.
template <bool Compact, bool Window> __global__ void greedy(TyloInferDFlash2BlockV1 b) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    __shared__ float scores[64];
    __shared__ int ids[64];
    __shared__ int64_t previous;
    if (!threadIdx.x) {
        previous = *b.anchor;
        if constexpr (Window)
            b.output[0] = previous;
    }
    __syncthreads();
    for (int row = 0; row < b.rows; ++row) {
        for (int c = warp; c < b.candidates; c += blockDim.x / 32) {
            const int i = row * b.candidates + c;
            const auto packed = uint64_t(b.compact[i]);
            const int token = int(uint32_t(packed));
            const float score =
                token >= 0 && token < b.vocabulary && previous >= 0 && previous < b.vocabulary
                    ? candidate_score(packed, previous, b.predecessor, b.successor, b.hidden + int64_t(row) * b.rank,
                                      Compact ? i : token, b.rank, lane)
                    : -CUDART_INF_F;
            if (!lane) {
                scores[c] = score;
                ids[c] = token;
            }
        }
        __syncthreads();
        if (!warp) {
            int best = 0;
            float score = -CUDART_INF_F;
            for (int c = lane; c < b.candidates; c += 32) {
                const float value = scores[c];
                if (value > score || (value == score && ids[c] >= 0 && ids[c] < best)) {
                    score = value;
                    best = ids[c];
                }
            }
            for (int shift = 16; shift; shift >>= 1) {
                const float other = __shfl_xor_sync(0xffffffffu, score, shift);
                const int id = __shfl_xor_sync(0xffffffffu, best, shift);
                if (other > score || (other == score && id < best)) {
                    score = other;
                    best = id;
                }
            }
            if (!lane)
                previous = best;
            if constexpr (Window) {
                if (!lane)
                    b.output[row + 1] = best;
            } else {
                for (int c = lane; c < b.candidates; c += 32)
                    scores[c] = isfinite(score) ? __expf(scores[c] - score) : 0.f;
                __syncwarp();
                if (!lane) {
                    // Preserve the original summation order at the confidence threshold.
                    float mass = 0.f;
                    for (int c = 0; c < b.candidates; ++c)
                        mass += scores[c];
                    const float probability = mass > 0.f ? 1.f / mass : 0.f;
                    b.output[row] = int64_t((uint64_t(__float_as_uint(probability)) << 32) | uint32_t(best));
                }
            }
        }
        __syncthreads();
    }
}

// Score four predecessor choices per warp, reusing the hidden and successor
// elements while preserving the scalar selector's multiplication order.
template <bool Compact, int group_size> __global__ void score_edges(TyloInferDFlash2BlockV1 b) {
    const int candidate = blockIdx.x * blockDim.y + threadIdx.y, lane = threadIdx.x;
    const int count = b.candidates;
    if (candidate >= count)
        return;
    const int groups = (count + group_size - 1) / group_size;
    const int group = int(blockIdx.y) - 1;
    const int row = group < 0 ? 0 : 1 + group / groups;
    const int first = group < 0 ? 0 : group % groups * group_size;
    const int pair = group_size == 1 ? int(blockIdx.y) : (row ? 1 + (row - 1) * count + first : 0);
    const int index = row * count + candidate;
    const auto packed = uint64_t(b.compact[index]);
    const int token = int(uint32_t(packed));
    const int length = group_size == 1 || !row ? 1 : min(group_size, count - first);
    const bool valid = token >= 0 && token < b.vocabulary;
    const auto* hidden = b.hidden + int64_t(row) * b.rank;
    const auto* successor = b.successor + int64_t(Compact ? index : (valid ? token : 0)) * b.rank;
    int64_t previous[group_size];
    float edges[group_size]{};
#pragma unroll
    for (int i = 0; i < group_size; ++i) {
        const int64_t id = i >= length ? -1 : row ? int64_t(uint32_t(b.compact[pair - 1 + i])) : *b.anchor;
        previous[i] = valid && id >= 0 && id < b.vocabulary ? id : -1;
    }
    if constexpr (group_size == 1) {
        if (previous[0] < 0) {
            if (!lane)
                b.output[pair * count + candidate] = -1;
            return;
        }
    }
#pragma unroll 4
    for (int d = lane; d < b.rank; d += 32) {
        const float right = __uint_as_float(uint32_t(successor[d]) << 16);
        const float activation = hidden[d];
#pragma unroll
        for (int i = 0; i < group_size; ++i) {
            if (previous[i] < 0)
                continue;
            const float left = __uint_as_float(uint32_t(b.predecessor[previous[i] * b.rank + d]) << 16);
            edges[i] += (left * activation) * right;
        }
    }
#pragma unroll
    for (int i = 0; i < group_size; ++i) {
        if (i >= length)
            break;
        const float score = __uint_as_float(uint32_t(packed >> 32)) + warp_sum(edges[i]);
        if (!lane)
            b.output[(pair + i) * count + candidate] =
                previous[i] < 0 ? -1 : int64_t((uint64_t(__float_as_uint(score)) << 32) | uint32_t(token));
    }
}

int32_t result(cudaError_t status, char* error, size_t capacity) noexcept {
    if (status == cudaSuccess)
        return 1;
    if (error && capacity)
        std::snprintf(error, capacity, "%s", cudaGetErrorString(status));
    return -1;
}

template <bool Compact> cudaError_t probe_kernels() {
    cudaFuncAttributes attributes{};
    auto status = cudaFuncGetAttributes(&attributes, score_edges<Compact, 1>);
    if (status == cudaSuccess)
        status = cudaFuncGetAttributes(&attributes, score_edges<Compact, 4>);
    if (status == cudaSuccess)
        status = cudaFuncGetAttributes(&attributes, greedy<Compact, false>);
    if (status == cudaSuccess)
        status = cudaFuncGetAttributes(&attributes, greedy<Compact, true>);
    return status;
}

int32_t TYLOINFER_PLUGIN_CALL probe(char* error, size_t capacity) noexcept {
    auto status = probe_kernels<false>();
    if (status == cudaSuccess)
        status = probe_kernels<true>();
    if (status != cudaSuccess)
        (void)cudaGetLastError();
    return result(status, error, capacity);
}

template <bool Compact> void launch(const TyloInferDFlash2BlockV1& b) {
    const auto stream = static_cast<cudaStream_t>(b.stream);
    if (b.mode == TYLOINFER_DFLASH2_EDGES) {
        // Narrow candidate sets need the additional independent warps.
        const auto score = [&]<int Group>() {
            const int groups = (b.candidates + Group - 1) / Group;
            constexpr int warps = Group == 1 ? 8 : 4;
            const dim3 grid((b.candidates + warps - 1) / warps, 1 + (b.rows - 1) * groups);
            score_edges<Compact, Group><<<grid, dim3(32, warps), 0, stream>>>(b);
        };
        if (b.candidates <= 32)
            score.template operator()<1>();
        else
            score.template operator()<4>();
        return;
    }
    if (b.mode == TYLOINFER_DFLASH2_WINDOW)
        greedy<Compact, true><<<1, 512, 0, stream>>>(b);
    else
        greedy<Compact, false><<<1, 512, 0, stream>>>(b);
}

int32_t TYLOINFER_PLUGIN_CALL select_cuda(const TyloInferDFlash2BlockV1* block, char* error, size_t capacity) noexcept {
    if (!block || block->mode > TYLOINFER_DFLASH2_WINDOW || block->rows < 1 || block->rank < 1 ||
        block->vocabulary < 1 || block->candidates < 1 || block->candidates > 64 ||
        block->rows - 1 > 65534 / block->candidates || !block->compact || !block->anchor || !block->predecessor ||
        !block->successor || !block->hidden || !block->output)
        return 0;
    if (block->compact_successor)
        launch<true>(*block);
    else
        launch<false>(*block);
    return result(cudaGetLastError(), error, capacity);
}

// The draft is already computed. Compare expected committed tokens for the
// two reusable verification widths, including the guaranteed target token.
int32_t TYLOINFER_PLUGIN_CALL plan_with_history(const int64_t* walk, int32_t depth, int32_t remaining, double short_ms,
                                                double full_ms, uint64_t prefix_hits, uint64_t prefix_trials) noexcept {
    if (prefix_hits > prefix_trials)
        return 0;
    if (!walk || depth < 2 || remaining < 1 || remaining > depth)
        return 0;
    try {
        // Wide verification only helps after the short prefix survives.
        // Start with one successful observation so the first block uses its own scores.
        const double weight = depth / 2 > 1 ? (1. + prefix_hits) / (1. + prefix_trials) : 1.;
        return tyloi::engine::mtp::greedy_block_width(std::span<const int64_t>(walk, depth), depth, short_ms, full_ms,
                                                      remaining, weight);
    } catch (...) {
        return 0;
    }
}

int32_t TYLOINFER_PLUGIN_CALL verification_width(const int64_t* walk, int32_t depth, int32_t remaining, double short_ms,
                                                 double full_ms) noexcept {
    return plan_with_history(walk, depth, remaining, short_ms, full_ms, 0, 0);
}

// Divide a block of target rows across lanes for the initial probe. Each
// lane also verifies its anchor. Later probes use observed cohort costs.
int32_t TYLOINFER_PLUGIN_CALL initial_width(int32_t maximum, int32_t lanes) noexcept {
    if (lanes < 2 || maximum <= 1)
        return maximum;
    const auto rows = (int64_t(maximum) + 1) / lanes;
    return rows > 1 ? int32_t(rows - 1) : 1;
}

const TyloInferDFlash2V1 functions{
    sizeof(TyloInferDFlash2V1), TYLOINFER_DFLASH2_INTERFACE_VERSION, select_cuda, verification_width, initial_width,
    plan_with_history};
const void* TYLOINFER_PLUGIN_CALL get_interface(const char* name, uint32_t version) noexcept {
    return name && std::strcmp(name, TYLOINFER_DFLASH2_INTERFACE) == 0 && version == TYLOINFER_DFLASH2_INTERFACE_VERSION
               ? &functions
               : nullptr;
}
const TyloInferPluginV1 plugin{sizeof(TyloInferPluginV1),
                               TYLOINFER_PLUGIN_ABI,
                               TYLOINFER_PLUGIN_CUDA,
                               CUDART_VERSION / 1000,
                               "dflash2",
                               "1.0.0",
                               probe,
                               get_interface};
} // namespace

extern "C" TYLOINFER_PLUGIN_EXPORT const TyloInferPluginV1* TYLOINFER_PLUGIN_CALL
tyloinfer_optimization_query(const TyloInferPluginHostV1* host) noexcept {
    if (!host || host->struct_size < sizeof(TyloInferPluginHostV1) || host->abi_version != TYLOINFER_PLUGIN_ABI ||
        host->pointer_bits != sizeof(void*) * 8 || host->cuda_runtime_major != CUDART_VERSION / 1000)
        return nullptr;
    return &plugin;
}
