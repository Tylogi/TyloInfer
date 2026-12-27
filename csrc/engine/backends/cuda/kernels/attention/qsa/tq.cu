#include "tq.h"
#include "resident_append.h"
#include "tq_capability.h"
#include "../../dependent_launch.cuh"
#define GGML_COMMON_DECL_CUDA
#include "engine/tensor/encoding/ggml/src/ggml-common.h"
#include "../../projection/gguf/quantize.cuh"
#include "../../warp_sums.cuh"
#include "../../block_hadamard.cuh"
#include <cuda_fp16.h>
#include <math_constants.h>
#include <mma.h>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <climits>
#include <algorithm>
#include "tq_indexer.cuh"
#include "tq_indexer_integer.cuh"

namespace tyloinfer::qsa {
namespace {
__global__ void publish_blocks(uint64_t* table, const int32_t* ids, const uint64_t* records, uint64_t* previous,
                               int count) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= count)
        return;
    // Classic device atomics preserve the publication order without the
    // Windows cuda::atomic header's otherwise unnecessary SM70 build floor.
    __threadfence();
    const auto old = atomicExch(reinterpret_cast<unsigned long long*>(table + ids[at]),
                                static_cast<unsigned long long>(records[at]));
    __threadfence();
    if (previous)
        previous[at] = old;
}
__global__ void snapshot_blocks(const uint64_t* table, const SelectedBlock* selected, TqBlockView* out, int total) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= total)
        return;
    const auto block = selected[at];
    if (block.id < 0 || !block.token_mask) {
        out[at] = TqBlockView{};
        return;
    }
    const auto address =
        atomicCAS(reinterpret_cast<unsigned long long*>(const_cast<uint64_t*>(table) + block.id), 0ULL, 0ULL);
    __threadfence();
    // Every selected logical block must have a recent or historical image.
    // A missing record is a violated residency invariant, never a zero KV row.
    if (!address) {
        asm volatile("trap;");
        return;
    }
    out[at] = *reinterpret_cast<const TqBlockView*>(address);
}
__device__ float warp_sum(float value) {
    for (int d = 16; d; d /= 2)
        value += __shfl_xor_sync(0xffffffff, value, d);
    return value;
}
__device__ float warp_min(float value) {
    for (int d = 16; d; d /= 2)
        value = fminf(value, __shfl_xor_sync(0xffffffff, value, d));
    return value;
}
__device__ float warp_max(float value) {
    for (int d = 16; d; d /= 2)
        value = fmaxf(value, __shfl_xor_sync(0xffffffff, value, d));
    return value;
}

template <int W>
__global__ void restore_modes(const float* keys, const float* values, const float* ks, const float* vs, float* out_k,
                              float* out_v, int heads, int width) {
    const int d = threadIdx.x, head = blockIdx.x, block = blockIdx.y, kind = blockIdx.z;
    const float* input = kind ? values : keys;
    const float* signs = kind ? vs : ks;
    float* output = kind ? out_v : out_k;
    __shared__ float work[4 * W];
    float modes[4];
    for (int m = 0; m < 4; ++m)
        modes[m] = input[((int64_t(block) * heads + head) * 4 + m) * W + d];
    tyloi::cuda::hadamard::transform<W>(modes, work);
    if (d < width)
        for (int t = 0; t < 4; ++t) {
            float x = 0;
            for (int m = 0; m < 4; ++m)
                x += ((__popc(unsigned(t & m)) & 1) ? -.5f : .5f) * modes[m];
            output[((int64_t(block) * 4 + t) * heads + head) * width + d] = x * rsqrtf(float(W)) * signs[d];
        }
}
__global__ void group_selected(const int32_t* tokens, SelectedBlock* blocks, int columns, int count, int total) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at >= total)
        return;
    const int q = at / count, slot = at % count;
    SelectedBlock result;
    for (int j = 0; j < 4 && slot * 4 + j < columns; ++j) {
        const int token = tokens[int64_t(q) * columns + slot * 4 + j];
        if (token < 0)
            continue;
        const int id = token / 4;
        if (result.id >= 0 && result.id != id) {
            asm volatile("trap;");
            return;
        }
        result.id = id;
        result.token_mask |= 1u << (token & 3);
    }
    blocks[at] = result;
}
__device__ float read_input(const void* x, bool fp16, int64_t at) {
    return fp16 ? __half2float(reinterpret_cast<const half*>(x)[at]) : reinterpret_cast<const float*>(x)[at];
}
__global__ void stage_append(const void* keys, const void* values, const void* index, bool kh, bool vh, bool ih,
                             const float* old_k, const float* old_v, const float* old_i, float* k, float* v, float* raw,
                             int tokens, int prior, int heads, int width, int iw, int64_t kt, int64_t ks, int64_t vt,
                             int64_t vs, int64_t it, const int64_t* position = nullptr, int staged = 0,
                             PendingPoolPositions pool = {}) {
    if (position)
        prior = int(*position & 3);
    const int64_t at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x, channels = int64_t(heads) * width,
                  cols = 2 * channels + iw;
    if (pool.starts && at < int64_t(pool.axes) * (staged / 4)) {
        const int blocks = staged / 4, axis = int(at) / blocks, block = int(at) % blocks;
        const int offset = min(max(block * 4 - prior, 0), tokens - 1);
        auto value = pool.absolute[axis * pool.axis_stride + offset * pool.token_stride];
        if (!block)
            value = pool.previous[3] > 0 ? pool.previous[axis] : value - prior;
        pool.starts[at] = value;
    }
    if (at >= int64_t(position ? staged : tokens + prior) * cols)
        return;
    const auto row = at / cols, col = at % cols;
    if (row >= tokens + prior) {
        if (col < channels)
            k[row * channels + col] = 0;
        else if (col < 2 * channels)
            v[row * channels + col - channels] = 0;
        else
            raw[row * iw + col - 2 * channels] = 0;
        return;
    }
    if (col < channels)
        k[row * channels + col] = row < prior
                                      ? old_k[row * channels + col]
                                      : read_input(keys, kh, (row - prior) * kt + (col / width) * ks + col % width);
    else if (col < 2 * channels) {
        const auto d = col - channels;
        v[row * channels + d] = row < prior ? old_v[row * channels + d]
                                            : read_input(values, vh, (row - prior) * vt + (d / width) * vs + d % width);
    } else {
        const auto d = col - 2 * channels;
        raw[row * iw + d] = row < prior ? old_i[row * iw + d] : read_input(index, ih, (row - prior) * it + d);
    }
}
__global__ void commit_tail(const float* k, const float* v, const float* raw, float* out_k, float* out_v, float* out_i,
                            int tokens, int remainder, int channels, int iw) {
    const int64_t at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x, cols = int64_t(2) * channels + iw;
    if (at >= int64_t(remainder) * cols)
        return;
    const auto row = at / cols, col = at % cols, source = tokens - remainder + row;
    if (col < channels)
        out_k[row * channels + col] = k[source * channels + col];
    else if (col < 2LL * channels)
        out_v[row * channels + col - channels] = v[source * channels + col - channels];
    else
        out_i[row * iw + col - 2 * channels] = raw[source * iw + col - 2 * channels];
}
__global__ void pack_archive(const uint8_t* k, const uint8_t* v, const float* raw, uint8_t* output, int64_t bytes,
                             int64_t values) {
    const auto at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at < bytes)
        output[at] = k[at];
    else if (at < 2 * bytes)
        output[at] = v[at - bytes];
    else if (at - 2 * bytes < values)
        reinterpret_cast<half*>(output + 2 * bytes)[at - 2 * bytes] = __float2half_rn(raw[at - 2 * bytes]);
}
__global__ void archive_indexer(const int16_t* codes, const uint16_t* scales, const int16_t* zero, uint16_t* output,
                                int width, int64_t start, const int64_t* position, bool complete_only) {
    if (complete_only && ((*position & 3) != 3))
        return;
    const auto block = position ? *position / 4 : start + blockIdx.x;
    auto* destination = output + int64_t(blockIdx.x) * (width + 2);
    for (int d = threadIdx.x; d < width; d += blockDim.x)
        destination[d] = uint16_t(codes[block * width + d]);
    if (!threadIdx.x) {
        destination[width] = scales[block];
        destination[width + 1] = uint16_t(zero[block]);
    }
}
__global__ void copy_pending_tail(PendingTail source, PendingTail destination, int64_t keys, int64_t rotated,
                                  int64_t index) {
    auto at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at < keys) {
        destination.key[at] = source.key[at];
        return;
    }
    at -= keys;
    if (at < keys) {
        destination.value[at] = source.value[at];
        return;
    }
    at -= keys;
    if (at < rotated) {
        destination.rotated_key[at] = source.rotated_key[at];
        return;
    }
    at -= rotated;
    if (at < rotated) {
        destination.rotated_value[at] = source.rotated_value[at];
        return;
    }
    at -= rotated;
    if (at < index)
        destination.index[at] = source.index[at];
}
__global__ void publish_graph_batch(PendingBatchPublication b) {
    const auto at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto first = *b.position / 4;
    const int staged = int(*b.position & 3) + b.tokens, complete = staged / 4, remainder = staged % 4;
    const int64_t channels = int64_t(b.heads) * b.width;
    const int64_t record_bytes =
        2LL * b.image_bytes + 8LL * b.index_width + (b.archive_index ? 2LL * (b.index_width + 2) : 0);
    if (at < int64_t(complete) * record_bytes) {
        const auto block = at / record_bytes, offset = at % record_bytes;
        const auto destination = b.destinations[(first + block) % b.destination_slots];
        uint8_t value = 0;
        if (offset < b.image_bytes) {
            value = b.keys[block * b.image_bytes + offset];
            const_cast<uint8_t*>(destination.key)[offset] = value;
        } else if (offset < 2LL * b.image_bytes) {
            value = b.values[block * b.image_bytes + offset - b.image_bytes];
            const_cast<uint8_t*>(destination.value)[offset - b.image_bytes] = value;
        } else if (offset < 2LL * b.image_bytes + 8LL * b.index_width) {
            const auto d = offset - 2LL * b.image_bytes;
            const auto bits = __half_as_ushort(__float2half_rn(b.raw_index[block * 4 * b.index_width + d / 2]));
            value = uint8_t(bits >> ((d & 1) * 8));
        } else {
            const auto d = offset - 2LL * b.image_bytes - 8LL * b.index_width;
            const auto id = first + block;
            if (d < 2LL * b.index_width)
                value = reinterpret_cast<const uint8_t*>(b.index_codes + id * b.index_width)[d];
            else if (d < 2LL * b.index_width + 2)
                value = reinterpret_cast<const uint8_t*>(b.index_scales + id)[d - 2LL * b.index_width];
            else
                value = reinterpret_cast<const uint8_t*>(b.index_zero + id)[d - 2LL * b.index_width - 2];
        }
        b.archive[at] = value;
    }
    if (at < complete)
        b.views[first + at] = b.destinations[(first + at) % b.destination_slots];
    if (!at && remainder) {
        const auto stride = 4LL * b.heads * b.padded_width;
        b.views[first + complete] = {reinterpret_cast<const uint8_t*>(b.fp16_keys + complete * stride),
                                     reinterpret_cast<const uint8_t*>(b.fp16_values + complete * stride), 0, 0};
    }
    const auto columns = 2 * channels + b.index_width;
    if (at < int64_t(remainder) * columns) {
        const auto row = at / columns, col = at % columns, source = staged - remainder + row;
        if (col < channels)
            b.tail.key[row * channels + col] = b.raw_keys[source * channels + col];
        else if (col < 2 * channels)
            b.tail.value[row * channels + col - channels] = b.raw_values[source * channels + col - channels];
        else
            b.tail.index[row * b.index_width + col - 2 * channels] =
                b.raw_index[source * b.index_width + col - 2 * channels];
    }
    // The causal pass commits rotations from the raw tail and immutable seed.
}
__device__ __forceinline__ float mix_mode(const float (&x)[4], int mode) {
    float value = 0;
#pragma unroll
    for (int t = 0; t < 4; ++t)
        value += ((__popc(unsigned(t & mode)) & 1) ? -.5f : .5f) * x[t];
    return value;
}

// Complete blocks always mix before rotation. Reuse this order for a
// single append crossing the block boundary, including after a restore.
template <int W> __device__ __forceinline__ void complete_modes(const float (&x)[4], float (&modes)[4], float* work) {
#pragma unroll
    for (int m = 0; m < 4; ++m)
        modes[m] = mix_mode(x, m);
    tyloi::cuda::hadamard::transform<W>(modes, work);
#pragma unroll
    for (int m = 0; m < 4; ++m)
        modes[m] *= rsqrtf(float(W));
}

template <int W, bool F16>
__device__ __forceinline__ void block_modes(const void* input, const float* signs, int block, int head, int tokens,
                                            int heads, int width, float (&modes)[4], float* work,
                                            float* rotated = nullptr) {
    const int d = threadIdx.x;
    float x[4];
#pragma unroll
    for (int t = 0; t < 4; ++t) {
        const int token = block * 4 + t;
        const auto at = (int64_t(token) * heads + head) * width + d;
        x[t] = token < tokens && d < width ? read_input(input, F16, at) * signs[d] : 0.f;
    }
    if (block * 4 + 3 < tokens) {
        complete_modes<W>(x, modes, work);
        if (rotated)
            for (int t = 0; t < 4; ++t)
                x[t] = mix_mode(modes, t);
    } else {
        // Keep pending tokens in the same basis as incremental append.
        tyloi::cuda::hadamard::transform<W>(x, work);
        for (int t = 0; t < 4; ++t)
            x[t] *= rsqrtf(float(W));
        for (int m = 0; m < 4; ++m)
            modes[m] = mix_mode(x, m);
    }
    if (rotated)
        for (int t = 0; t < 4; ++t)
            rotated[((int64_t(block) * 4 + t) * heads + head) * W + d] = x[t];
}

template <int W>
__device__ __forceinline__ void rotate_query_row(const void* input, const float* signs, float* output, int row,
                                                 int heads, int width, int64_t token_stride, int64_t head_stride,
                                                 bool fp16, float* work) {
    const int d = threadIdx.x, token = row / heads, head = row % heads;
    const auto offset = int64_t(token) * token_stride + int64_t(head) * head_stride;
    float x = d < width ? read_input(input, fp16, offset + d) * signs[d] : 0.f;
    x = tyloi::cuda::hadamard::transform<W>(x, work);
    output[int64_t(row) * W + d] = x * rsqrtf(float(W));
}

__device__ __forceinline__ void snapshot_causal_pending(const PendingBatchCausalViews& b, int64_t at) {
    if (at >= int64_t(b.queries) * b.selected_blocks)
        return;
    const auto query = at / b.selected_blocks, position = b.query_positions[query];
    auto selected = b.selected[at];
    if (b.staged_selected) {
        // Each partial query sees its own reconstructed block after the
        // canonical rows. Preserve the original mask and logical boundary.
        const bool partial = (position & 3) != 3;
        const auto alias = b.prefix_base + int(query);
        if (at % b.selected_blocks == 0)
            b.staged_positions[query] = partial ? int64_t(alias) * 4 + (position & 3) : position;
        if (selected.id > position / 4)
            selected = {};
        else if (partial && selected.id == position / 4)
            selected.id = alias;
        b.staged_selected[at] = selected;
        return;
    }
    if (selected.id < 0 || !selected.token_mask) {
        b.views[at] = TqBlockView{};
        return;
    }
    if ((position & 3) != 3 && selected.id == position / 4) {
        const auto offset = query * b.heads * 4 * b.padded_width;
        b.views[at] = {reinterpret_cast<const uint8_t*>(b.keys + offset),
                       reinterpret_cast<const uint8_t*>(b.values + offset), 0, 0};
    } else
        b.views[at] = b.source_views[b.source_snapshots ? at : selected.id];
}

// View construction only publishes addresses. The pending images and rotated
// queries are consumed by the next kernel, so these tiles may run independently.
template <int W> __global__ void prepare_causal_pending(PendingBatchCausalViews b, int images, int rotations) {
    __shared__ float work[W];
    const int tile = int(blockIdx.x);
    if (tile >= images) {
        const int row = tile - images;
        if (row < rotations)
            rotate_query_row<W>(b.query.input, b.key_signs, b.query.output, row, b.query.heads, b.width, b.query_stride,
                                b.query.head_stride, b.query.fp16, work);
        else
            snapshot_causal_pending(b, int64_t(row - rotations) * W + threadIdx.x);
        return;
    }
    const int d = threadIdx.x, kind = tile & 1;
    const int head = (tile / 2) % b.heads, query = (tile / 2) / b.heads;
    const bool commit = query == b.queries;
    const auto start = b.append_position ? *b.append_position : b.staged_begin;
    const auto position = commit ? start + b.tokens - 1 : b.query_positions[query];
    const int last = int(position & 3), prior = int(start & 3);
    if (last == 3)
        return; // Completed blocks keep their canonical representation.
    const auto block = position / 4, first = start / 4;
    const auto* input = kind ? b.raw_values : b.raw_keys;
    const auto* saved = kind ? b.previous_rotated_values : b.previous_rotated_keys;
    const auto* signs = kind ? b.value_signs : b.key_signs;
    float x[4];
    for (int t = 0; t < 4; ++t) {
        if (t > last) {
            x[t] = 0.f;
            continue;
        }
        if (block == first && t < prior) {
            x[t] = saved[(int64_t(t) * b.heads + head) * W + d];
            continue;
        }
        const auto row = (block - first) * 4 + t;
        const float value = d < b.width ? input[(row * b.heads + head) * b.width + d] : 0.f;
        // Retain the same per-token rotation as append_pending.
        float rotated = value * signs[d];
        rotated = tyloi::cuda::hadamard::transform<W>(rotated, work);
        if constexpr (W == 256)
            __syncthreads();
        x[t] = rotated * rsqrtf(float(W));
    }
    if (commit) {
        auto* output = kind ? b.committed_rotated_values : b.committed_rotated_keys;
        for (int t = 0; t <= last; ++t)
            output[(int64_t(t) * b.heads + head) * W + d] = x[t];
        return;
    }
    auto* pending = reinterpret_cast<half*>(kind ? b.values : b.keys);
    half modes[4];
    for (int m = 0; m < 4; ++m)
        modes[m] = __float2half_rn(mix_mode(x, m));
    for (int t = 0; t < 4; ++t) {
        half value = modes[t];
        if (b.staged_selected) {
            // Match stage_attention_blocks, including rounding the modes
            // before the inverse four-token transform.
            float sum = 0.f;
            for (int m = 0; m < 4; ++m)
                sum += ((__popc(unsigned(t & m)) & 1) ? -.5f : .5f) * __half2float(modes[m]);
            value = __float2half_rn(sum);
        }
        pending[((int64_t(query) * b.heads + head) * 4 + t) * W + d] = value;
    }
}

__device__ __forceinline__ void pending_ranges(float x, float* ranges, int d) {
    const float lo = warp_min(fminf(x, 0.f)), hi = warp_max(fmaxf(x, 0.f));
    if (!(d & 31)) {
        ranges[(d / 256) * 16 + (d % 256) / 32] = lo;
        ranges[(d / 256) * 16 + 8 + (d % 256) / 32] = hi;
    }
}
__device__ __forceinline__ void store_pending_row(float x, int row, int d, int rows, int kind, const TqBlockView& view,
                                                  uint8_t* archive, const float* ranges) {
    if (!(view.key_bits & 255u) && !(view.value_bits & 255u)) {
        const auto at = int64_t(row) * 256 + d;
        reinterpret_cast<half*>(const_cast<uint8_t*>(kind ? view.value : view.key))[at] = __float2half_rn(x);
        reinterpret_cast<half*>(archive + int64_t(kind) * rows * 512)[at] = __float2half_rn(x);
        return;
    }
    const int meta = (3 * rows + 3) & ~3, bytes = meta + 256 * rows;
    float low = 0, high = 0;
    for (int w = 0; w < 8; ++w) {
        low = fminf(low, ranges[w]);
        high = fmaxf(high, ranges[8 + w]);
    }
    const float step = fmaxf((high - low) / 255.f, 0x1p-24f);
    auto scale = __float2half_rn(step);
    if (__half2float(scale) < step)
        scale = __ushort_as_half(__half_as_ushort(scale) + 1);
    const float s = __half2float(scale);
    const int zero = max(-128, min(127, -128 - int(nearbyintf(low / s))));
    const auto code = uint8_t(int8_t(max(-128, min(127, int(nearbyintf(x / s)) + zero))));
    auto* image = const_cast<uint8_t*>(kind ? view.value : view.key);
    auto* saved = archive + kind * bytes;
    image[meta + row * 256 + d] = code;
    saved[meta + row * 256 + d] = code;
    if (!d) {
        reinterpret_cast<half*>(image)[row] = scale;
        reinterpret_cast<half*>(saved)[row] = scale;
        image[2 * rows + row] = uint8_t(int8_t(zero));
        saved[2 * rows + row] = uint8_t(int8_t(zero));
    }
    if (!row && d < meta - 3 * rows) {
        image[3 * rows + d] = 0;
        saved[3 * rows + d] = 0;
    }
}

template <int W, bool Query = false, bool Commit = false>
__global__ void append_pending(const void* keys, const void* values, const void* index, bool key_half, bool value_half,
                               bool index_half, const int64_t* position, float* tail_k, float* tail_v, float* tail_i,
                               float* rotated_k, float* rotated_v, const float* ks, const float* vs, half* pending_k,
                               half* pending_v, TqBlockView* views, int heads, int width, int iw, int64_t khs,
                               int64_t vhs, float* km, float* vm, const void* query, float* rotated_query,
                               int query_heads, int64_t qhs, bool query_half, PendingCommit commit) {
    const int d = threadIdx.x;
    if constexpr (Query)
        if (blockIdx.x >= 2 * heads) {
            const int head = blockIdx.x - 2 * heads;
            __shared__ float query_work[W];
            rotate_query_row<W>(query, ks, rotated_query, head, query_heads, width, 0, qhs, query_half, query_work);
            return;
        }
    const int head = Query ? int(blockIdx.x) % heads : int(blockIdx.x);
    const int kind = Query ? int(blockIdx.x) / heads : int(blockIdx.y), prior = int(*position & 3);
    auto* tail = kind ? tail_v : tail_k;
    const auto* signs = kind ? vs : ks;
    const auto value = d < width ? read_input(kind ? values : keys, kind ? value_half : key_half,
                                              int64_t(head) * (kind ? vhs : khs) + d)
                                 : 0.f;
    // Only the newly appended slot is mutated. Repeated warmup at the same
    // position leaves the committed prefix intact.
    if (d < width)
        tail[(int64_t(prior) * heads + head) * width + d] = value;
    if (!kind && !head)
        for (int i = d; i < iw; i += W)
            tail_i[prior * iw + i] = read_input(index, index_half, i);
    __shared__ float work[4 * W];
    float x[4], modes[4];
    if (prior == 3) {
        for (int t = 0; t < 3; ++t)
            x[t] = d < width ? tail[(int64_t(t) * heads + head) * width + d] * signs[d] : 0.f;
        x[3] = value * signs[d];
        complete_modes<W>(x, modes, work);
    } else {
        auto* saved = kind ? rotated_v : rotated_k;
        const float rotated = tyloi::cuda::hadamard::transform<W>(value * signs[d], work) * rsqrtf(float(W));
        saved[(int64_t(prior) * heads + head) * W + d] = rotated;
        for (int t = 0; t < 4; ++t)
            x[t] = t < prior ? saved[(int64_t(t) * heads + head) * W + d] : t == prior ? rotated : 0.f;
        for (int m = 0; m < 4; ++m)
            modes[m] = mix_mode(x, m);
    }
    auto* pending = kind ? pending_v : pending_k;
    for (int m = 0; m < 4; ++m) {
        const auto at = (int64_t(head) * 4 + m) * W + d;
        pending[at] = __float2half_rn(modes[m]);
        if (prior == 3 && km && vm)
            (kind ? vm : km)[at] = modes[m];
    }
    if constexpr (Commit)
        if (prior == 3) {
            const auto view = commit.destinations[(*position / 4) % commit.slots];
            const int rows = heads * 4 * (W / 256);
            const bool half_image = !(view.key_bits & 255u) && !(view.value_bits & 255u);
            if (!half_image) {
                if constexpr (W == 256)
                    __syncthreads();
                for (int m = 0; m < 4; ++m)
                    pending_ranges(modes[m], work + m * (W / 16), d);
                __syncthreads();
            }
            for (int m = 0; m < 4; ++m)
                store_pending_row(modes[m], (head * 4 + m) * (W / 256) + d / 256, d % 256, rows, kind, view,
                                  commit.archive, work + m * (W / 16) + (d / 256) * 16);
            if (!kind && !head) {
                const int bytes = half_image ? rows * 512 : ((3 * rows + 3) & ~3) + 256 * rows;
                for (int i = d; i < 4 * iw; i += W)
                    reinterpret_cast<half*>(commit.archive + 2 * bytes)[i] = __float2half_rn(tail_i[i]);
                if (!d)
                    views[*position / 4] = view;
            }
            return;
        }
    if (!kind && !head && !d)
        views[*position / 4] = {reinterpret_cast<const uint8_t*>(pending_k),
                                reinterpret_cast<const uint8_t*>(pending_v), 0, 0};
}

__global__ void finalize_pending(const float* km, const float* vm, const float* raw, const TqBlockView* destination,
                                 TqBlockView* views, const int64_t* position, uint8_t* archive, int rows, int iw,
                                 int slots, bool complete_only) {
    if (complete_only && ((*position & 3) != 3))
        return;
    const int row = blockIdx.x, kind = blockIdx.y, d = threadIdx.x;
    const auto view = destination[(*position / 4) % slots];
    const bool half_image = !(view.key_bits & 255u) && !(view.value_bits & 255u);
    const int bytes = half_image ? rows * 512 : ((3 * rows + 3) & ~3) + 256 * rows;
    const float x = (kind ? vm : km)[int64_t(row) * 256 + d];
    __shared__ float ranges[16];
    if (!half_image) {
        pending_ranges(x, ranges, d);
        __syncthreads();
    }
    store_pending_row(x, row, d, rows, kind, view, archive, ranges);
    if (!row && !kind) {
        for (int i = d; i < 4 * iw; i += 256)
            reinterpret_cast<half*>(archive + 2 * bytes)[i] = __float2half_rn(raw[i]);
        if (!d)
            views[*position / 4] = view;
    }
}
__global__ void initialize_destinations(uint8_t* payload, TqBlockView* output, int bytes, int slots,
                                        unsigned tag = 254) {
    const int id = blockIdx.x * blockDim.x + threadIdx.x;
    if (id >= slots)
        return;
    output[id] = {payload + int64_t(2 * id) * bytes, payload + int64_t(2 * id + 1) * bytes, tag, tag};
}
__global__ void publish_contiguous_views(TqBlockView base, TqBlockView* output, int bytes, int count) {
    const auto id = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id >= count)
        return;
    output[id] = {base.key + id * bytes, base.value + id * bytes, base.key_bits, base.value_bits};
}

template <int W, bool F16>
__global__ void prepare_modes(const void* keys, const void* values, const float* ks, const float* vs, float* km,
                              float* vm, half* pending_k, half* pending_v, int tokens, int heads, int width,
                              float* rotated_k, float* rotated_v) {
    const int d = threadIdx.x, head = blockIdx.x, block = blockIdx.y, kind = blockIdx.z;
    const auto* input = kind ? values : keys;
    const auto* signs = kind ? vs : ks;
    auto* output = kind ? vm : km;
    auto* pending = kind ? pending_v : pending_k;
    float modes[4];
    __shared__ float work[4 * W];
    block_modes<W, F16>(input, signs, block, head, tokens, heads, width, modes, work, kind ? rotated_v : rotated_k);
    for (int mode = 0; mode < 4; ++mode) {
        const auto at = ((int64_t(block) * heads + head) * 4 + mode) * W + d;
        const auto value = modes[mode];
        output[at] = value;
        if (pending)
            pending[at] = __float2half_rn(value);
    }
}

__device__ __forceinline__ float affine_value(float value) { return value; }
__device__ __forceinline__ float affine_value(half value) { return __half2float(value); }

template <bool Records, typename Input>
__device__ __forceinline__ void affine_encode_row(const Input* input, int16_t* output, uint16_t* scales, int16_t* zero,
                                                  int width, int64_t row, uint16_t* archive = nullptr) {
    const int lane = threadIdx.x;
    float lo = 0, hi = 0;
    for (int d = lane; d < width; d += 32) {
        const float x = affine_value(input[d]);
        lo = fminf(lo, x);
        hi = fmaxf(hi, x);
    }
    lo = warp_min(lo);
    hi = warp_max(hi);
    // Keep the range subtraction and reciprocal multiplication separately
    // rounded, including vectors exactly on an FP16 scale boundary.
    const float step = fmaxf(__fmul_rn(__fsub_rn(hi, lo), 1.f / 65535.f), 0x1p-24f);
    auto scale = __float2half_rn(step);
    if (__half2float(scale) < step)
        scale = __ushort_as_half(__half_as_ushort(scale) + 1);
    const float s = __half2float(scale);
    const int zp = max(-32768, min(32767, -32768 - int(nearbyintf(lo / s))));
    if (!lane) {
        if constexpr (Records) {
            output[row * (width + 2) + width] = int16_t(__half_as_ushort(scale));
            output[row * (width + 2) + width + 1] = int16_t(zp);
        } else {
            scales[row] = __half_as_ushort(scale);
            zero[row] = int16_t(zp);
        }
        if (archive) {
            archive[width] = __half_as_ushort(scale);
            archive[width + 1] = uint16_t(int16_t(zp));
        }
    }
    for (int d = lane; d < width; d += 32) {
        const float x = affine_value(input[d]);
        const int code = max(-32768, min(32767, int(nearbyintf(x / s)) + zp));
        output[int64_t(row) * (width + (Records ? 2 : 0)) + d] = int16_t(code);
        if (archive)
            archive[d] = uint16_t(int16_t(code));
    }
}

template <bool Records>
__global__ void affine_encode(const float* input, int16_t* output, uint16_t* scales, int16_t* zero, int width,
                              const int64_t* position = nullptr, int capacity = INT_MAX, bool complete_only = false,
                              uint16_t* archive = nullptr) {
    if (complete_only && ((*position & 3) != 3))
        return;
    const int64_t input_row = blockIdx.x;
    const int64_t row = position ? *position / 4 + input_row : input_row;
    if (row >= 0 && row < capacity)
        affine_encode_row<Records>(input + input_row * width, output, scales, zero, width, row, archive);
}

// Use one grid for the projected keys, values and affine index records.
// A lane owns its destination and may have a different sequence length.
__global__ void append_resident_kernel(ResidentAppend packet) {
    const auto& lane = packet.lanes[blockIdx.z];
    const int token = int(blockIdx.y);
    if (token >= lane.tokens)
        return;
    const int64_t position = lane.positions[token];
    if (position < 0 || position >= lane.capacity || position >= lane.index_capacity)
        return;
    if (!blockIdx.x) {
        if (threadIdx.x >= 32)
            return;
        const auto first = token * packet.index_pitch;
        if (packet.half_index)
            affine_encode_row<true>(static_cast<const half*>(lane.index) + first, lane.records, nullptr, nullptr,
                                    packet.index_width, position);
        else
            affine_encode_row<true>(static_cast<const float*>(lane.index) + first, lane.records, nullptr, nullptr,
                                    packet.index_width, position);
        return;
    }
    const bool key = int(blockIdx.x) <= packet.heads;
    const int head = int(blockIdx.x) - 1 - (key ? 0 : packet.heads);
    const auto* source = key ? lane.keys : lane.values;
    const bool half_input = key ? packet.half_keys : packet.half_values;
    const auto from = token * (key ? packet.kt : packet.vt) + head * (key ? packet.kh : packet.vh);
    auto* target = (key ? lane.key_cache : lane.value_cache) +
                   head * (key ? lane.key_head_pitch : lane.value_head_pitch) + position * packet.width;
    for (int d = threadIdx.x; d < packet.width; d += blockDim.x)
        target[d] = half_input ? static_cast<const uint16_t*>(source)[from + d]
                               : __half_as_ushort(__float2half_rn(static_cast<const float*>(source)[from + d]));
}

template <typename Input>
__global__ void affine_encode_at(const Input* input, int64_t stride, int16_t* records, const void* positions,
                                 bool wide_positions, int width, int capacity) {
    const int64_t i = blockIdx.x;
    const int64_t row =
        wide_positions ? static_cast<const int64_t*>(positions)[i] : static_cast<const int32_t*>(positions)[i];
    if (row >= 0 && row < capacity)
        affine_encode_row<true>(input + i * stride, records, nullptr, nullptr, width, row);
}

// A single-query warp shares its query across four keys and four heads.
// Aligned pairs reduce input loads; scalar loads handle arbitrary alignment.
// Multi-query warps retain two keys and one head at a time to bound register
// lifetimes. Both paths accumulate in FP32 before descending XOR reductions.
constexpr int affine_score_threads = 256;
template <int QT, bool Records = false, bool Pairs = false, bool Weighted = false, int Threads = affine_score_threads,
          int SingleRows = 4, bool Fixed = false>
__global__ __launch_bounds__(Threads, QT == 1 ? 4 : 1) void affine_scores(
    const float* query, const int16_t* keys, const uint16_t* scales, const int16_t* zero, const int64_t* positions,
    float* output, int queries, int heads, int width, int blocks, int pool = 4, const float* head_weights = nullptr,
    bool reserve_tail = false) {
    if constexpr (Fixed) {
        heads = 4;
        width = 128;
    }
    constexpr int Rows = QT == 1 ? SingleRows : 2;
    const int lane = threadIdx.x & 31, base = (blockIdx.x * (Threads / 32) + threadIdx.x / 32) * Rows,
              first = blockIdx.y * QT;
    if (base >= blocks)
        return;
    if constexpr (Weighted) {
        const auto batch = int64_t(blockIdx.z);
        query += batch * queries * heads * width;
        keys += batch * blocks * (width + 2);
        positions += batch * queries;
        output += batch * queries * blocks;
        head_weights += batch * queries * heads;
    }
    // Unpacked index rows each represent four tokens.
    const int pooling = Records ? pool : 4;
    bool active[QT][Rows];
    bool any = false;
#pragma unroll
    for (int q = 0; q < QT; ++q) {
        int64_t limit = 0;
        if (first + q < queries) {
            if constexpr (Weighted) {
                const auto position = positions[first + q];
                if (position >= 0)
                    limit = int64_t((uint64_t(position) + !reserve_tail) / pooling);
            } else
                limit = positions ? (positions[first + q] + 1) / pooling : blocks;
        }
#pragma unroll
        for (int r = 0; r < Rows; ++r) {
            active[q][r] = first + q < queries && base + r < blocks && base + r < limit;
            any |= active[q][r];
        }
    }
    if (!any) {
        if (!lane)
            for (int q = 0; q < QT; ++q)
                if (first + q < queries)
                    for (int r = 0; r < Rows; ++r)
                        if (base + r < blocks)
                            output[int64_t(first + q) * blocks + base + r] = -CUDART_INF_F;
        return;
    }
    const int stride = width + (Records ? 2 : 0);
    float scale[Rows];
    int zp[Rows];
#pragma unroll
    for (int r = 0; r < Rows; ++r) {
        scale[r] = base + r < blocks
                       ? __half2float(__ushort_as_half(Records ? uint16_t(keys[int64_t(base + r) * stride + width])
                                                               : scales[base + r]))
                       : 0.f;
        zp[r] = base + r < blocks ? (Records ? keys[int64_t(base + r) * stride + width + 1] : zero[base + r]) : 0;
    }
    constexpr int HT = QT == 1 ? 4 : 1;
    float score[QT][Rows] = {};
    for (int first_head = 0; first_head < heads; first_head += HT) {
        float dot[QT][HT][Rows] = {};
        if constexpr (Pairs) {
            for (int d = 2 * lane; d < width; d += 64) {
                float k0[Rows], k1[Rows];
#pragma unroll
                for (int r = 0; r < Rows; ++r) {
                    short2 packed{};
                    if (base + r < blocks) {
                        const auto* pointer = keys + int64_t(base + r) * stride + d;
                        packed = *reinterpret_cast<const short2*>(pointer);
                    }
                    k0[r] = float(int(packed.x) - zp[r]) * scale[r];
                    k1[r] = float(int(packed.y) - zp[r]) * scale[r];
                }
#pragma unroll
                for (int q = 0; q < QT; ++q)
                    if (first + q < queries) {
#pragma unroll
                        for (int h = 0; h < HT; ++h)
                            if (first_head + h < heads) {
                                const auto* pointer = query + (int64_t(first + q) * heads + first_head + h) * width + d;
                                const auto x = *reinterpret_cast<const float2*>(pointer);
#pragma unroll
                                for (int r = 0; r < Rows; ++r)
                                    if (QT == 1 || active[q][r]) {
                                        dot[q][h][r] = fmaf(x.x, k0[r], dot[q][h][r]);
                                        dot[q][h][r] = fmaf(x.y, k1[r], dot[q][h][r]);
                                    }
                            }
                    }
            }
        } else {
            for (int d = lane; d < width; d += 32) {
                float k[Rows];
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    k[r] =
                        base + r < blocks ? float(int(keys[int64_t(base + r) * stride + d]) - zp[r]) * scale[r] : 0.f;
#pragma unroll
                for (int q = 0; q < QT; ++q)
                    if (first + q < queries) {
#pragma unroll
                        for (int h = 0; h < HT; ++h)
                            if (first_head + h < heads) {
                                const float x = query[(int64_t(first + q) * heads + first_head + h) * width + d];
#pragma unroll
                                // Singleton masks are applied at publication. Keeping
                                // their predicates outside the FMA loop reduces live
                                // registers without changing any active score's order.
                                for (int r = 0; r < Rows; ++r)
                                    if (QT == 1 || active[q][r])
                                        dot[q][h][r] = fmaf(x, k[r], dot[q][h][r]);
                            }
                    }
            }
        }
        if constexpr (QT == 1) {
#pragma unroll
            for (int r = 0; r < Rows; ++r) {
                float heads_dot[HT];
#pragma unroll
                for (int h = 0; h < HT; ++h)
                    heads_dot[h] = dot[0][h][r];
                const float positive = fmaxf(tyloi::cuda::warp_sums::reduce<HT>(heads_dot, lane), 0.f);
// Retain the head accumulation order after sharing the
// pairwise warp reduction across its independent outputs.
#pragma unroll
                for (int h = 0; h < HT; ++h)
                    if (first_head + h < heads) {
                        const float value = __shfl_sync(0xffffffffu, positive, tyloi::cuda::warp_sums::owner<HT>(h));
                        if constexpr (Weighted) {
                            const float weight =
                                first < queries ? head_weights[int64_t(first) * heads + first_head + h] : 0.f;
                            score[0][r] = fmaf(value, weight, score[0][r]);
                        } else
                            score[0][r] += value;
                    }
            }
        } else {
#pragma unroll
            for (int q = 0; q < QT; ++q) {
#pragma unroll
                for (int h = 0; h < HT; ++h)
                    if (QT != 1 || first_head + h < heads) {
                        float weight = 1.f;
                        if constexpr (Weighted)
                            weight =
                                first + q < queries ? head_weights[int64_t(first + q) * heads + first_head + h] : 0.f;
#pragma unroll
                        for (int r = 0; r < Rows; ++r) {
                            const float positive = fmaxf(warp_sum(dot[q][h][r]), 0.f);
                            if constexpr (Weighted)
                                score[q][r] = fmaf(positive, weight, score[q][r]);
                            else
                                score[q][r] += positive;
                        }
                    }
            }
        }
    }
    if (!lane) {
#pragma unroll
        for (int q = 0; q < QT; ++q)
            if (first + q < queries) {
#pragma unroll
                for (int r = 0; r < Rows; ++r)
                    if (base + r < blocks)
                        output[int64_t(first + q) * blocks + base + r] =
                            active[q][r] ? score[q][r] * (Weighted  ? rsqrtf(float(width) * heads)
                                                          : Records ? rsqrtf(float(width))
                                                                    : 1.f)
                                         : -CUDART_INF_F;
            }
    }
}

template <bool Records = false>
static int launch_affine_scores_pairs(const float* query, const int16_t* keys, const uint16_t* scales,
                                      const int16_t* zero, const int64_t* positions, float* output, int queries,
                                      int heads, int width, int blocks, cudaStream_t stream, int pool = 4) {
    // Every key row and query head must preserve short2/float2 alignment.
    if (queries != 1 || (width & 1) || (reinterpret_cast<std::uintptr_t>(keys) & 3u) ||
        (reinterpret_cast<std::uintptr_t>(query) & 7u))
        return int(cudaErrorNotSupported);
    // Four independent key warps expose the singleton index work to more
    // SMs while keeping every lane FMA and descending-XOR reduction intact.
    if (heads == 4 && width == 128)
        affine_scores<1, Records, true, false, 128, 1, true><<<unsigned((int64_t(blocks) + 3) / 4), 128, 0, stream>>>(
            query, keys, scales, zero, positions, output, queries, heads, width, blocks, pool);
    else
        affine_scores<1, Records, true, false, 128, 1><<<unsigned((int64_t(blocks) + 3) / 4), 128, 0, stream>>>(
            query, keys, scales, zero, positions, output, queries, heads, width, blocks, pool);
    const auto status = cudaGetLastError();
    if (status == cudaSuccess)
        if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
            static std::atomic<bool> reported{false};
            if (!reported.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr,
                             "native_indexer_affine16_pairs actual_match=1 queries=%d blocks=%d heads=%d width=%d "
                             "records=%d vector_coordinates=2 fp32=1\n",
                             queries, blocks, heads, width, int(Records));
        }
    return int(status);
}

__global__ void affine_record_decode(const int16_t* records, float* output, int rows, int width) {
    const auto at = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= int64_t(rows) * width)
        return;
    const auto row = at / width;
    const auto* record = records + row * (width + 2);
    output[at] = float(int(record[at % width]) - int(record[width + 1])) *
                 __half2float(__ushort_as_half(uint16_t(record[width])));
}

__global__ void online8(const float* input, const half* book, const uint8_t* candidates, int bins, float bin_min,
                        float bin_step, float book_rms, float relative, half* anchors, uint8_t* payload, uint8_t* trace,
                        float* sse) {
    const int tid = threadIdx.x, row = blockIdx.x, lane = tid & 31, warp = tid / 32;
    const float x = input[int64_t(row) * 256 + tid];
    __shared__ float old[256], sums[8], cross[8], targets[256], scale;
    __shared__ unsigned long long minimum[8];
    __shared__ int boundary;
    float energy = warp_sum(x * x);
    if (!lane)
        sums[warp] = energy;
    __syncthreads();
    if (!tid) {
        float total = 0;
        for (int w = 0; w < 8; ++w)
            total += sums[w];
        const float anchor = fmaxf(sqrtf(total / 256) / book_rms / relative, 0x1p-24f);
        anchors[row] = __float2half_rn(anchor);
        scale = total > 0 ? __half2float(anchors[row]) * relative : 1.f;
    }
    __syncthreads();
    targets[tid] = x / scale;
    __syncthreads();
    auto* history = trace + int64_t(row) * 256 * 256;
    auto* symbols = payload + int64_t(row) * 256;
    for (int pass = 0; pass < 2; ++pass) {
        old[tid] = (pass && tid != boundary) ? CUDART_INF_F : 0;
        __syncthreads();
        const int steps = pass ? 256 : 32;
        for (int t = 0; t < steps; ++t) {
            const float target = targets[pass ? t : 224 + t];
            const int bin = max(0, min(bins - 1, int(nearbyintf((target - bin_min) / bin_step))));
            const auto packed_choices =
                *reinterpret_cast<const unsigned long long*>(candidates + (int64_t(bin) * 256 + tid) * 8);
            float best = CUDART_INF_F;
            int predecessor = 0;
#pragma unroll
            for (int c = 0; c < 8; ++c) {
                const int previous = int((packed_choices >> (c * 8)) & 255);
                const float delta = __half2float(book[(previous << 8) | tid]) - target;
                const float cost = fmaf(delta, delta, old[previous]);
                if (cost < best) {
                    best = cost;
                    predecessor = previous;
                }
            }
            __syncthreads();
            old[tid] = best;
            if (pass)
                history[t * 256 + tid] = uint8_t(predecessor);
            __syncthreads();
        }
        if (!pass) {
            auto key = (static_cast<unsigned long long>(__float_as_uint(old[tid])) << 32) | unsigned(tid);
            for (int d = 16; d; d /= 2)
                key = min(key, __shfl_down_sync(0xffffffff, key, d));
            if (!lane)
                minimum[warp] = key;
            __syncthreads();
            if (!tid) {
                auto best = minimum[0];
                for (int w = 1; w < 8; ++w)
                    best = min(best, minimum[w]);
                boundary = int(best & 255);
            }
            __syncthreads();
        }
    }
    if (!tid) {
        // The endpoint equals the starting symbol, so all stored states are
        // closed inside this 256-element ring; no cross-block state is hidden.
        int state = boundary;
        for (int t = 255; t >= 0; --t) {
            symbols[255 - t] = uint8_t(state);
            state = history[t * 256 + state];
        }
    }
    __syncthreads();
    const int low = symbols[255 - tid], high = symbols[(256 - tid) & 255];
    const float y = __half2float(book[(high << 8) | low]);
    float numerator = warp_sum(x * y), denominator = warp_sum(y * y);
    if (!lane) {
        cross[warp] = numerator;
        sums[warp] = denominator;
    }
    __syncthreads();
    if (!tid) {
        float a = 0, b = 0;
        for (int w = 0; w < 8; ++w) {
            a += cross[w];
            b += sums[w];
        }
        const auto anchor = __float2half_rn(a > 0 ? fmaxf(a / fmaxf(b * relative, 1e-30f), 0x1p-24f) : 0.f);
        anchors[row] = anchor;
        scale = __half2float(anchor) * relative;
    }
    __syncthreads();
    const float error = x - __half2float(__float2half_rn(y * scale));
    const float loss = warp_sum(error * error);
    if (!lane)
        sums[warp] = loss;
    __syncthreads();
    if (!tid) {
        float total = 0;
        for (int w = 0; w < 8; ++w)
            total += sums[w];
        sse[row] = total;
    }
}

__device__ int row_bits(const uint8_t* data, int rows, int row, int uniform) {
    if (uniform != 255)
        return uniform;
    const auto* map = data + 2 * rows + (rows + 1) / 2;
    const int bit = 3 * row, byte = bit / 8, shift = bit & 7;
    unsigned code = map[byte] >> shift;
    if (shift > 5)
        code |= unsigned(map[byte + 1]) << (8 - shift);
    return 1 + (code & 7);
}

template <int W, bool F16, bool Graph = false>
__global__ void prepare_images(const void* keys, const void* values, const float* ks, const float* vs,
                               uint8_t* key_images, uint8_t* value_images, int tokens, int heads, int width,
                               const int64_t* position = nullptr, half* fp16_k = nullptr, half* fp16_v = nullptr) {
    const int d = threadIdx.x, head = blockIdx.x, block = blockIdx.y, kind = blockIdx.z;
    if constexpr (Graph) {
        tokens += int(*position & 3);
        if (block * 4 >= tokens)
            return;
    }
    const auto* input = kind ? values : keys;
    const auto* signs = kind ? vs : ks;
    float y[4];
    __shared__ float work[4 * W], ranges[8 * 32];
    block_modes<W, F16>(input, signs, block, head, tokens, heads, width, y, work);
    if constexpr (Graph) {
        if (!key_images || block * 4 + 3 >= tokens) {
            auto* image = kind ? fp16_v : fp16_k;
            for (int m = 0; m < 4; ++m)
                image[((int64_t(block) * heads + head) * 4 + m) * W + d] = __float2half_rn(y[m]);
            return;
        }
    }
    const int ring = d / 256, lane = d & 31, warp = d / 32;
    for (int m = 0; m < 4; ++m) {
        const float lo = warp_min(fminf(y[m], 0.f)), hi = warp_max(fmaxf(y[m], 0.f));
        if (!lane) {
            ranges[m * 64 + warp] = lo;
            ranges[m * 64 + 32 + warp] = hi;
        }
    }
    __syncthreads();
    const int rows = heads * 4 * (W / 256), meta = (3 * rows + 3) & ~3;
    auto* image = (kind ? value_images : key_images) + int64_t(block) * (meta + rows * 256);
    for (int m = 0; m < 4; ++m) {
        float lo = 0, hi = 0;
        for (int w = ring * 8; w < (ring + 1) * 8; ++w) {
            lo = fminf(lo, ranges[m * 64 + w]);
            hi = fmaxf(hi, ranges[m * 64 + 32 + w]);
        }
        const float step = fmaxf((hi - lo) / 255.f, 0x1p-24f);
        auto scale = __float2half_rn(step);
        if (__half2float(scale) < step)
            scale = __ushort_as_half(__half_as_ushort(scale) + 1);
        const float s = __half2float(scale);
        const int zero = max(-128, min(127, -128 - int(nearbyintf(lo / s))));
        const int row = (head * 4 + m) * (W / 256) + ring;
        if (!(d & 255)) {
            reinterpret_cast<half*>(image)[row] = scale;
            image[2 * rows + row] = uint8_t(int8_t(zero));
        }
        image[meta + row * 256 + (d & 255)] = uint8_t(int8_t(max(-128, min(127, int(nearbyintf(y[m] / s)) + zero))));
    }
}

struct TqRowView {
    const uint32_t* words = nullptr;
    float scale = 0;
    int bits = 0;
};
__device__ TqRowView tq_row(const uint8_t* data, int uniform, int row, int rows, const half* relative) {
    const unsigned state_bits = unsigned(uniform) >> 8;
    uniform &= 255;
    if (!uniform)
        return {reinterpret_cast<const uint32_t*>(data + row * 512), 0, 0};
    if (uniform == 254) {
        const int meta = (3 * rows + 3) & ~3;
        const int zero = int(reinterpret_cast<const int8_t*>(data + 2 * rows)[row]);
        return {reinterpret_cast<const uint32_t*>(data + meta + row * 256),
                __half2float(reinterpret_cast<const half*>(data)[row]), 254 | ((zero + 128) << 8)};
    }
    const int bits = row_bits(data, rows, row, uniform);
    int offset = 0;
    if (uniform != 255)
        offset = row * 8 * bits;
    else
        for (int previous = 0; previous < row; ++previous)
            offset += 8 * row_bits(data, rows, previous, uniform);
    int metadata = 2 * rows + (rows + 1) / 2 + (uniform == 255 ? (3 * rows + 7) / 8 : 0);
    metadata = (metadata + 3) & ~3;
    const auto* words = reinterpret_cast<const uint32_t*>(data + metadata) + offset;
    const float anchor = __half2float(reinterpret_cast<const half*>(data)[row]);
    const auto selector = (data[2 * rows + row / 2] >> ((row & 1) * 4)) & 15;
    if (state_bits > 16) {
        asm volatile("trap;");
        return {};
    }
    return {words, __fmul_rn(anchor, __half2float(relative[selector])), bits | int(state_bits << 16)};
}
__device__ __forceinline__ float tq_state_value(uint32_t state, float scale) {
    const uint32_t product = state * 0x83dcd12du;
#if __CUDA_ARCH__ >= 610
    const unsigned sum = __dp4a(product, 0x01010101u, 0u);
#else
    const unsigned sum = (product & 255) + ((product >> 8) & 255) + ((product >> 16) & 255) + (product >> 24);
#endif
    const auto base = __float2half_rn(
        fmaf(float(sum + 1024), __half2float(__ushort_as_half(0x1eee)), __half2float(__ushort_as_half(0xc931))));
    return __half2float(__float2half_rn(__fmul_rn(__half2float(base), scale)));
}

__device__ __forceinline__ float tq_value(const TqRowView row, int col) {
    if (!row.bits)
        return __half2float(reinterpret_cast<const half*>(row.words)[col]);
    if ((row.bits & 255) == 254)
        return float(int(reinterpret_cast<const int8_t*>(row.words)[col]) - (row.bits >> 8) + 128) * row.scale;
    const auto* words = row.words;
    const auto bits = row.bits & 255;
    const int bit = (255 - col) * bits, word = bit / 32, shift = bit & 31;
    // word is already in [0,8*bits); only its successor can wrap. Avoid
    // variable integer division in every decoded K/V coordinate.
    const int next = word + 1;
    const auto lo = words[word], hi = words[next == 8 * bits ? 0 : next];
    const unsigned profile = unsigned(row.bits) >> 16;
    const uint32_t state = __funnelshift_r(lo, hi, shift) & ((1u << (profile ? profile : 16)) - 1);
    return tq_state_value(state, row.scale);
}

// Decode packed adjacent coordinates without expanding persistent KV.
__device__ __forceinline__ float4 tq_values4(const TqRowView row, int col) {
    if ((row.bits & 255) == 254) {
        const uint32_t x = row.words[col / 4];
        const int z = (row.bits >> 8) - 128;
        return make_float4(
            float(int(int8_t(x & 255)) - z) * row.scale, float(int(int8_t((x >> 8) & 255)) - z) * row.scale,
            float(int(int8_t((x >> 16) & 255)) - z) * row.scale, float(int(int8_t(x >> 24)) - z) * row.scale);
    }
    if (!row.bits) {
        const auto* x = reinterpret_cast<const half*>(row.words) + col;
        const half2 a = *reinterpret_cast<const half2*>(x), b = *reinterpret_cast<const half2*>(x + 2);
        const auto p = __half22float2(a), q = __half22float2(b);
        return make_float4(p.x, p.y, q.x, q.y);
    }
    const unsigned bits = unsigned(row.bits) & 255u, profile = unsigned(row.bits) >> 16;
    const unsigned state_bits = profile ? profile : 16u;
    const unsigned first = (252u - unsigned(col)) * bits, word = first / 32u, shift = first & 31u;
    // Four adjacent coordinates share a circular bitstream window. A rare
    // wide state/unaligned start spans three words and uses scalar reads.
    if (shift + 3u * bits + state_bits > 64u)
        return make_float4(tq_value(row, col), tq_value(row, col + 1), tq_value(row, col + 2), tq_value(row, col + 3));
    const auto lo = row.words[word], hi = row.words[word + 1u == 8u * bits ? 0u : word + 1u];
    const auto mask = (1u << state_bits) - 1u;
    float value[4];
#pragma unroll
    for (unsigned i = 0; i < 4; ++i) {
        const unsigned offset = shift + (3u - i) * bits;
        const auto state = (offset < 32u ? __funnelshift_r(lo, hi, offset) : (hi >> (offset - 32u))) & mask;
        value[i] = tq_state_value(state, row.scale);
    }
    return make_float4(value[0], value[1], value[2], value[3]);
}

__global__ void decode_modes(const TqBlockView* blocks, float* keys, float* values, const half* relative, int rows) {
    const int row = blockIdx.x % rows, block = blockIdx.x / rows, kind = blockIdx.y;
    const auto view = blocks[block];
    __shared__ TqRowView source;
    if (!threadIdx.x)
        source = tq_row(kind ? view.value : view.key, kind ? view.value_bits : view.key_bits, row, rows, relative);
    __syncthreads();
    (kind ? values : keys)[(int64_t(block) * rows + row) * 256 + threadIdx.x] = tq_value(source, threadIdx.x);
}

__global__ void clear_requested_blocks(uint32_t* requested, int count) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count)
        requested[i] = 0;
}
__global__ void mark_requested_blocks(const SelectedBlock* selected, uint32_t* requested, int64_t total, int count) {
    const int64_t i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= total)
        return;
    const auto b = selected[i];
    if (b.id >= 0 && b.id < count && b.token_mask)
        atomicExch(requested + b.id, 1u);
}

// Decode once for a batch, with the same FP32 H4 sum and final FP16
// rounding as sparse_attention_mma8. Layout: [block,head,token,padded].
template <int W>
__global__ void stage_attention_blocks(const TqBlockView* blocks, const half* relative, half* keys, half* values,
                                       int heads, const uint32_t* requested) {
    constexpr int Rings = W / 256;
    const int block = blockIdx.x / heads, head = blockIdx.x % heads, kind = blockIdx.y;
    if (!requested[block])
        return;
    const auto view = blocks[block];
    const auto* image = kind ? view.value : view.key;
    const auto flags = kind ? view.value_bits : view.key_bits;
    __shared__ TqRowView source[4 * Rings];
    if (threadIdx.x < 4 * Rings)
        source[threadIdx.x] =
            image ? tq_row(image, flags, head * 4 * Rings + threadIdx.x, heads * 4 * Rings, relative) : TqRowView{};
    __syncthreads();
    for (int d = 4 * threadIdx.x; d < W; d += 4 * blockDim.x) {
        float4 mode[4];
#pragma unroll
        for (int m = 0; m < 4; ++m)
            mode[m] = image ? tq_values4(source[m * Rings + d / 256], d & 255) : make_float4(0, 0, 0, 0);
#pragma unroll
        for (int t = 0; t < 4; ++t) {
            float4 a = make_float4(0, 0, 0, 0);
#pragma unroll
            for (int m = 0; m < 4; ++m) {
                const float sign = (__popc(unsigned(t & m)) & 1) ? -.5f : .5f;
                a.x += sign * mode[m].x;
                a.y += sign * mode[m].y;
                a.z += sign * mode[m].z;
                a.w += sign * mode[m].w;
            }
            auto* out = (kind ? values : keys) + ((int64_t(block) * heads + head) * 4 + t) * W + d;
            *reinterpret_cast<half2*>(out) = __floats2half2_rn(a.x, a.y);
            *reinterpret_cast<half2*>(out + 2) = __floats2half2_rn(a.z, a.w);
        }
    }
}

template <int W>
__global__ void rotate_query(const void* input, const float* signs, float* output, int heads, int width,
                             int64_t token_stride, int64_t head_stride, bool fp16) {
    __shared__ float work[W];
    rotate_query_row<W>(input, signs, output, int(blockIdx.x), heads, width, token_stride, head_stride, fp16, work);
}

template <int W, bool Snapshots, int SG>
__device__ __forceinline__ void sparse_attention_impl(const float* query, const half* relative,
                                                      const TqBlockView* blocks, const SelectedBlock* selected,
                                                      const int64_t* positions, float* partial, float* stats,
                                                      float* block_log_mass, int heads, int kv_heads, int width,
                                                      int count, int parts, int head_offset = 0) {
    constexpr int N = W / 32;
    const int lane = threadIdx.x & 31, group = threadIdx.x / 32;
    const int part = blockIdx.x, kv_group = blockIdx.y, token = blockIdx.z;
    const int gqa = heads / kv_heads, groups = (gqa + SG - 1) / SG;
    const int kh = kv_group / groups, local = (kv_group % groups) * SG + group + head_offset, head = kh * gqa + local;
    const bool active = local < gqa;
    const int64_t row = int64_t(token) * heads + head;
    const int span = (count + parts - 1) / parts;
    float q[N], acc[N];
    for (int i = 0; i < N; ++i) {
        q[i] = active ? query[row * W + lane + 32 * i] : 0;
        acc[i] = 0;
    }
    __shared__ __align__(16) float key[4 * W], value[4 * W];
    __shared__ TqRowView key_rows[4 * (W / 256)], value_rows[4 * (W / 256)];
    float maximum = -CUDART_INF_F, mass = 0;
    const auto boundary = positions[token];
    const int begin = part * span, end = min(count, (part + 1) * span);
    __shared__ SelectedBlock chosen[2];
    __shared__ TqBlockView images[2];
    if (!threadIdx.x && begin < end) {
        const auto item = selected[int64_t(token) * count + begin];
        chosen[0] = item;
        images[0] = item.id >= 0 && item.token_mask ? blocks[Snapshots ? int64_t(token) * count + begin : item.id]
                                                    : TqBlockView{};
    }
    __syncthreads();
    for (int slot = begin; slot < end; ++slot) {
        const auto selected_block = chosen[(slot - begin) & 1];
        const bool valid = selected_block.id >= 0 && selected_block.token_mask;
        const auto view = images[(slot - begin) & 1];
        const int rings = W / 256, rows = kv_heads * 4 * rings;
        // Canonical Affine8 has a fixed row address. Construct each packed
        // row descriptor at the consumer, without the descriptor publication
        // barrier needed by variable-width TQ records.
        if (valid && view.key_bits == 254 && view.value_bits == 254) {
            const int meta = (3 * rows + 3) & ~3;
            for (int at = 4 * threadIdx.x; at < 4 * W; at += blockDim.x * 4) {
                const int mode = at / W, d = at % W, r = kh * 4 * rings + mode * rings + d / 256;
                const int kz = int(reinterpret_cast<const int8_t*>(view.key + 2 * rows)[r]);
                const int vz = int(reinterpret_cast<const int8_t*>(view.value + 2 * rows)[r]);
                const TqRowView k{reinterpret_cast<const uint32_t*>(view.key + meta + r * 256),
                                  __half2float(reinterpret_cast<const half*>(view.key)[r]), 254 | ((kz + 128) << 8)};
                const TqRowView v{reinterpret_cast<const uint32_t*>(view.value + meta + r * 256),
                                  __half2float(reinterpret_cast<const half*>(view.value)[r]), 254 | ((vz + 128) << 8)};
                reinterpret_cast<float4*>(key)[at / 4] = tq_values4(k, d & 255);
                reinterpret_cast<float4*>(value)[at / 4] = tq_values4(v, d & 255);
            }
        } else {
            if (threadIdx.x < 4 * rings) {
                const auto row = kh * 4 * rings + threadIdx.x;
                key_rows[threadIdx.x] = valid ? tq_row(view.key, view.key_bits, row, rows, relative) : TqRowView{};
                value_rows[threadIdx.x] =
                    valid ? tq_row(view.value, view.value_bits, row, rows, relative) : TqRowView{};
            }
            __syncthreads();
            for (int at = 4 * threadIdx.x; at < 4 * W; at += blockDim.x * 4) {
                const int mode = at / W, d = at % W, r = mode * rings + d / 256;
                reinterpret_cast<float4*>(key)[at / 4] =
                    valid ? tq_values4(key_rows[r], d & 255) : make_float4(0, 0, 0, 0);
                reinterpret_cast<float4*>(value)[at / 4] =
                    valid ? tq_values4(value_rows[r], d & 255) : make_float4(0, 0, 0, 0);
            }
        }
        __syncthreads();
        float mode_score[4], scores[4], weights[4];
        for (int m = 0; m < 4; ++m) {
            float dot = 0;
            for (int i = 0; i < N; ++i)
                dot = fmaf(q[i], key[m * W + lane + i * 32], dot);
            mode_score[m] = warp_sum(dot) * rsqrtf(float(width));
        }
        float block_top = -CUDART_INF_F;
        for (int t = 0; t < 4; ++t) {
            float dot = 0;
            for (int m = 0; m < 4; ++m)
                dot += ((__popc(unsigned(t & m)) & 1) ? -.5f : .5f) * mode_score[m];
            const bool causal =
                valid && (selected_block.token_mask & (1u << t)) && int64_t(selected_block.id) * 4 + t <= boundary;
            scores[t] = causal ? dot : -CUDART_INF_F;
            block_top = fmaxf(block_top, scores[t]);
        }
        float block_mass = 0;
        for (int t = 0; t < 4; ++t) {
            weights[t] = isfinite(scores[t]) ? expf(scores[t] - block_top) : 0;
            block_mass += weights[t];
        }
        if (block_log_mass && active && !lane)
            block_log_mass[row * count + slot] = block_mass > 0 ? block_top + logf(block_mass) : -CUDART_INF_F;
        const float top = fmaxf(maximum, block_top);
        const float factor = isfinite(maximum) ? expf(maximum - top) : 0;
        mass *= factor;
        const float block_factor = isfinite(block_top) ? expf(block_top - top) : 0;
        for (int t = 0; t < 4; ++t) {
            weights[t] *= block_factor;
            mass += weights[t];
        }
        maximum = top;
        float modes[4];
        for (int m = 0; m < 4; ++m) {
            float sum = 0;
            for (int t = 0; t < 4; ++t)
                sum += ((__popc(unsigned(t & m)) & 1) ? -.5f : .5f) * weights[t];
            modes[m] = sum;
        }
        for (int i = 0; i < N; ++i) {
            acc[i] *= factor;
            for (int m = 0; m < 4; ++m)
                acc[i] = fmaf(modes[m], value[m * W + lane + i * 32], acc[i]);
        }
        // The other descriptor slot is no longer consumed by any warp.
        // Publish the next selected image with the existing end-of-tile
        // barrier, keeping the format branch uniform across this CTA.
        if (!threadIdx.x && slot + 1 < end) {
            const int next = ((slot - begin) & 1) ^ 1;
            const auto item = selected[int64_t(token) * count + slot + 1];
            chosen[next] = item;
            images[next] = item.id >= 0 && item.token_mask
                               ? blocks[Snapshots ? int64_t(token) * count + slot + 1 : item.id]
                               : TqBlockView{};
        }
        __syncthreads();
    }
    if (active) {
        const int64_t at = row * parts + part;
        for (int i = 0; i < N; ++i)
            partial[at * W + lane + i * 32] = acc[i];
        if (!lane) {
            stats[at * 2] = maximum;
            stats[at * 2 + 1] = mass;
        }
    }
}

template <int W, bool Snapshots, int SG>
__global__ void sparse_attention(const float* query, const half* relative, const TqBlockView* blocks,
                                 const SelectedBlock* selected, const int64_t* positions, float* partial, float* stats,
                                 float* block_log_mass, int heads, int kv_heads, int width, int count, int parts) {
    sparse_attention_impl<W, Snapshots, SG>(query, relative, blocks, selected, positions, partial, stats,
                                            block_log_mass, heads, kv_heads, width, count, parts);
}

// Sixteen GQA heads share the decoded sixteen-token tile. QK and PV use
// FP16 tensor-core operands with FP32 accumulation, as in FP16 attention.
template <int W, bool Snapshots>
__global__ void sparse_attention_mma(const float* query, const half* relative, const TqBlockView* blocks,
                                     const SelectedBlock* selected, const int64_t* positions, float* partial,
                                     float* stats, float* block_log_mass, int heads, int kv_heads, int width, int count,
                                     int parts) {
#if __CUDA_ARCH__ >= 700
    namespace wmma = nvcuda::wmma;
    constexpr int N = W / 32, rings = W / 256, P = W + 8;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32, part = blockIdx.x, token = blockIdx.z;
    const int gqa = heads / kv_heads, groups = (gqa + 15) / 16, kh = blockIdx.y / groups,
              base = (blockIdx.y % groups) * 16;
    extern __shared__ __align__(32) unsigned char storage[];
    // Eight half elements skew successive rows across shared-memory banks.
    // WMMA still receives aligned bases and legal leading dimensions.
    auto* qh = reinterpret_cast<half*>(storage);
    auto* key = qh + 16 * P;
    auto* value = key + 16 * P;
    auto* temporary = reinterpret_cast<float*>(value + 16 * P);
    auto* scores = temporary + 16 * P;
    auto* probability = reinterpret_cast<half*>(scores + 256);
    __shared__ TqRowView kr[16 * rings], vr[16 * rings];
    __shared__ SelectedBlock chosen[4];
    for (int at = tid; at < 16 * W; at += 128) {
        const int h = at / W, d = at % W, head = kh * gqa + base + h;
        qh[h * P + d] = __float2half_rn(base + h < gqa ? query[(int64_t(token) * heads + head) * W + d] : 0);
    }
    float accum[4][N], maximum[4], mass[4];
    for (int r = 0; r < 4; ++r) {
        maximum[r] = -CUDART_INF_F;
        mass[r] = 0;
        for (int i = 0; i < N; ++i)
            accum[r][i] = 0;
    }
    const int tiles = (count + 3) / 4, begin = 4 * (part * tiles / parts),
              end = min(count, 4 * ((part + 1) * tiles / parts));
    const auto boundary = positions[token];
    for (int first = begin; first < end; first += 4) {
        if (tid < 4)
            chosen[tid] = first + tid < end ? selected[int64_t(token) * count + first + tid] : SelectedBlock{};
        __syncthreads();
        if (tid < 16 * rings) {
            const int b = tid / (4 * rings), r = tid % (4 * rings), slot = first + b;
            const auto selection = chosen[b];
            const bool valid = selection.id >= 0 && selection.token_mask;
            const auto view = valid ? blocks[Snapshots ? int64_t(token) * count + slot : selection.id] : TqBlockView{};
            kr[tid] = valid ? tq_row(view.key, view.key_bits, kh * 4 * rings + r, kv_heads * 4 * rings, relative)
                            : TqRowView{};
            vr[tid] = valid ? tq_row(view.value, view.value_bits, kh * 4 * rings + r, kv_heads * 4 * rings, relative)
                            : TqRowView{};
        }
        __syncthreads();
        for (int at = tid; at < 4 * W; at += 128) {
            const int b = at / W, d = at % W;
            const bool valid = chosen[b].id >= 0 && chosen[b].token_mask;
            float k[4], v[4];
            for (int m = 0; m < 4; ++m) {
                const int r = (b * 4 + m) * rings + d / 256;
                k[m] = valid ? tq_value(kr[r], d & 255) : 0;
                v[m] = valid ? tq_value(vr[r], d & 255) : 0;
            }
            for (int t = 0; t < 4; ++t) {
                float a = 0, c = 0;
                for (int m = 0; m < 4; ++m) {
                    const float sign = (__popc(unsigned(t & m)) & 1) ? -.5f : .5f;
                    a += sign * k[m];
                    c += sign * v[m];
                }
                key[(b * 4 + t) * P + d] = __float2half_rn(a);
                value[(b * 4 + t) * P + d] = __float2half_rn(c);
            }
        }
        __syncthreads();
        if (!warp) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.f);
            for (int d = 0; d < W; d += 16) {
                wmma::load_matrix_sync(a, qh + d, P);
                wmma::load_matrix_sync(b, key + d, P);
                wmma::mma_sync(c, a, b, c);
            }
            wmma::store_matrix_sync(scores, c, 16, wmma::mem_row_major);
        }
        __syncthreads();
        float factors[4];
        for (int r = 0; r < 4; ++r) {
            const int local = warp + 4 * r, head = kh * gqa + base + local;
            const bool active = base + local < gqa;
            float score = -CUDART_INF_F;
            if (lane < 16 && active) {
                const auto selection = chosen[lane / 4];
                if (selection.id >= 0 && (selection.token_mask & (1u << (lane & 3))) &&
                    int64_t(selection.id) * 4 + (lane & 3) <= boundary)
                    score = scores[local * 16 + lane] * rsqrtf(float(width));
            }
            const float top = fmaxf(maximum[r], warp_max(score));
            factors[r] = isfinite(maximum[r]) ? expf(maximum[r] - top) : 0;
            const float weight = isfinite(score) ? expf(score - top) : 0;
            mass[r] = mass[r] * factors[r] + warp_sum(weight);
            maximum[r] = top;
            if (lane < 16)
                probability[local * 16 + lane] = __float2half_rn(weight);
            if (block_log_mass) {
                const float sum2 = weight + __shfl_xor_sync(0xffffffff, weight, 1);
                const float sum4 = sum2 + __shfl_xor_sync(0xffffffff, sum2, 2);
                if (active && lane < 16 && !(lane & 3) && first + lane / 4 < end)
                    block_log_mass[(int64_t(token) * heads + head) * count + first + lane / 4] =
                        sum4 > 0 ? top + logf(sum4) : -CUDART_INF_F;
            }
        }
        __syncthreads();
        for (int column = warp; column < W / 16; column += 4) {
            wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a;
            wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::row_major> b;
            wmma::fragment<wmma::accumulator, 16, 16, 16, float> c;
            wmma::fill_fragment(c, 0.f);
            wmma::load_matrix_sync(a, probability, 16);
            wmma::load_matrix_sync(b, value + column * 16, P);
            wmma::mma_sync(c, a, b, c);
            wmma::store_matrix_sync(temporary + column * 16, c, P, wmma::mem_row_major);
        }
        __syncthreads();
        for (int r = 0; r < 4; ++r)
            for (int i = 0; i < N; ++i)
                accum[r][i] = fmaf(accum[r][i], factors[r], temporary[(warp + 4 * r) * P + lane + i * 32]);
        __syncthreads();
    }
    for (int r = 0; r < 4; ++r) {
        const int local = base + warp + 4 * r, head = kh * gqa + local;
        if (local < gqa) {
            const auto at = (int64_t(token) * heads + head) * parts + part;
            for (int i = 0; i < N; ++i)
                partial[at * W + lane + i * 32] = accum[r][i];
            if (!lane) {
                stats[at * 2] = maximum[r];
                stats[at * 2 + 1] = mass[r];
            }
        }
    }
#endif
}

#include "tq_mma.cuh"
#include "tq_mma_decode.cuh"

struct MmaCapabilityApi {
    cudaError_t device(int* value) { return cudaGetDevice(value); }
    cudaError_t attribute(int* value, cudaDeviceAttr attribute, int device) {
        return cudaDeviceGetAttribute(value, attribute, device);
    }
    cudaError_t function(cudaFuncAttributes* value, const void* kernel) { return cudaFuncGetAttributes(value, kernel); }
    cudaError_t dynamic_shared(const void* kernel, int bytes) {
        return cudaFuncSetAttribute(kernel, cudaFuncAttributeMaxDynamicSharedMemorySize, bytes);
    }
    cudaError_t occupancy(int* blocks, const void* kernel, int bytes) {
        return cudaOccupancyMaxActiveBlocksPerMultiprocessor(blocks, kernel, 256, bytes);
    }
    void clear_unsupported() { (void)cudaGetLastError(); }
};

template <int W, bool Snapshots, bool Narrow = false, int HeadTiles = 1>
cudaError_t mma_attention_available(bool& available, int* resident = nullptr, int* sms = nullptr) {
    static thread_local detail::MmaCapability cached;
    available = false;
    if (resident)
        *resident = 0;
    if (sms)
        *sms = 0;
    constexpr int dynamic = Narrow ? (W + 8) * 32 + 4352 * HeadTiles : (W + 8) * 160 + 1536;
    const void* function = Narrow ? reinterpret_cast<const void*>(sparse_attention_mma8<W, Snapshots, false, HeadTiles>)
                                  : reinterpret_cast<const void*>(sparse_attention_mma<W, Snapshots>);
    MmaCapabilityApi api;
    // m16n8k16 needs SM80; WMMA needs SM70. Narrow kernels also need two
    // resident CTAs; a second head tile must not spill local accumulators.
    const auto status =
        detail::query_mma_capability(cached, api, function, dynamic, Narrow ? 8 : 7, Narrow, Narrow && HeadTiles > 1);
    if (status != cudaSuccess)
        return status;
    available = cached.available;
    if (resident)
        *resident = cached.resident_blocks;
    if (sms)
        *sms = cached.multiprocessors;
    return cudaSuccess;
}

template <int W, bool Snapshots>
cudaError_t narrow_attention_head_tiles(int gqa, int& tiles, int* resident = nullptr, int* sms = nullptr) {
    // A second tile is useful only when a KV head serves more than eight
    // query heads. Resource checks use the actual compiled kernel/device.
    tiles = 0;
    bool available = false;
    if (gqa > 8) {
        const auto status = mma_attention_available<W, Snapshots, true, 2>(available, resident, sms);
        if (status != cudaSuccess)
            return status;
        if (available) {
            tiles = 2;
            return cudaSuccess;
        }
    }
    const auto status = mma_attention_available<W, Snapshots, true>(available, resident, sms);
    if (status == cudaSuccess && available)
        tiles = 1;
    return status;
}

template <int W, bool Snapshots>
int attention_partitions(int queries, int heads, int kv_heads, int count, bool fp16, bool fp16_math, int& result) {
    const int legacy = std::min(queries > 8 ? 4 : 64, count);
    result = legacy;
    if (queries > 8 || !(fp16 || fp16_math) || heads / kv_heads < 4)
        return int(cudaSuccess);
    int resident = 0, sms = 0, tiles_per_head = 0;
    const auto status = narrow_attention_head_tiles<W, Snapshots>(heads / kv_heads, tiles_per_head, &resident, &sms);
    if (status != cudaSuccess)
        return int(status);
    if (!tiles_per_head || resident <= 0 || sms <= 0)
        return int(cudaSuccess);
    const int tile_heads = 8 * tiles_per_head;
    const auto groups = int64_t(queries) * kv_heads * ((heads / kv_heads + tile_heads - 1) / tile_heads);
    const auto capacity = int64_t(sms) * resident;
    const int tiles = int((int64_t(count) + 3) / 4);
    const int limit = int(std::min({int64_t(128), int64_t(tiles), std::max<int64_t>(1, capacity / groups)}));
    // Minimize serial tiles without introducing another occupancy wave.
    // Then use the fewest partitions that preserve that tile count,
    // reducing both partial writes and the final merge. This depends only
    // on available kernel resources and the requested attention workload.
    const int iterations = (tiles + limit - 1) / limit;
    const int needed = (tiles + iterations - 1) / iterations;
    result = needed;
    return int(cudaSuccess);
}

template <int W, bool Half, int PrefetchedParts = 0>
__global__ void merge_output(const float* partial, const float* stats, const float* signs, void* output,
                             float* log_norm, int width, int parts, const void* gate, bool gate_half, int heads,
                             int64_t gt, int64_t gh, void* quantized_output, const SelectedBlock* selected,
                             const int64_t* positions, float* hits, int count) {
    if (quantized_output) {
        tyloi::cuda::dependent_release();
        tyloi::cuda::dependent_wait();
    }
    if constexpr (PrefetchedParts)
        parts = PrefetchedParts;
    const int d = threadIdx.x, row = blockIdx.x;
    // Each selection slot has one owner across this query's output heads.
    // RAM history needs these hits but no attention-mass reduction.
    if (hits) {
        const int token = row / heads, head = row % heads;
        for (int64_t slot = int64_t(head) * W + d; slot < count; slot += int64_t(heads) * W) {
            const auto block = selected[int64_t(token) * count + slot];
            const auto visible = positions[token] - int64_t(block.id) * 4 + 1;
            const auto mask = visible <= 0 ? 0u : visible >= 4 ? 15u : (1u << int(visible)) - 1;
            if (block.id >= 0 && (block.token_mask & mask))
                atomicAdd(hits + block.id, 1.f);
        }
    }
    // Load each partition's maximum and mass once, before reading the output tiles.
    constexpr int MaxParts = 128;
    static_assert(PrefetchedParts <= MaxParts);
    __shared__ float work[W], factors[MaxParts], denominator;
    if (d < 32) {
        constexpr int rounds = ((PrefetchedParts ? PrefetchedParts : MaxParts) + 31) / 32;
        float maxima[rounds], masses[rounds];
        float maximum = -CUDART_INF_F;
#pragma unroll
        for (int k = 0; k < rounds; ++k) {
            const int p = d + k * 32;
            const auto at = (int64_t(row) * parts + p) * 2;
            maxima[k] = p < parts ? stats[at] : -CUDART_INF_F;
            masses[k] = p < parts ? stats[at + 1] : 0.f;
            maximum = fmaxf(maximum, maxima[k]);
        }
        maximum = warp_max(maximum);
        float local_mass = 0;
#pragma unroll
        for (int k = 0; k < rounds; ++k) {
            const int p = d + k * 32;
            if (p < parts) {
                const float factor = isfinite(maxima[k]) ? expf(maxima[k] - maximum) : 0.f;
                factors[p] = factor;
                local_mass += factor * masses[k];
            }
        }
        const float mass = warp_sum(local_mass);
        if (!d) {
            denominator = mass;
            if (log_norm)
                log_norm[row] = mass > 0 ? maximum + logf(mass) : -CUDART_INF_F;
        }
    }

    const float sign = d < width ? signs[d] : 0.f;
    const float activation =
        gate && d < width
            ? 1.f /
                  (1.f + expf(-read_input(gate, gate_half, int64_t(row / heads) * gt + int64_t(row % heads) * gh + d)))
            : 1.f;
    float values[PrefetchedParts ? PrefetchedParts : 1];
    if constexpr (PrefetchedParts) {
#pragma unroll
        for (int p = 0; p < PrefetchedParts; ++p)
            values[p] = partial[(int64_t(row) * parts + p) * W + d];
        __threadfence_block();
    }
    __syncthreads();
    float sum = 0;
    if constexpr (PrefetchedParts) {
#pragma unroll
        for (int p = 0; p < PrefetchedParts; ++p)
            sum += factors[p] * values[p];
    } else
        for (int p = 0; p < parts; ++p)
            sum += factors[p] * partial[(int64_t(row) * parts + p) * W + d];
    float x = denominator > 0 ? sum / denominator : 0;
    x = tyloi::cuda::hadamard::transform<W>(x, work);
    if (d < width) {
        float value = x * sign * rsqrtf(float(W));
        if (gate)
            value *= activation;
        if (quantized_output) {
            const float rounded = Half ? __half2float(__float2half_rn(value)) : value;
            tyloi::cuda::gguf::store_q8(rounded, int64_t(row) * width + d, static_cast<block_q8_1*>(quantized_output));
        }
        if constexpr (Half)
            reinterpret_cast<half*>(output)[int64_t(row) * width + d] = __float2half_rn(value);
        else
            reinterpret_cast<float*>(output)[int64_t(row) * width + d] = value;
    }
}

template <bool Mass, bool Dependent = false>
__global__ void observe_selection(const SelectedBlock* selected, const int64_t* positions, const float* block_log_mass,
                                  const float* log_norm, float* hits, float* mass, int heads, int count) {
    if constexpr (Dependent) {
        tyloi::cuda::dependent_release();
        tyloi::cuda::dependent_wait();
    }
    // Each warp reads adjacent blocks for one query head. Four warps share
    // the head reduction, keeping those reads coalesced while shortening
    // the serial head loop and exposing more independent block groups.
    constexpr int head_warps = 4;
    const int lane = threadIdx.x, warp = threadIdx.y;
    const int slot = blockIdx.x * 32 + lane, token = blockIdx.y;
    SelectedBlock block{};
    bool active = slot < count;
    if (active) {
        block = selected[int64_t(token) * count + slot];
        const auto visible = positions[token] - int64_t(block.id) * 4 + 1;
        const auto causal_mask = visible <= 0 ? 0u : visible >= 4 ? 15u : (1u << int(visible)) - 1;
        active = block.id >= 0 && (block.token_mask & causal_mask);
    }
    if constexpr (!Mass) {
        if (active)
            atomicAdd(hits + block.id, 1.f);
        return;
    }
    float value = 0;
    for (int h = warp; active && h < heads; h += head_warps) {
        const auto row = int64_t(token) * heads + h;
        const float a = block_log_mass[row * count + slot], b = log_norm[row];
        if (isfinite(a) && isfinite(b))
            value += expf(a - b);
    }
    __shared__ float partial[head_warps][32];
    partial[warp][lane] = value;
    __syncthreads();
    if (!warp && active) {
        value = partial[0][lane] + partial[1][lane] + partial[2][lane] + partial[3][lane];
        atomicAdd(hits + block.id, 1.f);
        atomicAdd(mass + block.id, value / heads);
    }
}

template <int W, bool Snapshots>
int launch_attention(const void* query, const float* ks, const float* vs, const uint16_t* relative,
                     const TqBlockView* blocks, const SelectedBlock* selected, const int64_t* positions, void* output,
                     float* rotated, float* partial, float* stats, float* block_log_mass, float* log_norm, float* hits,
                     float* mass, int queries, int heads, int kv_heads, int width, int count, int parts,
                     int64_t token_stride, int64_t head_stride, cudaStream_t stream, const void* gate, bool gate_half,
                     bool output_half, int64_t gt, int64_t gh, bool query_half, bool allow_fp16_math,
                     bool query_pre_rotated, const uint16_t* staged_keys = nullptr,
                     const uint16_t* staged_values = nullptr, void* quantized_output = nullptr) {
    // Wider GQA groups reuse a decoded microblock across more query heads.
    // This depends on the attention geometry, independent of the GPU model.
#define ATTEND(SG)                                                                                                     \
    sparse_attention<W, Snapshots, SG>                                                                                 \
        <<<dim3(parts, kv_heads*((heads / kv_heads + SG - 1) / SG), queries), min(heads / kv_heads, SG) * 32, 0,       \
           stream>>>(rotated, reinterpret_cast<const half*>(relative), blocks, selected, positions, partial, stats,    \
                     block_log_mass, heads, kv_heads, width, count, parts)
    // At least half of either 8/16-head tile must carry useful work. FP32 callers
    // opt into inference math explicitly; normalization often emits FP32.
    int head_tiles = 0, multiprocessors = 0;
    if ((query_half || allow_fp16_math) && heads / kv_heads >= 4) {
        const auto status =
            narrow_attention_head_tiles<W, Snapshots>(heads / kv_heads, head_tiles, nullptr, &multiprocessors);
        if (status != cudaSuccess)
            return int(status);
    }
    const bool use_narrow_mma = head_tiles != 0;
    bool use_mma = use_narrow_mma;
    if (!use_mma && (query_half || allow_fp16_math) && heads / kv_heads >= 8) {
        const auto status = mma_attention_available<W, Snapshots>(use_mma);
        if (status != cudaSuccess)
            return int(status);
    }
    // A capability failure must reach the caller before any attention work is
    // submitted, rather than leaking into a later kernel's last-error check.
    if (!query_pre_rotated)
        rotate_query<W><<<queries * heads, W, 0, stream>>>(query, ks, rotated, heads, width, token_stride, head_stride,
                                                           query_half);
    static thread_local unsigned reported = 0;
    const unsigned category = queries == 1 ? 1 : queries <= 8 ? 2 : 4;
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_QSA_TQ");
        trace && trace[0] == '1' && !(reported & category)) {
        reported |= category;
        std::fprintf(stderr,
                     "native_qsa_tq_attention actual_match=1 tensor_core=%d query_fp16=%d queries=%d heads=%d "
                     "kv_heads=%d padded=%d parts=%d\n",
                     (use_narrow_mma ? 8 * head_tiles
                      : use_mma      ? 16
                                     : 0),
                     int(query_half), queries, heads, kv_heads, W, parts);
    }
#define NARROW_ATTEND(TILES, STAGED)                                                                                   \
    sparse_attention_mma8<W, Snapshots, STAGED, TILES>                                                                 \
        <<<dim3(parts, kv_heads*((heads / kv_heads + 8 * TILES - 1) / (8 * TILES)), queries), 256,                     \
           (W + 8) * 32 + 4352 * TILES, stream>>>(rotated, reinterpret_cast<const half*>(relative), blocks, selected,  \
                                                  positions, partial, stats, block_log_mass, heads, kv_heads, width,   \
                                                  count, parts, reinterpret_cast<const half*>(staged_keys),            \
                                                  reinterpret_cast<const half*>(staged_values))
    const bool predecode = use_narrow_mma && W == 256 && queries == 1 && heads / kv_heads == 8 && head_tiles == 1 &&
                           count >= 256 && std::int64_t(parts) * 8 >= count && !(staged_keys && staged_values) &&
                           tyloi::cuda::env_flag("TYLOINFER_QSA_PREDECODE", true);
    if (predecode) {
        // Extra decoding warps help only when partitions contain a second
        // four-block tile. Keep the original launch for single-tile work.
#define PREDECODE(THREADS, STREAM)                                                                                     \
    sparse_attention_mma8_predecode<Snapshots, THREADS, STREAM>                                                        \
        <<<dim3(parts, kv_heads*((heads / kv_heads + 7) / 8)), THREADS, 264 * 128 + 4352, stream>>>(                   \
            rotated, reinterpret_cast<const half*>(relative), blocks, selected, positions, partial, stats,             \
            block_log_mass, heads, kv_heads, width, count, parts)
        if ((count + 3) / 4 > parts) {
            // Retain row streaming only for the validated 1/2/4-KV-head,
            // one/two-wave grids. Three KV heads and larger grids favor the
            // original throughput schedule, particularly for compressed KV.
            // The SM count comes from the capability query already made above.
            if (kv_heads <= 4 && !(kv_heads & (kv_heads - 1)) &&
                std::int64_t(parts) * kv_heads <= 2 * std::int64_t(multiprocessors)) {
                PREDECODE(512, true);
            } else {
                PREDECODE(512, false);
            }
        } else {
            PREDECODE(256, false);
        }
#undef PREDECODE
    } else if (use_narrow_mma) {
        const bool staged = !Snapshots && staged_keys && staged_values;
        if (head_tiles == 2) {
            if (staged) {
                NARROW_ATTEND(2, true);
            } else {
                NARROW_ATTEND(2, false);
            }
        } else {
            if (staged) {
                NARROW_ATTEND(1, true);
            } else {
                NARROW_ATTEND(1, false);
            }
        }
    } else if (use_mma)
        sparse_attention_mma<W, Snapshots>
            <<<dim3(parts, kv_heads * ((heads / kv_heads + 15) / 16), queries), 128, (W + 8) * 160 + 1536, stream>>>(
                rotated, reinterpret_cast<const half*>(relative), blocks, selected, positions, partial, stats,
                block_log_mass, heads, kv_heads, width, count, parts);
    else if (heads / kv_heads > 4) {
        ATTEND(8);
    } else {
        ATTEND(4);
    }
#undef NARROW_ATTEND
#undef ATTEND
    // The standard 2048-token recall plus its causal tail produces 65
    // partitions. Keep its independent partials in registers; all other
    // geometries retain the general merge and the same partition plan.
#define MERGE(P)                                                                                                       \
    do {                                                                                                               \
        if (output_half)                                                                                               \
            tyloi::cuda::launch_dependent(quantized_output != nullptr, merge_output<W, true, P>, queries * heads, W,   \
                                          0, stream, partial, stats, vs, output, log_norm, width, parts, gate,         \
                                          gate_half, heads, gt, gh, quantized_output, selected, positions,             \
                                          mass ? nullptr : hits, count);                                               \
        else                                                                                                           \
            tyloi::cuda::launch_dependent(quantized_output != nullptr, merge_output<W, false, P>, queries * heads, W,  \
                                          0, stream, partial, stats, vs, output, log_norm, width, parts, gate,         \
                                          gate_half, heads, gt, gh, quantized_output, selected, positions,             \
                                          mass ? nullptr : hits, count);                                               \
    } while (false)
    if constexpr (W == 256) {
        if (parts == 65) {
            MERGE(65);
        } else {
            MERGE(0);
        }
    } else {
        MERGE(0);
    }
#undef MERGE
    if (hits && mass) {
        if (quantized_output)
            tyloi::cuda::launch_dependent(true, observe_selection<true, true>, dim3((count + 31) / 32, queries),
                                          dim3(32, 4), 0, stream, selected, positions, block_log_mass, log_norm, hits,
                                          mass, heads, count);
        else
            observe_selection<true><<<dim3((count + 31) / 32, queries), dim3(32, 4), 0, stream>>>(
                selected, positions, block_log_mass, log_norm, hits, mass, heads, count);
    }
    return int(cudaGetLastError());
}
} // namespace

int tq_observe_selection_mass(const SelectedBlock* selected, const int64_t* positions, const float* log_mass,
                              const float* norm, float* hits, float* mass, int queries, int heads, int count,
                              cudaStream_t stream) {
    if (!selected || !positions || !log_mass || !norm || !hits || !mass || queries <= 0 || heads <= 0 || count <= 0)
        return int(cudaErrorInvalidValue);
    observe_selection<true><<<dim3((count + 31) / 32, queries), dim3(32, 4), 0, stream>>>(
        selected, positions, log_mass, norm, hits, mass, heads, count);
    return int(cudaGetLastError());
}

int tq_observe_selection_hits(const SelectedBlock* selected, const int64_t* positions, float* hits, int queries,
                              int count, cudaStream_t stream) {
    if (!selected || !positions || !hits || queries <= 0 || count <= 0)
        return int(cudaErrorInvalidValue);
    observe_selection<false><<<dim3(unsigned((int64_t(count) + 31) / 32), queries), 32, 0, stream>>>(
        selected, positions, nullptr, nullptr, hits, nullptr, 0, count);
    return int(cudaGetLastError());
}

int tq_attention_partitions(int queries, int heads, int kv_heads, int padded, int count, bool fp16, bool fp16_math,
                            int* partitions, bool snapshots) {
    if (partitions)
        *partitions = 0;
    if (!partitions || queries <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads || count <= 0)
        return int(cudaErrorInvalidValue);
#define PLAN(W)                                                                                                        \
    return snapshots ? attention_partitions<W, true>(queries, heads, kv_heads, count, fp16, fp16_math, *partitions)    \
                     : attention_partitions<W, false>(queries, heads, kv_heads, count, fp16, fp16_math, *partitions)
    switch (padded) {
    case 256:
        PLAN(256);
    case 512:
        PLAN(512);
    case 1024:
        PLAN(1024);
    default:
        return int(cudaErrorInvalidValue);
    }
#undef PLAN
}

int tq_publish_blocks(uint64_t* table, const int32_t* ids, const uint64_t* records, uint64_t* previous, int count,
                      cudaStream_t stream) {
    if (!table || !ids || !records || count <= 0)
        return int(cudaErrorInvalidValue);
    publish_blocks<<<(count + 127) / 128, 128, 0, stream>>>(table, ids, records, previous, count);
    return int(cudaGetLastError());
}
int tq_snapshot_blocks(const uint64_t* table, const SelectedBlock* selected, TqBlockView* output, int queries,
                       int count, cudaStream_t stream) {
    if (!table || !selected || !output || queries <= 0 || count <= 0)
        return int(cudaErrorInvalidValue);
    snapshot_blocks<<<(queries * count + 127) / 128, 128, 0, stream>>>(table, selected, output, queries * count);
    return int(cudaGetLastError());
}

int tq_prepare_modes(const void* keys, const void* values, bool fp16, const float* ks, const float* vs, float* km,
                     float* vm, uint16_t* pending_k, uint16_t* pending_v, int tokens, int heads, int width, int padded,
                     cudaStream_t stream, float* rotated_k, float* rotated_v) {
    if (!keys || !values || !ks || !vs || !km || !vm || tokens <= 0 || heads <= 0 || width <= 0 || width > padded)
        return int(cudaErrorInvalidValue);
#define PREPARE(W, F)                                                                                                  \
    prepare_modes<W, F><<<dim3(heads, (tokens + 3) / 4, 2), W, 0, stream>>>(                                           \
        keys, values, ks, vs, km, vm, reinterpret_cast<half*>(pending_k), reinterpret_cast<half*>(pending_v), tokens,  \
        heads, width, rotated_k, rotated_v)
    if (fp16) {
        switch (padded) {
        case 256:
            PREPARE(256, true);
            break;
        case 512:
            PREPARE(512, true);
            break;
        case 1024:
            PREPARE(1024, true);
            break;
        default:
            return int(cudaErrorInvalidValue);
        }
    } else {
        switch (padded) {
        case 256:
            PREPARE(256, false);
            break;
        case 512:
            PREPARE(512, false);
            break;
        case 1024:
            PREPARE(1024, false);
            break;
        default:
            return int(cudaErrorInvalidValue);
        }
    }
#undef PREPARE
    return int(cudaGetLastError());
}

int tq_prepare_affine8(const void* keys, const void* values, bool fp16, const float* ks, const float* vs, uint8_t* ki,
                       uint8_t* vi, int tokens, int heads, int width, int padded, cudaStream_t stream) {
    if (!keys || !values || !ks || !vs || !ki || !vi || tokens <= 0 || heads <= 0 || width <= 0 || width > padded)
        return int(cudaErrorInvalidValue);
#define AFFINE(W, F)                                                                                                   \
    prepare_images<W, F>                                                                                               \
        <<<dim3(heads, (tokens + 3) / 4, 2), W, 0, stream>>>(keys, values, ks, vs, ki, vi, tokens, heads, width)
    if (fp16) {
        switch (padded) {
        case 256:
            AFFINE(256, true);
            break;
        case 512:
            AFFINE(512, true);
            break;
        case 1024:
            AFFINE(1024, true);
            break;
        default:
            return int(cudaErrorInvalidValue);
        }
    } else {
        switch (padded) {
        case 256:
            AFFINE(256, false);
            break;
        case 512:
            AFFINE(512, false);
            break;
        case 1024:
            AFFINE(1024, false);
            break;
        default:
            return int(cudaErrorInvalidValue);
        }
    }
#undef AFFINE
    return int(cudaGetLastError());
}

int tq_decode_modes(const TqBlockView* blocks, float* keys, float* values, const uint16_t* relative, int count,
                    int heads, int padded, cudaStream_t stream) {
    if (!blocks || !keys || !values || !relative || count <= 0 || heads <= 0 || padded < 256 || padded % 256)
        return int(cudaErrorInvalidValue);
    const auto rows = int64_t(heads) * 4 * (padded / 256);
    if (rows > std::numeric_limits<int>::max() || count > std::numeric_limits<int>::max() / rows)
        return int(cudaErrorInvalidValue);
    decode_modes<<<dim3(unsigned(count * rows), 2), 256, 0, stream>>>(
        blocks, keys, values, reinterpret_cast<const half*>(relative), int(rows));
    return int(cudaGetLastError());
}

int indexer_affine16_encode(const float* input, int16_t* output, uint16_t* scales, int16_t* zero, int rows, int width,
                            cudaStream_t stream) {
    if (!input || !output || !scales || !zero || rows <= 0 || width <= 0)
        return int(cudaErrorInvalidValue);
    affine_encode<false><<<rows, 32, 0, stream>>>(input, output, scales, zero, width);
    return int(cudaGetLastError());
}
int indexer_affine16_append(const float* input, int16_t* output, uint16_t* scales, int16_t* zero,
                            const int64_t* position, int width, cudaStream_t stream, bool complete_only) {
    if (!input || !output || !scales || !zero || !position || width <= 0)
        return int(cudaErrorInvalidValue);
    affine_encode<false><<<1, 32, 0, stream>>>(input, output, scales, zero, width, position, INT_MAX, complete_only);
    return int(cudaGetLastError());
}
int indexer_affine16_append_archive(const float* input, int16_t* output, uint16_t* scales, int16_t* zero,
                                    const int64_t* position, int width, uint16_t* archive, cudaStream_t stream) {
    if (!input || !output || !scales || !zero || !position || !archive || width <= 0)
        return int(cudaErrorInvalidValue);
    // The same lane publishes the exact encoded bits to both destinations.
    // Incomplete blocks leave both the live index and archive untouched.
    affine_encode<false><<<1, 32, 0, stream>>>(input, output, scales, zero, width, position, INT_MAX, true, archive);
    return int(cudaGetLastError());
}
int indexer_affine16_append_batch(const float* input, int16_t* output, uint16_t* scales, int16_t* zero,
                                  const int64_t* position, int rows, int width, int capacity, cudaStream_t stream) {
    if (!input || !output || !scales || !zero || !position || rows <= 0 || width <= 0 || capacity <= 0)
        return int(cudaErrorInvalidValue);
    affine_encode<false><<<rows, 32, 0, stream>>>(input, output, scales, zero, width, position, capacity);
    return int(cudaGetLastError());
}
int indexer_affine16_rank(const float* query, const int16_t* keys, const uint16_t* scales, const int16_t* zero,
                          const int64_t* positions, float* output, int queries, int heads, int width, int blocks,
                          int keep, cudaStream_t stream) {
    if (keep > 0 && keep <= blocks && query && keys && scales && zero && positions && output && queries > 1 &&
        heads > 0 && width > 0) {
        const int status = launch_affine_scores_tensor(query, keys, scales, zero, positions, output, queries, heads,
                                                       width, blocks, stream, 4, keep);
        if (status != int(cudaErrorNotSupported))
            return status;
    }
    return indexer_affine16_scores(query, keys, scales, zero, positions, output, queries, heads, width, blocks, stream);
}
int indexer_affine16_scores(const float* query, const int16_t* keys, const uint16_t* scales, const int16_t* zero,
                            const int64_t* positions, float* output, int queries, int heads, int width, int blocks,
                            cudaStream_t stream) {
    if (!query || !keys || !scales || !zero || !positions || !output || queries <= 0 || heads <= 0 || width <= 0 ||
        blocks <= 0)
        return int(cudaErrorInvalidValue);
    const int paired =
        launch_affine_scores_pairs(query, keys, scales, zero, positions, output, queries, heads, width, blocks, stream);
    if (paired != int(cudaErrorNotSupported))
        return paired;
#define SCORES(QT)                                                                                                     \
    affine_scores<QT>                                                                                                  \
        <<<dim3((blocks + (QT == 1 ? 31 : 15)) / (QT == 1 ? 32 : 16), (queries + QT - 1) / QT), affine_score_threads,  \
           0, stream>>>(query, keys, scales, zero, positions, output, queries, heads, width, blocks)
    const int tensor = launch_affine_scores_tensor(query, keys, scales, zero, positions, output, queries, heads, width,
                                                   blocks, stream);
    if (tensor != int(cudaErrorNotSupported))
        return tensor;
    const int tiled =
        launch_affine_scores_tiled(query, keys, scales, zero, positions, output, queries, heads, width, blocks, stream);
    if (tiled != int(cudaErrorNotSupported))
        return tiled;
    if (queries == 1) {
        SCORES(1);
    } else if (queries == 2) {
        SCORES(2);
    } else {
        SCORES(4);
    }
#undef SCORES
    return int(cudaGetLastError());
}
int append_resident(const ResidentAppend& packet, int lanes, int tokens, cudaStream_t stream) {
    static_assert(sizeof(ResidentAppend) <= 4096);
    if (lanes < 1 || lanes > ResidentAppend::capacity || tokens < 1 || tokens > 65535 || packet.heads < 1 ||
        packet.heads > (INT_MAX - 1) / 2 || packet.width < 1 || packet.index_width < 1)
        return int(cudaErrorInvalidValue);
    append_resident_kernel<<<dim3(1 + packet.heads * 2, tokens, lanes), 128, 0, stream>>>(packet);
    return int(cudaGetLastError());
}

int indexer_affine16_pack(const float* input, int16_t* output, int rows, int width, cudaStream_t stream) {
    if (!input || !output || rows <= 0 || width <= 0)
        return int(cudaErrorInvalidValue);
    affine_encode<true><<<rows, 32, 0, stream>>>(input, output, nullptr, nullptr, width);
    return int(cudaGetLastError());
}
int indexer_affine16_pack_at(const void* input, bool half_input, int64_t row_stride, int16_t* records,
                             const void* positions, bool wide_positions, int rows, int width, int capacity,
                             cudaStream_t stream) {
    if (!input || !records || !positions || rows < 1 || width < 1 || width > INT_MAX - 2 || row_stride < width ||
        capacity < rows)
        return int(cudaErrorInvalidValue);
    if (half_input)
        affine_encode_at<<<rows, 32, 0, stream>>>(static_cast<const half*>(input), row_stride, records, positions,
                                                  wide_positions, width, capacity);
    else
        affine_encode_at<<<rows, 32, 0, stream>>>(static_cast<const float*>(input), row_stride, records, positions,
                                                  wide_positions, width, capacity);
    return int(cudaGetLastError());
}
int indexer_affine16_unpack(const int16_t* records, float* output, int rows, int width, cudaStream_t stream) {
    if (!records || !output || rows <= 0 || width <= 0)
        return int(cudaErrorInvalidValue);
    const auto n = int64_t(rows) * width;
    affine_record_decode<<<unsigned((n + 255) / 256), 256, 0, stream>>>(records, output, rows, width);
    return int(cudaGetLastError());
}
int indexer_affine16_record_scores(const float* query, const int16_t* records, const int64_t* positions, float* output,
                                   int queries, int heads, int width, int blocks, int pool, cudaStream_t stream) {
    if (!query || !records || !output || queries <= 0 || heads <= 0 || width <= 0 || blocks <= 0 || pool <= 0)
        return int(cudaErrorInvalidValue);
    const int paired = launch_affine_scores_pairs<true>(query, records, nullptr, nullptr, positions, output, queries,
                                                        heads, width, blocks, stream, pool);
    if (paired != int(cudaErrorNotSupported))
        return paired;
    const int tensor = launch_affine_scores_tensor<true>(query, records, nullptr, nullptr, positions, output, queries,
                                                         heads, width, blocks, stream, pool);
    if (tensor != int(cudaErrorNotSupported))
        return tensor;
    const int tiled = launch_affine_scores_tiled<true>(query, records, nullptr, nullptr, positions, output, queries,
                                                       heads, width, blocks, stream, pool);
    if (tiled != int(cudaErrorNotSupported))
        return tiled;
#define RECORD_SCORES(QT)                                                                                              \
    affine_scores<QT, true>                                                                                            \
        <<<dim3((blocks + (QT == 1 ? 31 : 15)) / (QT == 1 ? 32 : 16), (queries + QT - 1) / QT), affine_score_threads,  \
           0, stream>>>(query, records, nullptr, nullptr, positions, output, queries, heads, width, blocks, pool)
    if (queries == 1) {
        RECORD_SCORES(1);
    } else if (queries == 2) {
        RECORD_SCORES(2);
    } else {
        RECORD_SCORES(4);
    }
#undef RECORD_SCORES
    return int(cudaGetLastError());
}
int index_pool_affine16_scores(const float* query, const int16_t* records, const float* head_weights,
                               const int64_t* positions, float* output, int queries, int heads, int width, int blocks,
                               int pool, bool reserve_tail, cudaStream_t stream, void* workspace,
                               std::size_t workspace_bytes, int batches) {
    if (!query || !records || !head_weights || !positions || !output || queries <= 0 || heads <= 0 || width <= 0 ||
        width > INT_MAX - 2 || blocks <= 0 || pool <= 0 || batches <= 0 ||
        batches > std::numeric_limits<uint16_t>::max() || queries > INT_MAX / batches)
        return int(cudaErrorInvalidValue);
    const auto status =
        launch_affine_scores_integer(query, records, nullptr, nullptr, positions, output, queries, heads, width, blocks,
                                     1, pool, workspace, workspace_bytes, stream, head_weights, reserve_tail, batches);
    if (status != int(cudaErrorNotSupported))
        return status;
    constexpr int queries_per_block = 4;
    const dim3 grid(unsigned((int64_t(blocks) + 15) / 16),
                    unsigned((int64_t(queries) + queries_per_block - 1) / queries_per_block), unsigned(batches));
    affine_scores<queries_per_block, true, false, true>
        <<<grid, affine_score_threads, 0, stream>>>(query, records, nullptr, nullptr, positions, output, queries, heads,
                                                    width, blocks, pool, head_weights, reserve_tail);
    return int(cudaGetLastError());
}
int tq8_fit_online(const float* rows, const uint16_t* codebook, const uint8_t* candidates, int bins, float bin_min,
                   float bin_step, float book_rms, float relative, uint16_t* anchors, uint8_t* payload, uint8_t* trace,
                   float* sse, int count, cudaStream_t stream) {
    if (!rows || !codebook || !candidates || bins < 2 || !(bin_step > 0) || !(book_rms > 0) || !(relative > 0) ||
        !anchors || !payload || !trace || !sse || count <= 0)
        return int(cudaErrorInvalidValue);
    online8<<<count, 256, 0, stream>>>(rows, reinterpret_cast<const half*>(codebook), candidates, bins, bin_min,
                                       bin_step, book_rms, relative, reinterpret_cast<half*>(anchors), payload, trace,
                                       sse);
    return int(cudaGetLastError());
}
int tq_restore_modes(const float* keys, const float* values, const float* ks, const float* vs, float* out_k,
                     float* out_v, int blocks, int heads, int width, int padded, cudaStream_t stream) {
    if (!keys || !values || !ks || !vs || !out_k || !out_v || blocks <= 0 || heads <= 0 || width <= 0 || width > padded)
        return int(cudaErrorInvalidValue);
#define RESTORE(W)                                                                                                     \
    restore_modes<W><<<dim3(heads, blocks, 2), W, 0, stream>>>(keys, values, ks, vs, out_k, out_v, heads, width)
    switch (padded) {
    case 256:
        RESTORE(256);
        break;
    case 512:
        RESTORE(512);
        break;
    case 1024:
        RESTORE(1024);
        break;
    default:
        return int(cudaErrorInvalidValue);
    }
#undef RESTORE
    return int(cudaGetLastError());
}
int tq_group_selected(const int32_t* tokens, SelectedBlock* blocks, int queries, int columns, cudaStream_t stream) {
    if (!tokens || !blocks || queries <= 0 || columns <= 0)
        return int(cudaErrorInvalidValue);
    const int count = (columns + 3) / 4;
    if (queries > std::numeric_limits<int>::max() / count)
        return int(cudaErrorInvalidValue);
    const int total = queries * count;
    group_selected<<<unsigned((std::size_t(total) + 255) / 256), 256, 0, stream>>>(tokens, blocks, columns, count,
                                                                                   total);
    return int(cudaGetLastError());
}
int tq_stage_append(const void* keys, const void* values, const void* index, bool kh, bool vh, bool ih,
                    const float* old_k, const float* old_v, const float* old_i, float* k, float* v, float* raw,
                    int tokens, int prior, int heads, int width, int iw, int64_t kt, int64_t ks, int64_t vt, int64_t vs,
                    int64_t it, cudaStream_t stream) {
    if (!keys || !values || !index || !k || !v || !raw || tokens <= 0 || prior < 0 || prior > 3 || heads <= 0 ||
        width <= 0 || iw <= 0 || (prior && (!old_k || !old_v || !old_i)))
        return int(cudaErrorInvalidValue);
    const auto total = int64_t(tokens + prior) * (int64_t(2) * heads * width + iw);
    stage_append<<<unsigned((total + 255) / 256), 256, 0, stream>>>(keys, values, index, kh, vh, ih, old_k, old_v,
                                                                    old_i, k, v, raw, tokens, prior, heads, width, iw,
                                                                    kt, ks, vt, vs, it);
    return int(cudaGetLastError());
}
int tq_commit_tail(const float* k, const float* v, const float* raw, float* out_k, float* out_v, float* out_i,
                   int tokens, int remainder, int heads, int width, int iw, cudaStream_t stream) {
    if (!k || !v || !raw || !out_k || !out_v || !out_i || tokens <= 0 || remainder < 0 || remainder > 3 ||
        remainder > tokens || heads <= 0 || width <= 0 || iw <= 0)
        return int(cudaErrorInvalidValue);
    if (!remainder)
        return 0;
    const auto total = int64_t(remainder) * (int64_t(2) * heads * width + iw);
    commit_tail<<<unsigned((total + 255) / 256), 256, 0, stream>>>(k, v, raw, out_k, out_v, out_i, tokens, remainder,
                                                                   heads * width, iw);
    return int(cudaGetLastError());
}
int tq_pack_archive(const uint8_t* k, const uint8_t* v, const float* raw, uint8_t* output, int blocks, int image_bytes,
                    int iw, cudaStream_t stream) {
    if (!k || !v || !raw || !output || blocks <= 0 || image_bytes <= 0 || image_bytes % 2 || iw <= 0)
        return int(cudaErrorInvalidValue);
    const auto bytes = int64_t(blocks) * image_bytes, values = int64_t(blocks) * 4 * iw, total = 2 * bytes + values;
    pack_archive<<<unsigned((total + 255) / 256), 256, 0, stream>>>(k, v, raw, output, bytes, values);
    return int(cudaGetLastError());
}
int tq_archive_indexer(const int16_t* codes, const uint16_t* scales, const int16_t* zero, uint8_t* archive,
                       std::size_t offset, int blocks, int width, int64_t start, const int64_t* position,
                       cudaStream_t stream, bool complete_only) {
    if (!codes || !scales || !zero || !archive || (offset & 1) || blocks <= 0 || width <= 0 ||
        (!position && (complete_only || start < 0 || start > INT64_MAX - blocks)) || (position && blocks != 1))
        return int(cudaErrorInvalidValue);
    archive_indexer<<<blocks, 128, 0, stream>>>(codes, scales, zero, reinterpret_cast<uint16_t*>(archive + offset),
                                                width, start, position, complete_only);
    return int(cudaGetLastError());
}
int tq_copy_pending_tail(PendingTail source, PendingTail destination, int heads, int width, int padded, int iw,
                         cudaStream_t stream) {
    if (!source.key || !source.value || !source.index || !source.rotated_key || !source.rotated_value ||
        !destination.key || !destination.value || !destination.index || !destination.rotated_key ||
        !destination.rotated_value || heads <= 0 || width <= 0 || padded < width || iw <= 0)
        return int(cudaErrorInvalidValue);
    const auto keys = 4LL * heads * width, rotated = 4LL * heads * padded, index = 4LL * iw;
    const auto total = 2 * keys + 2 * rotated + index;
    if ((total + 255) / 256 > INT_MAX)
        return int(cudaErrorInvalidValue);
    copy_pending_tail<<<unsigned((total + 255) / 256), 256, 0, stream>>>(source, destination, keys, rotated, index);
    return int(cudaGetLastError());
}
int tq_stage_graph_batch(const void* keys, const void* values, const void* index, bool kh, bool vh, bool ih,
                         PendingTail previous, const int64_t* position, float* k, float* v, float* raw, int tokens,
                         int staged, int heads, int width, int iw, int64_t kt, int64_t ks, int64_t vt, int64_t vs,
                         int64_t it, cudaStream_t stream, PendingPoolPositions pool) {
    if (!keys || !values || !index || !position || !previous.key || !previous.value || !previous.index || !k || !v ||
        !raw || tokens < 1 || tokens > 8 || staged < (tokens + 3 + 3) / 4 * 4 || heads <= 0 || width <= 0 || iw <= 0 ||
        kt <= 0 || ks <= 0 || vt <= 0 || vs <= 0 || it <= 0)
        return int(cudaErrorInvalidValue);
    if (pool.starts && (!pool.absolute || !pool.previous || (pool.axes != 1 && pool.axes != 3) ||
                        pool.axis_stride <= 0 || pool.token_stride <= 0 || staged % 4))
        return int(cudaErrorInvalidValue);
    const auto total = int64_t(staged) * (2LL * heads * width + iw);
    if ((total + 255) / 256 > INT_MAX)
        return int(cudaErrorInvalidValue);
    stage_append<<<unsigned((total + 255) / 256), 256, 0, stream>>>(
        keys, values, index, kh, vh, ih, previous.key, previous.value, previous.index, k, v, raw, tokens, 0, heads,
        width, iw, kt, ks, vt, vs, it, position, staged, pool);
    return int(cudaGetLastError());
}
int tq_prepare_graph_images(const float* keys, const float* values, const float* ks, const float* vs,
                            const int64_t* position, int tokens, int heads, int width, int padded, uint8_t* ki,
                            uint8_t* vi, uint16_t* fp16_k, uint16_t* fp16_v, cudaStream_t stream) {
    if (!keys || !values || !ks || !vs || !position || !fp16_k || !fp16_v || bool(ki) != bool(vi) || tokens < 2 ||
        tokens > 8 || heads <= 0 || width <= 0 || width > padded)
        return int(cudaErrorInvalidValue);
    const dim3 grid(heads, (tokens + 6) / 4, 2);
#define IMAGES(W)                                                                                                      \
    prepare_images<W, false, true><<<grid, W, 0, stream>>>(keys, values, ks, vs, ki, vi, tokens, heads, width,         \
                                                           position, reinterpret_cast<half*>(fp16_k),                  \
                                                           reinterpret_cast<half*>(fp16_v))
    switch (padded) {
    case 256:
        IMAGES(256);
        break;
    case 512:
        IMAGES(512);
        break;
    case 1024:
        IMAGES(1024);
        break;
    default:
        return int(cudaErrorInvalidValue);
    }
#undef IMAGES
    return int(cudaGetLastError());
}
int tq_publish_graph_batch(const PendingBatchPublication& b, cudaStream_t stream) {
    if (!b.position || !b.keys || !b.values || !b.fp16_keys || !b.fp16_values || !b.raw_keys || !b.raw_values ||
        !b.raw_index || !b.index_codes || !b.index_scales || !b.index_zero || !b.destinations || !b.views ||
        !b.archive || !b.tail.key || !b.tail.value || !b.tail.index || !b.tail.rotated_key || !b.tail.rotated_value ||
        b.tokens < 1 || b.tokens > 8 || b.heads <= 0 || b.width <= 0 || b.padded_width < b.width ||
        b.index_width <= 0 || b.image_bytes <= 0 || b.destination_slots <= 0)
        return int(cudaErrorInvalidValue);
    const auto record = 2LL * b.image_bytes + 8LL * b.index_width + (b.archive_index ? 2LL * (b.index_width + 2) : 0);
    const auto total =
        std::max<int64_t>({int64_t((b.tokens + 3) / 4) * record, 3LL * (2LL * b.heads * b.width + b.index_width),
                           3LL * b.heads * b.padded_width});
    if ((total + 255) / 256 > INT_MAX)
        return int(cudaErrorInvalidValue);
    publish_graph_batch<<<unsigned((total + 255) / 256), 256, 0, stream>>>(b);
    return int(cudaGetLastError());
}
int tq_batch_causal_views(const PendingBatchCausalViews& b, cudaStream_t stream) {
    const bool commit = b.append_position != nullptr;
    if (!b.raw_keys || !b.raw_values || !b.key_signs || !b.value_signs ||
        (commit && (!b.previous_rotated_keys || !b.previous_rotated_values || !b.committed_rotated_keys ||
                    !b.committed_rotated_values || b.tokens > 8)) ||
        (!commit && (b.staged_begin < 0 || b.staged_begin % 4 || !b.queries)) || b.tokens < 2 || b.queries < 0 ||
        b.queries > b.tokens || b.heads <= 0 || b.width <= 0 || b.width > b.padded_width ||
        (b.queries &&
         (!b.query_positions || !b.selected || !b.keys || !b.values || b.selected_blocks <= 0 ||
          (b.staged_selected ? (!b.staged_positions || b.prefix_base <= 0) : (!b.source_views || !b.views)))))
        return int(cudaErrorInvalidValue);
    if (b.query.heads < 0 || (b.query.heads && (!b.queries || !b.query.input || !b.query.output ||
                                                b.query.head_stride <= 0 || b.query_stride <= 0)))
        return int(cudaErrorInvalidValue);
    if (b.padded_width != 256 && b.padded_width != 512 && b.padded_width != 1024)
        return int(cudaErrorInvalidValue);
    const auto images = int64_t(b.heads) * (b.queries + int(commit)) * 2;
    const auto rotations = int64_t(b.queries) * b.query.heads;
    const auto views = int64_t(b.queries) * b.selected_blocks;
    const auto tiles = images + rotations + (views + b.padded_width - 1) / b.padded_width;
    if (tiles > INT_MAX)
        return int(cudaErrorInvalidValue);
    const auto launch = [&]<int W>() {
        prepare_causal_pending<W><<<unsigned(tiles), W, 0, stream>>>(b, int(images), int(rotations));
    };
    if (b.padded_width == 256)
        launch.template operator()<256>();
    else if (b.padded_width == 512)
        launch.template operator()<512>();
    else
        launch.template operator()<1024>();
    return int(cudaGetLastError());
}
int tq_append_pending(const void* key, const void* value, const void* index, bool kh, bool vh, bool ih,
                      const int64_t* position, float* tail_k, float* tail_v, float* tail_i, float* rotated_k,
                      float* rotated_v, const float* ks, const float* vs, uint16_t* pk, uint16_t* pv,
                      TqBlockView* views, int heads, int width, int padded, int iw, int64_t khs, int64_t vhs,
                      cudaStream_t stream, float* km, float* vm, const PendingQuery* query, PendingCommit commit) {
    if (!key || !value || !index || !position || !tail_k || !tail_v || !tail_i || !rotated_k || !rotated_v || !ks ||
        !vs || !pk || !pv || !views || heads <= 0 || width <= 0 || width > padded || iw <= 0 || khs <= 0 || vhs <= 0)
        return int(cudaErrorInvalidValue);
    if (query && (!query->input || !query->output || query->heads <= 0 || query->head_stride < width ||
                  heads > INT_MAX / 2 || query->heads > INT_MAX - 2 * heads))
        return int(cudaErrorInvalidValue);
    if ((commit.destinations || commit.archive || commit.slots) &&
        (!commit.destinations || !commit.archive || commit.slots <= 0))
        return int(cudaErrorInvalidValue);
#define PENDING_IMPL(W, C)                                                                                             \
    do {                                                                                                               \
        if (query)                                                                                                     \
            append_pending<W, true, C><<<2 * heads + query->heads, W, 0, stream>>>(                                    \
                key, value, index, kh, vh, ih, position, tail_k, tail_v, tail_i, rotated_k, rotated_v, ks, vs,         \
                reinterpret_cast<half*>(pk), reinterpret_cast<half*>(pv), views, heads, width, iw, khs, vhs, km, vm,   \
                query->input, query->output, query->heads, query->head_stride, query->fp16, commit);                   \
        else                                                                                                           \
            append_pending<W, false, C><<<dim3(heads, 2), W, 0, stream>>>(                                             \
                key, value, index, kh, vh, ih, position, tail_k, tail_v, tail_i, rotated_k, rotated_v, ks, vs,         \
                reinterpret_cast<half*>(pk), reinterpret_cast<half*>(pv), views, heads, width, iw, khs, vhs, km, vm,   \
                nullptr, nullptr, 0, 0, false, commit);                                                                \
    } while (false)
#define PENDING(W)                                                                                                     \
    do {                                                                                                               \
        if (commit.destinations) {                                                                                     \
            PENDING_IMPL(W, true);                                                                                     \
        } else {                                                                                                       \
            PENDING_IMPL(W, false);                                                                                    \
        }                                                                                                              \
    } while (false)
    switch (padded) {
    case 256:
        PENDING(256);
        break;
    case 512:
        PENDING(512);
        break;
    case 1024:
        PENDING(1024);
        break;
    default:
        return int(cudaErrorInvalidValue);
    }
#undef PENDING
#undef PENDING_IMPL
    return int(cudaGetLastError());
}
int tq_finalize_pending(const float* km, const float* vm, const float* raw, const TqBlockView* destination,
                        TqBlockView* views, const int64_t* position, uint8_t* archive, int rows, int iw, int slots,
                        cudaStream_t stream, bool complete_only) {
    if (!km || !vm || !raw || !destination || !views || !position || !archive || rows <= 0 || iw <= 0 || slots <= 0)
        return int(cudaErrorInvalidValue);
    finalize_pending<<<dim3(rows, 2), 256, 0, stream>>>(km, vm, raw, destination, views, position, archive, rows, iw,
                                                        slots, complete_only);
    return int(cudaGetLastError());
}
int tq_initialize_destinations(uint8_t* payload, TqBlockView* output, int bytes, int slots, cudaStream_t stream) {
    if (!payload || !output || bytes <= 0 || slots <= 0)
        return int(cudaErrorInvalidValue);
    initialize_destinations<<<(slots + 127) / 128, 128, 0, stream>>>(payload, output, bytes, slots);
    return int(cudaGetLastError());
}
int tq_initialize_fp16_destinations(uint8_t* payload, TqBlockView* output, int bytes, int slots, cudaStream_t stream) {
    if (!payload || !output || bytes <= 0 || slots <= 0)
        return int(cudaErrorInvalidValue);
    initialize_destinations<<<(slots + 127) / 128, 128, 0, stream>>>(payload, output, bytes, slots, 0);
    return int(cudaGetLastError());
}
int tq_publish_contiguous_views(TqBlockView base, TqBlockView* output, int bytes, int count, cudaStream_t stream) {
    if (count < 0 || bytes <= 0 || !base.key || !base.value || !output)
        return int(cudaErrorInvalidValue);
    if (!count)
        return int(cudaSuccess);
    publish_contiguous_views<<<unsigned((int64_t(count) + 127) / 128), 128, 0, stream>>>(base, output, bytes, count);
    return int(cudaGetLastError());
}
int tq_sparse_attention_staged(const uint16_t* staged_keys, const uint16_t* staged_values, const void* query,
                               const float* ks, const float* vs, const uint16_t* relative, const TqBlockView* blocks,
                               const SelectedBlock* selected, const int64_t* positions, void* output, float* rotated,
                               float* partial, float* stats, float* block_log_mass, float* log_norm, float* hits,
                               float* mass, int queries, int heads, int kv_heads, int width, int padded, int count,
                               int parts, int64_t ts, int64_t hs, cudaStream_t stream, bool snapshots, const void* gate,
                               bool gate_half, bool output_half, int64_t gt, int64_t gh, bool query_half,
                               bool allow_fp16_math, bool query_pre_rotated, void* quantized_output) {
    if (!query || !ks || !vs || !relative || !blocks || !selected || !positions || !output || !rotated || !partial ||
        !stats || (quantized_output && (width % 32)) || (mass && (!hits || !block_log_mass || !log_norm)) ||
        queries <= 0 || heads <= 0 || kv_heads <= 0 || heads % kv_heads || width <= 0 || width > padded || count <= 0 ||
        parts <= 0 || parts > 128 || ts <= 0 || hs <= 0 || (gate && (gt <= 0 || gh <= 0)))
        return int(cudaErrorInvalidValue);
#define CALL(W, S)                                                                                                     \
    launch_attention<W, S>(query, ks, vs, relative, blocks, selected, positions, output, rotated, partial, stats,      \
                           block_log_mass, log_norm, hits, mass, queries, heads, kv_heads, width, count, parts, ts,    \
                           hs, stream, gate, gate_half, output_half, gt, gh, query_half, allow_fp16_math,              \
                           query_pre_rotated, staged_keys, staged_values, quantized_output)
    if (snapshots) {
        switch (padded) {
        case 256:
            return CALL(256, true);
        case 512:
            return CALL(512, true);
        case 1024:
            return CALL(1024, true);
        default:
            return int(cudaErrorInvalidValue);
        }
    }
    switch (padded) {
    case 256:
        return CALL(256, false);
    case 512:
        return CALL(512, false);
    case 1024:
        return CALL(1024, false);
    default:
        return int(cudaErrorInvalidValue);
    }
#undef CALL
}
int tq_sparse_attention(const void* query, const float* ks, const float* vs, const uint16_t* relative,
                        const TqBlockView* blocks, const SelectedBlock* selected, const int64_t* positions,
                        void* output, float* rotated, float* partial, float* stats, float* block_log_mass,
                        float* log_norm, float* hits, float* mass, int queries, int heads, int kv_heads, int width,
                        int padded, int count, int parts, int64_t ts, int64_t hs, cudaStream_t stream, bool snapshots,
                        const void* gate, bool gate_half, bool output_half, int64_t gt, int64_t gh, bool query_half,
                        bool allow_fp16_math, bool query_pre_rotated, void* quantized_output) {
    return tq_sparse_attention_staged(nullptr, nullptr, query, ks, vs, relative, blocks, selected, positions, output,
                                      rotated, partial, stats, block_log_mass, log_norm, hits, mass, queries, heads,
                                      kv_heads, width, padded, count, parts, ts, hs, stream, snapshots, gate, gate_half,
                                      output_half, gt, gh, query_half, allow_fp16_math, query_pre_rotated,
                                      quantized_output);
}

int tq_prefill_staging_available(int heads, int kv_heads, int padded, bool* available) {
    if (!available)
        return int(cudaErrorInvalidValue);
    *available = false;
    if (heads <= 0 || kv_heads <= 0 || heads % kv_heads || heads / kv_heads < 4)
        return int(cudaSuccess);
    switch (padded) {
    case 256:
        return int(mma_attention_available<256, false, true>(*available));
    case 512:
        return int(mma_attention_available<512, false, true>(*available));
    case 1024:
        return int(mma_attention_available<1024, false, true>(*available));
    default:
        return int(cudaSuccess);
    }
}
int tq_stage_attention_blocks(const TqBlockView* blocks, const uint16_t* relative, uint16_t* keys, uint16_t* values,
                              int count, int heads, int padded, cudaStream_t stream, const SelectedBlock* selected,
                              int queries, int selected_count, uint32_t* requested) {
    if (!blocks || !relative || !keys || !values || !selected || !requested || queries <= 0 || selected_count <= 0 ||
        count <= 0 || heads <= 0 || count > INT_MAX / heads || (padded != 256 && padded != 512 && padded != 1024))
        return int(cudaErrorInvalidValue);
    clear_requested_blocks<<<unsigned((int64_t(count) + 255) / 256), 256, 0, stream>>>(requested, count);
    const auto total = int64_t(queries) * selected_count;
    mark_requested_blocks<<<unsigned((total + 255) / 256), 256, 0, stream>>>(selected, requested, total, count);
#define STAGE(W)                                                                                                       \
    stage_attention_blocks<W><<<dim3(count* heads, 2), 128, 0, stream>>>(                                              \
        blocks, reinterpret_cast<const half*>(relative), reinterpret_cast<half*>(keys),                                \
        reinterpret_cast<half*>(values), heads, requested)
    switch (padded) {
    case 256:
        STAGE(256);
        break;
    case 512:
        STAGE(512);
        break;
    case 1024:
        STAGE(1024);
        break;
    default:
        return int(cudaErrorInvalidValue);
    }
#undef STAGE
    return int(cudaGetLastError());
}
} // namespace tyloinfer::qsa
