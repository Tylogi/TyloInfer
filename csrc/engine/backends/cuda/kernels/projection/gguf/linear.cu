#include "linear.h"
#include "q6_group.h"
#include "window.h"
#include "routes/stream_plan.cuh"
#include "compact/compact.h"
#include "engine/weights/encoding/gguf_quant.h"
#include "engine/backends/cuda/kernels/ggml/common.cuh"
#include "decode.cuh"
#include "dot/dot.cuh"
#include "dot/q5_group32.cuh"
#include "../../warp_sums.cuh"
#include "../../system_ready.cuh"
#include "../../ffn/situ.cuh"
#include "../../moe/reduce.cuh"
#include "routes/rows.cuh"
#include "routes/shared.cuh"
#include "quantize.cuh"
#include "gate_up.cuh"
#include "dense/rows.cuh"
#include "dense/streamed_q5.cuh"
#include "dense/interleaved.cuh"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "../../kernel_dispatch_trace.h"
#include <algorithm>
#include <numeric>
#include <atomic>
#include <climits>
#include <stdexcept>
#include <cstdio>
#include <cstdlib>
#include <type_traits>

namespace tyloi::cuda::gguf {
namespace {
template <int Format>
inline constexpr bool has_decoded_weight = requires { typename PreparedDot<Format>::DecodedWeight; };
// Prepared IQ dot products reuse each Q8 activation across two output rows.
// Keep standalone and grouped M=1 projections on the same reduction tree.
template <int Format>
inline constexpr bool dense_m1_row_reuse =
    Format == GGML_TYPE_IQ1_S || Format == GGML_TYPE_IQ1_M || Format == GGML_TYPE_IQ2_XXS ||
    Format == GGML_TYPE_IQ2_XS || Format == GGML_TYPE_IQ2_S || Format == GGML_TYPE_IQ3_XXS ||
    Format == GGML_TYPE_IQ3_S || Format == GGML_TYPE_Q2_K || Format == GGML_TYPE_Q4_K || Format == GGML_TYPE_Q5_K ||
    Format == GGML_TYPE_Q6_K || Format == GGML_TYPE_IQ4_XS;
template <int Format>
inline constexpr bool dense_long_reduction =
    Format == GGML_TYPE_IQ1_S || Format == GGML_TYPE_IQ1_M || Format == GGML_TYPE_IQ2_XXS ||
    Format == GGML_TYPE_IQ2_XS || Format == GGML_TYPE_IQ2_S || Format == GGML_TYPE_IQ3_XXS ||
    Format == GGML_TYPE_Q2_K || Format == GGML_TYPE_IQ4_XS;
constexpr int projection_reduction_warps(std::int64_t parts) {
    // Populate complete warps on short axes without issuing multiple passes
    // through the same row. Large reductions retain the four-warp tile.
    if (parts < 64)
        return 1;
    const auto needed = (parts + 31) / 32;
    return int(needed < 4 ? needed : 4);
}
__global__ void copy_cpu_input(const float* input, float* mapped, std::int64_t count) {
    const auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        mapped[i] = input[i];
}
__global__ void snapshot_direct_cpu_plan(const std::uint64_t* source, const std::uint32_t* cancelled,
                                         std::uint64_t* destination, std::uint64_t capacity,
                                         const volatile std::int32_t* cpu_slots, std::int32_t* device_slots,
                                         std::int64_t slots, const RouteGroup* host_groups, RouteGroup* device_groups,
                                         std::int64_t group_capacity) {
    __shared__ stream_plan_detail::Header header;
    StreamPlanSnapshot p;
    p.mapped = source;
    p.cancelled = cancelled;
    p.snapshot = destination;
    p.capacity = capacity;
    p.cpu_slots = const_cast<const std::int32_t*>(cpu_slots);
    p.device_slots = device_slots;
    p.slots = slots;
    p.host_groups = host_groups;
    p.device_groups = device_groups;
    p.group_capacity = group_capacity;
    stream_plan_detail::read_header(p, header);
    __syncthreads();
    stream_plan_detail::copy_payload(p, header);
}
template <typename Input, bool Full>
__global__ void quantize_q8(const Input* input, std::int64_t count, block_q8_1* output) {
    // Allow downstream projections to read immutable weights while this
    // block waits for the producer of the activation.
    dependent_release();
    dependent_wait();
    const auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (Full || i < count)
        store_q8<true>(input[i], i, output);
}
template <bool Half, bool Masked>
__global__ void swiglu_q8(const float* gate, const float* up, std::int64_t count, float limit, block_q8_1* output,
                          std::int64_t columns, const std::uint32_t* active_slots) {
    const auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= count)
        return;
    if constexpr (Masked)
        if (!(*active_slots & (1u << (i / columns))))
            return;
    const auto value = swiglu_q8_value<Half>(gate[i], up[i], limit);
    store_q8(value, i, output);
}

template <int Format, int Rows>
__global__ void project_dense_q8_rows(const std::uint8_t* packed, std::uint64_t stride, std::int64_t rows,
                                      std::int64_t columns, int tokens, const block_q8_1* input, void* output,
                                      bool half_output) {
    const auto row = std::int64_t(blockIdx.x) * 4 + threadIdx.y;
    if (row >= rows)
        return;
    float sums[Rows]{};
    q8_dot_row_partials<Format, Rows>(packed + row * stride, input, columns, threadIdx.x, tokens, sums);
    constexpr int Capacity = warp_sums::capacity(Rows);
    float values[Capacity]{};
#pragma unroll
    for (int t = 0; t < Rows; ++t)
        values[t] = sums[t];
    const int lane = threadIdx.x, token = warp_sums::index<Capacity>(lane);
    const float sum = warp_sums::reduce<Capacity>(values, lane);
    if (token < tokens && lane == warp_sums::owner<Capacity>(token))
        store_projection(output, std::int64_t(token) * rows + row, sum, half_output);
}

template <bool PositionMajor>
__global__ void swiglu_paired_half_q8(const half* gate, const half* up, int64_t gate_stride, int64_t up_stride,
                                      int64_t tokens, int64_t width, block_q8_1* output) {
    const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= tokens * width)
        return;
    const auto row = i / width, column = i % width;
    const float value = swiglu_q8_value<true>(__half2float(gate[row * gate_stride + column]),
                                              __half2float(up[row * up_stride + column]), 0.f);
    if constexpr (PositionMajor)
        store_q8_position_major(value, i, width, int(tokens), output);
    else
        store_q8(value, i, output);
}

__global__ void situ_paired_q8(const float* input, int64_t elements, int64_t width, float beta, float inverse_beta,
                               float linear_beta, float inverse_linear_beta, block_q8_1* output) {
    const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= elements)
        return;
    const auto at = i + i / width * width;
    const float value =
        situ_product(input[at], input[at + width], beta, inverse_beta, linear_beta, inverse_linear_beta);
    store_q8(value, i, output);
}

#include "dense/group.cuh"
#include "dense/pairs.cuh"

template <int Format, bool Routed>
__global__ void project_q8(const std::uint8_t* packed, const std::uint64_t* addresses, std::uint64_t stride,
                           std::int64_t experts, std::int64_t rows, std::int64_t columns, const std::int64_t* ids,
                           std::int64_t tokens, std::int64_t routes, const block_q8_1* input, bool routed_input,
                           void* output, bool preserve_missing = false, bool half_output = false,
                           const RouteGroup* groups = nullptr) {
    const auto index = std::int64_t(blockIdx.x) * 4 + threadIdx.y;
    const auto count = Routed ? tokens * routes * rows : rows;
    if (index >= count)
        return;
    const auto row = Routed ? index % rows : index;
    const auto group = Routed ? index / rows : 0;
    if (Routed && groups && group >= groups[0].count)
        return;
    const auto slot = Routed && groups ? groups[group + 1].slots[0] : group;
    const auto expert = Routed ? (groups ? groups[group + 1].expert : ids[slot]) : 0;
    const auto address =
        Routed ? (expert >= 0 && expert < experts ? addresses[expert] : 0) : reinterpret_cast<std::uint64_t>(packed);
    const auto* weight = reinterpret_cast<const std::uint8_t*>(address) + row * stride;
    const int lane = threadIdx.x;
    for (std::int64_t token = 0; token < (Routed ? 1 : tokens); ++token) {
        const auto input_row = Routed ? (routed_input ? slot : slot / routes) : token;
        const float value = address ? q8_dot<Format>(weight, input + input_row * (columns / 32), columns, lane) : 0.f;
        if (!lane && (address || !preserve_missing)) {
            if constexpr (Routed)
                store_projection(static_cast<float*>(output), slot * rows + row, value);
            else
                store_projection(output, token * rows + row, value, half_output);
        }
    }
}
// A long K can leave a reused-row grid short of the device's actual resident
// block capacity. Four K warps retain two-row activation reuse and expose
// enough CTAs without a global partial-result buffer or another kernel.
template <int Format>
int dense_reuse_k_warps(std::int64_t rows, std::int64_t columns, std::uint64_t group_reused_blocks = 0) {
    // Match the windowed Q5 reduction so KV rounding does not depend on batching.
    if constexpr (Format == GGML_TYPE_Q5_K)
        return whole_q8_k_warps(columns);
    else if constexpr (Format == GGML_TYPE_IQ4_XS || Format == GGML_TYPE_Q6_K) {
        // Both decoders cover complete Q8 groups. Keep their K partition
        // independent of output-row count so wide row grids also benefit
        // from coalesced cooperative reads rather than forcing one warp.
        return canonical_iq4_k_warps(columns);
    } else if constexpr (!dense_m1_row_reuse<Format> || Format == GGML_TYPE_IQ1_S || Format == GGML_TYPE_IQ1_M)
        return 1;
    else {
        const auto parts = columns / M1PreparedDot<Format>::qk * M1PreparedDot<Format>::parts;
        if (parts < 4 * 32)
            return 1; // At least one fragment per cooperating lane.
        // Three K warps avoid a partial final wave when they divide the
        // fragment count evenly and four warps do not.
        const int cooperative_warps = parts % (3 * 32) == 0 && parts % (4 * 32) != 0 ? 3 : 4;
        int device = 0;
        auto check = [](cudaError_t e) {
            if (e != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(e));
        };
        check(cudaGetDevice(&device));
        static thread_local int cached_device = -1, sms = 0, active = 0;
        if (cached_device != device) {
            check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
            check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, project_dense_reused_q8<Format, 2>, 128, 0));
            cached_device = device;
        }
        const auto blocks = group_reused_blocks ? group_reused_blocks : std::uint64_t((rows + 7) / 8);
        return active > 0 && blocks < std::uint64_t(sms) * unsigned(active) ? cooperative_warps : 1;
    }
}

// Streaming Q6 rows favor more independent readers. Cache-resident matrices
// retain two-row activation reuse; the FP32 reduction tree is identical.
bool exceeds_l2(std::int64_t rows, std::uint64_t stride) {
    int device = 0;
    const auto check = [](cudaError_t status) {
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    };
    check(cudaGetDevice(&device));
    static thread_local int cached_device = -1, bytes = 0;
    if (cached_device != device) {
        check(cudaDeviceGetAttribute(&bytes, cudaDevAttrL2CacheSize, device));
        cached_device = device;
    }
    return bytes > 0 && stride > 0 && std::uint64_t(rows) > std::uint64_t(bytes) / stride;
}

// A one-warp row leaves only ceil(N/4) CTAs. Cooperating on K gives
// each output its own CTA when that grid cannot fill the actual resident
// capacity. Large matrices keep the lower-overhead four-output layout.
template <int Format>
bool single_token_dense_cooperative(std::int64_t rows, std::int64_t parts, std::uint64_t group_blocks = 0) {
    constexpr bool supported = Format == GGML_TYPE_Q8_0 || Format == GGML_TYPE_Q5_K || Format == GGML_TYPE_Q6_K ||
                               Format == GGML_TYPE_IQ4_XS || dense_long_reduction<Format>;
    if constexpr (!supported || dense_m1_row_reuse<Format>)
        return false;
    else {
        if (parts < 64 || rows < 1 || rows > INT_MAX)
            return false;
        if (const auto* option = tyloi::cuda::env_lookup("TYLOINFER_GGUF_DENSE_M1_COOPERATIVE");
            option && option[0] == '0')
            return false;
        // Four warps shorten the serial chain on long reductions. Require
        // four weight fragments per cooperating lane to amortize the shared
        // partial reduction; the cutoff is independent of model dimensions.
        if constexpr (dense_long_reduction<Format>)
            if (parts >= 4 * 32 * 4)
                return true;
        if constexpr (Format != GGML_TYPE_Q8_0 && Format != GGML_TYPE_Q5_K && Format != GGML_TYPE_Q6_K &&
                      Format != GGML_TYPE_IQ4_XS)
            return false;
        int device = 0, sms = 0, active = 0;
        const auto checked = [](cudaError_t status) {
            if (status != cudaSuccess)
                throw std::runtime_error(cudaGetErrorString(status));
        };
        checked(cudaGetDevice(&device));
        checked(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        const void* function = group_blocks ? reinterpret_cast<const void*>(project_dense_group<1>)
                                            : reinterpret_cast<const void*>(project_q8<Format, false>);
        checked(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, function, 128, 0));
        const auto blocks = group_blocks ? group_blocks : std::uint64_t((rows + 3) / 4);
        return active > 0 && blocks < std::uint64_t(sms) * std::uint64_t(active);
    }
}
template <int Format>
__global__ void project_grouped_q8(const std::uint64_t* addresses, std::uint64_t stride, std::int64_t experts,
                                   std::int64_t rows, std::int64_t columns, const RouteGroup* groups,
                                   std::int64_t routes, const block_q8_1* input, bool routed_input, float* output,
                                   bool preserve_missing) {
    const auto tiles = (rows + 3) / 4;
    // Separate the two dimensions: no 64-bit division is needed to recover
    // an expert group and an output row inside the persistent work loop.
    for (int index = blockIdx.y; index < groups[0].count; index += gridDim.y) {
        const auto* group = groups + 1 + index;
        for (auto tile = std::int64_t(blockIdx.x); tile < tiles; tile += gridDim.x) {
            const auto row = tile * 4 + threadIdx.y;
            if (row >= rows)
                continue;
            const auto address = group->expert >= 0 && group->expert < experts ? addresses[group->expert] : 0;
            if (group->count == 1) {
                const auto slot = group->slots[0], input_row = routed_input ? slot : slot / int(routes);
                const float value =
                    address ? q8_dot<Format>(reinterpret_cast<const std::uint8_t*>(address) + row * stride,
                                             input + std::int64_t(input_row) * (columns / 32), columns, threadIdx.x)
                            : 0.f;
                if (!threadIdx.x && (address || !preserve_missing))
                    output[slot * rows + row] = value;
                continue;
            }
            const auto apply = [&]<int Lanes>() {
                const int token = threadIdx.x / Lanes;
                const bool active = token < group->count;
                const auto slot = active ? group->slots[token] : 0;
                const auto input_row = routed_input ? slot : slot / int(routes);
                const float value =
                    address
                        ? q8_dot_subwarp<Format, Lanes>(reinterpret_cast<const std::uint8_t*>(address) + row * stride,
                                                        input + std::int64_t(input_row) * (columns / 32), columns,
                                                        threadIdx.x, active)
                        : 0.f;
                if (threadIdx.x % Lanes == 0 && active && (address || !preserve_missing))
                    output[slot * rows + row] = value;
            };
            if (group->count <= 2)
                apply.template operator()<16>();
            else if (group->count <= 4)
                apply.template operator()<8>();
            else
                apply.template operator()<4>();
        }
    }
}
__device__ float staged_value(int type, const std::uint8_t* row, std::uint64_t column) {
    switch (type) {
    case GGML_TYPE_F16:
        return __half2float(reinterpret_cast<const half*>(row)[column]);
    case GGML_TYPE_BF16:
        return __uint_as_float(std::uint32_t(reinterpret_cast<const std::uint16_t*>(row)[column]) << 16);
    case GGML_TYPE_F32:
        return reinterpret_cast<const float*>(row)[column];
#define TYLOINFER_GGUF_VALUE(name)                                                                                     \
    case GGML_TYPE_##name:                                                                                             \
        return gguf_value<GGML_TYPE_##name>(row, column);
        TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_VALUE)
#undef TYLOINFER_GGUF_VALUE
    default:
        return 0.f;
    }
}

template <typename Output>
__global__ void decode_packet(const std::uint8_t* packet, std::int64_t rows, std::int64_t columns, Output* output) {
    const auto* descriptors = reinterpret_cast<const StagedRow*>(packet);
    for (auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < rows * columns;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        const auto descriptor = descriptors[i / columns];
        output[i] = Output(staged_value(descriptor.type, packet + descriptor.offset, i % columns));
    }
}

template <int Format, typename Output, bool Embedding>
__global__ void decode_rows(const std::uint8_t* packed, std::uint64_t stride, std::int64_t rows, std::int64_t columns,
                            const std::int64_t* ids, std::int64_t count, Output* output) {
    const auto index = (std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x) * 8;
    const auto step = std::int64_t(gridDim.x) * blockDim.x * 8;
    for (auto i = index; i < count * columns; i += step) {
        const auto row = Embedding ? ids[i / columns] : i / columns;
        float values[8]{};
        if (row >= 0 && row < rows)
            gguf_values8<Format>(packed + std::uint64_t(row) * stride, i % columns, values);
        gguf_store8(output + i, values);
    }
}

// One warp per output row; all tokens reuse the packed row in the same launch.
// This exact FP32 path also provides a reference for subsequent integer dots.
template <int Format>
__global__ void project_rows(const std::uint8_t* packed, std::uint64_t stride, std::int64_t rows, std::int64_t columns,
                             const float* input, std::int64_t tokens, float* output) {
    const auto row = std::int64_t(blockIdx.x) * 4 + threadIdx.y;
    if (row >= rows)
        return;
    const int lane = threadIdx.x;
    for (std::int64_t token = 0; token < tokens; ++token) {
        float sum = 0.f;
        for (std::int64_t k = lane; k < columns; k += 32)
            sum = fmaf(gguf_value<Format>(packed + std::uint64_t(row) * stride, k), input[token * columns + k], sum);
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        if (!lane)
            output[token * rows + row] = sum;
    }
}

void checked_launch() {
    const auto error = cudaGetLastError();
    if (error != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(error));
}

template <int Format>
__global__ void project_experts(const std::uint64_t* addresses, std::uint64_t stride, std::int64_t experts,
                                std::int64_t rows, std::int64_t columns, const std::int64_t* ids, std::int64_t slots,
                                std::int64_t routes, const float* input, bool routed_input, float* output) {
    const auto index = std::int64_t(blockIdx.x) * 4 + threadIdx.y;
    if (index >= slots * rows)
        return;
    const auto slot = index / rows, row = index % rows, expert = ids[slot];
    const auto address = expert >= 0 && expert < experts ? addresses[expert] : 0;
    const int lane = threadIdx.x;
    float sum = 0.f;
    if (address) {
        const auto* packed = reinterpret_cast<const std::uint8_t*>(address) + row * stride;
        const auto* x = input + (routed_input ? slot : slot / routes) * columns;
        for (std::int64_t k = lane; k < columns; k += 32)
            sum = fmaf(gguf_value<Format>(packed, k), x[k], sum);
    }
    for (int offset = 16; offset; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane)
        output[index] = sum;
}

template <typename Output, bool Embedding>
void decode(ggml_type type, const void* packed, std::uint64_t stride, std::int64_t rows, std::int64_t columns,
            const std::int64_t* ids, std::int64_t count, Output* output, cudaStream_t stream) {
    if (count == 0)
        return;
    const auto blocks = static_cast<unsigned>(std::min<std::int64_t>(65535, (count * columns + 2047) / 2048));
    switch (type) {
#define TYLOINFER_GGUF_DECODE(name)                                                                                    \
    case GGML_TYPE_##name:                                                                                             \
        decode_rows<GGML_TYPE_##name, Output, Embedding><<<blocks, 256, 0, stream>>>(                                  \
            static_cast<const std::uint8_t*>(packed), stride, rows, columns, ids, count, output);                      \
        break;
        TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_DECODE)
#undef TYLOINFER_GGUF_DECODE
    default:
        throw std::invalid_argument("unsupported CUDA GGUF decoder");
    }
    checked_launch();
}
} // namespace

void snapshot_direct_plan(const void* mapped, const std::uint32_t* cancelled, void* snapshot, std::uint64_t capacity,
                          const std::int32_t* cpu_slots, std::int32_t* device_slots, std::int64_t slots,
                          const RouteGroup* host_groups, RouteGroup* device_groups, std::int64_t group_capacity,
                          cudaStream_t stream) {
    snapshot_direct_cpu_plan<<<1, 256, 0, stream>>>(static_cast<const std::uint64_t*>(mapped), cancelled,
                                                    static_cast<std::uint64_t*>(snapshot), capacity, cpu_slots,
                                                    device_slots, slots, host_groups, device_groups, group_capacity);
    checked_launch();
}
void publish_cpu_input(const float* input, float* mapped, std::int64_t count, cudaStream_t stream) {
    if (count <= 0)
        return;
    copy_cpu_input<<<unsigned((count + 255) / 256), 256, 0, stream>>>(input, mapped, count);
    checked_launch();
}
void reduce_moe_output(const float* pairs, const float* weights, std::int64_t tokens, std::int64_t routes,
                       std::int64_t columns, bool half_output, void* output, const float* cpu_values,
                       const std::uint32_t* cpu_masks, const std::uint32_t* cpu_ready, cudaStream_t stream,
                       std::uint64_t* cpu_waited_until, const void* shared_f16) {
    if (!tokens || !columns)
        return;
    if (tokens < 0 || routes <= 0 || columns < 0 || tokens > INT64_MAX / columns || (shared_f16 && !half_output) ||
        ((cpu_values == nullptr) != (cpu_masks == nullptr)) || (cpu_ready && !cpu_values) ||
        (cpu_waited_until && !cpu_ready))
        throw std::invalid_argument("GGUF routed output geometry");
    const auto blocks = unsigned(std::min<std::int64_t>(65535, (tokens * columns + 255) / 256));
    // One system-memory flag read for the whole grid. Repeating it in every
    // reduction CTA makes PCIe control latency grow with matrix width. A
    // public Graph stage may already have joined CPU completion on this
    // stream; in that case the paired values/masks need no second wait.
    if (cpu_ready)
        tyloi::cuda::wait_mapped_flag(cpu_ready, stream, cpu_waited_until);
    const auto launch = [&]<bool Half>() {
        const auto run = [&]<bool MultiWordMask>() {
            const auto function = moe_reduce_detail::reduce_float_pairs<Half, MultiWordMask>;
            function<<<blocks, 256, 0, stream>>>(pairs, weights, tokens, routes, columns, output, cpu_values, cpu_masks,
                                                 static_cast<const half*>(shared_f16));
            if (dispatch_trace::enabled() && (cpu_masks || shared_f16))
                dispatch_trace::record(stream, "gguf_routed_reduce", reinterpret_cast<const void*>(function),
                                       "shared_output=" + std::to_string(shared_f16 != nullptr) +
                                           " packed_cpu_mask=" + std::to_string(cpu_masks != nullptr));
        };
        if (cpu_masks && routes > 32)
            run.template operator()<true>();
        else
            run.template operator()<false>();
    };
    if (half_output)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
    checked_launch();
}
void reduce_moe_output_shared_f32(const float* pairs, const float* weights, std::int64_t tokens, std::int64_t routes,
                                  std::int64_t columns, float* output, const float* shared, const float* cpu_values,
                                  const std::uint32_t* cpu_masks, cudaStream_t stream) {
    if (!tokens || !columns)
        return;
    if (tokens < 0 || routes <= 0 || columns < 0 || tokens > INT64_MAX / columns || !pairs || !weights || !output ||
        !shared || ((cpu_values == nullptr) != (cpu_masks == nullptr)))
        throw std::invalid_argument("GGUF shared F32 routed output geometry");
    const auto blocks = unsigned(std::min<std::int64_t>(65535, (tokens * columns + 255) / 256));
    const auto launch = [&]<bool MultiWordMask>() {
        const auto function = moe_reduce_detail::reduce_half_pairs_shared_float<MultiWordMask>;
        function<<<blocks, 256, 0, stream>>>(pairs, weights, tokens, routes, columns, output, cpu_values, cpu_masks,
                                             shared);
        if (dispatch_trace::enabled())
            dispatch_trace::record(stream, "gguf_routed_reduce_shared_f32", reinterpret_cast<const void*>(function),
                                   "routed_rounding=f16 shared=f32");
    };
    if (cpu_masks && routes > 32)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
    checked_launch();
}
void staged_rows(const void* packet, std::int64_t rows, std::int64_t columns, void* output, bool half_output,
                 cudaStream_t stream) {
    if (!rows)
        return;
    const auto blocks = static_cast<unsigned>(std::min<std::int64_t>(65535, (rows * columns + 255) / 256));
    const auto* source = static_cast<const std::uint8_t*>(packet);
    if (half_output)
        decode_packet<<<blocks, 256, 0, stream>>>(source, rows, columns, static_cast<half*>(output));
    else
        decode_packet<<<blocks, 256, 0, stream>>>(source, rows, columns, static_cast<float*>(output));
    checked_launch();
}

void dequantize_rows(ggml_type type, const void* packed, std::uint64_t stride, std::int64_t rows, std::int64_t columns,
                     void* output, bool half_output, cudaStream_t stream) {
    if (type >= GGML_TYPE_PTQ1_0 && type <= GGML_TYPE_TQK4) {
        compact_dequantize(CompactFormat(type), packed, stride, rows, columns, output, half_output, stream);
        return;
    }
    if (half_output)
        decode<half, false>(type, packed, stride, rows, columns, nullptr, rows, static_cast<half*>(output), stream);
    else
        decode<float, false>(type, packed, stride, rows, columns, nullptr, rows, static_cast<float*>(output), stream);
}

void embedding_rows(ggml_type type, const void* packed, std::uint64_t stride, std::int64_t rows, std::int64_t columns,
                    const std::int64_t* ids, std::int64_t count, float* output, cudaStream_t stream) {
    decode<float, true>(type, packed, stride, rows, columns, ids, count, output, stream);
}

void matvec(ggml_type type, const void* packed, std::uint64_t stride, std::int64_t rows, std::int64_t columns,
            const float* input, std::int64_t tokens, float* output, cudaStream_t stream) {
    if (!tokens || !rows)
        return;
    if (type >= GGML_TYPE_PTQ1_0 && type <= GGML_TYPE_TQK4) {
        compact_project(CompactFormat(type), packed, stride, rows, columns, input, CompactInput::Float32, tokens,
                        output, false, stream);
        return;
    }
    const dim3 threads(32, 4);
    const auto blocks = static_cast<unsigned>((rows + 3) / 4);
    switch (type) {
#define TYLOINFER_GGUF_MATVEC(name)                                                                                    \
    case GGML_TYPE_##name:                                                                                             \
        project_rows<GGML_TYPE_##name><<<blocks, threads, 0, stream>>>(static_cast<const std::uint8_t*>(packed),       \
                                                                       stride, rows, columns, input, tokens, output);  \
        break;
        TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_MATVEC)
#undef TYLOINFER_GGUF_MATVEC
    default:
        throw std::invalid_argument("unsupported CUDA GGUF projection");
    }
    checked_launch();
}

std::uint64_t q8_row_bytes(std::int64_t columns) {
    if (columns <= 0 || columns % 32)
        throw std::invalid_argument("GGUF Q8 activation requires complete 32-value blocks");
    return std::uint64_t(columns / 32) * sizeof(block_q8_1);
}
namespace {
template <class Input>
void submit_q8(const Input* input, std::int64_t tokens, std::int64_t columns, void* packed, cudaStream_t stream) {
    q8_row_bytes(columns);
    if (!tokens)
        return;
    const auto count = tokens * columns;
    const auto blocks = static_cast<unsigned>((count + 255) / 256);
    auto* output = static_cast<block_q8_1*>(packed);
    // Complete 32-value groups guarantee that even the tail uses full warps.
    const auto kernel = count % 256 == 0 ? quantize_q8<Input, true> : quantize_q8<Input, false>;
    launch_dependent(true, kernel, blocks, 256, 0, stream, input, count, output);
    checked_launch();
    if (dispatch_trace::enabled())
        dispatch_trace::record(
            stream, "gguf_quantize_q8", reinterpret_cast<const void*>(kernel),
            "M=" + std::to_string(tokens) + " full=" + std::to_string(count % 256 == 0) +
                " dependent=" + std::to_string(dependent_kernel_supported(reinterpret_cast<const void*>(kernel))));
}
} // namespace
void quantize_input(const float* input, std::int64_t tokens, std::int64_t columns, void* packed, cudaStream_t stream) {
    submit_q8(input, tokens, columns, packed, stream);
}
void quantize_input_f16(const void* input, std::int64_t tokens, std::int64_t columns, void* packed,
                        cudaStream_t stream) {
    submit_q8(static_cast<const half*>(input), tokens, columns, packed, stream);
}
bool supports_interleaved_activation(ggml_type type, std::int64_t tokens) noexcept {
    return tokens >= 2 && tokens <= 4 &&
           (type == GGML_TYPE_IQ3_S || type == GGML_TYPE_IQ3_XXS || type == GGML_TYPE_IQ4_XS);
}
std::uint64_t interleaved_activation_bytes(std::int64_t tokens, std::int64_t columns) {
    q8_row_bytes(columns);
    if (tokens < 2 || tokens > 8 || columns > INT_MAX)
        throw std::invalid_argument("GGUF interleaved activation geometry differs");
    if (tokens >= 5)
        return std::uint64_t(columns) * std::uint64_t(tokens) * 11 / 8;
    return std::uint64_t(columns) * (tokens == 2 ? 2 : 4) * 9 / 8;
}
void quantize_input_interleaved(const void* input, bool half_input, std::int64_t tokens, std::int64_t columns,
                                void* output, void* native, cudaStream_t stream) {
    interleaved_activation_bytes(tokens, columns);
    if (!input || !output)
        throw std::invalid_argument("GGUF interleaved activation storage missing");
    if (tokens >= 5 && (reinterpret_cast<std::uintptr_t>(output) & 15))
        throw std::invalid_argument("GGUF split Q8 code planes require 16-byte alignment");
    const auto blocks = unsigned((tokens * columns + 255) / 256);
    if (half_input)
        quantize_position_major<<<blocks, 256, 0, stream>>>(static_cast<const half*>(input), columns, int(tokens),
                                                            output, static_cast<block_q8_1*>(native));
    else
        quantize_position_major<<<blocks, 256, 0, stream>>>(static_cast<const float*>(input), columns, int(tokens),
                                                            output, static_cast<block_q8_1*>(native));
    checked_launch();
}
void matvec_interleaved(ggml_type type, const void* packed, std::uint64_t stride, std::int64_t rows,
                        std::int64_t columns, const void* input, std::int64_t tokens, void* output, bool half_output,
                        cudaStream_t stream) {
    interleaved_activation_bytes(tokens, columns);
    if (!supports_interleaved_activation(type, tokens) || rows < 0 || rows > INT_MAX ||
        columns % ggml_blck_size(type) || stride < std::uint64_t(columns / ggml_blck_size(type)) * ggml_type_size(type))
        throw std::invalid_argument("GGUF interleaved projection geometry differs");
    if (!rows)
        return;
    const auto capacity = tokens == 2 ? 2 : 4;
    const auto* scales = reinterpret_cast<const float*>(static_cast<const std::uint8_t*>(input) + columns * capacity);
    const auto launch = [&]<int Format, int Count>() {
        const auto run = [&]<bool Cooperative, int Warps>() {
            constexpr int Outputs = Cooperative ? 2 : 4;
            const auto function = project_dense_position_major<Format, Count, Cooperative, Warps>;
            function<<<unsigned((rows + Outputs - 1) / Outputs), dim3(32, Warps), 0, stream>>>(
                static_cast<const std::uint8_t*>(packed), stride, rows, int(columns), input, scales, output,
                half_output);
            if (tyloi::cuda::dispatch_trace::enabled())
                tyloi::cuda::dispatch_trace::record(
                    stream, "gguf_dense_position_major", reinterpret_cast<const void*>(function),
                    "format=" + std::to_string(Format) + " M=" + std::to_string(Count) +
                        " cooperative=" + std::to_string(Cooperative) + " warps=" + std::to_string(Warps) +
                        " streamed_iq4=" + std::to_string(Format == GGML_TYPE_IQ4_XS && Cooperative));
        };
        if constexpr (Format == GGML_TYPE_IQ4_XS) {
            const int warps = canonical_iq4_k_warps(columns);
            if (warps == 3)
                run.template operator()<true, 3>();
            else if (warps == 4)
                run.template operator()<true, 4>();
            else
                run.template operator()<false, 4>();
        } else
            run.template operator()<false, 4>();
    };
    const auto select = [&]<int Format>() {
        if (tokens == 2)
            launch.template operator()<Format, 2>();
        else if (tokens == 3)
            launch.template operator()<Format, 3>();
        else
            launch.template operator()<Format, 4>();
    };
    if (type == GGML_TYPE_IQ3_S)
        select.template operator()<GGML_TYPE_IQ3_S>();
    else if (type == GGML_TYPE_IQ3_XXS)
        select.template operator()<GGML_TYPE_IQ3_XXS>();
    else
        select.template operator()<GGML_TYPE_IQ4_XS>();
    checked_launch();
}

// Retain enough independent row tiles to occupy the device when widening
// the token window. Cache the resource query per kernel and current device.
template <int M, int Warps> static bool has_q8_wave(unsigned tiles, std::int64_t tokens) {
    int device = 0;
    dependent_check(cudaGetDevice(&device));
    static thread_local int cached_device = -1;
    static thread_local unsigned wave = 0;
    if (cached_device != device) {
        int sms = 0, blocks = 0;
        dependent_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
        dependent_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(
            &blocks, project_dense_group_whole<M, Warps, GGML_TYPE_Q8_0>, 32 * Warps, 0));
        wave = unsigned(sms) * unsigned(blocks);
        cached_device = device;
    }
    return wave && std::uint64_t(tiles) * (tokens / M) >= wave;
}

void matvec_group(const DenseProjection* projections, std::size_t count, std::int64_t columns, const void* native_input,
                  const void* interleaved_input, std::int64_t tokens, bool half_output, cudaStream_t stream) {
    if (tokens < 1 || tokens > 32 || (tokens > 4 && tokens % 2) || columns < 1 || columns > INT_MAX ||
        (!projections && count))
        throw std::invalid_argument("GGUF dense group geometry differs");
    if (try_underfilled_q6_group(projections, count, columns, native_input, tokens, half_output, stream))
        return;
    // Judge M1 against all submitted matrices, so a tiny projection beside
    // a large saturated one does not multiply its launch work unnecessarily.
    std::uint64_t group_blocks = 0, group_reused_blocks = 0;
    if (tokens == 1)
        for (std::size_t i = 0; i < count; ++i) {
            if (projections[i].rows > 0 && projections[i].rows <= INT_MAX) {
                group_blocks += std::uint64_t(projections[i].rows + 3) / 4;
                // Every ordinary reused-row member emits eight output rows.
                // A full group does not need extra K warps for each small member.
                group_reused_blocks += std::uint64_t(projections[i].rows + 7) / 8;
            }
        }
    DenseGroupPacket packet{};
    unsigned blocks = 0;
    const auto submit = [&] {
        if (!packet.count)
            return;
        const bool hc = tokens == 1 && columns == 8192 && !half_output && packet.count == 2 &&
                        ((packet.entries[0].projection.rows == 256 && packet.entries[1].projection.rows == 4) ||
                         (packet.entries[0].projection.rows == 4 && packet.entries[1].projection.rows == 256)) &&
                        std::all_of(packet.entries, packet.entries + packet.count, [](const auto& e) {
                            return e.projection.type == GGML_TYPE_Q8_0 && e.cooperative && e.warps == 4;
                        });
        if (hc) {
            launch_dependent(true, project_dense_hc_q8_prefetched, blocks, dim3(32, 4), 0, stream, packet,
                             static_cast<const block_q8_1*>(native_input));
            if (dispatch_trace::enabled())
                dispatch_trace::record(stream, "gguf_hc_down_prefetched",
                                       reinterpret_cast<const void*>(project_dense_hc_q8_prefetched),
                                       "M=1 columns=8192 rows=256+4 warps=4 prefetch_fragments=8");
            checked_launch();
            packet = {};
            blocks = 0;
            return;
        }
        const bool single = tokens == 1 && std::none_of(packet.entries, packet.entries + packet.count,
                                                        [](const auto& entry) { return entry.cooperative; });
        if (single) {
            const bool long_k = std::any_of(packet.entries, packet.entries + packet.count, [](const auto& e) {
                switch (e.projection.type) {
#define REUSED_LONG(name)                                                                                              \
    case GGML_TYPE_##name:                                                                                             \
        return dense_m1_row_reuse<GGML_TYPE_##name> && e.warps > 1;
                    TYLOINFER_GGUF_FORMATS(REUSED_LONG)
#undef REUSED_LONG
                default:
                    return false;
                }
            });
            // Complete small projections before large peers. Preserve each
            // projection's output and its already-computed tile count.
            if (!long_k) {
                std::stable_sort(packet.entries, packet.entries + packet.count,
                                 [](const auto& a, const auto& b) { return a.projection.rows < b.projection.rows; });
                unsigned next = 0;
                for (int i = 0; i < packet.count; ++i) {
                    auto& entry = packet.entries[i];
                    const auto tiles = entry.end - entry.begin;
                    entry.begin = next;
                    next += tiles;
                    entry.end = next;
                }
            }
            // The long-reduction kernel keeps its own K-cooperative layout.
            if (!long_k && try_dense_pair_single(packet, int(columns), static_cast<const block_q8_1*>(native_input),
                                                 half_output, stream)) {
                checked_launch();
                packet = {};
                blocks = 0;
                return;
            }
            if (!long_k && columns == 2048 && blocks >= 1024 &&
                std::all_of(packet.entries, packet.entries + packet.count,
                            [](const auto& e) { return e.projection.type == GGML_TYPE_Q8_0; })) {
                unsigned end = 0;
                for (int i = 0; i < packet.count; ++i) {
                    auto& e = packet.entries[i];
                    e.begin = end;
                    end += unsigned((e.projection.rows + 15) / 16);
                    e.end = end;
                }
                // Complete 2048-column groups retain the same four-row reduction.
                const bool gdn = packet.count == 4 && !half_output && packet.entries[0].projection.rows == 32 &&
                                 packet.entries[1].projection.rows == 32 && packet.entries[2].projection.rows == 4096 &&
                                 packet.entries[3].projection.rows == 8192;
                const bool qsa = packet.count == 3 && !half_output && packet.entries[0].projection.rows == 512 &&
                                 packet.entries[1].projection.rows == 512 && packet.entries[2].projection.rows == 8192;
                if (gdn || qsa) {
                    end = 0;
                    for (int i = 0; i < packet.count; ++i) {
                        auto& e = packet.entries[i];
                        e.begin = end;
                        end += unsigned((e.projection.rows + 7) / 8);
                        e.end = end;
                    }
                    launch_dependent(true, project_dense_group_q8_prefetched, end, dim3(32, 4), 0, stream, packet,
                                     static_cast<const block_q8_1*>(native_input));
                    if (dispatch_trace::enabled())
                        dispatch_trace::record(stream, qsa ? "gguf_qsa_input_prefetched" : "gguf_gdn_input_prefetched",
                                               reinterpret_cast<const void*>(project_dense_group_q8_prefetched),
                                               "M=1 columns=2048 outputs=8 prefetch_fragments=4");
                    checked_launch();
                    packet = {};
                    blocks = 0;
                    return;
                }
                project_dense_group_q8_single<4><<<end, dim3(32, 4), 0, stream>>>(
                    packet, int(columns), static_cast<const block_q8_1*>(native_input), half_output);
                if (tyloi::cuda::dispatch_trace::enabled())
                    tyloi::cuda::dispatch_trace::record(stream, "gguf_dense_group_q8_reuse",
                                                        reinterpret_cast<const void*>(project_dense_group_q8_single<4>),
                                                        "M=1 matrices=" + std::to_string(packet.count) + " outputs=16");
                checked_launch();
                packet = {};
                blocks = 0;
                return;
            }
            const auto function = long_k ? project_dense_group_single_long : project_dense_group_single;
            function<<<blocks, dim3(32, 4), 0, stream>>>(packet, int(columns),
                                                         static_cast<const block_q8_1*>(native_input), half_output);
            if (tyloi::cuda::dispatch_trace::enabled())
                tyloi::cuda::dispatch_trace::record(stream, "gguf_dense_group_single",
                                                    reinterpret_cast<const void*>(function),
                                                    "M=1 matrices=" + std::to_string(packet.count));
            checked_launch();
            packet = {};
            blocks = 0;
            return;
        }
        if (tokens > 1 &&
            std::all_of(packet.entries, packet.entries + packet.count, [](const auto& e) { return e.whole_group; })) {
            // Keep complete existing K partitions in each block. In
            // particular, three cooperating warps need no idle fourth warp.
            int block_warps = 1;
            for (int i = 0; i < packet.count; ++i)
                block_warps = std::min(4, std::lcm(block_warps, packet.entries[i].warps));
            std::uint64_t total = 0;
            for (int i = 0; i < packet.count; ++i) {
                const auto& e = packet.entries[i];
                const int outputs = 2 * (block_warps / e.warps);
                total += (std::uint64_t(e.projection.rows) + outputs - 1) / outputs;
            }
            // More, smaller blocks must still fit CUDA's x grid. The
            // original four-warp packet has already passed that bound.
            if (total > INT_MAX)
                block_warps = 4;
            unsigned next = 0;
            for (int i = 0; i < packet.count; ++i) {
                auto& e = packet.entries[i];
                const int outputs = 2 * (block_warps / e.warps);
                const auto tiles = unsigned((std::uint64_t(e.projection.rows) + outputs - 1) / outputs);
                e.begin = next;
                next += tiles;
                e.end = next;
            }
            const auto launch = [&]<int BlockWarps>() {
                const auto emit = [&]<int M, int Format>() {
                    const auto function = project_dense_group_whole<M, BlockWarps, Format>;
                    const dim3 grid(next, unsigned(tokens / M));
                    launch_dependent(Format == GGML_TYPE_Q8_0, function, grid, dim3(32, BlockWarps), 0, stream, packet,
                                     int(columns), static_cast<const block_q8_1*>(native_input), half_output);
                    if (tyloi::cuda::dispatch_trace::enabled())
                        tyloi::cuda::dispatch_trace::record(
                            stream, "gguf_dense_group_whole", reinterpret_cast<const void*>(function),
                            "M=" + std::to_string(tokens) + " matrices=" + std::to_string(packet.count) +
                                " tile=" + std::to_string(M) + " block_warps=" + std::to_string(BlockWarps) +
                                " whole_q8_groups=1 format=" + std::to_string(Format));
                };
                // Each warp reduces two rows. Up to sixteen tokens fit
                // without changing the dot product or cross-warp reduction.
                const bool q8 = std::all_of(packet.entries, packet.entries + packet.count, [](const auto& e) {
                    return e.projection.type == GGML_TYPE_Q8_0 && e.warps == BlockWarps;
                });
                if (q8 && tokens > 4) {
                    const auto try_tile = [&]<int M>() {
                        if (tokens % M || !has_q8_wave<M, BlockWarps>(next, tokens))
                            return false;
                        emit.template operator()<M, GGML_TYPE_Q8_0>();
                        return true;
                    };
                    if (try_tile.template operator()<16>() || try_tile.template operator()<12>() ||
                        try_tile.template operator()<8>() || try_tile.template operator()<6>())
                        return;
                }
                const auto count = [&]<int M>() {
                    if (q8)
                        emit.template operator()<M, GGML_TYPE_Q8_0>();
                    else
                        emit.template operator()<M, -1>();
                };
                if (tokens % 4 == 0)
                    count.template operator()<4>();
                else if (tokens % 3 == 0)
                    count.template operator()<3>();
                else
                    count.template operator()<2>();
            };
            if (block_warps == 1)
                launch.template operator()<1>();
            else if (block_warps == 2)
                launch.template operator()<2>();
            else if (block_warps == 3)
                launch.template operator()<3>();
            else
                launch.template operator()<4>();
            checked_launch();
            packet = {};
            blocks = 0;
            return;
        }
        const auto launch = [&]<int M>() {
            const auto function = project_dense_group<M>;
            function<<<blocks, dim3(32, 4), 0, stream>>>(
                packet, int(columns), static_cast<const block_q8_1*>(native_input), interleaved_input, half_output);
            if (tyloi::cuda::dispatch_trace::enabled())
                tyloi::cuda::dispatch_trace::record(
                    stream, "gguf_dense_group", reinterpret_cast<const void*>(function),
                    "M=" + std::to_string(M) + " matrices=" + std::to_string(packet.count) + " whole_q8_groups=" +
                        std::to_string(std::count_if(packet.entries, packet.entries + packet.count,
                                                     [](const auto& entry) { return entry.whole_group; })) +
                        " streamed_iq4=" +
                        std::to_string(
                            std::count_if(packet.entries, packet.entries + packet.count, [](const auto& entry) {
                                return entry.position_major && entry.cooperative &&
                                       entry.projection.type == GGML_TYPE_IQ4_XS;
                            })));
        };
        if (tokens == 1)
            launch.template operator()<1>();
        else if (tokens == 2)
            launch.template operator()<2>();
        else if (tokens == 3)
            launch.template operator()<3>();
        else
            launch.template operator()<4>();
        checked_launch();
        packet = {};
        blocks = 0;
    };
    for (std::size_t i = 0; i < count; ++i) {
        const auto& p = projections[i];
        if (p.rows < 0 || p.rows > INT_MAX)
            throw std::invalid_argument("GGUF dense group projection differs");
        // Empty matrices require no storage or activation packet. In
        // particular, a zero-size tensor may legitimately have a null pointer.
        if (!p.rows)
            continue;
        if (!p.packed || !p.output)
            throw std::invalid_argument("GGUF dense group projection storage is absent");
        DenseGroupEntry entry{};
        entry.projection = p;
        int outputs = 4;
        const auto geometry = [&]<int Format>() {
            if (columns % Dot<Format>::qk ||
                p.stride < std::uint64_t(columns / Dot<Format>::qk) * ggml_type_size(p.type))
                throw std::invalid_argument("GGUF dense group row encoding differs");
            entry.position_major = supports_interleaved_activation(p.type, tokens);
            entry.warps = projection_reduction_warps(columns / Dot<Format>::qk * Dot<Format>::parts);
            constexpr bool supports_cooperative = Format == GGML_TYPE_Q8_0 || Format == GGML_TYPE_Q3_K ||
                                                  Format == GGML_TYPE_IQ4_NL || Format == GGML_TYPE_Q5_K ||
                                                  Format == GGML_TYPE_Q6_K || Format == GGML_TYPE_IQ4_XS;
            entry.cooperative =
                (supports_cooperative || (tokens == 1 && dense_long_reduction<Format>)) && p.rows <= INT_MAX / tokens &&
                p.stride <= INT_MAX && entry.warps > 1 &&
                (tokens > 1 || single_token_dense_cooperative<Format>(
                                   p.rows, columns / Dot<Format>::qk * Dot<Format>::parts, group_blocks));
            if constexpr (dense_m1_row_reuse<Format>)
                if (tokens == 1)
                    entry.warps = dense_reuse_k_warps<Format>(p.rows, columns, group_reused_blocks);
            // Keep IQ4_XS K accumulation independent of packet/layout/M.
            // Each row still reuses its decoded weights across all tokens.
            if constexpr (Format == GGML_TYPE_IQ4_XS) {
                entry.warps = canonical_iq4_k_warps(columns);
                entry.cooperative = tokens > 1 && entry.warps > 1 && p.rows <= INT_MAX / tokens && p.stride <= INT_MAX;
            }
            if constexpr (Format == GGML_TYPE_Q8_0 || Format == GGML_TYPE_Q3_K || Format == GGML_TYPE_IQ4_NL)
                if (tokens > 1 && columns / Dot<Format>::qk * Dot<Format>::parts >= 64 && p.rows <= INT_MAX / tokens &&
                    p.stride <= INT_MAX) {
                    entry.whole_group = true;
                    entry.cooperative = true;
                    entry.warps = projection_reduction_warps(columns / WholeQ8Prepared::qk);
                }
            if constexpr (Format == GGML_TYPE_Q4_K || Format == GGML_TYPE_Q5_K || Format == GGML_TYPE_Q6_K) {
                // Native 32-value groups require the decoder's actual source
                // alignment. Other external views retain the scalar decoder.
                if (tokens > 1 && p.rows <= INT_MAX / tokens && p.stride <= INT_MAX &&
                    !((reinterpret_cast<std::uintptr_t>(p.packed) | p.stride) & (Format == GGML_TYPE_Q5_K   ? 15u
                                                                                 : Format == GGML_TYPE_Q4_K ? 3u
                                                                                                            : 1u))) {
                    entry.whole_group = true;
                    entry.cooperative = true;
                    entry.warps = Format == GGML_TYPE_Q4_K   ? 1
                                  : Format == GGML_TYPE_Q6_K ? active_q8_k_warps(columns)
                                                             : whole_q8_k_warps(columns);
                }
            }
            if (tokens > 4 && (p.type != GGML_TYPE_Q8_0 || !entry.whole_group || entry.position_major))
                throw std::invalid_argument("GGUF tiled group requires native whole Q8 rows");
            if (entry.position_major) {
                if constexpr (Format == GGML_TYPE_IQ4_XS)
                    if (entry.warps > 1)
                        outputs = 2;
            } else if (entry.whole_group)
                outputs = 2 * (4 / entry.warps);
            else if (entry.cooperative)
                outputs = tokens == 1 || (Format == GGML_TYPE_Q6_K && tokens == 2) ? 1 : 2;
            else if (tokens == 1) {
                if constexpr (dense_m1_row_reuse<Format>)
                    outputs = 2 * (4 / entry.warps);
                else
                    outputs = 8;
            }
            if (entry.position_major ? !interleaved_input : !native_input)
                throw std::invalid_argument("GGUF dense group activation layout is absent");
        };
        switch (p.type) {
#define TYLOINFER_GGUF_BATCH_GEOMETRY(name)                                                                            \
    case GGML_TYPE_##name:                                                                                             \
        geometry.template operator()<GGML_TYPE_##name>();                                                              \
        break;
            TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_BATCH_GEOMETRY)
#undef TYLOINFER_GGUF_BATCH_GEOMETRY
        default:
            throw std::invalid_argument("GGUF dense group format unsupported");
        }
        const auto tiles = std::uint64_t(p.rows + outputs - 1) / outputs;
        // CUDA's x grid dimension is bounded by INT_MAX. Start another packet
        // before a legal matrix would overflow the combined grid.
        if (packet.count == DenseGroupCapacity || std::uint64_t(blocks) + tiles > INT_MAX)
            submit();
        entry.begin = blocks;
        blocks += unsigned(tiles);
        entry.end = blocks;
        packet.entries[packet.count++] = entry;
    }
    submit();
}

template <int Format, int Count, int Outputs, int Warps, bool WarpFirst> static auto affine_group_kernel() {
    if constexpr (Format == GGML_TYPE_Q5_K && Count <= 4) {
        return project_dense_streamed_q5<Count, Warps>;
    } else {
        using Prepared = std::conditional_t<Format == GGML_TYPE_Q5_K, DirectQ5Group, M1PreparedDot<GGML_TYPE_Q6_K>>;
        return project_dense_cooperative_q8<Format, Count, Outputs, Warps, Prepared, WarpFirst>;
    }
}

template <int Format, typename Output>
bool try_dense_cooperative(const void* packed, std::uint64_t stride, std::int64_t rows, std::int64_t columns,
                           const void* input, std::int64_t tokens, Output* output, cudaStream_t stream) {
    // These formats spend their multi-token time on repeated activation
    // loads/dots. Two to four warps cooperate on the reduction and share a
    // decoded fragment across tokens. Short axes retain the one-warp path;
    // cooperative block size follows the number of independent weight parts.
    constexpr bool supported = Format == GGML_TYPE_Q8_0 || Format == GGML_TYPE_Q3_K || Format == GGML_TYPE_IQ4_NL ||
                               Format == GGML_TYPE_Q5_K || Format == GGML_TYPE_Q6_K || Format == GGML_TYPE_IQ4_XS ||
                               dense_long_reduction<Format>;
    if constexpr (!supported)
        return false;
    else {
        if constexpr (Format != GGML_TYPE_Q8_0 && Format != GGML_TYPE_Q3_K && Format != GGML_TYPE_IQ4_NL &&
                      Format != GGML_TYPE_Q5_K && Format != GGML_TYPE_Q6_K && Format != GGML_TYPE_IQ4_XS)
            if (tokens != 1)
                return false;
        if (tokens < 1 || tokens > 8 || rows > INT_MAX / tokens || columns > INT_MAX || stride > INT_MAX)
            return false;
        if constexpr (Format == GGML_TYPE_Q5_K || Format == GGML_TYPE_Q6_K)
            if (tokens > 1 && columns % 256 == 0 &&
                ((reinterpret_cast<std::uintptr_t>(packed) | stride) & (Format == GGML_TYPE_Q5_K ? 15u : 1u)) == 0) {
                // Whole 32-value groups amortize code decoding and normalization
                // over the token window. Q5's uint4 gathers need vector alignment;
                // Q6 reconstructs aligned words from its halfword-aligned blocks.
                const int warps = Format == GGML_TYPE_Q6_K ? active_q8_k_warps(columns) : whole_q8_k_warps(columns);
                const auto count = [&]<int Count>() {
                    constexpr bool WarpFirst = Format == GGML_TYPE_Q6_K || Count <= 4;
                    constexpr int Outputs = WarpFirst ? 2 : 1;
                    const auto run = [&]<int Warps>() {
                        const auto function = affine_group_kernel<Format, Count, Outputs, Warps, WarpFirst>();
                        function<<<unsigned((rows + Outputs - 1) / Outputs), dim3(32, Warps), 0, stream>>>(
                            static_cast<const std::uint8_t*>(packed), int(stride), int(rows), int(columns), int(tokens),
                            static_cast<const block_q8_1*>(input), output, std::is_same_v<Output, half>);
                        if (tyloi::cuda::dispatch_trace::enabled())
                            tyloi::cuda::dispatch_trace::record(
                                stream,
                                Format == GGML_TYPE_Q5_K && Count <= 4 ? "gguf_dense_streamed_q5"
                                                                       : "gguf_dense_affine_group32",
                                reinterpret_cast<const void*>(function),
                                "format=" + std::to_string(Format) + " M=" + std::to_string(tokens) +
                                    " outputs=" + std::to_string(Outputs) + " warps=" + std::to_string(Warps) +
                                    " affine_group=32 direct_weight_gather=1 warp_first=" + std::to_string(WarpFirst));
                    };
                    dispatch_k_warps(warps, run);
                };
                if (tokens == 2)
                    count.template operator()<2>();
                else if (tokens == 3)
                    count.template operator()<3>();
                else if (tokens == 4)
                    count.template operator()<4>();
                else
                    count.template operator()<8>();
                return true;
            }
        if constexpr (Format == GGML_TYPE_IQ4_XS)
            if (canonical_iq4_k_warps(columns) == 1)
                return false;
        // Short reductions retain the row kernel's accumulation order.
        // Mixed packets apply the same boundary before selecting whole groups.
        if (columns / Dot<Format>::qk * Dot<Format>::parts < 64)
            return false;
        if (tokens == 1 &&
            !single_token_dense_cooperative<Format>(rows, columns / Dot<Format>::qk * Dot<Format>::parts))
            return false;
        const auto launch = [&](auto capacity) {
            constexpr int Count = decltype(capacity)::value;
            // Q8_0 amortizes normalization across complete 32-value groups;
            // its two-row tile also shares the activation words. Other
            // formats retain the smaller row tile for longer windows.
            // Q6_K's two-row tile now shares decoded activation words and
            // scales. Three or four tokens amortize that tile; a two-token
            // Q6_K window retains the lighter one-row projection.
            constexpr bool WholeQ8 =
                (Format == GGML_TYPE_Q8_0 || Format == GGML_TYPE_Q3_K || Format == GGML_TYPE_IQ4_NL) && Count > 1;
            constexpr int Outputs =
                WholeQ8 || (Count > 1 && Count <= 4 && (Format != GGML_TYPE_Q6_K || Count > 2)) ? 2 : 1;
            using Prepared = std::conditional_t<WholeQ8, WholeWindowDot<Format>, PreparedDot<Format>>;
            const auto run = [&]<int Warps>() {
                if constexpr (Format == GGML_TYPE_Q8_0 && Count == 1 && Warps == 4)
                    if (columns == 4096) {
                        const auto* option = tyloi::cuda::env_lookup("TYLOINFER_GGUF_Q8_PREFETCH");
                        if (!option || option[0] != '0') {
                            // Two rows amortize scheduling and activation reads. The
                            // fragment, cross-warp and shuffle sums stay unchanged.
                            if (rows == 2048) {
                                tyloi::cuda::launch_dependent(true, project_dense_q8_rows_prefetched<2>,
                                                              unsigned(rows / 2), dim3(32, 4), 0, stream,
                                                              static_cast<const std::uint8_t*>(packed), stride,
                                                              static_cast<const block_q8_1*>(input),
                                                              static_cast<void*>(output), std::is_same_v<Output, half>);
                                if (tyloi::cuda::dispatch_trace::enabled())
                                    tyloi::cuda::dispatch_trace::record(
                                        stream, "gguf_dense_q8_pair_prefetched",
                                        reinterpret_cast<const void*>(project_dense_q8_rows_prefetched<2>),
                                        "M=1 columns=4096 rows=2048 outputs=2 immutable_weight_prefetch=1");
                                return;
                            }
                            tyloi::cuda::launch_dependent(
                                true, project_dense_q8_prefetched, unsigned(rows), dim3(32, 4), 0, stream,
                                static_cast<const std::uint8_t*>(packed), stride, static_cast<const block_q8_1*>(input),
                                static_cast<void*>(output), std::is_same_v<Output, half>);
                            if (tyloi::cuda::dispatch_trace::enabled())
                                tyloi::cuda::dispatch_trace::record(
                                    stream, "gguf_dense_q8_prefetched",
                                    reinterpret_cast<const void*>(project_dense_q8_prefetched),
                                    "M=1 columns=4096 warps=4 immutable_weight_prefetch=1");
                            return;
                        }
                    }
                constexpr bool Prefetch = Format == GGML_TYPE_Q8_0 && WholeQ8;
                const auto function = project_dense_cooperative_q8 < Format, Count, Outputs, Warps, Prepared,
                           Format == GGML_TYPE_IQ4_XS || WholeQ8, Prefetch > ;
                tyloi::cuda::launch_dependent(
                    Prefetch, function, unsigned((rows + Outputs - 1) / Outputs), dim3(32, Warps), 0, stream,
                    static_cast<const std::uint8_t*>(packed), int(stride), int(rows), int(columns), int(tokens),
                    static_cast<const block_q8_1*>(input), static_cast<void*>(output), std::is_same_v<Output, half>);
                if (tyloi::cuda::dispatch_trace::enabled())
                    tyloi::cuda::dispatch_trace::record(
                        stream, "gguf_dense_cooperative", reinterpret_cast<const void*>(function),
                        "format=" + std::to_string(Format) + " M=" + std::to_string(tokens) +
                            " outputs=" + std::to_string(Outputs) + " warps=" + std::to_string(Warps) +
                            " whole_q8_group=" + std::to_string(WholeQ8) +
                            " immutable_weight_prefetch=" + std::to_string(Prefetch));
            };
            const int warps = Format == GGML_TYPE_IQ4_XS
                                  ? canonical_iq4_k_warps(columns)
                                  : projection_reduction_warps(columns / Prepared::qk * Prepared::parts);
            if constexpr (WholeQ8)
                if (warps == 1) {
                    run.template operator()<1>();
                    return;
                }
            if (warps == 2)
                run.template operator()<2>();
            else if (warps == 3)
                run.template operator()<3>();
            else
                run.template operator()<4>();
        };
        if (tokens == 1)
            launch(std::integral_constant<int, 1>{});
        else if (tokens == 2)
            launch(std::integral_constant<int, 2>{});
        else if (tokens == 3)
            launch(std::integral_constant<int, 3>{});
        else if (tokens == 4)
            launch(std::integral_constant<int, 4>{});
        else if constexpr (Format == GGML_TYPE_Q8_0 || Format == GGML_TYPE_Q3_K || Format == GGML_TYPE_IQ4_NL) {
            if (tokens == 5)
                launch(std::integral_constant<int, 5>{});
            else if (tokens == 6)
                launch(std::integral_constant<int, 6>{});
            else if (tokens == 7)
                launch(std::integral_constant<int, 7>{});
            else
                launch(std::integral_constant<int, 8>{});
        } else
            launch(std::integral_constant<int, 8>{});
        return true;
    }
}

template <typename Output>
void matvec_q8_typed(ggml_type type, const void* packed, std::uint64_t stride, std::int64_t rows, std::int64_t columns,
                     const void* input, std::int64_t tokens, Output* output, cudaStream_t stream) {
    if (!tokens || !rows)
        return;
    if (type >= GGML_TYPE_PTQ1_0 && type <= GGML_TYPE_TQK4) {
        compact_project(CompactFormat(type), packed, stride, rows, columns, input, CompactInput::Q8_1, tokens, output,
                        std::is_same_v<Output, half>, stream);
        return;
    }
    if (project_dense_window_q8(type, packed, stride, rows, columns, input, tokens, output,
                                std::is_same_v<Output, half>, stream))
        return;
    if (tokens > 8) {
        // A single native projection can use the same row grid as a packet
        // of matrices. Complete four-token tiles have no serial M=1 tail.
        if (type == GGML_TYPE_Q8_0 && tokens <= 32 && tokens % 4 == 0 && columns >= 512 && columns <= INT_MAX &&
            columns % 32 == 0 && rows <= INT_MAX / tokens && stride <= INT_MAX) {
            const DenseProjection p{packed, stride, rows, output, type};
            matvec_group(&p, 1, columns, input, nullptr, tokens, std::is_same_v<Output, half>, stream);
            return;
        }
        // Keep the existing bounded accumulator tiles instead of falling
        // back to one complete weight read per token. Native MTP history
        // expands each token into multiple HC streams before this projection.
        const auto* activation = static_cast<const block_q8_1*>(input);
        for (std::int64_t first = 0; first < tokens; first += 8)
            matvec_q8_typed(type, packed, stride, rows, columns, activation + first * (columns / 32),
                            std::min<std::int64_t>(8, tokens - first), output + first * rows, stream);
        if (tyloi::cuda::dispatch_trace::enabled() && tokens <= 32 && type >= 0 && type < GGML_TYPE_COUNT) {
            static thread_local std::uint64_t seen[GGML_TYPE_COUNT]{};
            const auto bit = std::uint64_t(1) << tokens;
            if (!(seen[type] & bit)) {
                seen[type] |= bit;
                std::fprintf(stderr, "native_gguf_dense_history_tiles format=%d rows=%lld tile_rows=8 calls=%lld\n",
                             int(type), static_cast<long long>(tokens), static_cast<long long>((tokens + 7) / 8));
            }
        }
        return;
    }
    const dim3 threads(32, 4);
    const auto blocks = static_cast<unsigned>((rows + 3) / 4);
    const bool shared_rows = tokens >= 2 && tokens <= 8;
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH");
        trace && trace[0] != '0' && type >= 0 && type < GGML_TYPE_COUNT && tokens <= 32) {
        static thread_local std::uint64_t seen[GGML_TYPE_COUNT]{};
        const auto bit = std::uint64_t(1) << tokens;
        if (!(seen[type] & bit)) {
            seen[type] |= bit;
            std::fprintf(
                stderr, "native_gguf_dense_dispatch format=%d rows=%lld shared_weight_blocks=%d output_half=%d\n",
                int(type), static_cast<long long>(tokens), int(shared_rows), int(std::is_same_v<Output, half>));
        }
    }
    switch (type) {
#define TYLOINFER_GGUF_Q8(name)                                                                                        \
    case GGML_TYPE_##name:                                                                                             \
        if (tokens == 1 && rows <= INT_MAX && columns <= INT_MAX && dense_m1_row_reuse<GGML_TYPE_##name>) {            \
            const int k_warps = dense_reuse_k_warps<GGML_TYPE_##name>(rows, columns);                                  \
            auto function = k_warps == 3   ? project_dense_reused_q8<GGML_TYPE_##name, 2, 3, 3>                        \
                            : k_warps == 4 ? project_dense_reused_q8<GGML_TYPE_##name, 2, 4>                           \
                                           : project_dense_reused_q8<GGML_TYPE_##name, 2>;                             \
            if constexpr (GGML_TYPE_##name == GGML_TYPE_Q5_K)                                                          \
                if (k_warps == 2)                                                                                      \
                    function = project_dense_reused_q8<GGML_TYPE_Q5_K, 2, 2>;                                          \
            int outputs = 2 * (4 / k_warps);                                                                           \
            if constexpr (GGML_TYPE_##name == GGML_TYPE_Q6_K)                                                          \
                if (k_warps == 1 && exceeds_l2(rows, stride)) {                                                        \
                    function = project_dense_reused_q8<GGML_TYPE_Q6_K, 1>;                                             \
                    outputs = 4;                                                                                       \
                }                                                                                                      \
            function<<<unsigned((rows + outputs - 1) / outputs), dim3(32, k_warps == 3 ? 3 : 4), 0, stream>>>(         \
                static_cast<const std::uint8_t*>(packed), stride, int(rows), int(columns),                             \
                static_cast<const block_q8_1*>(input), output, std::is_same_v<Output, half>);                          \
            if (tyloi::cuda::dispatch_trace::enabled())                                                                \
                tyloi::cuda::dispatch_trace::record(                                                                   \
                    stream, "gguf_dense_reused", reinterpret_cast<const void*>(function),                              \
                    "format=" + std::to_string(GGML_TYPE_##name) + " M=1 k_warps=" + std::to_string(k_warps) +         \
                        " output_rows=" + std::to_string(outputs));                                                    \
        } else if (try_dense_cooperative<GGML_TYPE_##name, Output>(packed, stride, rows, columns, input, tokens,       \
                                                                   output, stream)) {                                  \
        } else if (shared_rows) {                                                                                      \
            const auto launch = [&](auto capacity) {                                                                   \
                project_dense_q8_rows<GGML_TYPE_##name, decltype(capacity)::value><<<blocks, threads, 0, stream>>>(    \
                    static_cast<const std::uint8_t*>(packed), stride, rows, columns, int(tokens),                      \
                    static_cast<const block_q8_1*>(input), output, std::is_same_v<Output, half>);                      \
            };                                                                                                         \
            if (tokens == 2)                                                                                           \
                launch(std::integral_constant<int, 2>{});                                                              \
            else if (tokens == 3)                                                                                      \
                launch(std::integral_constant<int, 3>{});                                                              \
            else if (tokens == 4)                                                                                      \
                launch(std::integral_constant<int, 4>{});                                                              \
            else                                                                                                       \
                launch(std::integral_constant<int, 8>{});                                                              \
        } else                                                                                                         \
            project_q8<GGML_TYPE_##name, false><<<blocks, threads, 0, stream>>>(                                       \
                static_cast<const std::uint8_t*>(packed), nullptr, stride, 0, rows, columns, nullptr, tokens, 0,       \
                static_cast<const block_q8_1*>(input), false, output, false, std::is_same_v<Output, half>);            \
        break;
        TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_Q8)
#undef TYLOINFER_GGUF_Q8
    default:
        throw std::invalid_argument("unsupported CUDA GGUF integer projection");
    }
    checked_launch();
}

void matvec_q8(ggml_type type, const void* packed, std::uint64_t stride, std::int64_t rows, std::int64_t columns,
               const void* input, std::int64_t tokens, float* output, cudaStream_t stream) {
    matvec_q8_typed(type, packed, stride, rows, columns, input, tokens, output, stream);
}
void matvec_q8_f16(ggml_type type, const void* packed, std::uint64_t stride, std::int64_t rows, std::int64_t columns,
                   const void* input, std::int64_t tokens, void* output, cudaStream_t stream) {
    matvec_q8_typed(type, packed, stride, rows, columns, input, tokens, static_cast<half*>(output), stream);
}

void quantize_moe_hidden(const float* gate, const float* up, std::int64_t rows, std::int64_t columns, bool half_output,
                         float limit, void* output, cudaStream_t stream, const std::uint32_t* active_slots) {
    q8_row_bytes(columns);
    if (!rows)
        return;
    if (active_slots && (rows < 0 || rows > 32))
        throw std::invalid_argument("GGUF SwiGLU slot mask geometry");
    const auto launch = [&]<bool Half, bool Masked>() {
        swiglu_q8<Half, Masked><<<unsigned((rows * columns + 255) / 256), 256, 0, stream>>>(
            gate, up, rows * columns, limit, static_cast<block_q8_1*>(output), columns, active_slots);
        if (tyloi::cuda::dispatch_trace::enabled())
            tyloi::cuda::dispatch_trace::record(
                stream, "gguf_moe_swiglu_q8", reinterpret_cast<const void*>(swiglu_q8<Half, Masked>),
                "half=" + std::to_string(Half) + " slot_mask=" + std::to_string(Masked));
    };
    const auto select = [&]<bool Half>() {
        if (active_slots)
            launch.template operator()<Half, true>();
        else
            launch.template operator()<Half, false>();
    };
    if (half_output)
        select.template operator()<true>();
    else
        select.template operator()<false>();
    checked_launch();
}

void gate_up_swiglu_q8_f16(const void* gate_up, int64_t tokens, int64_t width, void* quantized, bool position_major,
                           cudaStream_t stream) {
    gate_up_swiglu_q8_f16(gate_up, static_cast<const half*>(gate_up) + width, 2 * width, 2 * width, tokens, width,
                          quantized, position_major, stream);
}

void gate_up_swiglu_q8_f16(const void* gate, const void* up, int64_t gate_stride, int64_t up_stride, int64_t tokens,
                           int64_t width, void* quantized, bool position_major, cudaStream_t stream) {
    q8_row_bytes(width);
    if (tokens < 0 || gate_stride < width || up_stride < width)
        throw std::invalid_argument("GGUF shared SwiGLU Q8 row geometry invalid");
    if (position_major) {
        interleaved_activation_bytes(tokens, width);
        if (tokens >= 5 && (reinterpret_cast<std::uintptr_t>(quantized) & 15))
            throw std::invalid_argument("GGUF split Q8 code planes require 16-byte alignment");
    }
    if (!tokens)
        return;
    const auto launch = [&](auto interleaved) {
        swiglu_paired_half_q8<decltype(interleaved)::value><<<unsigned((tokens * width + 255) / 256), 256, 0, stream>>>(
            static_cast<const half*>(gate), static_cast<const half*>(up), gate_stride, up_stride, tokens, width,
            static_cast<block_q8_1*>(quantized));
        if (tyloi::cuda::dispatch_trace::enabled())
            tyloi::cuda::dispatch_trace::record(
                stream, "gguf_shared_swiglu_q8",
                reinterpret_cast<const void*>(swiglu_paired_half_q8<decltype(interleaved)::value>),
                "rows=" + std::to_string(tokens) + " position_major=" + std::to_string(position_major));
    };
    if (position_major)
        launch(std::true_type{});
    else
        launch(std::false_type{});
    checked_launch();
}

void gate_up_situ_q8(const float* gate_up, int64_t rows, int64_t width, float beta, float linear_beta, void* quantized,
                     cudaStream_t stream) {
    q8_row_bytes(width);
    if (rows < 1 || width > INT_MAX / rows || beta <= 0 || !std::isfinite(beta) || linear_beta < 0 ||
        !std::isfinite(linear_beta))
        throw std::invalid_argument("invalid SiTU Q8 projection geometry");
    const auto elements = rows * width;
    situ_paired_q8<<<unsigned((elements + 255) / 256), 256, 0, stream>>>(
        gate_up, elements, width, beta, 1.f / beta, linear_beta, linear_beta > 0 ? 1.f / linear_beta : 0.f,
        static_cast<block_q8_1*>(quantized));
    checked_launch();
}

void routed_matvec_q8(ggml_type type, const std::uint64_t* addresses, std::uint64_t stride, std::int64_t experts,
                      std::int64_t rows, std::int64_t columns, const std::int64_t* ids, std::int64_t tokens,
                      std::int64_t routes, const void* input, bool routed_input, float* output, cudaStream_t stream,
                      bool preserve_missing, const RouteGroup* groups) {
    if (!tokens || !rows || !routes)
        return;
    if (try_compact_routed_project_async(CompactFormat(type), addresses, stride, experts, rows, columns, ids, groups,
                                         tokens, routes, input, routed_input, output, stream, preserve_missing))
        return;
    // The compact indexing path needs 32-bit element and activation-block
    // offsets. Large tensors retain the original 64-bit implementation.
    const bool compact = experts > 0 && experts <= INT_MAX && rows > 0 && rows <= INT_MAX && columns > 0 &&
                         columns <= INT_MAX && routes > 0 && routes <= INT_MAX && tokens > 0 &&
                         tokens <= INT_MAX / routes && tokens * routes <= INT_MAX / rows && columns / 32 > 0 &&
                         tokens * routes <= INT_MAX / (columns / 32);
    if (compact) {
        const auto launch = [&]<int Format>() {
            // Small reduction axes leave most of a full warp idle. Evaluate
            // more rows per block while retaining each virtual lane's sum.
            const int items = int(columns / Dot<Format>::qk * Dot<Format>::parts);
            const auto invoke = [&](auto width) {
                constexpr int Lanes = decltype(width)::value;
                const auto count = tokens * routes * rows;
                project_routed_subrow_q8<Format, Lanes>
                    <<<unsigned((count + 128 / Lanes - 1) / (128 / Lanes)), 128, 0, stream>>>(
                        addresses, stride, int(experts), int(rows), int(columns), ids, int(tokens * routes),
                        int(routes), static_cast<const block_q8_1*>(input), routed_input, output, preserve_missing,
                        groups);
                if (tyloi::cuda::dispatch_trace::enabled())
                    tyloi::cuda::dispatch_trace::record(
                        stream, "gguf_routed_subrow",
                        reinterpret_cast<const void*>(project_routed_subrow_q8<Format, Lanes>),
                        "format=" + std::to_string(Format) + " M=" + std::to_string(tokens) +
                            " lanes=" + std::to_string(Lanes));
            };
            if (items < 64 && Dot<Format>::qk <= 64)
                invoke(std::integral_constant<int, 8>{});
            else if (items < 128)
                invoke(std::integral_constant<int, 16>{});
            else {
                // Wide reductions already fill a warp. Preserve the original
                // dot rather than serializing its fragments into sub-rows.
                project_q8<Format, true><<<unsigned((tokens * routes * rows + 3) / 4), dim3(32, 4), 0, stream>>>(
                    nullptr, addresses, stride, experts, rows, columns, ids, tokens, routes,
                    static_cast<const block_q8_1*>(input), routed_input, output, preserve_missing, false, groups);
                if (tyloi::cuda::dispatch_trace::enabled())
                    tyloi::cuda::dispatch_trace::record(
                        stream, "gguf_routed_warp", reinterpret_cast<const void*>(project_q8<Format, true>),
                        "format=" + std::to_string(Format) + " M=" + std::to_string(tokens));
            }
        };
        switch (type) {
#define TYLOINFER_GGUF_SUBROW(name)                                                                                    \
    case GGML_TYPE_##name:                                                                                             \
        launch.template operator()<GGML_TYPE_##name>();                                                                \
        break;
            TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_SUBROW)
#undef TYLOINFER_GGUF_SUBROW
        default:
            throw std::invalid_argument("unsupported CUDA GGUF integer routed projection");
        }
        checked_launch();
        return;
    }
    const dim3 threads(32, 4);
    const auto blocks = static_cast<unsigned>((tokens * routes * rows + 3) / 4);
    switch (type) {
#define TYLOINFER_GGUF_ROUTED_Q8(name)                                                                                 \
    case GGML_TYPE_##name:                                                                                             \
        project_q8<GGML_TYPE_##name, true><<<blocks, threads, 0, stream>>>(                                            \
            nullptr, addresses, stride, experts, rows, columns, ids, tokens, routes,                                   \
            static_cast<const block_q8_1*>(input), routed_input, output, preserve_missing, false, groups);             \
        break;
        TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_ROUTED_Q8)
#undef TYLOINFER_GGUF_ROUTED_Q8
    default:
        throw std::invalid_argument("unsupported CUDA GGUF integer routed projection");
    }
    checked_launch();
}

bool supports_shared_routed_decode(ggml_type type) noexcept {
    switch (type) {
#define TYLOINFER_GGUF_SHARED_SUPPORT(name)                                                                            \
    case GGML_TYPE_##name:                                                                                             \
        return has_decoded_weight<GGML_TYPE_##name>;
        TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_SHARED_SUPPORT)
#undef TYLOINFER_GGUF_SHARED_SUPPORT
    default:
        return false;
    }
}
namespace {
struct RoutedProjectionLaunch {
    const uint64_t* gate_addresses;
    const uint64_t* up_addresses;
    uint64_t gate_stride, up_stride;
    int experts, rows, columns, tokens, routes;
    const int64_t* ids;
    const RouteGroup* groups;
    const void* input;
    float* gate;
    float* up;
    cudaStream_t stream;
    bool preserve_missing, routed_input;
    void* hidden;
    bool half_output;
    float limit;
};
void projection_check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
template <int Format, int Lanes> bool launch_direct_projection_pair(const RoutedProjectionLaunch& a) {
    const void* function;
    constexpr bool staged = StagedPreparedDot<Format>::words != 0;
    if (staged || a.groups) {
        constexpr int Threads = staged ? 256 : 128;
        project_gate_up_table_q8<Format, Lanes>
            <<<dim3(unsigned((a.rows + Threads / Lanes - 1) / (Threads / Lanes)), unsigned(a.tokens * a.routes)),
               Threads, 0, a.stream>>>(a.gate_addresses, a.up_addresses, a.gate_stride, a.up_stride, a.experts, a.rows,
                                       a.columns, a.tokens * a.routes, a.ids, a.groups, a.routes,
                                       static_cast<const block_q8_1*>(a.input), a.gate, a.up, a.preserve_missing);
        function = reinterpret_cast<const void*>(project_gate_up_table_q8<Format, Lanes>);
    } else {
        project_gate_up_direct_q8<Format, Lanes>
            <<<unsigned((int64_t(a.tokens) * a.routes * a.rows + 128 / Lanes - 1) / (128 / Lanes)), 128, 0, a.stream>>>(
                a.gate_addresses, a.up_addresses, a.gate_stride, a.up_stride, a.experts, a.rows, a.columns,
                a.tokens * a.routes, a.ids, a.routes, static_cast<const block_q8_1*>(a.input), a.gate, a.up,
                a.preserve_missing);
        function = reinterpret_cast<const void*>(project_gate_up_direct_q8<Format, Lanes>);
    }
    if (tyloi::cuda::dispatch_trace::enabled())
        tyloi::cuda::dispatch_trace::record(a.stream, "gguf_routed_gate_up_direct", function,
                                            "format=" + std::to_string(Format) + " M=1 lanes=" + std::to_string(Lanes) +
                                                " expert_cta=" + std::to_string(staged || a.groups) +
                                                " shared_lookup=" + std::to_string(staged) +
                                                " slot_groups=" + std::to_string(a.groups != nullptr));
    return true;
}
template <int Format, int Capacity, int Lanes, bool Paired, bool Quantized>
bool launch_planar_projection(const RoutedProjectionLaunch& a) {
    constexpr int Threads = Quantized ? 32 * Lanes : 256, TileRows = Threads / Lanes;
    const auto function =
        reinterpret_cast<const void*>(project_gate_up_planar_q8<Format, Capacity, Lanes, Paired, Quantized>);
    const auto bytes =
        std::size_t(Capacity) * ((a.columns / 32) * sizeof(block_q8_1) + (Quantized ? 64 * sizeof(float) : 0));
    int device = 0, sms = 0, max_shared = 0;
    projection_check(cudaGetDevice(&device));
    projection_check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
    projection_check(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
    cudaFuncAttributes attributes;
    projection_check(cudaFuncGetAttributes(&attributes, function));
    if (bytes + attributes.sharedSizeBytes > std::size_t(max_shared))
        return false;
    if (bytes > std::size_t(attributes.maxDynamicSharedSizeBytes))
        projection_check(cudaFuncSetAttribute(function, cudaFuncAttributeMaxDynamicSharedMemorySize, int(bytes)));
    int active = 0;
    projection_check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, function, Threads, bytes));
    if (active <= 0)
        return false;
    const auto x = unsigned((a.rows + int64_t(TileRows) - 1) / TileRows);
    const auto y =
        unsigned(std::min<int64_t>(a.tokens * a.routes, std::max<int64_t>(1, int64_t(active) * sms * 2 / x)));
    project_gate_up_planar_q8<Format, Capacity, Lanes, Paired, Quantized>
        <<<dim3(x, y), dim3(32, Threads / 32), bytes, a.stream>>>(
            a.gate_addresses, a.up_addresses, a.gate_stride, a.up_stride, a.experts, a.rows, a.columns,
            a.tokens * a.routes, a.ids, a.groups, a.routes, static_cast<const block_q8_1*>(a.input), a.gate, a.up,
            a.preserve_missing, a.routed_input, static_cast<block_q8_1*>(a.hidden), a.half_output, a.limit);
    if (tyloi::cuda::dispatch_trace::enabled())
        tyloi::cuda::dispatch_trace::record(a.stream,
                                            Quantized ? "gguf_routed_gate_up_hidden_q8"
                                            : Paired  ? "gguf_routed_gate_up_planar"
                                                      : "gguf_routed_planar",
                                            function,
                                            "paired=" + std::to_string(Paired) + " format=" + std::to_string(Format) +
                                                " M=" + std::to_string(a.tokens) + " lanes=" + std::to_string(Lanes) +
                                                " direct_codebook=" + std::to_string(Quantized && Capacity == 1) +
                                                " shared_bytes=" + std::to_string(bytes));
    return true;
}
template <int Format, int Lanes, bool Paired, bool Quantized>
bool launch_projection_rows(const RoutedProjectionLaunch& a) {
    switch (a.tokens) {
    case 1:
        return launch_planar_projection<Format, 1, Lanes, Paired, Quantized>(a);
    case 2:
        return launch_planar_projection<Format, 2, Lanes, Paired, Quantized>(a);
    case 3:
        return launch_planar_projection<Format, 3, Lanes, Paired, Quantized>(a);
    default:
        return launch_planar_projection<Format, 4, Lanes, Paired, Quantized>(a);
    }
}
template <int Format, bool Paired, bool Quantized> bool launch_projection_format(const RoutedProjectionLaunch& a) {
    if (a.columns % Dot<Format>::qk)
        return false;
    const int64_t items = int64_t(a.columns) / Dot<Format>::qk * Dot<Format>::parts;
    if constexpr (Paired && !Quantized)
        if (a.tokens == 1) {
            if (items < 64 && Dot<Format>::qk <= 64)
                return launch_direct_projection_pair<Format, 8>(a);
            if (items < 128)
                return launch_direct_projection_pair<Format, 16>(a);
            return launch_direct_projection_pair<Format, 32>(a);
        }
    if constexpr (Dot<Format>::qk <= 64) {
        if (items < 64)
            return launch_projection_rows<Format, 8, Paired, Quantized>(a);
        if (items < 128)
            return launch_projection_rows<Format, 16, Paired, Quantized>(a);
        return launch_projection_rows<Format, 32, Paired, Quantized>(a);
    }
    return launch_projection_rows<Format, 16, Paired, Quantized>(a);
}
template <bool Paired, bool Quantized = false>
bool try_planar_routed_q8(ggml_type type, const uint64_t* gate_addresses, const uint64_t* up_addresses,
                          uint64_t gate_stride, uint64_t up_stride, int64_t experts, int64_t rows, int64_t columns,
                          const int64_t* ids, const RouteGroup* groups, int64_t tokens, int64_t routes,
                          const void* input, float* gate, float* up, cudaStream_t stream, bool preserve_missing,
                          bool routed_input, void* hidden = nullptr, bool half_output = false, float limit = 0.f) {
    if (tokens < 1 || tokens > 8 || (tokens > 1 && !groups) || experts < 1 || experts > INT_MAX || rows < 1 ||
        rows > INT_MAX || columns < 1 || columns > INT_MAX || routes < 1 || routes > INT_MAX / tokens ||
        tokens * routes > INT_MAX / rows || columns % 32)
        return false;
    if constexpr (Quantized)
        if (rows % 32 || !hidden)
            return false;
    if constexpr (!Paired)
        if (tokens == 1)
            return false;
    const RoutedProjectionLaunch a{gate_addresses,   up_addresses, gate_stride, up_stride,   int(experts),
                                   int(rows),        int(columns), int(tokens), int(routes), ids,
                                   groups,           input,        gate,        up,          stream,
                                   preserve_missing, routed_input, hidden,      half_output, limit};
    bool launched = false;
    // Explicit function templates keep all three independent modes in their
    // dispatch types: a projection, a pair, and a pair with a Q8 epilogue.
    switch (type) {
    case GGML_TYPE_IQ3_XXS:
        launched = launch_projection_format<GGML_TYPE_IQ3_XXS, Paired, Quantized>(a);
        break;
    case GGML_TYPE_IQ3_S:
        launched = launch_projection_format<GGML_TYPE_IQ3_S, Paired, Quantized>(a);
        break;
    case GGML_TYPE_IQ2_XXS:
        launched = launch_projection_format<GGML_TYPE_IQ2_XXS, Paired, Quantized>(a);
        break;
    case GGML_TYPE_IQ2_XS:
        launched = launch_projection_format<GGML_TYPE_IQ2_XS, Paired, Quantized>(a);
        break;
    case GGML_TYPE_IQ2_S:
        launched = launch_projection_format<GGML_TYPE_IQ2_S, Paired, Quantized>(a);
        break;
    case GGML_TYPE_Q2_0:
        launched = launch_projection_format<GGML_TYPE_Q2_0, Paired, Quantized>(a);
        break;
    default:
        return false;
    }
    if (launched)
        checked_launch();
    return launched;
}
} // namespace
bool try_gate_up_matvec_q8(ggml_type type, const uint64_t* gate_addresses, const uint64_t* up_addresses,
                           uint64_t gate_stride, uint64_t up_stride, int64_t experts, int64_t rows, int64_t columns,
                           const int64_t* ids, const RouteGroup* groups, int64_t tokens, int64_t routes,
                           const void* input, float* gate, float* up, cudaStream_t stream, bool preserve_missing) {
    if (try_compact_routed_project_async(CompactFormat(type), gate_addresses, gate_stride, experts, rows, columns, ids,
                                         groups, tokens, routes, input, false, gate, stream, preserve_missing,
                                         up_addresses, up_stride, up))
        return true;
    return try_planar_routed_q8<true>(type, gate_addresses, up_addresses, gate_stride, up_stride, experts, rows,
                                      columns, ids, groups, tokens, routes, input, gate, up, stream, preserve_missing,
                                      false);
}
bool try_gate_up_hidden_q8(ggml_type type, const uint64_t* gate_addresses, const uint64_t* up_addresses,
                           uint64_t gate_stride, uint64_t up_stride, int64_t experts, int64_t rows, int64_t columns,
                           const int64_t* ids, const RouteGroup* groups, int64_t tokens, int64_t routes,
                           const void* input, void* hidden, bool half_output, float limit, cudaStream_t stream) {
    return try_planar_routed_q8<true, true>(type, gate_addresses, up_addresses, gate_stride, up_stride, experts, rows,
                                            columns, ids, groups, tokens, routes, input, nullptr, nullptr, stream,
                                            false, false, hidden, half_output, limit);
}
void grouped_routed_matvec_q8(ggml_type type, const std::uint64_t* addresses, std::uint64_t stride,
                              std::int64_t experts, std::int64_t rows, std::int64_t columns, const std::int64_t* ids,
                              const RouteGroup* groups, std::int64_t tokens, std::int64_t routes, const void* input,
                              bool routed_input, float* output, cudaStream_t stream, bool preserve_missing) {
    if (try_compact_routed_project_async(CompactFormat(type), addresses, stride, experts, rows, columns, ids, groups,
                                         tokens, routes, input, routed_input, output, stream, preserve_missing))
        return;
    if (!groups || tokens <= 1 || tokens * routes > INT_MAX) {
        routed_matvec_q8(type, addresses, stride, experts, rows, columns, ids, tokens, routes, input, routed_input,
                         output, stream, preserve_missing, tokens == 1 ? groups : nullptr);
        return;
    }
    if (!rows || !routes)
        return;
    if (try_planar_routed_q8<false>(type, addresses, nullptr, stride, 0, experts, rows, columns, ids, groups, tokens,
                                    routes, input, output, nullptr, stream, preserve_missing, routed_input))
        return;
    if (tokens <= 8) {
        const bool compact = experts > 0 && experts <= INT_MAX && rows > 0 && rows <= INT_MAX && columns > 0 &&
                             columns <= INT_MAX && routes > 0 && routes <= INT_MAX && tokens <= INT_MAX / routes &&
                             tokens * routes <= INT_MAX / rows && columns / 32 > 0 &&
                             tokens * routes <= INT_MAX / (columns / 32);
        bool launched = false;
        if (compact && supports_shared_routed_decode(type)) {
            const auto check = [](cudaError_t status) {
                if (status != cudaSuccess)
                    throw std::runtime_error(cudaGetErrorString(status));
            };
            int device = 0, sms = 0, max_shared = 0;
            check(cudaGetDevice(&device));
            check(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, device));
            check(cudaDeviceGetAttribute(&max_shared, cudaDevAttrMaxSharedMemoryPerBlockOptin, device));
            const auto bytes =
                std::size_t(::tyloi::cuda::route_group_capacity(int(tokens))) * columns / 32 * sizeof(block_q8_1);
            const auto invoke = [&]<int Format>() {
                if constexpr (requires { typename PreparedDot<Format>::DecodedWeight; }) {
                    const auto launch = [&]<int Capacity>() {
                        const auto function = reinterpret_cast<const void*>(project_routed_shared_q8<Format, Capacity>);
                        cudaFuncAttributes attributes;
                        check(cudaFuncGetAttributes(&attributes, function));
                        // Full activation staging is optional. The existing flat
                        // kernel remains available if an input exceeds real SMEM.
                        if (bytes + attributes.sharedSizeBytes > std::size_t(max_shared))
                            return;
                        if (bytes > std::size_t(attributes.maxDynamicSharedSizeBytes))
                            check(cudaFuncSetAttribute(function, cudaFuncAttributeMaxDynamicSharedMemorySize,
                                                       int(bytes)));
                        int active = 0;
                        check(cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, function, 256, bytes));
                        if (active <= 0)
                            return;
                        constexpr int Lanes = Dot<Format>::qk <= 64 ? 8 : 16;
                        const auto x = unsigned((rows + 256 / Lanes - 1) / (256 / Lanes));
                        const auto y = unsigned(std::max<std::int64_t>(
                            1, std::min<std::int64_t>(tokens * routes,
                                                      std::max<std::int64_t>(1, std::int64_t(active) * sms * 2 / x))));
                        project_routed_shared_q8<Format, Capacity><<<dim3(x, y), dim3(32, 8), bytes, stream>>>(
                            addresses, stride, int(experts), int(rows), int(columns), int(tokens * routes), ids, groups,
                            int(routes), static_cast<const block_q8_1*>(input), routed_input, output, preserve_missing);
                        if (tyloi::cuda::dispatch_trace::enabled())
                            tyloi::cuda::dispatch_trace::record(
                                stream, "gguf_routed_shared", function,
                                "format=" + std::to_string(Format) + " M=" + std::to_string(tokens) +
                                    " lanes=" + std::to_string(Lanes) + " shared_bytes=" + std::to_string(bytes));
                        launched = true;
                    };
                    if (tokens == 2)
                        launch.template operator()<2>();
                    else if (tokens == 3)
                        launch.template operator()<3>();
                    else
                        launch.template operator()<4>();
                }
            };
            switch (type) {
#define TYLOINFER_GGUF_SHARED_LAUNCH(name)                                                                             \
    case GGML_TYPE_##name:                                                                                             \
        invoke.template operator()<GGML_TYPE_##name>();                                                                \
        break;
                TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_SHARED_LAUNCH)
#undef TYLOINFER_GGUF_SHARED_LAUNCH
            default:
                break;
            }
        }
        if (launched)
            checked_launch();
        else
            routed_matvec_q8(type, addresses, stride, experts, rows, columns, ids, tokens, routes, input, routed_input,
                             output, stream, preserve_missing);
        return;
    }
    const dim3 threads(32, 4);
    int device = 0, multiprocessors = 0;
    const auto device_status = cudaGetDevice(&device);
    if (device_status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(device_status));
    const auto sm_status = cudaDeviceGetAttribute(&multiprocessors, cudaDevAttrMultiProcessorCount, device);
    if (sm_status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(sm_status));
    const int capacity = ::tyloi::cuda::route_group_capacity(int(tokens));
    switch (type) {
#define TYLOINFER_GGUF_ROUTED_GROUP(name)                                                                              \
    case GGML_TYPE_##name: {                                                                                           \
        int active = 0;                                                                                                \
        const auto status =                                                                                            \
            cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, project_grouped_q8<GGML_TYPE_##name>, 128, 0);      \
        if (status != cudaSuccess)                                                                                     \
            throw std::runtime_error(cudaGetErrorString(status));                                                      \
        const auto target = std::max(1, active * multiprocessors * 2);                                                 \
        const auto x = unsigned(std::min<std::int64_t>((rows + 3) / 4, target));                                       \
        const auto y = unsigned(std::min<std::int64_t>(tokens * routes, std::max(1, target / int(x))));                \
        project_grouped_q8<GGML_TYPE_##name><<<dim3(x, y), threads, 0, stream>>>(                                      \
            addresses, stride, experts, rows, columns, groups, routes, static_cast<const block_q8_1*>(input),          \
            routed_input, output, preserve_missing);                                                                   \
        break;                                                                                                         \
    }
        TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_ROUTED_GROUP)
#undef TYLOINFER_GGUF_ROUTED_GROUP
    default:
        throw std::invalid_argument("unsupported CUDA GGUF grouped routed projection");
    }
    checked_launch();
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1') {
        static std::atomic<std::uint64_t> reported[9]{};
        const auto mask = std::uint64_t(1) << unsigned(type);
        if (!(reported[capacity].fetch_or(mask, std::memory_order_relaxed) & mask))
            std::fprintf(stderr,
                         "native_gguf_routed_dispatch format=%d rows=%lld group_capacity=%d shared_weight_decode=1\n",
                         int(type), static_cast<long long>(tokens), capacity);
    }
}

void routed_matvec(ggml_type type, const std::uint64_t* addresses, std::uint64_t stride, std::int64_t experts,
                   std::int64_t rows, std::int64_t columns, const std::int64_t* ids, std::int64_t tokens,
                   std::int64_t routes, const float* input, bool routed_input, float* output, cudaStream_t stream) {
    if (!tokens || !rows || !routes)
        return;
    const auto slots = tokens * routes;
    const dim3 threads(32, 4);
    const auto blocks = static_cast<unsigned>((slots * rows + 3) / 4);
    switch (type) {
#define TYLOINFER_GGUF_ROUTED(name)                                                                                    \
    case GGML_TYPE_##name:                                                                                             \
        project_experts<GGML_TYPE_##name><<<blocks, threads, 0, stream>>>(                                             \
            addresses, stride, experts, rows, columns, ids, slots, routes, input, routed_input, output);               \
        break;
        TYLOINFER_GGUF_FORMATS(TYLOINFER_GGUF_ROUTED)
#undef TYLOINFER_GGUF_ROUTED
    default:
        throw std::invalid_argument("unsupported CUDA GGUF routed projection");
    }
    checked_launch();
}
} // namespace tyloi::cuda::gguf
