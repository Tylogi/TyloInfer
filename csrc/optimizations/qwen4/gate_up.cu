#include "dependent.cuh"
#include "plugins/cuda/qwen4/gate_up.h"
#include "engine/backends/cuda/kernels/async_copy.cuh"
#include "engine/backends/cuda/kernels/moe/route_tiles.cuh"
#include "engine/weights/encoding/gguf_quant.h"
#include "engine/backends/cuda/kernels/ggml/common.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/decode.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/dot/dot.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/dot/whole_affine_k.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/quantize.cuh"
#include "engine/backends/cuda/kernels/warp_sums.cuh"
#include "engine/backends/cuda/kernels/kernel_dispatch_trace.h"
#include <climits>
#include <stdexcept>
#include <type_traits>

namespace tyloi::optimizations::qwen4 {
namespace {
// A single affine projection can keep four partial sums in registers.
// Indexed codebooks and multiple activations need more lanes for their live data.
template <int Format, int Capacity, bool Fused>
constexpr int projection_lanes = !Fused ? 32 : (Capacity == 1 && Format != GGML_TYPE_IQ4_XS ? 8 : 16);

template <int Format, int Capacity, bool Fused>
__device__ __forceinline__ void gate_up_tile(int group_index, const std::uint64_t* gate, const std::uint64_t* up,
                                             std::uint64_t gate_stride, std::uint64_t up_stride, int experts, int rows,
                                             int columns, const std::int64_t* ids, const cuda::RouteGroup* groups,
                                             int routes, const block_q8_1* input, float* gate_output, float* up_output,
                                             block_q8_1* hidden) {
    // Accumulate each Q8 block in integers before applying its scale. Every
    // token count uses the same reduction tree and FP16 SwiGLU boundaries.
    using F = std::conditional_t<Format == GGML_TYPE_IQ4_XS, tyloi::cuda::gguf::M1PreparedDot<Format>,
                                 tyloi::cuda::gguf::WholeAffineK<Format>>;
    constexpr int Lanes = projection_lanes<Format, Capacity, Fused>, Parts = 32 / Lanes, Tile = Fused ? 32 : 8;
    const int tid = int(threadIdx.x), lane = tid % Lanes, row = int(blockIdx.x) * Tile + tid / Lanes;
    const auto* group = groups ? groups + 1 + group_index : nullptr;
    const auto expert = group ? group->expert : ids[group_index];
    const int count = group ? group->count : 1;
    const auto ga = expert >= 0 && expert < experts ? gate[expert] : 0;
    const auto ua = expert >= 0 && expert < experts ? up[expert] : 0;
    if (!ga && !ua) {
        // A resident hit leaves both streamed addresses empty. Clear the
        // matching slots without fetching their inputs or reducing zero dots.
        if constexpr (Fused) {
            constexpr int Words = sizeof(block_q8_1) / sizeof(unsigned);
            if (tid < count * Words) {
                const int token = tid / Words;
                const int slot = group ? group->slots[token] : group_index;
                auto* output = reinterpret_cast<unsigned*>(hidden + std::int64_t(slot) * (rows / 32) + blockIdx.x);
                output[tid % Words] = 0;
            }
        } else if (tid < count * Tile) {
            const int column = int(blockIdx.x) * Tile + tid % Tile;
            const int slot = group ? group->slots[tid / Tile] : group_index;
            if (column < rows) {
                const auto index = std::int64_t(slot) * rows + column;
                gate_output[index] = up_output[index] = 0.f;
            }
        }
        return;
    }
    constexpr bool Wide = Capacity == 4;
    extern __shared__ __align__(16) unsigned activation_words[];
    const int words = columns / 32 * int(sizeof(block_q8_1) / sizeof(unsigned));
    for (int t = 0; t < count; ++t) {
        const int slot = group ? group->slots[t] : group_index;
        const auto* source = reinterpret_cast<const unsigned*>(input) + (slot / routes) * words;
        // Queue the full tile before waiting. For short tiles the direct
        // vector copy avoids issuing a separate commit and wait.
        const auto* vectors = reinterpret_cast<const uint4*>(source);
        auto* target = reinterpret_cast<uint4*>(activation_words + t * words);
        for (int i = tid; i < words / 4; i += blockDim.x) {
            if constexpr (!Wide)
                target[i] = vectors[i];
            else
                cuda_detail::copy_16_async(reinterpret_cast<half*>(target + i),
                                           reinterpret_cast<const half*>(vectors + i));
        }
    }
    if constexpr (Wide) {
        cuda_detail::copy_async_commit();
        cuda_detail::copy_async_wait();
    }
    __syncthreads();
    constexpr bool StageOffsets = Wide && Format != GGML_TYPE_IQ4_XS;
    if constexpr (StageOffsets) {
        F::stage_offsets(activation_words, count * (columns / 32));
        __syncthreads();
    }
    const auto* staged = reinterpret_cast<const block_q8_1*>(activation_words);
    __shared__ __align__(4) half projection_values[Fused ? Capacity * 64 : 2];
    const auto compute = [&]<int Count>() {
        const auto write = [&]<bool IsUp>(const auto& sums) {
            constexpr int Reduction = tyloi::cuda::warp_sums::capacity(Count);
            float values[Reduction]{};
#pragma unroll
            for (int t = 0; t < Count; ++t) {
                // Fold offsets 16 then 8 before the warp reduction to preserve rounding.
                if constexpr (Parts == 4)
                    values[t] = (sums[t][0] + sums[t][2]) + (sums[t][1] + sums[t][3]);
                else if constexpr (Parts == 2)
                    values[t] = sums[t][0] + sums[t][1];
                else
                    values[t] = sums[t][0];
            }
            const float value = tyloi::cuda::warp_sums::reduce<Reduction, Lanes>(values, lane);
            const int token = tyloi::cuda::warp_sums::index<Reduction, Lanes>(lane);
            if (token < Count && lane == tyloi::cuda::warp_sums::owner<Reduction, Lanes>(token) && row < rows) {
                if constexpr (Fused)
                    projection_values[2 * (token * 32 + tid / Lanes) + (IsUp ? 1 : 0)] = __float2half_rn(value);
                else {
                    const int slot = group ? group->slots[token] : group_index;
                    (IsUp ? up_output : gate_output)[std::int64_t(slot) * rows + row] = value;
                }
            }
        };
        // A full tile amortizes the extra live weight fragment across
        // its four Q8 rows. Affine dots already read activations in place.
        if constexpr (Format == GGML_TYPE_IQ4_XS && Wide) {
            float gate_sums[Count][Parts]{}, up_sums[Count][Parts]{};
#pragma unroll
            for (int p = 0; p < Parts; ++p)
                for (int i = lane + p * Lanes; row < rows && i < columns / F::qk * F::parts; i += 32) {
                    const int block = i / F::parts, part = F::step * (i % F::parts);
                    const auto load = [&](std::uint64_t address, std::uint64_t stride) {
                        return F::load(reinterpret_cast<const std::uint8_t*>(address) + std::uint64_t(row) * stride,
                                       block, part);
                    };
                    using Weight = decltype(load(ga, gate_stride));
                    const auto gw = ga ? load(ga, gate_stride) : Weight{};
                    const auto uw = ua ? load(ua, up_stride) : Weight{};
#pragma unroll
                    for (int t = 0; t < Count; ++t) {
                        const auto a = F::load_activation(staged + t * (columns / 32) + block * (F::qk / 32), part);
                        if (ga)
                            gate_sums[t][p] += F::apply_activation(gw, a);
                        if (ua)
                            up_sums[t][p] += F::apply_activation(uw, a);
                    }
                }
            write.template operator()<false>(gate_sums);
            write.template operator()<true>(up_sums);
        } else {
            const auto project = [&]<bool IsUp>() {
                const auto address = IsUp ? ua : ga, stride = IsUp ? up_stride : gate_stride;
                float sums[Count][Parts]{};
#pragma unroll
                for (int p = 0; p < Parts; ++p)
                    for (int i = lane + p * Lanes; row < rows && address && i < columns / F::qk * F::parts; i += 32) {
                        const int block = i / F::parts, part = F::step * (i % F::parts);
                        const auto weight = F::load(
                            reinterpret_cast<const std::uint8_t*>(address) + std::uint64_t(row) * stride, block, part);
#pragma unroll
                        for (int t = 0; t < Count; ++t) {
                            const auto a = F::load_activation(staged + t * (columns / 32) + block * (F::qk / 32), part);
                            if constexpr (StageOffsets)
                                sums[t][p] += F::template apply_activation<true>(weight, a);
                            else
                                sums[t][p] += F::apply_activation(weight, a);
                        }
                    }
                write.template operator()<IsUp>(sums);
            };
            project.template operator()<false>();
            project.template operator()<true>();
        }
        if constexpr (Fused) {
            __syncthreads();
            const int token = tid / 32, column = tid % 32;
            if (token < Count) {
                const int slot = group ? group->slots[token] : group_index;
                const auto pair = reinterpret_cast<const half2*>(projection_values)[token * 32 + column];
                const half g = __low2half(pair), u = __high2half(pair);
                const half sigmoid = __float2half_rn(1.f / (1.f + expf(-__half2float(g))));
                // Half operands multiply exactly in FP32, so native half
                // products preserve both reference rounding boundaries.
                const float value = __half2float(__hmul(__hmul(g, sigmoid), u));
                tyloi::cuda::gguf::store_q8(value, std::int64_t(slot) * rows + std::int64_t(blockIdx.x) * 32 + column,
                                            hidden);
            }
        }
    };
    if constexpr (Capacity == 1)
        compute.template operator()<1>();
    else if (count == 1)
        compute.template operator()<1>();
    else if constexpr (Capacity == 2)
        compute.template operator()<2>();
    else if (count == 2)
        compute.template operator()<2>();
    else if constexpr (Capacity == 3)
        compute.template operator()<3>();
    else if (count == 3)
        compute.template operator()<3>();
    else
        compute.template operator()<4>();
}

template <int Format, int Capacity, bool Fused>
__global__ void paired_gate_up(const std::uint64_t* gate, const std::uint64_t* up, std::uint64_t gate_stride,
                               std::uint64_t up_stride, int experts, int rows, int columns, const std::int64_t* ids,
                               const cuda::RouteGroup* groups, int routes, const block_q8_1* input, float* gate_output,
                               float* up_output, block_q8_1* hidden) {
    cuda::dependent_wait();
    cuda::dependent_release();
    cuda::visit_route_tiles<Capacity>(groups, [&](int index) {
        gate_up_tile<Format, Capacity, Fused>(index, gate, up, gate_stride, up_stride, experts, rows, columns, ids,
                                              groups, routes, input, gate_output, up_output, hidden);
    });
}
} // namespace

bool gate_up_cuda(ggml_type type, const std::uint64_t* gate, const std::uint64_t* up, std::uint64_t gate_stride,
                  std::uint64_t up_stride, int experts, int rows, int columns, const std::int64_t* ids,
                  const cuda::RouteGroup* groups, int tokens, int routes, const void* input, float* gate_output,
                  float* up_output, void* hidden, cudaStream_t stream) {
    if ((type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_IQ4_XS) || tokens < 1 ||
        (tokens > 1 && !groups) || experts < 1 || rows < 1 || columns < 256 || columns % 256 || routes < 1 ||
        routes > 65535 / tokens || (hidden && rows % 32) || !gate || !up || !ids || !input ||
        (!hidden && (!gate_output || !up_output)))
        return false;
    // Vector staging requires a 16-byte-aligned packet; other views use the generic operator.
    if (reinterpret_cast<std::uintptr_t>(input) % alignof(uint4))
        return false;
    const auto bytes = std::uint64_t(columns / 256) * (type == GGML_TYPE_Q4_K   ? sizeof(block_q4_K)
                                                       : type == GGML_TYPE_Q5_K ? sizeof(block_q5_K)
                                                                                : sizeof(block_iq4_xs));
    if (gate_stride < bytes || up_stride < bytes)
        return false;
    const auto launch = [&]<int Format, int Capacity, bool Fused>() {
        constexpr int Lanes = projection_lanes<Format, Capacity, Fused>, Tile = Fused ? 32 : 8;
        const auto kernel = paired_gate_up<Format, Capacity, Fused>;
        const auto shared = std::size_t(Capacity) * (columns / 32) * sizeof(block_q8_1);
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        if (shared > std::size_t(attributes.maxDynamicSharedSizeBytes) || Tile * Lanes > attributes.maxThreadsPerBlock)
            return false;
        launch_dependent(kernel, dim3(unsigned((rows - 1) / Tile + 1), cuda::route_grid_y<Capacity>(tokens, routes)),
                         Tile * Lanes, shared, stream, gate, up, gate_stride, up_stride, experts, rows, columns, ids,
                         groups, routes, static_cast<const block_q8_1*>(input), gate_output, up_output,
                         static_cast<block_q8_1*>(hidden));
        if (tyloi::cuda::dispatch_trace::enabled())
            tyloi::cuda::dispatch_trace::record(stream, "qwen4_package_gate_up", reinterpret_cast<const void*>(kernel),
                                                "M=" + std::to_string(tokens) + " tile=" + std::to_string(Capacity) +
                                                    " format=" + std::to_string(Format) +
                                                    " fused_hidden=" + std::to_string(Fused));
        return true;
    };
    const auto extent = [&]<int Format, bool Fused>() {
        if (tokens == 1)
            return launch.template operator()<Format, 1, Fused>();
        if (tokens == 2)
            return launch.template operator()<Format, 2, Fused>();
        if (tokens == 3)
            return launch.template operator()<Format, 3, Fused>();
        return launch.template operator()<Format, 4, Fused>();
    };
    if (type == GGML_TYPE_Q4_K) {
        if (hidden)
            return extent.template operator()<GGML_TYPE_Q4_K, true>();
        return extent.template operator()<GGML_TYPE_Q4_K, false>();
    } else if (type == GGML_TYPE_Q5_K) {
        if (hidden)
            return extent.template operator()<GGML_TYPE_Q5_K, true>();
        return extent.template operator()<GGML_TYPE_Q5_K, false>();
    } else {
        if (hidden)
            return extent.template operator()<GGML_TYPE_IQ4_XS, true>();
        return extent.template operator()<GGML_TYPE_IQ4_XS, false>();
    }
}
} // namespace tyloi::optimizations::qwen4
