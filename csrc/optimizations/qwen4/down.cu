#include "dependent.cuh"
#include "plugins/cuda/qwen4/down.h"
#include "engine/backends/cuda/kernels/async_copy.cuh"
#include "engine/backends/cuda/kernels/moe/route_tiles.cuh"
#include "engine/weights/encoding/gguf_quant.h"
#include "engine/backends/cuda/kernels/ggml/common.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/decode.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/dot/dot.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/dot/whole_affine_k.cuh"
#include "engine/backends/cuda/kernels/projection/gguf/routes/rows.cuh"
#include "engine/backends/cuda/kernels/warp_sums.cuh"
#include "engine/backends/cuda/kernels/kernel_dispatch_trace.h"
#include <climits>
#include <stdexcept>
#include <type_traits>

namespace tyloi::optimizations::qwen4 {
namespace {
// One tile reuses decoded weights across the tokens routed to an expert.
template <int Format> struct DownLayout {
    static constexpr bool WholeAffine = Format == GGML_TYPE_Q4_K || Format == GGML_TYPE_Q5_K;
    static constexpr bool WholeQ8 = WholeAffine || Format == GGML_TYPE_Q6_K;
    using F = std::conditional_t<WholeAffine, cuda::gguf::WholeAffineK<Format>,
                                 std::conditional_t<Format == GGML_TYPE_Q6_K, cuda::gguf::M1PreparedDot<Format>,
                                                    cuda::gguf::PreparedDot<Format>>>;
    static constexpr int Lanes = Format == GGML_TYPE_Q8_0 ? 16 : 8;
};

template <int Format, int Capacity, bool SinglePass>
__device__ __forceinline__ void down_tile(int index, const std::uint64_t* addresses, std::uint64_t stride, int experts,
                                          int rows, int columns, const std::int64_t* ids,
                                          const cuda::RouteGroup* groups, const block_q8_1* input, float* output,
                                          bool preserve_missing) {
    using Layout = DownLayout<Format>;
    using F = typename Layout::F;
    constexpr int Lanes = Layout::Lanes;
    constexpr bool WholeQ8 = Layout::WholeQ8;
    // When a row fits in one lane group, keep only the live partial sum.
    constexpr int Tile = 256 / Lanes, Parts = SinglePass ? 1 : 32 / Lanes;
    const int tid = int(threadIdx.x), lane = tid % Lanes;
    const int row = int(blockIdx.x) * Tile + tid / Lanes;
    const auto* group = groups ? groups + 1 + index : nullptr;
    const int count = group ? group->count : 1;
    const auto expert = group ? group->expert : ids[index];
    const auto address = expert >= 0 && expert < experts ? addresses[expert] : 0;
    if (!address) {
        if (!preserve_missing && !lane && row < rows)
            for (int t = 0; t < count; ++t)
                output[std::int64_t(group ? group->slots[t] : index) * rows + row] = 0.f;
        return;
    }
    extern __shared__ __align__(16) unsigned words[];
    const int input_words = columns / 32 * int(sizeof(block_q8_1) / sizeof(unsigned));
    if constexpr (Capacity > 1) {
        if (count > 1)
            for (int t = 0; t < count; ++t) {
                const int slot = group ? group->slots[t] : index;
                const auto* source = reinterpret_cast<const unsigned*>(input) + std::int64_t(slot) * input_words;
                for (int j = tid; j < input_words / 4; j += blockDim.x)
                    cuda_detail::copy_16_async(reinterpret_cast<half*>(words + t * input_words + j * 4),
                                               reinterpret_cast<const half*>(source + j * 4));
            }
        if (count > 1)
            cuda_detail::copy_async_commit();
    }
    const auto* staged = reinterpret_cast<const block_q8_1*>(words);
    const auto* weight = reinterpret_cast<const std::uint8_t*>(address) + std::uint64_t(row) * stride;
    const auto compute = [&]<int Count>() {
        const auto* activation = staged;
        if constexpr (Count == 1)
            activation = input + std::int64_t(group ? group->slots[0] : index) * (columns / 32);
        float sums[Count][Parts]{};
        const auto accumulate = [&](const auto& w, int block, int part, int p) {
#pragma unroll
            for (int t = 0; t < Count; ++t) {
                const auto* x = activation + t * (columns / 32) + block * (F::qk / 32);
                if constexpr (WholeQ8)
                    sums[t][p] += F::apply_activation(w, F::load_activation(x, part));
                else
                    sums[t][p] += F::apply(w, x);
            }
        };
        const int extent = columns / F::qk * F::parts;
        if constexpr (SinglePass) {
            // Fetch the weight fragment while shared activation copies are in flight.
            const int block = lane / F::parts, part = F::step * (lane % F::parts);
            const bool active = row < rows && lane < extent;
            using Weight = decltype(F::load(weight, block, part));
            const auto w = active ? F::load(weight, block, part) : Weight{};
            if constexpr (Count > 1) {
                cuda_detail::copy_async_wait();
                __syncthreads();
            }
            if (active)
                accumulate(w, block, part, 0);
        } else {
            if constexpr (Count > 1) {
                cuda_detail::copy_async_wait();
                __syncthreads();
            }
#pragma unroll
            for (int p = 0; p < Parts; ++p)
                for (int i = lane + p * Lanes; row < rows && i < extent; i += 32) {
                    const int block = i / F::parts, part = F::step * (i % F::parts);
                    accumulate(F::load(weight, block, part), block, part, p);
                }
        }
        constexpr int Reduction = cuda::warp_sums::capacity(Count);
        float values[Reduction]{};
#pragma unroll
        for (int t = 0; t < Count; ++t) {
            if constexpr (Parts == 1)
                values[t] = sums[t][0];
            else if constexpr (Parts == 2)
                values[t] = sums[t][0] + sums[t][1];
            else
                values[t] = (sums[t][0] + sums[t][2]) + (sums[t][1] + sums[t][3]);
        }
        const auto sum = cuda::warp_sums::reduce<Reduction, Lanes>(values, lane);
        const int token = cuda::warp_sums::index<Reduction, Lanes>(lane);
        if (token < Count && row < rows && lane == cuda::warp_sums::owner<Reduction, Lanes>(token))
            output[std::int64_t(group ? group->slots[token] : index) * rows + row] = sum;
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

template <int Format, int Capacity, bool SinglePass>
__global__ void project_down(const std::uint64_t* addresses, std::uint64_t stride, int experts, int rows, int columns,
                             const std::int64_t* ids, const cuda::RouteGroup* groups, const block_q8_1* input,
                             float* output, bool preserve_missing) {
    cuda::dependent_wait();
    cuda::dependent_release();
    cuda::visit_route_tiles<Capacity>(groups, [&](int index) {
        down_tile<Format, Capacity, SinglePass>(index, addresses, stride, experts, rows, columns, ids, groups, input,
                                                output, preserve_missing);
    });
}
} // namespace

bool down_cuda(ggml_type type, const std::uint64_t* addresses, std::uint64_t stride, int experts, int rows, int columns,
               const std::int64_t* ids, const cuda::RouteGroup* groups, int tokens, int routes, const void* input,
               float* output, bool preserve_missing, cudaStream_t stream) {
    if (tokens < 1 || (tokens > 1 && !groups) || experts < 1 || rows < 1 || columns < 256 || columns % 256 ||
        routes < 1 || routes > 65535 / tokens || !addresses || !ids || !input || !output)
        return false;
    if (type != GGML_TYPE_Q4_K && type != GGML_TYPE_Q5_K && type != GGML_TYPE_Q6_K && type != GGML_TYPE_Q8_0)
        return false;
    const auto block_size = type == GGML_TYPE_Q4_K   ? sizeof(block_q4_K)
                            : type == GGML_TYPE_Q5_K ? sizeof(block_q5_K)
                            : type == GGML_TYPE_Q6_K ? sizeof(block_q6_K)
                                                     : sizeof(block_q8_0);
    const auto block_elements = type == GGML_TYPE_Q8_0 ? 32 : 256;
    if (stride < std::uint64_t(columns / block_elements) * block_size)
        return false;
    if (tokens > 1 && reinterpret_cast<std::uintptr_t>(input) % alignof(uint4))
        return false;
    const auto launch = [&]<int Format, int Capacity>() {
        using Layout = DownLayout<Format>;
        using F = typename Layout::F;
        const bool single = columns / F::qk <= Layout::Lanes / F::parts;
        const auto kernel = single ? project_down<Format, Capacity, true> : project_down<Format, Capacity, false>;
        const auto shared = Capacity == 1 ? 0 : std::size_t(Capacity) * (columns / 32) * sizeof(block_q8_1);
        cudaFuncAttributes attributes{};
        const auto status = cudaFuncGetAttributes(&attributes, kernel);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        if (shared > std::size_t(attributes.maxDynamicSharedSizeBytes) || attributes.maxThreadsPerBlock < 256)
            return false;
        constexpr int Tile = 256 / Layout::Lanes;
        launch_dependent(kernel, dim3(unsigned((rows - 1) / Tile + 1), cuda::route_grid_y<Capacity>(tokens, routes)),
                         256, shared, stream, addresses, stride, experts, rows, columns, ids, groups,
                         static_cast<const block_q8_1*>(input), output, preserve_missing);
        if (cuda::dispatch_trace::enabled())
            cuda::dispatch_trace::record(stream, "qwen4_package_down", reinterpret_cast<const void*>(kernel),
                                         "M=" + std::to_string(tokens) + " tile=" + std::to_string(Capacity) +
                                             " format=" + std::to_string(Format) +
                                             " single_pass=" + std::to_string(single));
        return true;
    };
    const auto extent = [&]<int Format>() {
        if (tokens == 1)
            return launch.template operator()<Format, 1>();
        if (tokens == 2)
            return launch.template operator()<Format, 2>();
        if (tokens == 3)
            return launch.template operator()<Format, 3>();
        return launch.template operator()<Format, 4>();
    };
    switch (type) {
    case GGML_TYPE_Q4_K:
        return extent.template operator()<GGML_TYPE_Q4_K>();
    case GGML_TYPE_Q5_K:
        return extent.template operator()<GGML_TYPE_Q5_K>();
    case GGML_TYPE_Q6_K:
        return extent.template operator()<GGML_TYPE_Q6_K>();
    default:
        return extent.template operator()<GGML_TYPE_Q8_0>();
    }
}
} // namespace tyloi::optimizations::qwen4
