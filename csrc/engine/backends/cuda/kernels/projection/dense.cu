#include "../ffn/residual/bf16_activation.cuh"
#include "dense.h"
#include "../warp_sums.cuh"
#include "engine/backends/cuda/kernels/moe/routed_snapshot.h"
#include "engine/backends/cuda/native/context.h"
#include <stdexcept>
#include <cublas_v2.h>
#include "engine/tensor/encoding/quant/nint_tensor.h"
#include "../../ops/qwen4_exp.h"

#include <limits>
#include <climits>
#include <algorithm>
#include <map>
#include <mutex>
#include <type_traits>
#include <cstdlib>
#include <array>
#include <cstdio>
#include <cuda_bf16.h>
#include "../kernel_dispatch_trace.h"
#include "../ffn/residual/bf16_prefill_mix.cuh"

namespace {
template <class T> __device__ __forceinline__ float routed_float_load(T value) {
    if constexpr (std::is_same_v<T, std::uint16_t>)
        return __uint_as_float(std::uint32_t(value) << 16);
    else
        return float(value);
}

template <class T> __device__ __forceinline__ T routed_float_store(float value) {
    if constexpr (std::is_same_v<T, std::uint16_t>)
        return __bfloat16_as_ushort(__float2bfloat16_rn(value));
    else if constexpr (std::is_same_v<T, __half>)
        return __float2half_rn(value);
    else
        return value;
}

template <class T> __device__ __forceinline__ float2 routed_float_pair(const T* source) {
    if constexpr (std::is_same_v<T, std::uint16_t>) {
        const auto bits = *reinterpret_cast<const std::uint32_t*>(source);
        return make_float2(__uint_as_float(bits << 16), __uint_as_float(bits & 0xffff0000u));
    } else if constexpr (std::is_same_v<T, __half>)
        return __half22float2(*reinterpret_cast<const __half2*>(source));
    else
        return *reinterpret_cast<const float2*>(source);
}

template <class T, bool Grouped>
__global__ __launch_bounds__(128) void dense_indexed_projection_kernel(
    const T* input, const std::uint64_t* addresses, const std::int64_t* ids, const tyloi::cuda::RouteGroup* groups,
    T* output, int width, int outputs, std::int64_t slots, int routes, std::int64_t experts, bool routed_input) {
    // The shared route plan bounds each reuse tile to its eight slot entries.
    constexpr int Rows = Grouped ? 8 : 1;
    __shared__ float partial[Rows][4];
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    const auto count = Grouped ? std::int64_t(groups[0].count) : slots;
    for (std::int64_t block = blockIdx.x; block < count * outputs; block += gridDim.x) {
        const auto group = block / outputs;
        const int row = int(block % outputs);
        const auto expert = Grouped ? groups[group + 1].expert : ids[group];
        if (expert < 0 || expert >= experts || !addresses[expert])
            continue;
        const auto* weight = reinterpret_cast<const T*>(addresses[expert]) + std::int64_t(row) * width;
        const int active = Grouped ? groups[group + 1].count : 1;
        std::int64_t selected[Rows];
        const T* source[Rows];
        float sums[Rows]{};
#pragma unroll
        for (int m = 0; m < Rows; ++m)
            if (m < active) {
                selected[m] = Grouped ? groups[group + 1].slots[m] : group;
                source[m] = input + (routed_input ? selected[m] : selected[m] / routes) * width;
            }
        const bool packed =
            width % 2 == 0 &&
            (reinterpret_cast<std::uintptr_t>(weight) | reinterpret_cast<std::uintptr_t>(input)) % (2 * sizeof(T)) == 0;
        for (int pair = tid; pair < (width + 1) / 2; pair += 128) {
            const int column = pair * 2;
            float2 w;
            if (packed)
                w = routed_float_pair(weight + column);
            else
                w = make_float2(routed_float_load(weight[column]),
                                column + 1 < width ? routed_float_load(weight[column + 1]) : 0.f);
#pragma unroll
            for (int m = 0; m < Rows; ++m)
                if (m < active) {
                    float2 x;
                    if (packed)
                        x = routed_float_pair(source[m] + column);
                    else
                        x = make_float2(routed_float_load(source[m][column]),
                                        column + 1 < width ? routed_float_load(source[m][column + 1]) : 0.f);
                    sums[m] = __fmaf_rn(w.x, x.x, sums[m]);
                    if (column + 1 < width)
                        sums[m] = __fmaf_rn(w.y, x.y, sums[m]);
                }
        }
#pragma unroll
        for (int m = 0; m < Rows; ++m)
            if (m < active) {
#pragma unroll
                for (int step = 16; step; step >>= 1)
                    sums[m] += __shfl_down_sync(0xffffffffu, sums[m], step);
                if (!lane)
                    partial[m][warp] = sums[m];
            }
        __syncthreads();
        if (tid < active)
            output[selected[tid] * outputs + row] =
                routed_float_store<T>((partial[tid][0] + partial[tid][2]) + (partial[tid][1] + partial[tid][3]));
        __syncthreads();
    }
}

template <bool Vectorized, int Columns, bool Full>
__global__ __launch_bounds__(256) void dense_f32_projection_kernel(const float* __restrict__ input,
                                                                   const float* __restrict__ weight, float* output,
                                                                   int width, int outputs, int rows) {
    // Two outputs share activation loads. The last query tile may be partial.
    constexpr int Tile = 2;
    const int row0 = blockIdx.x * Tile, first = blockIdx.y * Columns;
    const int lane = threadIdx.x & 31, warp = threadIdx.x >> 5;
    float sums[Tile][Columns]{};
    if constexpr (Vectorized) {
        for (int i = threadIdx.x; i < width / 4; i += 256) {
            float4 w[Tile]{};
#pragma unroll
            for (int r = 0; r < Tile; ++r)
                if (row0 + r < outputs)
                    w[r] = reinterpret_cast<const float4*>(weight + int64_t(row0 + r) * width)[i];
#pragma unroll
            for (int m = 0; m < Columns; ++m)
                if (Full || first + m < rows) {
                    const auto x = reinterpret_cast<const float4*>(input + int64_t(first + m) * width)[i];
#pragma unroll
                    for (int r = 0; r < Tile; ++r) {
                        sums[r][m] = fmaf(w[r].x, x.x, sums[r][m]);
                        sums[r][m] = fmaf(w[r].y, x.y, sums[r][m]);
                        sums[r][m] = fmaf(w[r].z, x.z, sums[r][m]);
                        sums[r][m] = fmaf(w[r].w, x.w, sums[r][m]);
                    }
                }
        }
    } else {
        for (int i = threadIdx.x; i < width; i += 256) {
            float w[Tile]{};
#pragma unroll
            for (int r = 0; r < Tile; ++r)
                if (row0 + r < outputs)
                    w[r] = weight[int64_t(row0 + r) * width + i];
#pragma unroll
            for (int m = 0; m < Columns; ++m)
                if (Full || first + m < rows) {
                    const float x = input[int64_t(first + m) * width + i];
#pragma unroll
                    for (int r = 0; r < Tile; ++r)
                        sums[r][m] = fmaf(w[r], x, sums[r][m]);
                }
        }
    }
    __shared__ float partial[Tile][Columns][8];
    // Share the FP32 butterfly between lanes, then reduce eight warps per query.
    namespace sums_op = tyloi::cuda::warp_sums;
    constexpr int Capacity = sums_op::capacity(Columns);
    const int token = sums_op::index<Capacity>(lane);
#pragma unroll
    for (int r = 0; r < Tile; ++r) {
        float values[Capacity]{};
#pragma unroll
        for (int m = 0; m < Columns; ++m)
            values[m] = sums[r][m];
        const float sum = sums_op::reduce<Capacity>(values, lane);
        if (token < Columns && lane == sums_op::owner<Capacity>(token))
            partial[r][token][warp] = sum;
    }
    __syncthreads();
    const int m = threadIdx.x / 8, part = lane % 8;
    if (warp * 4 < Columns) {
#pragma unroll
        for (int r = 0; r < Tile; ++r) {
            const float x = m < Columns ? partial[r][m][part] : 0.f;
            const float sum = sums_op::plain<4, 8>(x);
            if (!part && row0 + r < outputs && m < Columns && first + m < rows)
                output[int64_t(first + m) * outputs + row0 + r] = sum;
        }
    }
}

template <class Input> __device__ __forceinline__ float dense_bf16_input(Input value) {
    if constexpr (std::is_same_v<Input, uint16_t>)
        return __uint_as_float(uint32_t(value) << 16);
    else
        return __bfloat162float(__float2bfloat16_rn(float(value)));
}
template <class Input> __device__ __forceinline__ float2 dense_bf16_input_pair(const Input* source) {
    if constexpr (std::is_same_v<Input, uint16_t>) {
        const auto packed = *reinterpret_cast<const uint32_t*>(source);
        return make_float2(__uint_as_float(packed << 16), __uint_as_float(packed & 0xffff0000u));
    } else {
        float2 values;
        if constexpr (std::is_same_v<Input, float>)
            values = *reinterpret_cast<const float2*>(source);
        else
            values = __half22float2(*reinterpret_cast<const half2*>(source));
        return __bfloat1622float2(__floats2bfloat162_rn(values.x, values.y));
    }
}
// Weight-pair traversal and token reuse follow Strata native_bf16.cu (MIT,
// LICENSES/Strata-MIT.txt). Each token has the singleton's sum tree.
template <int Rows, class Input, class Output, bool Packed>
__device__ __forceinline__ void dense_bf16_projection_row(const Input* input, const uint16_t* weight, Output* output,
                                                          int width, int outputs, int rows, int row) {
    const int tid = threadIdx.x, lane = tid & 31, warp = tid >> 5;
    float sums[Rows]{};
    const auto* weights = weight + size_t(row) * width;
    if constexpr (Packed) {
        for (int pair = tid; pair < width / 2; pair += 128) {
            const auto packed = reinterpret_cast<const uint32_t*>(weights)[pair];
            const float w0 = __uint_as_float(packed << 16), w1 = __uint_as_float(packed & 0xffff0000u);
#pragma unroll
            for (int m = 0; m < Rows; ++m)
                if (m < rows) {
                    const auto values = dense_bf16_input_pair(input + size_t(m) * width + 2 * pair);
                    sums[m] = __fmaf_rn(w0, values.x, sums[m]);
                    sums[m] = __fmaf_rn(w1, values.y, sums[m]);
                }
        }
    } else {
        for (int pair = tid; pair < (width + 1) / 2; pair += 128) {
            const int column = pair * 2;
            const float w0 = __uint_as_float(uint32_t(weights[column]) << 16);
            const float w1 = column + 1 < width ? __uint_as_float(uint32_t(weights[column + 1]) << 16) : 0.f;
#pragma unroll
            for (int m = 0; m < Rows; ++m)
                if (m < rows) {
                    const auto* source = input + size_t(m) * width + column;
                    sums[m] = __fmaf_rn(w0, dense_bf16_input(source[0]), sums[m]);
                    if (column + 1 < width)
                        sums[m] = __fmaf_rn(w1, dense_bf16_input(source[1]), sums[m]);
                }
        }
    }
    __shared__ float partial[Rows][4];
#pragma unroll
    for (int m = 0; m < Rows; ++m)
        if (m < rows) {
#pragma unroll
            for (int step = 16; step; step >>= 1)
                sums[m] += __shfl_down_sync(0xffffffffu, sums[m], step);
            if (!lane)
                partial[m][warp] = sums[m];
        }
    __syncthreads();
    if (tid < rows) {
        const float sum = (partial[tid][0] + partial[tid][2]) + (partial[tid][1] + partial[tid][3]);
        const float rounded = __bfloat162float(__float2bfloat16_rn(sum));
        if constexpr (std::is_same_v<Output, float>)
            output[size_t(tid) * outputs + row] = rounded;
        else
            output[size_t(tid) * outputs + row] = __float2half_rn(rounded);
    }
}

template <int Rows, class Input, class Output, bool Packed>
__global__ void __launch_bounds__(128) dense_bf16_projection_kernel(const Input* input, const uint16_t* weight,
                                                                    Output* output, int width, int outputs, int rows) {
    dense_bf16_projection_row<Rows, Input, Output, Packed>(input, weight, output, width, outputs, rows, blockIdx.x);
}

struct Bf16ProjectionGroup {
    static constexpr std::size_t capacity = 8;
    struct Member {
        const std::uint16_t* weight;
        void* output;
        int outputs;
    };
    Member members[capacity]{};
};

template <int Rows, class Input, class Output, bool Packed>
__global__ void __launch_bounds__(128)
    dense_bf16_projection_group_kernel(const Input* input, Bf16ProjectionGroup group, int width, int rows) {
    int row = blockIdx.x;
    std::size_t member = 0;
    while (row >= group.members[member].outputs)
        row -= group.members[member++].outputs;
    const auto projection = group.members[member];
    dense_bf16_projection_row<Rows, Input, Output, Packed>(
        input, projection.weight, static_cast<Output*>(projection.output), width, projection.outputs, rows, row);
}

template <class Launch> void dispatch_dense_bf16(int rows, ::tyloi::ScalarType type, Launch launch) {
    const auto dispatch = [&](auto input, auto output) {
        switch (rows) {
        case 1:
            launch(std::integral_constant<int, 1>{}, input, output);
            break;
        case 2:
            launch(std::integral_constant<int, 2>{}, input, output);
            break;
        case 3:
            launch(std::integral_constant<int, 3>{}, input, output);
            break;
        case 4:
            launch(std::integral_constant<int, 4>{}, input, output);
            break;
        default:
            launch(std::integral_constant<int, 8>{}, input, output);
            break;
        }
    };
    if (type == ::tyloi::kFloat32)
        dispatch(float{}, float{});
    else if (type == ::tyloi::kFloat16)
        dispatch(__half{}, __half{});
    else
        dispatch(uint16_t{}, __half{});
}

bool dense_bf16_input_supported(const ::tyloi::DenseTensor& input) {
    return input.defined() && input.is_cuda() && input.is_contiguous() && input.dim() >= 1 && input.size(-1) > 0 &&
           input.size(-1) < INT_MAX &&
           (input.scalar_type() == ::tyloi::kFloat16 || input.scalar_type() == ::tyloi::kFloat32 ||
            input.scalar_type() == ::tyloi::kBFloat16);
}

bool dense_bf16_weight_supported(const ::tyloi::DenseTensor& weight, const ::tyloi::DenseTensor& input) {
    return weight.defined() && weight.device() == input.device() && weight.is_contiguous() &&
           weight.scalar_type() == ::tyloi::kBFloat16 && weight.dim() == 2 && weight.size(0) > 0 &&
           weight.size(0) <= INT_MAX && weight.size(1) == input.size(-1);
}

::tyloi::DenseTensor dense_bf16_output(const ::tyloi::DenseTensor& input, std::int64_t width) {
    auto shape = input.sizes().vec();
    shape.back() = width;
    return ::tyloi::cuda::empty(
        shape, input.options().dtype(input.scalar_type() == ::tyloi::kFloat32 ? ::tyloi::kFloat32 : ::tyloi::kFloat16));
}

template <int Rows, class Input>
__global__ void __launch_bounds__(Rows == 1 ? 128 : 256)
    gr_bf16_down_kernel(const Input* input, const uint16_t* weight, float* output, int width, int rank, int streams,
                        const uint16_t* injection, float* injection_output) {
    const bool injecting = int(blockIdx.x) >= rank;
    const int row = injecting ? int(blockIdx.x) - rank : int(blockIdx.x);
    tyloi::cuda::detail::gr_bf16_activated_row<Rows>(input, injecting ? injection : weight,
                                                     injecting ? injection_output : output, width,
                                                     injecting ? streams : rank, streams, row, injecting);
}
template <int Rows, class Normalized>
__global__ void __launch_bounds__(256)
    gr_bf16_up_mix_kernel(const float* input, const Normalized* normalized, const uint16_t* weight, float* output,
                          int rank, int hidden, int streams) {
    // One warp owns a coordinate, with four 8-lane groups evaluating four
    // streams concurrently. Eight BF16 values per lane give contiguous 128B
    // transactions within each group; every loaded weight serves all tokens.
    const int column = blockIdx.x * 8 + (threadIdx.x >> 5), lane = threadIdx.x & 31;
    if (column >= hidden)
        return;
    const int group = lane / 8, part = lane % 8;
    float result[Rows]{};
    for (int base = 0; base < streams; base += 4) {
        const int stream = base + group;
        const int row = stream * hidden + column;
        float sums[Rows]{};
        if (stream < streams) {
            if (rank % 8 == 0 && reinterpret_cast<std::uintptr_t>(input) % 16 == 0 &&
                reinterpret_cast<std::uintptr_t>(weight) % 16 == 0)
                for (int begin = part * 8; begin < rank; begin += 64) {
                    const uint4 packed = *reinterpret_cast<const uint4*>(weight + size_t(row) * rank + begin);
                    const float4 w0 =
                        make_float4(__uint_as_float(packed.x << 16), __uint_as_float(packed.x & 0xffff0000u),
                                    __uint_as_float(packed.y << 16), __uint_as_float(packed.y & 0xffff0000u));
                    const float4 w1 =
                        make_float4(__uint_as_float(packed.z << 16), __uint_as_float(packed.z & 0xffff0000u),
                                    __uint_as_float(packed.w << 16), __uint_as_float(packed.w & 0xffff0000u));
#pragma unroll
                    for (int m = 0; m < Rows; ++m) {
                        sums[m] = tyloi::cuda::detail::gr_dense_dot4(
                            sums[m], w0, tyloi::cuda::detail::gr_dense_input4(input + size_t(m) * rank + begin));
                        sums[m] = tyloi::cuda::detail::gr_dense_dot4(
                            sums[m], w1, tyloi::cuda::detail::gr_dense_input4(input + size_t(m) * rank + begin + 4));
                    }
                }
            else
                for (int k = part; k < rank; k += 8) {
                    const float w = __uint_as_float(uint32_t(weight[size_t(row) * rank + k]) << 16);
#pragma unroll
                    for (int m = 0; m < Rows; ++m)
                        sums[m] = fmaf(w, input[size_t(m) * rank + k], sums[m]);
                }
        }
#pragma unroll
        for (int m = 0; m < Rows; ++m) {
#pragma unroll
            for (int offset = 4; offset > 0; offset >>= 1)
                sums[m] += __shfl_down_sync(0xffffffffu, sums[m], offset, 8);
            float product = 0;
            if (part == 0 && stream < streams)
                product =
                    __fmul_rn(1.f / (1.f + expf(-sums[m])), float(normalized[size_t(m) * hidden * streams + row]));
// Every lane participates in each shuffle, including inactive
// stream groups. Add in stream order as the ordinary mix does.
#pragma unroll
            for (int s = 0; s < 4; ++s) {
                const float value = __shfl_sync(0xffffffffu, product, s * 8);
                if (lane == 0 && base + s < streams)
                    result[m] = __fadd_rn(result[m], value);
            }
        }
    }
    if (lane == 0) {
#pragma unroll
        for (int m = 0; m < Rows; ++m)
            output[size_t(m) * hidden + column] = result[m] / float(streams);
    }
}

} // namespace

::tyloi::DenseTensor try_gr_bf16_prefill_projection_cuda(const ::tyloi::DenseTensor& input,
                                                         const ::tyloi::DenseTensor& weight) {

    const auto* setting = tyloi::cuda::env_lookup("TYLOINFER_GR_PREFILL_BF16");
    if (setting && setting[0] == '0')
        return {};
    // BF16 MMA has a 16-column output tile; smaller projections stay on
    // the existing path rather than paying a tensor-core staging round trip.
    if (!input.defined() || !weight.defined() || !input.is_cuda() || !weight.is_cuda() ||
        input.device() != weight.device() || weight.scalar_type() != ::tyloi::kBFloat16 || weight.dim() != 2 ||
        input.dim() < 1 || input.size(-1) <= 0 || weight.size(1) != input.size(-1) || weight.size(0) < 16 ||
        weight.size(0) > INT_MAX || weight.size(1) > INT_MAX ||
        (input.scalar_type() != ::tyloi::kFloat32 && input.scalar_type() != ::tyloi::kBFloat16))
        return {};
    const auto rows = input.numel() / input.size(-1);
    if (rows <= 32 || rows > INT_MAX)
        return {};
    const MfqCudaGuard guard(input.get_device());
    int major = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, input.get_device()));
    // Native BF16 tensor-core GEMM starts at compute capability 8.0.
    if (major < 8)
        return {};
    auto x = input.to(::tyloi::kBFloat16).contiguous(), w = weight.contiguous();
    // GEMM may select vectorized global loads; retain arbitrary input views.
    if (reinterpret_cast<std::uintptr_t>(x.data_ptr()) % 16)
        x = x.clone();
    if (reinterpret_cast<std::uintptr_t>(w.data_ptr()) % 16)
        w = w.clone();
    auto shape = input.sizes().vec();
    shape.back() = weight.size(0);
    auto output = ::tyloi::cuda::empty(shape, input.options().dtype(::tyloi::kFloat32));
    const auto stream = mfq_get_current_cuda_stream(input.get_device());
    for (const auto& tensor : {x, w, output})
        mfq_cuda_record_stream(tensor, stream);
    auto& blas = tyloi::cuda::default_context(input.get_device())->blas();
    blas.set_stream(stream);
    const float alpha = 1.f, beta = 0.f;
    const auto status = cublasGemmEx(
        blas.get(), CUBLAS_OP_T, CUBLAS_OP_N, int(weight.size(0)), int(rows), int(weight.size(1)), &alpha, w.data_ptr(),
        CUDA_R_16BF, int(weight.size(1)), x.data_ptr(), CUDA_R_16BF, int(weight.size(1)), &beta,
        output.data_ptr<float>(), CUDA_R_32F, int(weight.size(0)), CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP);
    if (status == CUBLAS_STATUS_NOT_SUPPORTED || status == CUBLAS_STATUS_ARCH_MISMATCH)
        return {};
    if (status != CUBLAS_STATUS_SUCCESS)
        throw std::runtime_error("BF16 residual prefill GEMM failed");
    static std::once_flag traced;
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"); trace && trace[0] == '1')
        std::call_once(traced, [&] {
            std::fprintf(
                stderr,
                "native_gr_prefill_bf16 actual_match=1 tokens=%lld rows=%lld columns=%lld fp32_accumulation=1\n",
                static_cast<long long>(rows), static_cast<long long>(weight.size(0)),
                static_cast<long long>(weight.size(1)));
        });
    return output;
}

::tyloi::DenseTensor try_dense_f32_projection_cuda(const ::tyloi::DenseTensor& input,
                                                   const ::tyloi::DenseTensor& weight) {

    if (!input.defined() || !weight.defined() || !input.is_cuda() || input.device() != weight.device() ||
        !input.is_contiguous() || !weight.is_contiguous() || input.scalar_type() != ::tyloi::kFloat32 ||
        weight.scalar_type() != ::tyloi::kFloat32 || input.dim() < 1 || weight.dim() != 2 || input.size(-1) < 1 ||
        input.size(-1) != weight.size(1) || weight.size(0) < 1 || weight.size(0) > INT_MAX || weight.size(1) > INT_MAX)
        return {};
    const auto rows = input.numel() / input.size(-1);
    // Fuse the existing short-window singleton calls with the same FMA and
    // reduction order. Larger windows retain the GEMM path below the adapter.
    if (rows < 1 || rows > 32)
        return {};
    static thread_local int cached_device = -1, sms = 0;
    if (cached_device != input.get_device()) {
        TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&sms, cudaDevAttrMultiProcessorCount, input.get_device()));
        cached_device = input.get_device();
    }
    const MfqCudaGuard guard(input.get_device());
    const auto stream = mfq_get_current_cuda_stream(input.get_device());
    auto shape = input.sizes().vec();
    shape.back() = weight.size(0);
    auto output = ::tyloi::cuda::empty(shape, input.options());
    for (const auto& tensor : {input, weight, output})
        mfq_cuda_record_stream(tensor, stream);
    const bool vectorized = weight.size(1) % 4 == 0 && (reinterpret_cast<std::uintptr_t>(input.data_ptr()) |
                                                        reinterpret_cast<std::uintptr_t>(weight.data_ptr())) %
                                                               16 ==
                                                           0;
    // Keep the accumulator count bounded as more verification rows arrive.
    const int columns =
        rows <= 8 && (weight.size(0) + 1) / 2 < int64_t(sms) * 2 ? int((rows + 1) / 2) : std::min(int(rows), 8);
    const int tiles = (int(rows) + columns - 1) / columns;
    const auto launch = [&]<int Columns>() {
        const auto select = [&]<bool Full>() {
            return vectorized ? dense_f32_projection_kernel<true, Columns, Full>
                              : dense_f32_projection_kernel<false, Columns, Full>;
        };
        const auto kernel =
            rows % Columns == 0 ? select.template operator()<true>() : select.template operator()<false>();
        kernel<<<dim3(unsigned((weight.size(0) + 1) / 2), tiles), 256, 0, stream.stream()>>>(
            input.data_ptr<float>(), weight.data_ptr<float>(), output.data_ptr<float>(), int(weight.size(1)),
            int(weight.size(0)), int(rows));
        if (tyloi::cuda::dispatch_trace::enabled())
            tyloi::cuda::dispatch_trace::record(
                stream.stream(), "dense_f32_projection", reinterpret_cast<const void*>(kernel),
                "M=" + std::to_string(rows) + " N=" + std::to_string(weight.size(0)) +
                    " K=" + std::to_string(weight.size(1)) + " output_tile=2 query_tiles=" + std::to_string(tiles));
    };
    switch (columns) {
    case 1:
        launch.template operator()<1>();
        break;
    case 2:
        launch.template operator()<2>();
        break;
    case 3:
        launch.template operator()<3>();
        break;
    case 4:
        launch.template operator()<4>();
        break;
    case 5:
        launch.template operator()<5>();
        break;
    case 6:
        launch.template operator()<6>();
        break;
    case 7:
        launch.template operator()<7>();
        break;
    default:
        launch.template operator()<8>();
        break;
    }
    TYLOINFER_CUDA_CHECK(cudaGetLastError());
    return output;
}

::tyloi::DenseTensor try_dense_bf16_projection_cuda(const ::tyloi::DenseTensor& input,
                                                    const ::tyloi::DenseTensor& weight) {

    if (!dense_bf16_input_supported(input) || !dense_bf16_weight_supported(weight, input))
        return {};
    const auto rows = input.numel() / input.size(-1);
    // The common adapter already uses one full GEMM from seven rows onward;
    // keep that tensor-core path instead of replacing it with a scalar dot.
    if (rows < 1 || rows > 6)
        return {};
    auto output = dense_bf16_output(input, weight.size(0));
    const MfqCudaGuard guard(input.get_device());
    const auto stream_handle = mfq_get_current_cuda_stream(input.get_device());
    const auto stream = stream_handle.stream();
    for (const auto& tensor : {input, weight, output})
        mfq_cuda_record_stream(tensor, stream_handle);
    const auto launch = [&](auto capacity, auto input_tag, auto output_tag) {
        using Input = decltype(input_tag);
        using Output = decltype(output_tag);
        // Packed pairs require complete rows and naturally aligned pair
        // loads. Odd widths and sliced/misaligned tensors keep scalar loads.
        const bool packed = weight.size(1) % 2 == 0 && reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 4 == 0 &&
                            reinterpret_cast<std::uintptr_t>(input.data_ptr()) % (2 * sizeof(Input)) == 0;
        const auto kernel = packed ? dense_bf16_projection_kernel<decltype(capacity)::value, Input, Output, true>
                                   : dense_bf16_projection_kernel<decltype(capacity)::value, Input, Output, false>;
        kernel<<<unsigned(weight.size(0)), 128, 0, stream>>>(
            static_cast<const Input*>(input.data_ptr()), static_cast<const uint16_t*>(weight.data_ptr()),
            static_cast<Output*>(output.data_ptr()), int(weight.size(1)), int(weight.size(0)), int(rows));
        if (tyloi::cuda::dispatch_trace::enabled())
            tyloi::cuda::dispatch_trace::record(stream, "dense_bf16_projection", reinterpret_cast<const void*>(kernel),
                                                "M=" + std::to_string(rows) + " N=" + std::to_string(weight.size(0)) +
                                                    " K=" + std::to_string(weight.size(1)) +
                                                    " packed_pairs=" + std::to_string(packed));
    };
    dispatch_dense_bf16(int(rows), input.scalar_type(), launch);
    TYLOINFER_CUDA_CHECK(cudaGetLastError());
    return output;
}

::tyloi::DenseTensor dense_indexed_projection_cuda(const ::tyloi::DenseTensor& input,
                                                   const ::tyloi::DenseTensor& addresses,
                                                   const ::tyloi::DenseTensor& ids, const ::tyloi::DenseTensor& groups,
                                                   ::tyloi::ScalarType weight_type, std::int64_t outputs) {
    using namespace tyloi;
    const auto floating = [](ScalarType type) { return type == kFloat16 || type == kBFloat16 || type == kFloat32; };
    if (!input.defined() || !input.is_cuda() || (input.dim() != 2 && input.dim() != 3) ||
        !floating(input.scalar_type()) || !floating(weight_type) || input.size(-1) <= 0 ||
        input.size(-1) > INT_MAX - 1 || outputs <= 0 || outputs > INT_MAX || !addresses.defined() ||
        addresses.device() != input.device() || !addresses.is_contiguous() || addresses.scalar_type() != kInt64 ||
        addresses.dim() != 1 || addresses.numel() <= 0 || !ids.defined() || ids.device() != input.device() ||
        ids.dim() != 2 || (ids.scalar_type() != kInt32 && ids.scalar_type() != kInt64) ||
        ids.size(0) != input.size(0) || ids.size(0) <= 0 || ids.size(1) <= 0 || ids.size(1) > INT_MAX ||
        (input.dim() == 3 && input.size(1) != ids.size(1)) || ids.numel() > INT64_MAX / outputs)
        throw std::invalid_argument("invalid floating indexed expert projection");
    // Descriptors come from the shared route-group producer and contain valid route slots.
    if (groups.defined() &&
        (groups.device() != input.device() || !groups.is_contiguous() || groups.scalar_type() != kUInt8 ||
         groups.dim() != 1 || reinterpret_cast<std::uintptr_t>(groups.data_ptr()) % alignof(cuda::RouteGroup) != 0 ||
         std::size_t(ids.numel()) >= SIZE_MAX / sizeof(cuda::RouteGroup) ||
         groups.nbytes() < (std::size_t(ids.numel()) + 1) * sizeof(cuda::RouteGroup)))
        throw std::invalid_argument("invalid floating indexed expert groups");
    const MfqCudaGuard guard(input.get_device());
    const auto stream = mfq_get_current_cuda_stream(input.get_device());
    auto x = input.to(weight_type).contiguous();
    auto indices = ids.to(kInt64).contiguous();
    auto output = cuda::zeros({ids.size(0), ids.size(1), outputs}, input.options().dtype(weight_type));
    for (const auto& tensor : {x, addresses, indices, groups, output})
        if (tensor.defined())
            mfq_cuda_record_stream(tensor, stream);
    // A grid-stride loop also handles route counts beyond the portable grid-Y limit.
    const auto blocks = static_cast<unsigned>(std::min<std::int64_t>(65535, ids.numel() * outputs));
    const auto launch = [&](auto tag) {
        using T = decltype(tag);
        const auto kernel =
            groups.defined() ? dense_indexed_projection_kernel<T, true> : dense_indexed_projection_kernel<T, false>;
        kernel<<<blocks, 128, 0, stream.stream()>>>(
            static_cast<const T*>(x.data_ptr()), addresses.data_ptr<std::uint64_t>(), indices.data_ptr<std::int64_t>(),
            groups.defined() ? groups.data_ptr<cuda::RouteGroup>() : nullptr, static_cast<T*>(output.data_ptr()),
            int(input.size(-1)), int(outputs), ids.numel(), int(ids.size(1)), addresses.numel(), input.dim() == 3);
        if (cuda::dispatch_trace::enabled())
            cuda::dispatch_trace::record(stream.stream(), "floating_indexed_experts",
                                         reinterpret_cast<const void*>(kernel),
                                         "M=" + std::to_string(ids.size(0)) + " routes=" + std::to_string(ids.size(1)) +
                                             " grouped=" + std::to_string(groups.defined()));
    };
    if (weight_type == kFloat32)
        launch(float{});
    else if (weight_type == kFloat16)
        launch(__half{});
    else
        launch(std::uint16_t{});
    TYLOINFER_CUDA_CHECK(cudaGetLastError());
    return output;
}

bool try_dense_bf16_projection_group_cuda(const ::tyloi::DenseTensor& input, std::span<const ::tyloi::Tensor> weights,
                                          std::span<::tyloi::DenseTensor> outputs) {
    if (weights.size() != outputs.size() || weights.size() < 2 || !dense_bf16_input_supported(input))
        return false;
    const auto width = int(input.size(-1));
    const auto rows = input.numel() / width;
    if (rows < 1 || rows > 6)
        return false;

    std::array<std::size_t, Bf16ProjectionGroup::capacity> indices;
    std::size_t count = 0;
    unsigned blocks = 0;
    for (std::size_t i = 0; i < weights.size() && count < indices.size(); ++i) {
        const auto* weight = weights[i].representation<::tyloi::DenseTensor>();
        if (outputs[i].defined() || !weight || !dense_bf16_weight_supported(*weight, input) ||
            weight->size(0) > INT_MAX - blocks)
            continue;
        indices[count++] = i;
        blocks += unsigned(weight->size(0));
    }
    if (count < 2)
        return false;

    const MfqCudaGuard guard(input.get_device());
    const auto stream = mfq_get_current_cuda_stream(input.get_device());
    mfq_cuda_record_stream(input, stream);
    Bf16ProjectionGroup group{};
    bool aligned_weights = width % 2 == 0;
    for (std::size_t slot = 0; slot < count; ++slot) {
        const auto index = indices[slot];
        const auto& weight = weights[index].dense();
        auto& output = outputs[index];
        output = dense_bf16_output(input, weight.size(0));
        group.members[slot] = {weight.data_ptr<std::uint16_t>(), output.data_ptr(), int(weight.size(0))};
        aligned_weights &= reinterpret_cast<std::uintptr_t>(weight.data_ptr()) % 4 == 0;
        mfq_cuda_record_stream(weight, stream);
        mfq_cuda_record_stream(output, stream);
    }
    dispatch_dense_bf16(int(rows), input.scalar_type(), [&](auto capacity, auto input_tag, auto output_tag) {
        using Input = decltype(input_tag);
        using Output = decltype(output_tag);
        const bool packed =
            aligned_weights && reinterpret_cast<std::uintptr_t>(input.data_ptr()) % (2 * sizeof(Input)) == 0;
        const auto kernel = packed
                                ? dense_bf16_projection_group_kernel<decltype(capacity)::value, Input, Output, true>
                                : dense_bf16_projection_group_kernel<decltype(capacity)::value, Input, Output, false>;
        kernel<<<blocks, 128, 0, stream.stream()>>>(static_cast<const Input*>(input.data_ptr()), group, width,
                                                    int(rows));
        if (tyloi::cuda::dispatch_trace::enabled())
            tyloi::cuda::dispatch_trace::record(stream.stream(), "dense_bf16_projection_group",
                                                reinterpret_cast<const void*>(kernel),
                                                "M=" + std::to_string(rows) + " matrices=" + std::to_string(count));
    });
    TYLOINFER_CUDA_CHECK(cudaGetLastError());
    return true;
}

static std::vector<::tyloi::DenseTensor> gr_bf16_activated_projections_cuda(const ::tyloi::DenseTensor& input,
                                                                            const ::tyloi::DenseTensor& down,
                                                                            const ::tyloi::DenseTensor& injection,
                                                                            int64_t streams) {

    const auto& weight = down.defined() ? down : injection;
    if (streams < 1 || streams > INT_MAX || !input.is_cuda() || !input.is_contiguous() || input.dim() < 1 ||
        input.size(-1) < 1 || input.size(-1) > INT_MAX || input.numel() / input.size(-1) < 1 ||
        input.numel() / input.size(-1) > 6 ||
        (input.scalar_type() != ::tyloi::kFloat16 && input.scalar_type() != ::tyloi::kFloat32) || !weight.defined() ||
        !weight.is_cuda() || !weight.is_contiguous() || weight.device() != input.device() ||
        weight.scalar_type() != ::tyloi::kBFloat16 || weight.dim() != 2 || weight.size(0) < 1 ||
        weight.size(0) > INT_MAX || weight.size(1) != input.size(-1))
        return {};
    if (injection.defined() &&
        (!injection.is_cuda() || !injection.is_contiguous() || injection.device() != input.device() ||
         injection.scalar_type() != ::tyloi::kBFloat16 || injection.dim() != 2 || injection.size(0) != streams ||
         injection.size(1) != input.size(-1) || (down.defined() && down.size(0) > INT_MAX - streams)))
        return {};
    const MfqCudaGuard guard(input.device());
    const int width = int(weight.size(1)), rank = down.defined() ? int(down.size(0)) : 0,
              rows = int(input.numel() / width);
    auto shape = input.sizes().vec();
    shape.back() = rank;
    auto output = rank ? ::tyloi::cuda::empty(shape, input.options().dtype(::tyloi::kFloat32)) : ::tyloi::DenseTensor{};
    ::tyloi::DenseTensor gates;
    if (injection.defined()) {
        shape.back() = streams;
        gates = ::tyloi::cuda::empty(shape, input.options().dtype(::tyloi::kFloat32));
    }
    const auto launch = [&](auto capacity, auto type) {
        using Input = decltype(type);
        constexpr int threads = decltype(capacity)::value == 1 ? 128 : 256;
        gr_bf16_down_kernel<decltype(capacity)::value, Input>
            <<<rank + (gates.defined() ? int(streams) : 0), threads, 0, mfq_current_cuda_stream()>>>(
                input.data_ptr<Input>(), down.defined() ? static_cast<const uint16_t*>(down.data_ptr()) : nullptr,
                output.defined() ? output.data_ptr<float>() : nullptr, width, rank, int(streams),
                gates.defined() ? static_cast<const uint16_t*>(injection.data_ptr()) : nullptr,
                gates.defined() ? gates.data_ptr<float>() : nullptr);
        if (tyloi::cuda::dispatch_trace::enabled())
            tyloi::cuda::dispatch_trace::record(
                mfq_current_cuda_stream(),
                rank ? (gates.defined() ? "gr_bf16_down_silu_injection" : "gr_bf16_down_silu") : "gr_bf16_injection",
                reinterpret_cast<const void*>(gr_bf16_down_kernel<decltype(capacity)::value, Input>),
                "M=" + std::to_string(rows) + " N=" + std::to_string(rank) + " K=" + std::to_string(width));
    };
    const auto types = [&](auto capacity) {
        if (input.scalar_type() == ::tyloi::kFloat16)
            launch(capacity, __half{});
        else
            launch(capacity, float{});
    };
    switch (rows) {
    case 1:
        types(std::integral_constant<int, 1>{});
        break;
    case 2:
        types(std::integral_constant<int, 2>{});
        break;
    case 3:
        types(std::integral_constant<int, 3>{});
        break;
    case 4:
        types(std::integral_constant<int, 4>{});
        break;
    case 5:
        types(std::integral_constant<int, 5>{});
        break;
    case 6:
        types(std::integral_constant<int, 6>{});
        break;
    }
    TYLOINFER_CUDA_CHECK(cudaGetLastError());
    return {output, gates};
}

std::vector<::tyloi::DenseTensor> try_gr_bf16_down_injection_cuda(const ::tyloi::DenseTensor& input,
                                                                  const ::tyloi::DenseTensor& weight,
                                                                  const ::tyloi::DenseTensor& injection,
                                                                  int64_t streams) {
    if (!weight.defined())
        return {};
    return gr_bf16_activated_projections_cuda(input, weight, injection, streams);
}

::tyloi::DenseTensor try_gr_bf16_injection_cuda(const ::tyloi::DenseTensor& input, const ::tyloi::DenseTensor& weight,
                                                int64_t streams) {
    auto projected = gr_bf16_activated_projections_cuda(input, {}, weight, streams);
    return projected.empty() ? ::tyloi::DenseTensor{} : projected[1];
}

::tyloi::DenseTensor try_gr_bf16_down_cuda(const ::tyloi::DenseTensor& input, const ::tyloi::DenseTensor& weight,
                                           int64_t streams) {
    auto result = try_gr_bf16_down_injection_cuda(input, weight, {}, streams);
    return result.empty() ? ::tyloi::DenseTensor{} : result[0];
}

::tyloi::DenseTensor try_gr_bf16_up_mix_cuda(const ::tyloi::DenseTensor& input, const ::tyloi::DenseTensor& normalized,
                                             const ::tyloi::DenseTensor& weight, int64_t streams) {
    if (auto output = try_gr_bf16_prefill_mix(input, normalized, weight, streams); output.defined())
        return output;

    if (streams < 1 || streams > INT_MAX || !input.is_cuda() || !input.is_contiguous() || input.dim() < 1 ||
        input.size(-1) < 1 || input.size(-1) > INT_MAX || input.numel() / input.size(-1) < 1 ||
        input.numel() / input.size(-1) > 6 || input.scalar_type() != ::tyloi::kFloat32 || !normalized.is_cuda() ||
        !normalized.is_contiguous() || normalized.device() != input.device() ||
        (normalized.scalar_type() != ::tyloi::kFloat16 && normalized.scalar_type() != ::tyloi::kFloat32) ||
        !weight.is_cuda() || !weight.is_contiguous() || weight.device() != input.device() ||
        weight.scalar_type() != ::tyloi::kBFloat16 || weight.dim() != 2 || weight.size(0) < streams ||
        weight.size(0) > INT_MAX || weight.size(0) % streams || weight.size(1) != input.size(-1))
        return {};
    const int rank = int(weight.size(1)), hidden = int(weight.size(0) / streams), rows = int(input.numel() / rank);
    auto expected = input.sizes().vec();
    expected.back() = weight.size(0);
    if (normalized.sizes().vec() != expected)
        return {};
    const MfqCudaGuard guard(input.device());
    auto shape = input.sizes().vec();
    shape.back() = hidden;
    auto output = ::tyloi::cuda::empty(shape, input.options());
    const auto launch = [&](auto capacity, auto type) {
        using Normalized = decltype(type);
        gr_bf16_up_mix_kernel<decltype(capacity)::value, Normalized>
            <<<(hidden + 7) / 8, 256, 0, mfq_current_cuda_stream()>>>(
                input.data_ptr<float>(), normalized.data_ptr<Normalized>(),
                static_cast<const uint16_t*>(weight.data_ptr()), output.data_ptr<float>(), rank, hidden, int(streams));
        if (tyloi::cuda::dispatch_trace::enabled())
            tyloi::cuda::dispatch_trace::record(
                mfq_current_cuda_stream(), "gr_bf16_up_mix",
                reinterpret_cast<const void*>(gr_bf16_up_mix_kernel<decltype(capacity)::value, Normalized>),
                "M=" + std::to_string(rows) + " N=" + std::to_string(weight.size(0)) + " K=" + std::to_string(rank));
    };
    const auto types = [&](auto capacity) {
        if (normalized.scalar_type() == ::tyloi::kFloat16)
            launch(capacity, __half{});
        else
            launch(capacity, float{});
    };
    switch (rows) {
    case 1:
        types(std::integral_constant<int, 1>{});
        break;
    case 2:
        types(std::integral_constant<int, 2>{});
        break;
    case 3:
        types(std::integral_constant<int, 3>{});
        break;
    case 4:
        types(std::integral_constant<int, 4>{});
        break;
    case 5:
        types(std::integral_constant<int, 5>{});
        break;
    case 6:
        types(std::integral_constant<int, 6>{});
        break;
    }
    TYLOINFER_CUDA_CHECK(cudaGetLastError());
    return output;
}

::tyloi::DenseTensor prepare_gr_dense_vector_right(const ::tyloi::DenseTensor& right) {
    if (!(right.is_cuda() && right.dim() == 2 && right.scalar_type() == ::tyloi::kFloat32 && right.size(0) > 0 &&
          right.size(0) % 4 == 0 && right.size(1) > 0 && right.size(1) <= 4))
        throw std::runtime_error("vector residual injection requires F32 [4*k, 1..4] weights");
    return right.reshape({right.size(0) / 4, 4, right.size(1)}).transpose(1, 2).contiguous();
}
