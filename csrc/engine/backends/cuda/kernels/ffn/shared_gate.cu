#include "../../ops/ffn/experts/shared_gate.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"
#include "../moe/reduce.cuh"
#include "engine/tensor/encoding/quant/nint_tensor.h"
#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <cstdlib>
#include <stdexcept>
#include <type_traits>

namespace tyloi::cuda::shared_gate_detail {
// Scalar dot/sigmoid fusion follows Strata's shared_expert.cu design.
// Input and dot are rounded to BF16 before the runtime's FP32 sigmoid.
template <int Threads, bool Pairs, bool Double, bool HalfGate = false, bool Multiply = false>
__global__ void project_sigmoid(const __half* input, const __nv_bfloat16* weight, __nv_bfloat16* dot,
                                std::conditional_t<HalfGate, __half, __nv_bfloat16>* gate, int64_t width,
                                const __half* expert = nullptr, int64_t output_width = 0) {
    static_assert(!Multiply || HalfGate);
    using Acc = std::conditional_t<Double, double, float>;
    __shared__ Acc partial[Threads / 32];
    __shared__ __half scale;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const auto* x = input + static_cast<std::size_t>(blockIdx.x) * width;
    Acc sum = 0;
    if constexpr (Pairs) {
        for (int64_t i = threadIdx.x * 2; i < width; i += Threads * 2) {
            const float a = __bfloat162float(__float2bfloat16_rn(__half2float(x[i])));
            if constexpr (Double)
                sum += Acc(a) * Acc(__bfloat162float(weight[i]));
            else
                sum = __fmaf_rn(__bfloat162float(weight[i]), a, sum);
            if (i + 1 < width) {
                const float b = __bfloat162float(__float2bfloat16_rn(__half2float(x[i + 1])));
                if constexpr (Double)
                    sum += Acc(b) * Acc(__bfloat162float(weight[i + 1]));
                else
                    sum = __fmaf_rn(__bfloat162float(weight[i + 1]), b, sum);
            }
        }
    } else {
        for (int64_t i = threadIdx.x; i < width; i += Threads) {
            const float a = __bfloat162float(__float2bfloat16_rn(__half2float(x[i])));
            if constexpr (Double)
                sum += Acc(a) * Acc(__bfloat162float(weight[i]));
            else
                sum = __fmaf_rn(__bfloat162float(weight[i]), a, sum);
        }
    }
#pragma unroll
    for (int offset = 16; offset; offset /= 2)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (lane == 0)
        partial[warp] = sum;
    __syncthreads();
    if (warp == 0) {
        sum = lane < Threads / 32 ? partial[lane] : Acc(0);
#pragma unroll
        for (int offset = 16; offset; offset /= 2)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        if (lane == 0) {
            const auto rounded = __float2bfloat16_rn(float(sum));
            if (dot)
                dot[blockIdx.x] = rounded;
            if constexpr (HalfGate) {
                // dense_projection returns the BF16 dot through FP16 before
                // sigmoid. Preserve that boundary and its FP16 result.
                const float projected = __half2float(__float2half_rn(__bfloat162float(rounded)));
                const auto sigmoid = __float2half_rn(1.f / (1.f + expf(-projected)));
                if constexpr (Multiply)
                    scale = sigmoid;
                else
                    gate[blockIdx.x] = sigmoid;
            } else
                gate[blockIdx.x] = __float2bfloat16_rn(1.f / (1.f + expf(-__bfloat162float(rounded))));
        }
    }
    if constexpr (Multiply) {
        __syncthreads();
        const auto offset = static_cast<std::size_t>(blockIdx.x) * output_width;
        for (int64_t i = threadIdx.x; i < output_width; i += Threads)
            gate[offset + i] = __hmul(scale, expert[offset + i]);
    }
}
} // namespace tyloi::cuda::shared_gate_detail

namespace {
// Four warps keep the scalar dot in the original 128-lane FMA order.
template <bool TiledOutput, class Input>
__device__ __forceinline__ void shared_dot(const Input* input, const float* weight, int64_t width, float* partial) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    float sum = 0.f;
    int64_t i = threadIdx.x;
    if constexpr (TiledOutput) {
        // Independent loads for a full dot segment, in the same FMA order.
        const auto consume = [&]<int N>() {
            for (; i + (N - 1) * 128 < width; i += N * 128) {
                float w[N], a[N];
#pragma unroll
                for (int u = 0; u < N; ++u) {
                    w[u] = weight[i + u * 128];
                    a[u] = float(input[i + u * 128]);
                }
#pragma unroll
                for (int u = 0; u < N; ++u)
                    sum = __fmaf_rn(w[u], a[u], sum);
            }
        };
        consume.template operator()<16>();
        consume.template operator()<4>();
    }
    for (; i < width; i += 128)
        sum = __fmaf_rn(weight[i], float(input[i]), sum);
    for (int offset = 16; offset; offset >>= 1)
        sum += __shfl_down_sync(0xffffffffu, sum, offset);
    if (!lane)
        partial[warp] = sum;
}

__device__ __forceinline__ float finish_shared_dot(float* partial) {
    __syncthreads();
    if (threadIdx.x < 32) {
        const int lane = threadIdx.x;
        float sum = lane < 4 ? partial[lane] : 0.f;
        for (int offset = 16; offset; offset >>= 1)
            sum += __shfl_down_sync(0xffffffffu, sum, offset);
        if (!lane)
            partial[0] = 1.f / (1.f + expf(-sum));
    }
    __syncthreads();
    return partial[0];
}

template <class Input, class Output, int Threads, bool Staged, bool TiledOutput = false>
__global__ void shared_gate_multiply_f32(const Input* input, const float* weight, const Output* expert, float* output,
                                         int64_t width, int64_t output_width) {
    __shared__ float partial[4];
    const auto* x = input + int64_t(blockIdx.x) * width;
    const float* dot_weight = weight;
    const Input* dot_input = x;
    if constexpr (Staged) {
        extern __shared__ uint4 storage[];
        auto* staged_weight = reinterpret_cast<float*>(storage);
        auto* staged_input = reinterpret_cast<Input*>(staged_weight + width);
        for (int64_t i = threadIdx.x; i < width; i += Threads) {
            staged_weight[i] = weight[i];
            staged_input[i] = x[i];
        }
        __syncthreads();
        dot_weight = staged_weight;
        dot_input = staged_input;
    }
    if (threadIdx.x < 128)
        shared_dot<TiledOutput>(dot_input, dot_weight, width, partial);
    const float gate = finish_shared_dot(partial);
    const auto first = int64_t(blockIdx.x) * output_width;
    const int64_t begin = TiledOutput ? int64_t(blockIdx.y) * 512 : 0;
    const int64_t end = TiledOutput ? min(output_width, begin + 512) : output_width;
    for (int64_t i = begin + threadIdx.x; i < end; i += Threads)
        output[first + i] = __fmul_rn(gate, float(expert[first + i]));
}

constexpr int output_lanes = 256;
template <class Expert, bool Host>
__global__ void reduce_gated_experts(const half* input, const float* weight, const Expert* expert, const float* pairs,
                                     const float* coefficients, float* output, int64_t routes, int64_t columns,
                                     const volatile float* host_values, const std::uint32_t* host_masks) {
    using namespace tyloi::cuda::moe_reduce_detail;
    __shared__ float partial[4];
    const int64_t token = blockIdx.y;
    const int64_t column = int64_t(blockIdx.x) * output_lanes + int(threadIdx.x) - 128;
    const int64_t index = token * columns + column;
    float routed = 0.f, value = 0.f;
    // The other warps reduce experts while the first four compute the gate.
    if (threadIdx.x < 128) {
        shared_dot<true>(input + token * columns, weight, columns, partial);
    } else if (column < columns) {
        value = widen(expert[index]);
        const float sum = sum_routes<float, half, false, Host, Host>(pairs, coefficients, token, column, routes,
                                                                     columns, host_values, host_masks);
        routed = __half2float(__float2half_rn(sum));
    }
    const float gate = finish_shared_dot(partial);
    if (threadIdx.x >= 128 && column < columns)
        output[index] = __fadd_rn(routed, __fmul_rn(gate, value));
}
} // namespace

void reduce_gated_experts_cuda(const tyloi::tensor::DenseTensor& input, const tyloi::tensor::DenseTensor& weight,
                               const tyloi::tensor::DenseTensor& expert, const tyloi::tensor::DenseTensor& pairs,
                               const tyloi::tensor::DenseTensor& coefficients, tyloi::tensor::DenseTensor& output,
                               const float* host_values, const std::uint32_t* host_masks) {
    using namespace tyloi;
    const auto valid = [&](const tyloi::tensor::DenseTensor& value) {
        return value.is_contiguous() && value.device() == input.device();
    };
    if (!input.is_cuda() || input.dim() != 2 || input.scalar_type() != tyloi::tensor::kFloat16 || !valid(input) ||
        input.size(0) < 1 || input.size(0) > 65535 || input.size(1) < 1 || input.size(1) > INT_MAX || !valid(weight) ||
        weight.dim() != 2 || weight.size(0) != 1 || weight.size(1) != input.size(1) ||
        weight.scalar_type() != tyloi::tensor::kFloat32 || !valid(expert) || expert.sizes() != input.sizes() ||
        (expert.scalar_type() != tyloi::tensor::kFloat16 && expert.scalar_type() != tyloi::tensor::kFloat32) ||
        !valid(output) || output.sizes() != input.sizes() || output.scalar_type() != tyloi::tensor::kFloat32 ||
        !valid(coefficients) || coefficients.scalar_type() != tyloi::tensor::kFloat32 || coefficients.dim() != 2 ||
        coefficients.size(0) != input.size(0) || coefficients.size(1) < 1 || !valid(pairs) || pairs.dim() != 3 ||
        pairs.size(0) != input.size(0) || pairs.size(1) != coefficients.size(1) || pairs.size(2) != input.size(1) ||
        pairs.scalar_type() != tyloi::tensor::kFloat32 || bool(host_values) != bool(host_masks))
        throw std::invalid_argument("invalid gated expert reduction");
    const MfqCudaGuard guard(input.device());
    const auto stream = tyloi::cuda::current_stream(input.get_device());
    for (const auto* tensor : {&input, &weight, &expert, &pairs, &coefficients})
        mfq_cuda_record_stream(*tensor, stream);
    mfq_cuda_record_stream(output, stream);
    const auto columns = input.size(1);
    const dim3 grid((columns + output_lanes - 1) / output_lanes, input.size(0));
    const auto launch = [&]<typename Expert, bool Host>() {
        const auto function = reduce_gated_experts<Expert, Host>;
        function<<<grid, 128 + output_lanes, 0, stream.stream()>>>(
            static_cast<const half*>(input.data_ptr()), weight.data_ptr<float>(),
            static_cast<const Expert*>(expert.data_ptr()), pairs.data_ptr<float>(), coefficients.data_ptr<float>(),
            output.data_ptr<float>(), coefficients.size(1), columns, host_values, host_masks);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    };
    const auto run = [&]<typename Expert>() {
        if (host_masks)
            launch.template operator()<Expert, true>();
        else
            launch.template operator()<Expert, false>();
    };
    if (expert.scalar_type() == tyloi::tensor::kFloat16)
        run.template operator()<half>();
    else
        run.template operator()<float>();
}

std::optional<tyloi::tensor::DenseTensor>
try_shared_gate_multiply_cuda(const tyloi::tensor::DenseTensor& input, const tyloi::tensor::DenseTensor& weight,
                              const tyloi::tensor::DenseTensor& expert_output) {

    const auto supported = [](const auto& value) {
        return value.defined() && value.is_cuda() && value.is_contiguous() && value.dim() == 2;
    };
    if (!supported(input) || !supported(weight) || !supported(expert_output))
        return std::nullopt;
    const bool half_gate = weight.scalar_type() == tyloi::tensor::kBFloat16 && input.size(0) <= 6 &&
                           input.scalar_type() == tyloi::tensor::kFloat16 &&
                           expert_output.scalar_type() == tyloi::tensor::kFloat16;
    if (input.device() != weight.device() || input.device() != expert_output.device() ||
        (!half_gate && weight.scalar_type() != tyloi::tensor::kFloat32) || weight.size(0) != 1 || input.size(1) < 1 ||
        weight.size(1) != input.size(1) || input.size(0) < 1 || expert_output.size(0) != input.size(0) ||
        expert_output.size(1) < 1 ||
        (input.scalar_type() != tyloi::tensor::kFloat16 && input.scalar_type() != tyloi::tensor::kFloat32) ||
        (expert_output.scalar_type() != tyloi::tensor::kFloat16 &&
         expert_output.scalar_type() != tyloi::tensor::kFloat32))
        return std::nullopt;
    // Scalar gates retain FP32 dots and outputs. More lanes hide the
    // dependent input loads and shorten the fused output pass.
    tyloi::cuda::DeviceGuard guard(input.get_device());
    int grid_limit = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&grid_limit, cudaDevAttrMaxGridDimX, input.get_device()));
    if (input.size(0) > grid_limit)
        return std::nullopt;
    const auto stream_handle = tyloi::cuda::current_stream(input.get_device());
    const auto stream = stream_handle.stream();
    if (half_gate) {
        auto output = ::tyloi::cuda::empty_like(expert_output);
        for (const auto& tensor : {input, weight, expert_output, output})
            mfq_cuda_record_stream(tensor, stream_handle);
        const auto function = tyloi::cuda::shared_gate_detail::project_sigmoid<128, true, false, true, true>;
        function<<<int(input.size(0)), 128, 0, stream>>>(
            static_cast<const __half*>(input.data_ptr()), static_cast<const __nv_bfloat16*>(weight.data_ptr()), nullptr,
            static_cast<__half*>(output.data_ptr()), input.size(1),
            static_cast<const __half*>(expert_output.data_ptr()), expert_output.size(1));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());

        return output;
    }
    auto output = ::tyloi::cuda::empty(expert_output.sizes(), expert_output.options().dtype(tyloi::tensor::kFloat32));
    for (const auto& tensor : {input, weight, expert_output, output})
        mfq_cuda_record_stream(tensor, stream_handle);
    const auto launch = [&](auto* source, auto* expert) {
        using Input = std::remove_cv_t<std::remove_pointer_t<decltype(source)>>;
        using Expert = std::remove_cv_t<std::remove_pointer_t<decltype(expert)>>;
        // Deduce the return type so Clang sees nvcc's kernel stub specialization before instantiation.
        const auto invoke = [&]<int Threads, bool Staged, bool TiledOutput = false>() {
            const auto function = shared_gate_multiply_f32<Input, Expert, Threads, Staged, TiledOutput>;
            cudaFuncAttributes attributes{};
            TYLOINFER_NATIVE_CUDA_CHECK(cudaFuncGetAttributes(&attributes, function));
            if (attributes.maxThreadsPerBlock < Threads)
                return false;
            size_t shared = 0;
            if constexpr (Staged) {
                int regular = 0, optin = 0;
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaDeviceGetAttribute(&regular, cudaDevAttrMaxSharedMemoryPerBlock, input.get_device()));
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaDeviceGetAttribute(&optin, cudaDevAttrMaxSharedMemoryPerBlockOptin, input.get_device()));
                const auto capacity = size_t(std::max(regular, optin));
                if (uint64_t(input.size(1)) > capacity / (sizeof(Input) + sizeof(float)))
                    return false;
                shared = size_t(input.size(1)) * (sizeof(Input) + sizeof(float));
                if (shared + attributes.sharedSizeBytes > capacity)
                    return false;
                if (shared > size_t(attributes.maxDynamicSharedSizeBytes))
                    TYLOINFER_NATIVE_CUDA_CHECK(
                        cudaFuncSetAttribute(function, cudaFuncAttributeMaxDynamicSharedMemorySize, int(shared)));
            }
            const auto tiles = TiledOutput ? unsigned((expert_output.size(1) - 1) / 512 + 1) : 1u;
            function<<<dim3(unsigned(input.size(0)), tiles), Threads, shared, stream>>>(
                source, weight.data_ptr<float>(), expert, output.data_ptr<float>(), input.size(1),
                expert_output.size(1));

            return true;
        };
        // Roughly eight input/output coordinates per lane bound the serial
        // work. This depends on work size, not a GPU or checkpoint identity.
        const auto work = std::max(input.size(1), expert_output.size(1));
        // Replicate the small scalar dot only when spare multiprocessors can
        // shorten the output pass without adding another wave of blocks.
        if (expert_output.size(1) > 1024) {
            int processors = 0;
            TYLOINFER_NATIVE_CUDA_CHECK(
                cudaDeviceGetAttribute(&processors, cudaDevAttrMultiProcessorCount, input.get_device()));
            const auto tiles = (expert_output.size(1) - 1) / 512 + 1;
            if (tiles <= 65535 && input.size(0) <= processors / 2 / tiles &&
                invoke.template operator()<256, false, true>())
                return;
        }
        if (work > 256 * 8 && invoke.template operator()<512, true>())
            return;
        if (work > 128 * 8 && invoke.template operator()<256, true>())
            return;
        if (!invoke.template operator()<128, false>())
            throw std::runtime_error("Shared gate exceeds device block resources");
    };
    const auto choose_output = [&](auto* source) {
        if (expert_output.scalar_type() == tyloi::tensor::kFloat16)
            launch(source, static_cast<const __half*>(expert_output.data_ptr()));
        else
            launch(source, expert_output.data_ptr<float>());
    };
    if (input.scalar_type() == tyloi::tensor::kFloat16)
        choose_output(static_cast<const __half*>(input.data_ptr()));
    else
        choose_output(input.data_ptr<float>());
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

std::optional<tyloi::tensor::DenseTensor> try_shared_gate_sigmoid_cuda(const tyloi::tensor::DenseTensor& input,
                                                                       const tyloi::tensor::DenseTensor& weight) {
    if (!input.defined() || !weight.defined() || !input.is_cuda() || !weight.is_cuda() ||
        input.get_device() != weight.get_device() || !input.is_contiguous() || !weight.is_contiguous() ||
        input.scalar_type() != tyloi::tensor::kFloat16 || weight.scalar_type() != tyloi::tensor::kBFloat16 ||
        input.dim() != 2 || weight.dim() != 2 || weight.size(0) != 1 || input.size(0) < 1 || input.size(1) < 1 ||
        input.size(1) != weight.size(1))
        return std::nullopt;
    tyloi::cuda::DeviceGuard guard(input.get_device());
    int maximum_grid = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&maximum_grid, cudaDevAttrMaxGridDimX, input.get_device()));
    if (input.size(0) > maximum_grid)
        return std::nullopt;
    auto output = ::tyloi::cuda::empty({input.size(0), 1}, input.options());
    const auto stream = tyloi::cuda::current_stream(input.get_device()).stream();
    tyloi::cuda::shared_gate_detail::project_sigmoid<128, true, false, true><<<int(input.size(0)), 128, 0, stream>>>(
        static_cast<const __half*>(input.data_ptr()), static_cast<const __nv_bfloat16*>(weight.data_ptr()), nullptr,
        static_cast<__half*>(output.data_ptr()), input.size(1));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());

    return output;
}
