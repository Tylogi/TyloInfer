// GLU activation helpers used by materialized prefill paths.

#include <cuda_fp16.h>
#include "activation_raw.h"
#include <cuda_bf16.h>
#include <cuda_runtime.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <stdexcept>
#include <type_traits>
#include <vector>

#include "glu.cuh"

// Calling libdevice explicitly keeps standalone FP32 GeGLU within its FP32
// tolerance even when Torch compiles the extension with --use_fast_math.
// Ordinary tanhf is rewritten to the lower-accuracy tanh.approx instruction.
extern "C" __device__ float __nv_tanhf(float);

__global__ void clipped_silu_mul_kernel(const half* gate, const half* up, half* output, int64_t count, float limit) {
    const auto i = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count) {
        const float g = fminf(__half2float(gate[i]), limit);
        const float u = fminf(fmaxf(__half2float(up[i]), -limit), limit);
        output[i] = __float2half_rn((g / (1.0f + expf(-g))) * u);
    }
}

template <typename T> __device__ __forceinline__ float activation_as_float(T value) {
    if constexpr (std::is_same_v<T, half>)
        return __half2float(value);
    else
        return static_cast<float>(value);
}

template <typename T> __device__ __forceinline__ T activation_from_float(float value) {
    if constexpr (std::is_same_v<T, half>)
        return __float2half_rn(value);
    else
        return static_cast<T>(value);
}

template <class T>
__global__ void gated_input_kernel(const T* input, const T* gate, T* output, std::int64_t count, bool silu) {
    for (auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        const auto value = activation_as_float(gate[i]);
        const auto activated = activation_from_float<T>((silu ? value : 1.f) / (1.f + expf(-value)));
        output[i] = activation_from_float<T>(__fmul_rn(activation_as_float(activated), activation_as_float(input[i])));
    }
}

template <class T, bool Clipped>
__global__ void staged_swiglu_kernel(const T* gate, const T* up, std::conditional_t<Clipped, half, T>* output,
                                     std::int64_t count, float limit) {
    for (auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += std::int64_t(blockDim.x) * gridDim.x) {
        float g = activation_as_float(gate[i]), u = activation_as_float(up[i]);
        if constexpr (Clipped) {
            g = fminf(g, limit);
            u = fminf(limit, fmaxf(-limit, u));
            const float sigmoid = 1.f / (1.f + expf(-g));
            output[i] = __float2half_rn(__fmul_rn(__fmul_rn(g, sigmoid), u));
        } else {
            const auto sigmoid = activation_from_float<T>(1.f / (1.f + expf(-g)));
            const auto activated = activation_from_float<T>(__fmul_rn(g, activation_as_float(sigmoid)));
            output[i] = activation_from_float<T>(__fmul_rn(activation_as_float(activated), u));
        }
    }
}

__global__ void silu_mul_f32_kernel(const float* __restrict__ gate, const float* __restrict__ up,
                                    float* __restrict__ out, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float g = gate[i];
        out[i] = (g / (1.0f + expf(-g))) * up[i];
    }
}

__global__ void silu_mul_f16_kernel(const half* __restrict__ gate, const half* __restrict__ up, half* __restrict__ out,
                                    size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        float g = __half2float(gate[i]);
        float u = __half2float(up[i]);
        out[i] = __float2half((g / (1.0f + expf(-g))) * u);
    }
}

__global__ void silu_mul_f16x2_kernel(const half2* __restrict__ gate, const half2* __restrict__ up,
                                      half2* __restrict__ out, size_t n) {
    const size_t pairs = n / 2;
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < pairs; i += (size_t)gridDim.x * blockDim.x) {
        const float2 g = __half22float2(gate[i]);
        const float2 u = __half22float2(up[i]);
        const float x = (g.x / (1.0f + expf(-g.x))) * u.x;
        const float y = (g.y / (1.0f + expf(-g.y))) * u.y;
        out[i] = __floats2half2_rn(x, y);
    }
    if ((n & 1) != 0 && blockIdx.x == 0 && threadIdx.x == 0) {
        const half* gate_tail = reinterpret_cast<const half*>(gate);
        const half* up_tail = reinterpret_cast<const half*>(up);
        half* out_tail = reinterpret_cast<half*>(out);
        const float g = __half2float(gate_tail[n - 1]);
        const float u = __half2float(up_tail[n - 1]);
        out_tail[n - 1] = __float2half((g / (1.0f + expf(-g))) * u);
    }
}

__global__ void silu_mul_bf16_kernel(const __nv_bfloat16* __restrict__ gate, const __nv_bfloat16* __restrict__ up,
                                     __nv_bfloat16* __restrict__ out, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float g = __bfloat162float(gate[i]);
        const float u = __bfloat162float(up[i]);
        const __nv_bfloat16 activated = __float2bfloat16(g / (1.0f + expf(-g)));
        out[i] = __float2bfloat16(__bfloat162float(activated) * u);
    }
}

template <typename scalar_t>
__global__ void gelu_mul_kernel(const scalar_t* __restrict__ gate, const scalar_t* __restrict__ up,
                                scalar_t* __restrict__ out, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float g = activation_as_float(gate[i]);
        const float u = activation_as_float(up[i]);
        float value;
        if constexpr (std::is_same_v<scalar_t, float>) {
            constexpr float kGeluA = 0.044715f;
            constexpr float kSqrt2OverPi = 0.79788456080286535587989211986876f;
            value = u * (0.5f * g * (1.0f + __nv_tanhf(kSqrt2OverPi * g * (1.0f + kGeluA * g * g))));
        } else {
            value = mfq_glu<true>(g, u);
        }
        if constexpr (!std::is_same_v<scalar_t, float>) {
            value = fminf(65504.0f, fmaxf(-65504.0f, value));
        }
        out[i] = activation_from_float<scalar_t>(value);
    }
}

// relu(x)^2: the ungated expert / projector activation. One line per element,
// f32 accumulation, the result is rounded back to the input dtype.
template <typename scalar_t>
__global__ void relu_squared_kernel(const scalar_t* __restrict__ input, scalar_t* __restrict__ out, size_t n) {
    for (size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x; i < n; i += (size_t)gridDim.x * blockDim.x) {
        const float value = fmaxf(activation_as_float(input[i]), 0.0f);
        out[i] = activation_from_float<scalar_t>(value * value);
    }
}

template <typename scalar_t>
__global__ void linear_gate_beta_kernel(const scalar_t* __restrict__ alpha, const scalar_t* __restrict__ beta,
                                        const float* __restrict__ dt_bias, const float* __restrict__ a_log,
                                        float* __restrict__ gate_t, float* __restrict__ beta_t, int64_t B, int64_t T,
                                        int64_t V, int64_t as0, int64_t as1, int64_t as2, int64_t bs0, int64_t bs1,
                                        int64_t bs2, bool stable_softplus) {
    size_t n = (size_t)B * (size_t)T * (size_t)V;
    for (size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x; idx < n; idx += (size_t)gridDim.x * blockDim.x) {
        int64_t v = (int64_t)(idx % (size_t)V);
        int64_t t = (int64_t)((idx / (size_t)V) % (size_t)T);
        int64_t b = (int64_t)(idx / ((size_t)T * (size_t)V));
        float a = activation_as_float(alpha[b * as0 + t * as1 + v * as2]) + dt_bias[v];
        float sp = stable_softplus ? fmaxf(a, 0.0f) + log1pf(expf(-fabsf(a))) : (a > 20.0f ? a : log1pf(expf(a)));
        float g = sp * -expf(a_log[v]);
        float bv = activation_as_float(beta[b * bs0 + t * bs1 + v * bs2]);
        float sig = 1.0f / (1.0f + expf(-bv));
        size_t out = ((size_t)b * (size_t)V + (size_t)v) * (size_t)T + (size_t)t;
        gate_t[out] = g;
        beta_t[out] = sig;
    }
}

namespace tyloi::cuda::activation_raw {
void staged_swiglu(const void* gate, const void* up, Type type, std::int64_t count, bool clipped, float limit,
                   void* output, cudaStream_t stream) {
    if (count < 0 || (count && (!gate || !up || !output)) || !std::isfinite(limit) || limit < 0)
        throw std::invalid_argument("Invalid staged SwiGLU operands");
    if (!count)
        return;
    const auto blocks = unsigned(std::min<std::int64_t>(65535, (count - 1) / 256 + 1));
    const auto launch = [&]<class T>() {
        if (clipped)
            staged_swiglu_kernel<T, true><<<blocks, 256, 0, stream>>>(
                static_cast<const T*>(gate), static_cast<const T*>(up), static_cast<half*>(output), count, limit);
        else
            staged_swiglu_kernel<T, false><<<blocks, 256, 0, stream>>>(
                static_cast<const T*>(gate), static_cast<const T*>(up), static_cast<T*>(output), count, limit);
    };
    if (type == Type::f16)
        launch.template operator()<half>();
    else if (type == Type::f32)
        launch.template operator()<float>();
    else if (type == Type::bf16)
        launch.template operator()<__nv_bfloat16>();
    else
        throw std::invalid_argument("staged SwiGLU dtype must be f32, f16, or bf16");
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void gated_input(const void* input, const void* gate, bool fp16, std::int64_t count, bool silu, void* output,
                 cudaStream_t stream) {
    if (count < 0 || (count && (!input || !gate || !output)))
        throw std::invalid_argument("Invalid materialized gate operands");
    if (!count)
        return;
    const auto blocks = unsigned(std::min<std::int64_t>(65535, (count - 1) / 256 + 1));
    if (fp16)
        gated_input_kernel<<<blocks, 256, 0, stream>>>(static_cast<const half*>(input), static_cast<const half*>(gate),
                                                       static_cast<half*>(output), count, silu);
    else
        gated_input_kernel<<<blocks, 256, 0, stream>>>(static_cast<const float*>(input),
                                                       static_cast<const float*>(gate), static_cast<float*>(output),
                                                       count, silu);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void silu_mul(const void* gate, const void* up, void* output, std::size_t n, Type type, cudaStream_t stream) {
    if (!n)
        return;
    constexpr int block = 256;
    const int grid = static_cast<int>(std::min<std::size_t>(4096, (n + block - 1) / block));
    if (type == Type::f32)
        silu_mul_f32_kernel<<<grid, block, 0, stream>>>(static_cast<const float*>(gate), static_cast<const float*>(up),
                                                        static_cast<float*>(output), n);
    else if (type == Type::f16) {
        const auto a = reinterpret_cast<std::uintptr_t>(gate) | reinterpret_cast<std::uintptr_t>(up) |
                       reinterpret_cast<std::uintptr_t>(output);
        if (n >= (1U << 18) && (a & (alignof(half2) - 1)) == 0) {
            const auto pairs = n / 2;
            const int blocks = static_cast<int>(std::min<std::size_t>(4096, (pairs + block - 1) / block));
            silu_mul_f16x2_kernel<<<blocks, block, 0, stream>>>(
                static_cast<const half2*>(gate), static_cast<const half2*>(up), static_cast<half2*>(output), n);
        } else
            silu_mul_f16_kernel<<<grid, block, 0, stream>>>(
                static_cast<const half*>(gate), static_cast<const half*>(up), static_cast<half*>(output), n);
    } else if (type == Type::bf16)
        silu_mul_bf16_kernel<<<grid, block, 0, stream>>>(static_cast<const __nv_bfloat16*>(gate),
                                                         static_cast<const __nv_bfloat16*>(up),
                                                         static_cast<__nv_bfloat16*>(output), n);
    else
        throw std::invalid_argument("silu_mul dtype must be f32, f16, or bf16");
}
void gelu_mul(const void* gate, const void* up, void* output, std::size_t n, Type type, cudaStream_t stream) {
    if (!n)
        return;
    constexpr int block = 256;
    const int grid = static_cast<int>(std::min<std::size_t>(4096, (n + block - 1) / block));
    if (type == Type::f32)
        gelu_mul_kernel<float><<<grid, block, 0, stream>>>(
            static_cast<const float*>(gate), static_cast<const float*>(up), static_cast<float*>(output), n);
    else if (type == Type::f16)
        gelu_mul_kernel<half><<<grid, block, 0, stream>>>(static_cast<const half*>(gate), static_cast<const half*>(up),
                                                          static_cast<half*>(output), n);
    else
        throw std::invalid_argument("gelu_mul dtype must be f32 or f16");
}
void clipped_silu_mul(const void* gate, const void* up, void* output, std::int64_t n, float limit,
                      cudaStream_t stream) {
    if (n)
        clipped_silu_mul_kernel<<<unsigned((n + 255) / 256), 256, 0, stream>>>(
            static_cast<const half*>(gate), static_cast<const half*>(up), static_cast<half*>(output), n, limit);
}
void relu_squared(const void* input, void* output, std::size_t n, Type type, cudaStream_t stream) {
    if (!n)
        return;
    constexpr int block = 256;
    const int grid = static_cast<int>(std::min<std::size_t>(4096, (n + block - 1) / block));
    if (type == Type::f32)
        relu_squared_kernel<float>
            <<<grid, block, 0, stream>>>(static_cast<const float*>(input), static_cast<float*>(output), n);
    else if (type == Type::f16)
        relu_squared_kernel<half>
            <<<grid, block, 0, stream>>>(static_cast<const half*>(input), static_cast<half*>(output), n);
    else if (type == Type::bf16)
        relu_squared_kernel<__nv_bfloat16><<<grid, block, 0, stream>>>(static_cast<const __nv_bfloat16*>(input),
                                                                       static_cast<__nv_bfloat16*>(output), n);
    else
        throw std::invalid_argument("relu_squared dtype must be f32, f16, or bf16");
}
void linear_gate_beta(const void* alpha, const void* beta, const float* bias, const float* log, float* gate,
                      float* beta_out, std::int64_t B, std::int64_t T, std::int64_t V, const std::int64_t as[3],
                      const std::int64_t bs[3], Type type, bool stable, cudaStream_t stream) {
    const auto n = static_cast<std::size_t>(B) * static_cast<std::size_t>(T) * static_cast<std::size_t>(V);
    if (!n)
        return;
    constexpr int block = 256;
    const int grid = static_cast<int>(std::min<std::size_t>(4096, (n + block - 1) / block));
    if (type == Type::f32)
        linear_gate_beta_kernel<float>
            <<<grid, block, 0, stream>>>(static_cast<const float*>(alpha), static_cast<const float*>(beta), bias, log,
                                         gate, beta_out, B, T, V, as[0], as[1], as[2], bs[0], bs[1], bs[2], stable);
    else if (type == Type::f16)
        linear_gate_beta_kernel<half>
            <<<grid, block, 0, stream>>>(static_cast<const half*>(alpha), static_cast<const half*>(beta), bias, log,
                                         gate, beta_out, B, T, V, as[0], as[1], as[2], bs[0], bs[1], bs[2], stable);
    else
        throw std::invalid_argument("linear_gate_beta dtype must be f32 or f16");
}
} // namespace tyloi::cuda::activation_raw
