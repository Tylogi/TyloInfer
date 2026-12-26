#pragma once

// Four independent 2048-column RMS groups retain the ordinary 256-thread
// reduction order. Their normalized FP32 values also feed the shared FP16 packet.
template <bool Post>
__global__ __launch_bounds__(1024) void hc_prefill_input_kernel(const float* input, const float* branch,
                                                                const float* injection, const float* weight, float eps,
                                                                float* updated, float* normalized, half* packed,
                                                                int32_t* exponents) {
    const int group = threadIdx.x / 256, lane = threadIdx.x % 256;
    const int64_t token = blockIdx.x, base = token * 8192 + group * 2048;
    float values[8], squared = 0;
    const float gate = Post ? injection[token * 4 + group] : 0.f;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = lane + j * 256;
        float value = input[base + c];
        if constexpr (Post) {
            value = __fadd_rn(value, __fmul_rn(branch[token * 2048 + c], gate));
            updated[base + c] = value;
        }
        values[j] = value;
        squared = __fadd_rn(squared, __fmul_rn(value, value));
    }
    __shared__ float partial[1024];
    partial[threadIdx.x] = squared;
    __syncthreads();
    for (int stride = 128; stride >= 64; stride /= 2) {
        if (lane < stride)
            partial[threadIdx.x] = __fadd_rn(partial[threadIdx.x], partial[threadIdx.x + stride]);
        __syncthreads();
    }
    if (lane < 32) {
        float sum = __fadd_rn(partial[threadIdx.x], partial[threadIdx.x + 32]);
        for (int stride = 16; stride; stride /= 2)
            sum = __fadd_rn(sum, __shfl_down_sync(0xffffffffu, sum, stride));
        if (!lane)
            partial[group * 256] = sum;
    }
    __syncthreads();
    const float inverse = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(partial[group * 256], 2048.f), eps)));
    float maximum = 0;
#pragma unroll
    for (int j = 0; j < 8; ++j) {
        const int c = lane + j * 256;
        values[j] = __fmul_rn(__fmul_rn(values[j], inverse), __fadd_rn(weight[group * 2048 + c], 1.f));
        normalized[base + c] = values[j];
        maximum = fmaxf(maximum, fabsf(values[j]));
    }
    __shared__ float maxima[32];
    __shared__ int exponent;
    for (int stride = 16; stride; stride /= 2)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, stride));
    if (threadIdx.x % 32 == 0)
        maxima[threadIdx.x / 32] = maximum;
    __syncthreads();
    if (threadIdx.x < 32) {
        maximum = maxima[threadIdx.x];
        for (int stride = 16; stride; stride /= 2)
            maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, stride));
        if (!threadIdx.x) {
            exponent = prefill_unit_exponent(maximum, 8192);
            exponents[token] = exponent;
        }
    }
    __syncthreads();
#pragma unroll
    for (int j = 0; j < 8; ++j)
        packed[base + lane + j * 256] = __float2half_rn(prefill_ldexp(values[j], -exponent));
}
