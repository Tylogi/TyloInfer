#pragma once

// Preserve the 128-column GDN RMS tree, FP64 epsilon addition, and FP32
// sigmoid/multiply boundaries while also publishing the projection packet.
__global__ void gdn_prefill_input_kernel(const float* attended, const float* gate, const float* weight, int64_t tokens,
                                         int64_t gate_stride, double eps, bool silu, float* normalized, half* packed,
                                         int32_t* exponents) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    const int64_t token = blockIdx.x;
    __shared__ float values[4096], maxima[8];
    __shared__ int exponent;
    float maximum = 0;
    for (int head = warp; head < 32; head += 8) {
        float x[4], sums[4];
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            x[j] = attended[(int64_t(head) * tokens + token) * 128 + lane + j * 32];
            sums[j] = __fadd_rn(0.f, __fmul_rn(x[j], x[j]));
        }
        float sum = __fadd_rn(__fadd_rn(sums[0], sums[2]), __fadd_rn(sums[1], sums[3]));
#pragma unroll
        for (int stride = 16; stride; stride /= 2) {
            const float other = __shfl_down_sync(0xffffffffu, sum, stride);
            if (lane < stride)
                sum = __fadd_rn(sum, other);
        }
        sum = __shfl_sync(0xffffffffu, sum, 0);
        const float mean = __fdiv_rn(sum, 128.f);
        const float variance = static_cast<float>(static_cast<double>(mean) + eps);
        const float inverse = __fdiv_rn(1.f, __fsqrt_rn(variance));
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int column = head * 128 + lane + j * 32;
            const float z = gate[token * gate_stride + column];
            const float sigmoid = __fdiv_rn(1.f, __fadd_rn(1.f, ::expf(-z)));
            const float activation = silu ? __fmul_rn(z, sigmoid) : sigmoid;
            const float scaled = __fmul_rn(__fmul_rn(x[j], inverse), weight[lane + j * 32]);
            const float value = __fmul_rn(scaled, activation);
            normalized[token * 4096 + column] = value;
            values[column] = value;
            maximum = fmaxf(maximum, fabsf(value));
        }
    }
    for (int stride = 16; stride; stride /= 2)
        maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, stride));
    if (!lane)
        maxima[warp] = maximum;
    __syncthreads();
    if (!warp) {
        maximum = lane < 8 ? maxima[lane] : 0.f;
        for (int stride = 16; stride; stride /= 2)
            maximum = fmaxf(maximum, __shfl_down_sync(0xffffffffu, maximum, stride));
        if (!lane) {
            exponent = prefill_unit_exponent(maximum, 4096);
            exponents[token] = exponent;
        }
    }
    __syncthreads();
    for (int column = threadIdx.x; column < 4096; column += 256)
        packed[token * 4096 + column] = __float2half_rn(prefill_ldexp(values[column], -exponent));
}
