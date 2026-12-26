#pragma once

#include <cuda_runtime.h>
#include <cmath>

namespace tyloi::cuda {

__device__ inline float situ_product(float gate, float up, float beta, float inverse_beta, float linear_beta,
                                     float inverse_linear_beta) {
    const float gated = beta * tanhf(gate * inverse_beta) / (1.f + expf(-gate));
    const float linear = linear_beta > 0 ? linear_beta * tanhf(up * inverse_linear_beta) : up;
    return gated * linear;
}

} // namespace tyloi::cuda
