#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace tyloi::optimizations::qwen4 {
void router_projection_cuda(const void* input, bool half_input, void* prepared_input, const float* weight,
                            float* output, int tokens, std::int64_t experts, std::int64_t width, cudaStream_t stream);
}
