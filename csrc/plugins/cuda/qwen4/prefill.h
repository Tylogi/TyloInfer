#pragma once
#include <cuda_runtime.h>
#include <cstdint>

namespace tyloi::optimizations::qwen4 {
bool tq_prefill_f32_available();
bool tq_prefill_f32_cuda(const void* decoded_half, const float* input, float* partial, float* output, int rows,
                         int columns, int tokens, int output_stride, cudaStream_t stream);
} // namespace tyloi::optimizations::qwen4
