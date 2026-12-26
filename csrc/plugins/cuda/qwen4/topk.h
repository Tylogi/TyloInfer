#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
namespace tyloi::optimizations::qwen4 {
bool topk256_available();
bool topk256_wide_available();
bool topk256_rows_available();
bool topk256_rows_cuda(const void* logits, bool half_input, int32_t* ids, float* weights, int rows, float scale,
                       cudaStream_t stream);
bool topk256_wide_cuda(const void* logits, bool half_input, int64_t* ids, float* weights, float scale,
                       cudaStream_t stream);
bool topk256_cuda(const void* logits, bool half_input, int32_t* ids, float* weights, float scale, cudaStream_t stream);
} // namespace tyloi::optimizations::qwen4
