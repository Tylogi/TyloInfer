#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
namespace tyloi::optimizations::qwen4 {
bool tq_fixed_available();
bool tq_fixed_cuda(const void* gate, const void* up, const void* down, const void* ids, int id_bytes, const void* input,
                   const float* weights, void* hidden, void* output, int experts, float limit, cudaStream_t stream);
} // namespace tyloi::optimizations::qwen4
