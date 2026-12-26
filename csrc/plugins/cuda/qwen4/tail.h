#pragma once
#include <cuda_runtime_api.h>
namespace tyloi::optimizations::qwen4 {
bool tq_shared_gate_available();
bool tq_gr_up_available();
bool tq_gr_down_available();
bool tq_gr_down_cuda(const float*, const void*, const void*, float*, float*, cudaStream_t);
bool tq_shared_gate_cuda(const void* input, const void* weight, const void* expert, void* output, cudaStream_t stream);
bool tq_gr_up_cuda(const float* input, const float* normalized, const void* weight, float* output, cudaStream_t stream);
} // namespace tyloi::optimizations::qwen4
