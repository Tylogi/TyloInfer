#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
namespace tyloi::optimizations::qwen4 {
bool mmq_scaled_available();
bool mmq_scaled_cuda(const float*, void*, std::int32_t*, int, std::int64_t, std::int64_t, cudaStream_t);
} // namespace tyloi::optimizations::qwen4
