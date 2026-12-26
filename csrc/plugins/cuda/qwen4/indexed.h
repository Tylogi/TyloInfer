#pragma once
#include <cuda_runtime.h>
#include <cstdint>
namespace tyloi::optimizations::qwen4 {
bool tq_indexed_short_available();
bool tq_indexed_short_cuda(const void* host_jobs, const void* device_jobs, std::uint32_t job_size, const void* input,
                           void* output, int count, int rows, int tile, bool pair, float limit, cudaStream_t stream);
bool tq_indexed_down_available();
bool tq_indexed_down_cuda(const void* host_jobs, const void* device_jobs, std::uint32_t job_size, const void* input,
                          void* output, int count, int rows, cudaStream_t stream);
} // namespace tyloi::optimizations::qwen4
