#pragma once
#include <cuda_runtime_api.h>
#include <cstdint>
namespace tyloi::optimizations::qwen4 {
bool tq_wide_available();
bool tq_wide_cuda(const void* host_views, int count, const float* input, std::uint32_t* scratch, float* output,
                  cudaStream_t stream);
bool tq_decode_f32_available();
bool tq_decode_f32_cuda(const std::uint32_t* words, const std::uint64_t* descriptors, const void* scales,
                        const float* bias, int rows, int columns, const float* input, std::uint32_t* scratch,
                        float* output, cudaStream_t stream);
} // namespace tyloi::optimizations::qwen4
