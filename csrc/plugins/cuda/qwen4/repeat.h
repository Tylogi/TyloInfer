#pragma once

#include <cuda_runtime_api.h>
#include <cstdint>

namespace tyloi::optimizations::qwen4 {

void repeat_hidden_cuda(const void* input, void* output, std::int64_t count, std::int64_t width, std::int64_t streams,
                        bool half_input, cudaStream_t stream);

} // namespace tyloi::optimizations::qwen4
