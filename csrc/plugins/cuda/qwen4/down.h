#pragma once
#include "engine/tensor/encoding/ggml/include/ggml.h"
#include "plugins/cuda/route_group.h"
#include <cuda_runtime_api.h>
#include <cstdint>

namespace tyloi::optimizations::qwen4 {
bool down_cuda(ggml_type type, const std::uint64_t* addresses, std::uint64_t stride, int experts, int rows, int columns,
               const std::int64_t* ids, const cuda::RouteGroup* groups, int tokens, int routes, const void* input,
               float* output, bool preserve_missing, cudaStream_t stream);
}
