#pragma once
#include "engine/tensor/encoding/ggml/include/ggml.h"
#include "plugins/cuda/route_group.h"
#include <cuda_runtime_api.h>
#include <cstdint>

namespace tyloi::optimizations::qwen4 {
bool gate_up_cuda(ggml_type type, const std::uint64_t* gate, const std::uint64_t* up, std::uint64_t gate_stride,
                  std::uint64_t up_stride, int experts, int rows, int columns, const std::int64_t* ids,
                  const cuda::RouteGroup* groups, int tokens, int routes, const void* input, float* gate_output,
                  float* up_output, void* hidden, cudaStream_t stream);
}
