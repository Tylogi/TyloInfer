#pragma once
#include <cuda_runtime_api.h>
#include "plugins/qwen4.h"
namespace tyloi::optimizations::qwen4 {
bool tq_gdn_decode_available();
bool tq_gdn_decode_cuda(const TyloInferQwen4GdnDecodeV1&, cudaStream_t);
} // namespace tyloi::optimizations::qwen4
