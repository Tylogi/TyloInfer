#pragma once
#include "../numeric_type.h"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace tyloi::cuda::embedding_raw {
/** Look up dense rows using the original aligned-vector or scalar launch. */
void dense(const void*, const int64_t*, void*, int tokens, int width, int vocabulary, NumericType, cudaStream_t);
} // namespace tyloi::cuda::embedding_raw
