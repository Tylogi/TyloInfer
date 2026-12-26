#pragma once
#include "engine/weights/encoding/gguf_quant.h"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace tyloi::cuda::gguf {
struct DenseProjection;
void project_q8_split_group(const DenseProjection* projections, std::size_t count, std::int64_t columns,
                            const void* input, std::int64_t tokens, bool half_output, cudaStream_t stream);
// Native Q8_1 activations, canonical weights, and no persistent workspace.
// Unsupported formats/windows retain the ordinary projection dispatcher.
bool project_dense_window_q8(ggml_type type, const void* packed, std::uint64_t stride, std::int64_t rows,
                             std::int64_t columns, const void* input, std::int64_t tokens, void* output,
                             bool half_output, cudaStream_t stream);
// Canonical Q4/Q5/Q6/IQ4 windows share the split activation packet at M=5..8.
// Eligibility follows actual block geometry/alignment, independently of GPU.
bool supports_dense_split_window_q8(ggml_type, const void*, std::uint64_t, std::int64_t, std::int64_t,
                                    std::int64_t) noexcept;
bool project_dense_split_window_q8(ggml_type, const void*, std::uint64_t, std::int64_t, std::int64_t, const void*,
                                   std::int64_t, void*, bool, cudaStream_t);

} // namespace tyloi::cuda::gguf
