#pragma once
#include "engine/tensor/encoding/ggml/include/ggml.h"
#include "engine/tensor/encoding/ggml/quant.h"
#include <cuda_runtime_api.h>
#include <cstdint>

namespace tyloi::cuda::gguf {
bool supports_m1_residual(ggml_type type) noexcept;
// FP16 projection rounding precedes FP16 residual addition, matching the
// independent projection and acc operators. Weights retain their GGUF layout.
void matvec_m1_residual(ggml_type type, const void* packed, std::uint64_t row_bytes, std::int64_t rows,
                        std::int64_t columns, const void* input, bool aligned_input, const void* residual, void* output,
                        cudaStream_t stream);

// GR residual update, exact grouped RMS, and the native Q8_1 activation.
// Each hidden group contains complete Q8 blocks. F32 updated storage must
// be distinct from residual; null branch/injection leaves residual unchanged.
void prepare_residual_input(const float* residual, const void* branch, bool half_branch, const void* injection,
                            bool half_injection, const float* norm, std::int64_t tokens, std::int64_t hidden,
                            std::int64_t streams, float eps, float* updated, float* normalized, void* native_q8,
                            cudaStream_t);

// F32 GR bottleneck SiLU + native Q8_1 packing and injection gate. The
// activation rounding and Q8 packet match the separate operations exactly.
void prepare_residual_activation(const float* down, const float* injection, std::int64_t tokens, std::int64_t columns,
                                 std::int64_t streams, void* packed, float* injection_output, cudaStream_t stream);
bool residual_mix_supported(ggml_type type) noexcept;
// Original compressed weights and native Q8_1 activations. FP32 projection,
// sigmoid, product rounding and stream reduction match separate operations.
void residual_mix(ggml_type type, const void* packed, std::uint64_t stride, std::int64_t rows, std::int64_t columns,
                  const void* input, std::int64_t tokens, const float* normalized, std::int64_t streams, float* output,
                  cudaStream_t stream);

// Packed rows retain the standard Gyro encoding and a per-neuron type.
// All pointers and the launch geometry are stable during graph replay.
void add_row_residual(const void* packed, const std::uint64_t* offsets, const std::int32_t* types,
                      std::int64_t first_row, std::int64_t rows, std::int64_t first_column, std::int64_t columns,
                      const float* input, float* output, std::int64_t tokens, const std::int64_t* expert_ids,
                      std::int64_t routes, std::int64_t experts, bool routed_input, cudaStream_t stream);
void add_residual_embedding(const void* packed, const std::uint64_t* offsets, const std::int32_t* types,
                            std::int64_t first_row, std::int64_t rows, std::int64_t first_column, std::int64_t columns,
                            const std::int64_t* ids, float* output, std::int64_t count, cudaStream_t stream);
} // namespace tyloi::cuda::gguf
