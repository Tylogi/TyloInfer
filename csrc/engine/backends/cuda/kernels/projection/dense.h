#pragma once
#include "backend.h"
#include <span>
#include <vector>

#include "engine/tensor/encoding/quant/nint_tensor.h"
tyloi::tensor::DenseTensor try_dense_f32_projection_cuda(const tyloi::tensor::DenseTensor& input,
                                                         const tyloi::tensor::DenseTensor& weight);
tyloi::tensor::DenseTensor try_dense_bf16_projection_cuda(const tyloi::tensor::DenseTensor& input,
                                                          const tyloi::tensor::DenseTensor& weight);
bool try_dense_bf16_projection_group_cuda(const tyloi::tensor::DenseTensor& input,
                                          std::span<const tyloi::tensor::Tensor> weights,
                                          std::span<tyloi::tensor::DenseTensor> outputs);
// Indexed expert images use the same floating representation as a dense matrix.
// A missing address or invalid expert ID produces a zero output slot.
tyloi::tensor::DenseTensor dense_indexed_projection_cuda(const tyloi::tensor::DenseTensor& input,
                                                         const tyloi::tensor::DenseTensor& addresses,
                                                         const tyloi::tensor::DenseTensor& ids,
                                                         const tyloi::tensor::DenseTensor& groups,
                                                         tyloi::tensor::ScalarType weight_type, std::int64_t outputs);
int nint_float_projection_resident_blocks(int device);

// Pack the F32 [column, stream] buffer as [column/4, stream, item].
tyloi::tensor::DenseTensor prepare_gr_dense_vector_right(const tyloi::tensor::DenseTensor& right);
tyloi::tensor::DenseTensor try_gr_bf16_prefill_projection_cuda(const tyloi::tensor::DenseTensor& input,
                                                               const tyloi::tensor::DenseTensor& weight);
std::vector<tyloi::tensor::DenseTensor> try_gr_bf16_down_injection_cuda(const tyloi::tensor::DenseTensor& input,
                                                                        const tyloi::tensor::DenseTensor& weight,
                                                                        const tyloi::tensor::DenseTensor& injection,
                                                                        int64_t streams);
tyloi::tensor::DenseTensor try_gr_bf16_down_cuda(const tyloi::tensor::DenseTensor& input,
                                                 const tyloi::tensor::DenseTensor& weight, int64_t streams);
tyloi::tensor::DenseTensor try_gr_bf16_injection_cuda(const tyloi::tensor::DenseTensor& input,
                                                      const tyloi::tensor::DenseTensor& weight, int64_t streams);
tyloi::tensor::DenseTensor try_gr_bf16_up_mix_cuda(const tyloi::tensor::DenseTensor& input,
                                                   const tyloi::tensor::DenseTensor& normalized,
                                                   const tyloi::tensor::DenseTensor& weight, int64_t streams);

// Direct packed affine projection, converting each activation to FP32 at load.
// No activation quantization, half output, or dense weight expansion.
tyloi::tensor::DenseTensor nint_float_projection_cuda(const tyloi::encoding::NintTensor&,
                                                      const tyloi::tensor::DenseTensor&, bool parallel_groups = true,
                                                      bool native_input = true, bool fixed_groups = true);
tyloi::tensor::DenseTensor nint_float_projection_activation_cuda(const tyloi::encoding::NintTensor&,
                                                                 const tyloi::tensor::DenseTensor&, int64_t streams,
                                                                 bool injection, bool parallel_groups = true,
                                                                 bool native_input = true, bool fixed_groups = true);
tyloi::tensor::DenseTensor nint_float_projection_mix_cuda(const tyloi::encoding::NintTensor&,
                                                          const tyloi::tensor::DenseTensor&,
                                                          const tyloi::tensor::DenseTensor& normalized, int64_t streams,
                                                          bool native_input = true, bool fixed_groups = true,
                                                          bool compact = false);
