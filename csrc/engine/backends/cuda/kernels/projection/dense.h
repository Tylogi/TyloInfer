#pragma once
#include "backend.h"
#include <span>
#include <vector>

#include "engine/tensor/encoding/quant/nint_tensor.h"
::tyloi::DenseTensor try_dense_f32_projection_cuda(const ::tyloi::DenseTensor& input,
                                                   const ::tyloi::DenseTensor& weight);
::tyloi::DenseTensor try_dense_bf16_projection_cuda(const ::tyloi::DenseTensor& input,
                                                    const ::tyloi::DenseTensor& weight);
bool try_dense_bf16_projection_group_cuda(const ::tyloi::DenseTensor& input, std::span<const ::tyloi::Tensor> weights,
                                          std::span<::tyloi::DenseTensor> outputs);
// Indexed expert images use the same floating representation as a dense matrix.
// A missing address or invalid expert ID produces a zero output slot.
::tyloi::DenseTensor dense_indexed_projection_cuda(const ::tyloi::DenseTensor& input,
                                                   const ::tyloi::DenseTensor& addresses,
                                                   const ::tyloi::DenseTensor& ids, const ::tyloi::DenseTensor& groups,
                                                   ::tyloi::ScalarType weight_type, std::int64_t outputs);
int nint_float_projection_resident_blocks(int device);

// Pack the F32 [column, stream] buffer as [column/4, stream, item].
::tyloi::DenseTensor prepare_gr_dense_vector_right(const ::tyloi::DenseTensor& right);
::tyloi::DenseTensor try_gr_bf16_prefill_projection_cuda(const ::tyloi::DenseTensor& input,
                                                         const ::tyloi::DenseTensor& weight);
std::vector<::tyloi::DenseTensor> try_gr_bf16_down_injection_cuda(const ::tyloi::DenseTensor& input,
                                                                  const ::tyloi::DenseTensor& weight,
                                                                  const ::tyloi::DenseTensor& injection,
                                                                  int64_t streams);
::tyloi::DenseTensor try_gr_bf16_down_cuda(const ::tyloi::DenseTensor& input, const ::tyloi::DenseTensor& weight,
                                           int64_t streams);
::tyloi::DenseTensor try_gr_bf16_injection_cuda(const ::tyloi::DenseTensor& input, const ::tyloi::DenseTensor& weight,
                                                int64_t streams);
::tyloi::DenseTensor try_gr_bf16_up_mix_cuda(const ::tyloi::DenseTensor& input, const ::tyloi::DenseTensor& normalized,
                                             const ::tyloi::DenseTensor& weight, int64_t streams);

// Direct packed affine projection, converting each activation to FP32 at load.
// No activation quantization, half output, or dense weight expansion.
::tyloi::DenseTensor nint_float_projection_cuda(const tyloi::NintTensor&, const ::tyloi::DenseTensor&,
                                                bool parallel_groups = true, bool native_input = true,
                                                bool fixed_groups = true);
::tyloi::DenseTensor nint_float_projection_activation_cuda(const tyloi::NintTensor&, const ::tyloi::DenseTensor&,
                                                           int64_t streams, bool injection, bool parallel_groups = true,
                                                           bool native_input = true, bool fixed_groups = true);
::tyloi::DenseTensor nint_float_projection_mix_cuda(const tyloi::NintTensor&, const ::tyloi::DenseTensor&,
                                                    const ::tyloi::DenseTensor& normalized, int64_t streams,
                                                    bool native_input = true, bool fixed_groups = true,
                                                    bool compact = false);
