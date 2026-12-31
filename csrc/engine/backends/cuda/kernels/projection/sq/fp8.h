#pragma once

#include <cstdint>

#include "backend.h"

// The CPU loader validates the self-describing wire payload and expands the
// compact three-bit q descriptor into row_q/row_symbol_byte_offsets.  CUDA
// never reads metadata back from the device and never keeps a full decoded
// weight resident.
tyloi::tensor::DenseTensor mxfp8_sq_dequant_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                                 tyloi::tensor::DenseTensor row_symbol_byte_offsets,
                                                 std::int64_t outputs, std::int64_t width, std::int64_t block_rows,
                                                 std::int64_t block_columns, std::int64_t scale_rows,
                                                 std::int64_t scale_columns, std::int64_t palettes_offset,
                                                 std::int64_t symbols_offset, std::int64_t scales_offset, bool fp32);

tyloi::tensor::DenseTensor fp8_128_sq_dequant_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                                   tyloi::tensor::DenseTensor row_symbol_byte_offsets,
                                                   std::int64_t outputs, std::int64_t width, std::int64_t scale_kind,
                                                   std::int64_t palettes_offset, std::int64_t symbols_offset,
                                                   std::int64_t scales_offset, bool fp32);

tyloi::tensor::DenseTensor mxfp8_sq_matmul_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                                tyloi::tensor::DenseTensor row_symbol_byte_offsets,
                                                tyloi::tensor::DenseTensor input, std::int64_t outputs,
                                                std::int64_t width, std::int64_t block_rows, std::int64_t block_columns,
                                                std::int64_t scale_rows, std::int64_t scale_columns,
                                                std::int64_t palettes_offset, std::int64_t symbols_offset,
                                                std::int64_t scales_offset);

tyloi::tensor::DenseTensor fp8_128_sq_matmul_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                                  tyloi::tensor::DenseTensor row_symbol_byte_offsets,
                                                  tyloi::tensor::DenseTensor input, std::int64_t outputs,
                                                  std::int64_t width, std::int64_t scale_kind,
                                                  std::int64_t palettes_offset, std::int64_t symbols_offset,
                                                  std::int64_t scales_offset);

tyloi::tensor::DenseTensor
mxfp8_sq_backward_input_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                             tyloi::tensor::DenseTensor row_symbol_byte_offsets,
                             tyloi::tensor::DenseTensor output_gradient, std::int64_t outputs, std::int64_t width,
                             std::int64_t block_rows, std::int64_t block_columns, std::int64_t scale_rows,
                             std::int64_t scale_columns, std::int64_t palettes_offset, std::int64_t symbols_offset,
                             std::int64_t scales_offset);

tyloi::tensor::DenseTensor fp8_128_sq_backward_input_cuda(tyloi::tensor::DenseTensor blob,
                                                          tyloi::tensor::DenseTensor row_q,
                                                          tyloi::tensor::DenseTensor row_symbol_byte_offsets,
                                                          tyloi::tensor::DenseTensor output_gradient,
                                                          std::int64_t outputs, std::int64_t width,
                                                          std::int64_t scale_kind, std::int64_t palettes_offset,
                                                          std::int64_t symbols_offset, std::int64_t scales_offset);

void mxfp8_sq_moe_matmul_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                              tyloi::tensor::DenseTensor row_symbol_byte_offsets, tyloi::tensor::DenseTensor input,
                              tyloi::tensor::DenseTensor expert_ids, tyloi::tensor::DenseTensor expert_local,
                              std::int64_t n_experts, std::int64_t local_experts, std::int64_t out_per_expert,
                              std::int64_t width, std::int64_t block_rows, std::int64_t block_columns,
                              std::int64_t scale_rows, std::int64_t scale_columns, std::int64_t palettes_offset,
                              std::int64_t symbols_offset, std::int64_t scales_offset,
                              tyloi::tensor::DenseTensor output);

void fp8_128_sq_moe_matmul_cuda(tyloi::tensor::DenseTensor blob, tyloi::tensor::DenseTensor row_q,
                                tyloi::tensor::DenseTensor row_symbol_byte_offsets, tyloi::tensor::DenseTensor input,
                                tyloi::tensor::DenseTensor expert_ids, tyloi::tensor::DenseTensor expert_local,
                                std::int64_t n_experts, std::int64_t local_experts, std::int64_t out_per_expert,
                                std::int64_t width, std::int64_t scale_kind, std::int64_t palettes_offset,
                                std::int64_t symbols_offset, std::int64_t scales_offset,
                                tyloi::tensor::DenseTensor output);
