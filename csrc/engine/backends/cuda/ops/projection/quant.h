#pragma once

#include "backend.h"

#include <cstdint>
#include <vector>

tyloi::tensor::DenseTensor
nint_matmul_online_f16_cuda(tyloi::tensor::DenseTensor bitstream, tyloi::tensor::DenseTensor row_q_bits,
                            tyloi::tensor::DenseTensor row_q_bit_offsets, tyloi::tensor::DenseTensor subgroup_scale,
                            tyloi::tensor::DenseTensor subgroup_minimum, tyloi::tensor::DenseTensor neuron_scale,
                            tyloi::tensor::DenseTensor neuron_minimum, tyloi::tensor::DenseTensor input,
                            int64_t group_size);

void nint_moe_grouped_matmul_hetero_cuda(tyloi::tensor::DenseTensor weight_ptrs, tyloi::tensor::DenseTensor pool_params,
                                         tyloi::tensor::DenseTensor expert_pool,
                                         tyloi::tensor::DenseTensor expert_local, tyloi::tensor::DenseTensor route_ids,
                                         tyloi::tensor::DenseTensor output, int64_t input_width, bool routed_input);

tyloi::tensor::DenseTensor nepq_hadamard_input_cuda(tyloi::tensor::DenseTensor input, tyloi::tensor::DenseTensor signs,
                                                    int64_t block_size);
// Selected packed rows; descriptors use the common NintRowBatch protocol.
tyloi::tensor::DenseTensor nint_selected_rows_cuda(tyloi::tensor::DenseTensor packed,
                                                   tyloi::tensor::DenseTensor descriptors, int64_t width);
void nint_selected_rows_into_cuda(tyloi::tensor::DenseTensor packed, tyloi::tensor::DenseTensor descriptors,
                                  tyloi::tensor::DenseTensor inverse, tyloi::tensor::DenseTensor output);
std::vector<tyloi::tensor::DenseTensor> nint8_one_quantize_reconstruct_cuda(tyloi::tensor::DenseTensor x);
tyloi::tensor::DenseTensor nint8_zero_mmq_f16_packed_cuda(tyloi::tensor::DenseTensor q,
                                                          tyloi::tensor::DenseTensor scale,
                                                          tyloi::tensor::DenseTensor x, int64_t neuron_len);
tyloi::tensor::DenseTensor nint8_zero_mmq_f32_packed_cuda(tyloi::tensor::DenseTensor q,
                                                          tyloi::tensor::DenseTensor scale,
                                                          tyloi::tensor::DenseTensor x, int64_t neuron_len);
// Packed GEMV accepts contiguous Half/Float activations (and gates). Float
// loads preserve the existing Half rounding inside the quantizer; output is
// always Half, with no intermediate converted activation tensor.
tyloi::tensor::DenseTensor
nint_matmul_ws_cuda(tyloi::tensor::DenseTensor q_packed, tyloi::tensor::DenseTensor row_q_bits,
                    tyloi::tensor::DenseTensor row_q_bit_offsets, tyloi::tensor::DenseTensor sub_scale,
                    tyloi::tensor::DenseTensor sub_min, tyloi::tensor::DenseTensor neuron_scale,
                    tyloi::tensor::DenseTensor neuron_min, tyloi::tensor::DenseTensor x, int64_t gs,
                    tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale);
// Caller proves every row is q8 with a 32-bit-aligned row bit offset.
// Misaligned storage or a non-four-element group uses the generic kernel.
tyloi::tensor::DenseTensor
nint_matmul_q8_ws_cuda(tyloi::tensor::DenseTensor q_packed, tyloi::tensor::DenseTensor row_q_bits,
                       tyloi::tensor::DenseTensor row_q_bit_offsets, tyloi::tensor::DenseTensor sub_scale,
                       tyloi::tensor::DenseTensor sub_min, tyloi::tensor::DenseTensor neuron_scale,
                       tyloi::tensor::DenseTensor neuron_min, tyloi::tensor::DenseTensor x, int64_t gs,
                       tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale);
tyloi::tensor::DenseTensor
nint_matmul_input_mul_ws_cuda(tyloi::tensor::DenseTensor q_packed, tyloi::tensor::DenseTensor row_q_bits,
                              tyloi::tensor::DenseTensor row_q_bit_offsets, tyloi::tensor::DenseTensor sub_scale,
                              tyloi::tensor::DenseTensor sub_min, tyloi::tensor::DenseTensor neuron_scale,
                              tyloi::tensor::DenseTensor neuron_min, tyloi::tensor::DenseTensor x,
                              tyloi::tensor::DenseTensor gate, int64_t activation_mode, int64_t gs,
                              tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale);
// Same all-row q8 proof and storage fallback as nint_matmul_q8_ws_cuda.
tyloi::tensor::DenseTensor
nint_matmul_input_mul_q8_ws_cuda(tyloi::tensor::DenseTensor q_packed, tyloi::tensor::DenseTensor row_q_bits,
                                 tyloi::tensor::DenseTensor row_q_bit_offsets, tyloi::tensor::DenseTensor sub_scale,
                                 tyloi::tensor::DenseTensor sub_min, tyloi::tensor::DenseTensor neuron_scale,
                                 tyloi::tensor::DenseTensor neuron_min, tyloi::tensor::DenseTensor x,
                                 tyloi::tensor::DenseTensor gate, int64_t activation_mode, int64_t gs,
                                 tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale);
tyloi::tensor::DenseTensor nint8_zero_gemv_ws_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor scale,
                                                   tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor qx,
                                                   tyloi::tensor::DenseTensor xscale);
tyloi::tensor::DenseTensor nint8_zero_dequant_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor scale,
                                                   int64_t neuron_len);
tyloi::tensor::DenseTensor nint8_zero_dequant_f32_cuda(tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor scale,
                                                       int64_t neuron_len);
tyloi::tensor::DenseTensor nint_decode_cuda(tyloi::tensor::DenseTensor q_packed, tyloi::tensor::DenseTensor row_q_bits,
                                            tyloi::tensor::DenseTensor row_q_bit_offsets,
                                            tyloi::tensor::DenseTensor sub_scale, tyloi::tensor::DenseTensor sub_min,
                                            tyloi::tensor::DenseTensor neuron_scale,
                                            tyloi::tensor::DenseTensor neuron_min, int64_t neuron_len, int64_t gs);
tyloi::tensor::DenseTensor
nint_decode_f32_cuda(tyloi::tensor::DenseTensor q_packed, tyloi::tensor::DenseTensor row_q_bits,
                     tyloi::tensor::DenseTensor row_q_bit_offsets, tyloi::tensor::DenseTensor sub_scale,
                     tyloi::tensor::DenseTensor sub_min, tyloi::tensor::DenseTensor neuron_scale,
                     tyloi::tensor::DenseTensor neuron_min, int64_t neuron_len, int64_t gs);
tyloi::tensor::DenseTensor nint_cublas_gemm_nt_f32acc_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor w);
tyloi::tensor::DenseTensor mxfp8_dequant_cuda(tyloi::tensor::DenseTensor values, tyloi::tensor::DenseTensor scales);
tyloi::tensor::DenseTensor mxfp8_small_m_cuda(tyloi::tensor::DenseTensor values, tyloi::tensor::DenseTensor scales,
                                              tyloi::tensor::DenseTensor x);
tyloi::tensor::DenseTensor mxfp8_matmul_f16_cuda(tyloi::tensor::DenseTensor values, tyloi::tensor::DenseTensor scales,
                                                 tyloi::tensor::DenseTensor input);
tyloi::tensor::DenseTensor mxfp8_small_m_f32_cuda(tyloi::tensor::DenseTensor values, tyloi::tensor::DenseTensor scales,
                                                  tyloi::tensor::DenseTensor x);
tyloi::tensor::DenseTensor mxfp8_gemm_f32_cuda(tyloi::tensor::DenseTensor values, tyloi::tensor::DenseTensor scales,
                                               tyloi::tensor::DenseTensor x);
tyloi::tensor::DenseTensor mxfp8_groupwise_small_m_cuda(tyloi::tensor::DenseTensor values,
                                                        tyloi::tensor::DenseTensor scales, tyloi::tensor::DenseTensor x,
                                                        int64_t groups);
tyloi::tensor::DenseTensor mxfp8_groupwise_small_m_f32_cuda(tyloi::tensor::DenseTensor values,
                                                            tyloi::tensor::DenseTensor scales,
                                                            tyloi::tensor::DenseTensor x, int64_t groups);
tyloi::tensor::DenseTensor mxfp4_dequant_cuda(tyloi::tensor::DenseTensor values, tyloi::tensor::DenseTensor scales);
tyloi::tensor::DenseTensor mxfp4_matmul_f16_cuda(tyloi::tensor::DenseTensor values, tyloi::tensor::DenseTensor scales,
                                                 tyloi::tensor::DenseTensor input);
tyloi::tensor::DenseTensor nvq_dequant_cuda(tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux,
                                            tyloi::tensor::DenseTensor sub_scale,
                                            tyloi::tensor::DenseTensor neuron_scale,
                                            tyloi::tensor::DenseTensor codebook, int64_t neuron_len, int64_t gs,
                                            int64_t sub_bits, int64_t format, int64_t sign_mode);
tyloi::tensor::DenseTensor nepq_dequant_cuda(tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux,
                                             tyloi::tensor::DenseTensor sub_scale,
                                             tyloi::tensor::DenseTensor neuron_scale,
                                             tyloi::tensor::DenseTensor table_pool, tyloi::tensor::DenseTensor bank_ids,
                                             int64_t neuron_len, int64_t sub_bits, int64_t format);
tyloi::tensor::DenseTensor nepq_sparse_residual_dequant_cuda(tyloi::tensor::DenseTensor dictionary,
                                                             tyloi::tensor::DenseTensor first,
                                                             tyloi::tensor::DenseTensor second, int64_t position_bits,
                                                             int64_t block_vectors, tyloi::tensor::DenseTensor weight);
tyloi::tensor::DenseTensor nvq_gemm_f16_cuda(tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux,
                                             tyloi::tensor::DenseTensor sub_scale,
                                             tyloi::tensor::DenseTensor neuron_scale,
                                             tyloi::tensor::DenseTensor codebook, tyloi::tensor::DenseTensor x,
                                             int64_t neuron_len, int64_t gs, int64_t sub_bits, int64_t format,
                                             int64_t sign_mode);
tyloi::tensor::DenseTensor nvq_gemv_ws_cuda(tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux,
                                            tyloi::tensor::DenseTensor sub_scale,
                                            tyloi::tensor::DenseTensor neuron_scale,
                                            tyloi::tensor::DenseTensor codebook, tyloi::tensor::DenseTensor x,
                                            int64_t neuron_len, int64_t gs, int64_t sub_bits, int64_t format,
                                            int64_t sign_mode, tyloi::tensor::DenseTensor qx,
                                            tyloi::tensor::DenseTensor xscale);
tyloi::tensor::DenseTensor nvq_gemv_qx_ws_cuda(tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux,
                                               tyloi::tensor::DenseTensor sub_scale,
                                               tyloi::tensor::DenseTensor neuron_scale,
                                               tyloi::tensor::DenseTensor codebook, int64_t neuron_len, int64_t gs,
                                               int64_t sub_bits, int64_t format, int64_t sign_mode,
                                               tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale);
tyloi::tensor::DenseTensor
nvq_gemv_qx_residual_ws_cuda(tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux,
                             tyloi::tensor::DenseTensor sub_scale, tyloi::tensor::DenseTensor neuron_scale,
                             tyloi::tensor::DenseTensor codebook, int64_t neuron_len, int64_t gs, int64_t sub_bits,
                             int64_t format, int64_t sign_mode, tyloi::tensor::DenseTensor qx,
                             tyloi::tensor::DenseTensor xscale, tyloi::tensor::DenseTensor residual);
tyloi::tensor::DenseTensor
nvq_gemv_multi2_ws_cuda(tyloi::tensor::DenseTensor first_indices, tyloi::tensor::DenseTensor first_aux,
                        tyloi::tensor::DenseTensor first_sub_scale, tyloi::tensor::DenseTensor first_neuron_scale,
                        tyloi::tensor::DenseTensor first_codebook, tyloi::tensor::DenseTensor second_indices,
                        tyloi::tensor::DenseTensor second_aux, tyloi::tensor::DenseTensor second_sub_scale,
                        tyloi::tensor::DenseTensor second_neuron_scale, tyloi::tensor::DenseTensor second_codebook,
                        tyloi::tensor::DenseTensor x, int64_t neuron_len, int64_t gs, int64_t first_sub_bits,
                        int64_t first_format, int64_t first_sign_mode, int64_t second_sub_bits, int64_t second_format,
                        int64_t second_sign_mode, tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale);
tyloi::tensor::DenseTensor
nvq_gemv_swiglu_ws_cuda(tyloi::tensor::DenseTensor gate_indices, tyloi::tensor::DenseTensor gate_aux,
                        tyloi::tensor::DenseTensor gate_sub_scale, tyloi::tensor::DenseTensor gate_neuron_scale,
                        tyloi::tensor::DenseTensor gate_codebook, tyloi::tensor::DenseTensor up_indices,
                        tyloi::tensor::DenseTensor up_aux, tyloi::tensor::DenseTensor up_sub_scale,
                        tyloi::tensor::DenseTensor up_neuron_scale, tyloi::tensor::DenseTensor up_codebook,
                        tyloi::tensor::DenseTensor x, int64_t neuron_len, int64_t gs, int64_t gate_sub_bits,
                        int64_t gate_format, int64_t gate_sign_mode, int64_t up_sub_bits, int64_t up_format,
                        int64_t up_sign_mode, tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale);
void nvq_ffn_swiglu_quant_ws_cuda(tyloi::tensor::DenseTensor gate_indices, tyloi::tensor::DenseTensor gate_aux,
                                  tyloi::tensor::DenseTensor gate_sub_scale,
                                  tyloi::tensor::DenseTensor gate_neuron_scale,
                                  tyloi::tensor::DenseTensor gate_codebook, tyloi::tensor::DenseTensor up_indices,
                                  tyloi::tensor::DenseTensor up_aux, tyloi::tensor::DenseTensor up_sub_scale,
                                  tyloi::tensor::DenseTensor up_neuron_scale, tyloi::tensor::DenseTensor up_codebook,
                                  tyloi::tensor::DenseTensor x, int64_t neuron_len, int64_t gs, int64_t gate_sub_bits,
                                  int64_t gate_format, int64_t gate_sign_mode, int64_t up_sub_bits, int64_t up_format,
                                  int64_t up_sign_mode, int64_t down_gs, tyloi::tensor::DenseTensor input_qx,
                                  tyloi::tensor::DenseTensor input_xscale, tyloi::tensor::DenseTensor output_qx,
                                  tyloi::tensor::DenseTensor output_xscale, tyloi::tensor::DenseTensor swiglu_scratch);
tyloi::tensor::DenseTensor nvq_gemv_gate_ws_cuda(tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux,
                                                 tyloi::tensor::DenseTensor sub_scale,
                                                 tyloi::tensor::DenseTensor neuron_scale,
                                                 tyloi::tensor::DenseTensor codebook, tyloi::tensor::DenseTensor x,
                                                 tyloi::tensor::DenseTensor gate, int64_t neuron_len, int64_t gs,
                                                 int64_t sub_bits, int64_t format, int64_t sign_mode, int64_t mode,
                                                 tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale);
tyloi::tensor::DenseTensor nvq_mmq_ws_cuda(tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux,
                                           tyloi::tensor::DenseTensor sub_scale,
                                           tyloi::tensor::DenseTensor neuron_scale, tyloi::tensor::DenseTensor codebook,
                                           tyloi::tensor::DenseTensor x, int64_t neuron_len, int64_t gs,
                                           int64_t sub_bits, int64_t format, int64_t sign_mode,
                                           tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale);
tyloi::tensor::DenseTensor nvq_mmq_gate_ws_cuda(tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux,
                                                tyloi::tensor::DenseTensor sub_scale,
                                                tyloi::tensor::DenseTensor neuron_scale,
                                                tyloi::tensor::DenseTensor codebook, tyloi::tensor::DenseTensor x,
                                                tyloi::tensor::DenseTensor gate, int64_t neuron_len, int64_t gs,
                                                int64_t sub_bits, int64_t format, int64_t sign_mode, int64_t mode,
                                                tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale);

namespace tyloi::cuda {
class Collectives;
tensor::Tensor fp32_group(Collectives& collectives, int primary, std::span<const tensor::Tensor> weights);
} // namespace tyloi::cuda
