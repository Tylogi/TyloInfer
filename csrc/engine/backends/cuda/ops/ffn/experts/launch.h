#pragma once

#include "backend.h"

#include <cstdint>
#include <vector>

std::vector<tyloi::tensor::DenseTensor> moe_topk_cuda(tyloi::tensor::DenseTensor logits, int64_t top_k,
                                                      bool use_sigmoid, bool use_sqrt_softplus, bool normalize,
                                                      bool delayed_softmax,
                                                      MfqOptional<tyloi::tensor::DenseTensor> bias, double norm_floor,
                                                      double scale);
tyloi::tensor::DenseTensor moe_sqrtsoftplus_weights_cuda(tyloi::tensor::DenseTensor logits,
                                                         tyloi::tensor::DenseTensor ids, double norm_floor,
                                                         double scale);
std::vector<tyloi::tensor::DenseTensor> moe_build_expert_map_cuda(tyloi::tensor::DenseTensor ids, int64_t n_experts,
                                                                  int64_t tile_m);
std::vector<tyloi::tensor::DenseTensor> moe_build_expert_maps_cuda(tyloi::tensor::DenseTensor ids, int64_t n_experts,
                                                                   int64_t tile_m, int64_t secondary_tile_m,
                                                                   int64_t tertiary_tile_m);
void moe_quantize_shared_input_cuda(tyloi::tensor::DenseTensor input, tyloi::tensor::DenseTensor descriptors,
                                    int64_t total_groups);
void moe_quantize_shared_nint_rows_cuda(tyloi::tensor::DenseTensor input, tyloi::tensor::DenseTensor descriptors,
                                        int64_t total_groups, bool quantize, tyloi::tensor::DenseTensor offsets,
                                        tyloi::tensor::DenseTensor scales, tyloi::tensor::DenseTensor minima,
                                        tyloi::tensor::DenseTensor row_metadata,
                                        tyloi::tensor::DenseTensor expert_local, tyloi::tensor::DenseTensor ids,
                                        int64_t output_rows, int64_t local_experts);
tyloi::tensor::DenseTensor mfe_nint_matmul_ws_cuda(
    tyloi::tensor::DenseTensor q_packed, tyloi::tensor::DenseTensor row_q_bits,
    tyloi::tensor::DenseTensor row_q_bit_offsets, tyloi::tensor::DenseTensor sub_scale,
    tyloi::tensor::DenseTensor sub_min, tyloi::tensor::DenseTensor neuron_scale, tyloi::tensor::DenseTensor neuron_min,
    tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor ids, tyloi::tensor::DenseTensor expert_local,
    int64_t n_experts, int64_t n_local_experts, int64_t out_per_expert, int64_t gs, int64_t epilogue_mode,
    bool route_map_ready, bool input_quantized, tyloi::tensor::DenseTensor out, tyloi::tensor::DenseTensor qx,
    tyloi::tensor::DenseTensor xscale, tyloi::tensor::DenseTensor ids_dst, tyloi::tensor::DenseTensor expert_bounds,
    tyloi::tensor::DenseTensor tile_bounds, tyloi::tensor::DenseTensor tile_experts, int64_t route_tile_m,
    int64_t pool_phase);
tyloi::tensor::DenseTensor nint8_zero_moe_grouped_matmul_pool_ws_cuda(
    tyloi::tensor::DenseTensor q, tyloi::tensor::DenseTensor scale, tyloi::tensor::DenseTensor x,
    tyloi::tensor::DenseTensor ids, tyloi::tensor::DenseTensor expert_local, int64_t n_experts, int64_t n_local_experts,
    int64_t out_per_expert, bool route_map_ready, bool input_quantized, bool use_f16_mma,
    tyloi::tensor::DenseTensor out, tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale,
    tyloi::tensor::DenseTensor counts, tyloi::tensor::DenseTensor cursors, tyloi::tensor::DenseTensor ids_dst,
    tyloi::tensor::DenseTensor expert_bounds, tyloi::tensor::DenseTensor tile_bounds,
    tyloi::tensor::DenseTensor tile_experts, int64_t route_tile_m);
tyloi::tensor::DenseTensor nvq_moe_grouped_matmul_pool_ws_cuda(
    tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux, tyloi::tensor::DenseTensor sub_scale,
    tyloi::tensor::DenseTensor neuron_scale, tyloi::tensor::DenseTensor codebook, tyloi::tensor::DenseTensor x,
    tyloi::tensor::DenseTensor ids, tyloi::tensor::DenseTensor expert_local, int64_t n_experts, int64_t pool_experts,
    int64_t out_per_expert, int64_t neuron_len, int64_t gs, int64_t sub_bits, int64_t format, int64_t sign_mode,
    bool input_quantized, tyloi::tensor::DenseTensor out, tyloi::tensor::DenseTensor qx,
    tyloi::tensor::DenseTensor xscale, tyloi::tensor::DenseTensor ids_dst, tyloi::tensor::DenseTensor expert_bounds,
    tyloi::tensor::DenseTensor tile_bounds, tyloi::tensor::DenseTensor tile_experts);
tyloi::tensor::DenseTensor nvq_moe_grouped_matmul_pool_f16_cuda(
    tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux, tyloi::tensor::DenseTensor sub_scale,
    tyloi::tensor::DenseTensor neuron_scale, tyloi::tensor::DenseTensor codebook, tyloi::tensor::DenseTensor x,
    tyloi::tensor::DenseTensor expert_local, int64_t n_experts, int64_t pool_experts, int64_t out_per_expert,
    int64_t neuron_len, int64_t gs, int64_t sub_bits, int64_t format, int64_t sign_mode, tyloi::tensor::DenseTensor out,
    tyloi::tensor::DenseTensor ids_dst, tyloi::tensor::DenseTensor expert_bounds,
    tyloi::tensor::DenseTensor tile_bounds, tyloi::tensor::DenseTensor tile_experts);
tyloi::tensor::DenseTensor nvq_moe_grouped_matmul_hetero_f16_cuda(
    tyloi::tensor::DenseTensor weight_ptrs, tyloi::tensor::DenseTensor weight_sizes,
    tyloi::tensor::DenseTensor pool_params, tyloi::tensor::DenseTensor expert_pool,
    tyloi::tensor::DenseTensor expert_local, tyloi::tensor::DenseTensor x, int64_t n_experts, int64_t out_per_expert,
    int64_t neuron_len, int64_t route_tile_m, tyloi::tensor::DenseTensor out, tyloi::tensor::DenseTensor ids_dst,
    tyloi::tensor::DenseTensor expert_bounds, tyloi::tensor::DenseTensor tile_bounds,
    tyloi::tensor::DenseTensor tile_experts, int64_t format_group, bool masked_experts);
tyloi::tensor::DenseTensor nvq_moe_grouped_matmul_hetero_ws_cuda(
    tyloi::tensor::DenseTensor weight_ptrs, tyloi::tensor::DenseTensor weight_sizes,
    tyloi::tensor::DenseTensor pool_params, tyloi::tensor::DenseTensor expert_pool,
    tyloi::tensor::DenseTensor expert_local, tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor ids,
    int64_t n_experts, int64_t out_per_expert, int64_t neuron_len, bool input_quantized, tyloi::tensor::DenseTensor out,
    tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale, bool dense_groups = false);
tyloi::tensor::DenseTensor nvq_moe_grouped_matmul_active_ws_cuda(
    tyloi::tensor::DenseTensor weight_ptrs, tyloi::tensor::DenseTensor weight_sizes,
    tyloi::tensor::DenseTensor pool_params, tyloi::tensor::DenseTensor expert_pool,
    tyloi::tensor::DenseTensor expert_local, tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor ids,
    int64_t n_experts, int64_t out_per_expert, int64_t neuron_len, bool input_quantized, tyloi::tensor::DenseTensor out,
    tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale, tyloi::tensor::DenseTensor active_plan);
tyloi::tensor::DenseTensor nepq_moe_grouped_matmul_pool_ws_cuda(
    tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux, tyloi::tensor::DenseTensor sub_scale,
    tyloi::tensor::DenseTensor neuron_scale, tyloi::tensor::DenseTensor table_pool, tyloi::tensor::DenseTensor bank_ids,
    tyloi::tensor::DenseTensor grouped_table_pool, tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor ids,
    tyloi::tensor::DenseTensor expert_local, int64_t n_experts, int64_t pool_experts, int64_t out_per_expert,
    int64_t neuron_len, int64_t sub_bits, int64_t format, bool input_quantized, tyloi::tensor::DenseTensor out,
    tyloi::tensor::DenseTensor qx, tyloi::tensor::DenseTensor xscale, tyloi::tensor::DenseTensor ids_dst,
    tyloi::tensor::DenseTensor expert_bounds, tyloi::tensor::DenseTensor tile_bounds,
    tyloi::tensor::DenseTensor tile_experts);
tyloi::tensor::DenseTensor nepq_moe_grouped_matmul_pool_f16_cuda(
    tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux, tyloi::tensor::DenseTensor sub_scale,
    tyloi::tensor::DenseTensor neuron_scale, tyloi::tensor::DenseTensor table_pool, tyloi::tensor::DenseTensor bank_ids,
    tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor expert_local, int64_t n_experts, int64_t pool_experts,
    int64_t out_per_expert, int64_t neuron_len, int64_t sub_bits, int64_t format, tyloi::tensor::DenseTensor out,
    tyloi::tensor::DenseTensor ids_dst, tyloi::tensor::DenseTensor expert_bounds,
    tyloi::tensor::DenseTensor tile_bounds, tyloi::tensor::DenseTensor tile_experts);
tyloi::tensor::DenseTensor nepq_sparse_residual_grouped_cuda(
    tyloi::tensor::DenseTensor dictionary, tyloi::tensor::DenseTensor first, tyloi::tensor::DenseTensor second,
    tyloi::tensor::DenseTensor input, tyloi::tensor::DenseTensor route_ids, tyloi::tensor::DenseTensor expert_local,
    int64_t out_per_expert, int64_t position_bits, int64_t block_vectors, tyloi::tensor::DenseTensor output);
tyloi::tensor::DenseTensor moe_weighted_reduce_cuda(tyloi::tensor::DenseTensor pair_output,
                                                    tyloi::tensor::DenseTensor weights);
tyloi::tensor::DenseTensor moe_swiglu_split_cuda(tyloi::tensor::DenseTensor gate_up);
tyloi::tensor::DenseTensor moe_swiglu_rounded_cuda(tyloi::tensor::DenseTensor gate, tyloi::tensor::DenseTensor up,
                                                   tyloi::tensor::DenseTensor sigmoid_table);
tyloi::tensor::DenseTensor moe_swiglu_sigmoid_table_cuda();
tyloi::tensor::DenseTensor moe_geglu_split_cuda(tyloi::tensor::DenseTensor gate_up);
tyloi::tensor::DenseTensor moe_apply_expert_scale_cuda(tyloi::tensor::DenseTensor weights,
                                                       tyloi::tensor::DenseTensor ids,
                                                       tyloi::tensor::DenseTensor scales);
tyloi::tensor::DenseTensor moe_add_shared_gate_cuda(tyloi::tensor::DenseTensor routed,
                                                    tyloi::tensor::DenseTensor shared,
                                                    tyloi::tensor::DenseTensor gate_logits);
tyloi::tensor::DenseTensor moe_weighted_reduce_shared_gate_cuda(tyloi::tensor::DenseTensor pair_output,
                                                                tyloi::tensor::DenseTensor weights,
                                                                tyloi::tensor::DenseTensor shared,
                                                                tyloi::tensor::DenseTensor gate_logits);
tyloi::tensor::DenseTensor mxfp4_moe_grouped_matmul_pool_f16_cuda(
    tyloi::tensor::DenseTensor values, tyloi::tensor::DenseTensor scales, tyloi::tensor::DenseTensor input,
    tyloi::tensor::DenseTensor ids, tyloi::tensor::DenseTensor expert_local, int64_t global_experts,
    int64_t pool_experts, int64_t out_per_expert, int64_t neuron_len, tyloi::tensor::DenseTensor output,
    tyloi::tensor::DenseTensor ids_dst, tyloi::tensor::DenseTensor expert_bounds,
    tyloi::tensor::DenseTensor tile_bounds, tyloi::tensor::DenseTensor tile_experts);
