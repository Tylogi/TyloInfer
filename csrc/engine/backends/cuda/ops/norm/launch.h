#pragma once

#include "backend.h"

#include <cstdint>
#include <vector>

tyloi::tensor::DenseTensor rms_norm_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor weight, double eps);
tyloi::tensor::DenseTensor rms_norm_concat_pair_cuda(const tyloi::tensor::DenseTensor& left,
                                                     const tyloi::tensor::DenseTensor& right,
                                                     const tyloi::tensor::DenseTensor& weight, double eps);
tyloi::tensor::DenseTensor rms_norm_offset_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor weight,
                                                double eps, double weight_offset);
tyloi::tensor::DenseTensor rms_norm_f16_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor weight,
                                             double eps, double weight_offset);
tyloi::tensor::DenseTensor grouped_rms_norm_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor weight,
                                                 int64_t group, double eps, double weight_offset);
// Grouped gated RMSNorm: y = weight * (x * silu(gate)) / sqrt(mean_group(hat^2) + eps),
// i.e. the gate is applied before the group mean square. x/gate are
// [..., D] contiguous CUDA tensors of any f32/f16/bf16 dtype (each may differ);
// group_size divides D; the output keeps the dtype of x.
tyloi::tensor::DenseTensor grouped_gated_rms_norm_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor gate,
                                                       tyloi::tensor::DenseTensor weight, int64_t group_size,
                                                       double eps);
tyloi::tensor::DenseTensor gdn_rms_norm_gate_cuda(tyloi::tensor::DenseTensor attended, tyloi::tensor::DenseTensor gate,
                                                  tyloi::tensor::DenseTensor weight, double eps, bool silu_gate,
                                                  bool output_half);
tyloi::tensor::DenseTensor qwen_rms_norm_bf16_cuda(tyloi::tensor::DenseTensor input, tyloi::tensor::DenseTensor weight,
                                                   double eps, double weight_offset);
std::vector<tyloi::tensor::DenseTensor> qwen_rms_norm_pair_bf16_cuda(tyloi::tensor::DenseTensor first,
                                                                     tyloi::tensor::DenseTensor second,
                                                                     tyloi::tensor::DenseTensor first_weight,
                                                                     tyloi::tensor::DenseTensor second_weight,
                                                                     double eps, double weight_offset);
std::vector<tyloi::tensor::DenseTensor> rms_norm_pair_f16_f32_offset_cuda(tyloi::tensor::DenseTensor first,
                                                                          tyloi::tensor::DenseTensor second,
                                                                          tyloi::tensor::DenseTensor first_weight,
                                                                          tyloi::tensor::DenseTensor second_weight,
                                                                          double eps, double weight_offset);
tyloi::tensor::DenseTensor l2_norm_cuda(tyloi::tensor::DenseTensor x, double eps);
tyloi::tensor::DenseTensor acc_cuda(tyloi::tensor::DenseTensor a, tyloi::tensor::DenseTensor b);
std::vector<tyloi::tensor::DenseTensor> acc_rms_norm_cuda(tyloi::tensor::DenseTensor a, tyloi::tensor::DenseTensor b,
                                                          tyloi::tensor::DenseTensor weight, double eps,
                                                          double weight_offset);
std::vector<tyloi::tensor::DenseTensor> acc_rms_norm_f16_cuda(tyloi::tensor::DenseTensor a,
                                                              tyloi::tensor::DenseTensor b,
                                                              tyloi::tensor::DenseTensor weight, double eps,
                                                              double weight_offset);
std::vector<tyloi::tensor::DenseTensor> acc_rms_norm_bf16_cuda(tyloi::tensor::DenseTensor a,
                                                               tyloi::tensor::DenseTensor b,
                                                               tyloi::tensor::DenseTensor weight, double eps,
                                                               double weight_offset);
std::vector<tyloi::tensor::DenseTensor> gemma4_attn_residual_pre_norms_f16_cuda(
    tyloi::tensor::DenseTensor residual, tyloi::tensor::DenseTensor attn, tyloi::tensor::DenseTensor attn_post_weight,
    tyloi::tensor::DenseTensor dense_pre_weight, tyloi::tensor::DenseTensor router_weight,
    tyloi::tensor::DenseTensor moe_pre_weight, double eps);
tyloi::tensor::DenseTensor gemma4_ffn_merge_f16_cuda(tyloi::tensor::DenseTensor dense, tyloi::tensor::DenseTensor moe,
                                                     tyloi::tensor::DenseTensor residual,
                                                     tyloi::tensor::DenseTensor dense_post_weight,
                                                     tyloi::tensor::DenseTensor moe_post_weight,
                                                     tyloi::tensor::DenseTensor final_post_weight,
                                                     tyloi::tensor::DenseTensor layer_scale, double eps);
tyloi::tensor::DenseTensor glm_dsa_indexer_layer_norm_cuda(tyloi::tensor::DenseTensor x,
                                                           tyloi::tensor::DenseTensor weight,
                                                           tyloi::tensor::DenseTensor bias, double eps);
