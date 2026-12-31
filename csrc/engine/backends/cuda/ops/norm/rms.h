#pragma once

#include "backend.h"

#include "engine/tensor/tensor.h"
#include "engine/ops/ops.h"
namespace tyloi::cuda::ops {
tensor::DenseTensor rms_norm(tensor::DenseTensor input, const tensor::DenseTensor& weight, double eps, double offset,
                             tensor::ScalarType output_type);
std::array<tensor::DenseTensor, 3> qkv_norm(std::array<tensor::DenseTensor, 3> values,
                                            std::array<const tensor::DenseTensor*, 3> weights, double eps,
                                            double offset, tensor::ScalarType output_type);
std::optional<tyloi::ops::ResidualNorms> residual_norms(tensor::DenseTensor residual, tensor::DenseTensor attention,
                                                        const tensor::DenseTensor& attention_weight,
                                                        const tensor::DenseTensor& dense_weight,
                                                        const tensor::DenseTensor& router_weight,
                                                        const tensor::DenseTensor& expert_weight, double eps);
tensor::DenseTensor merge_norms(tensor::DenseTensor dense, tensor::DenseTensor experts, tensor::DenseTensor residual,
                                const tensor::DenseTensor& dense_weight, const tensor::DenseTensor& expert_weight,
                                const tensor::DenseTensor& output_weight, const tensor::DenseTensor& scale, double eps);
} // namespace tyloi::cuda::ops

namespace tyloi::cuda::attention_ops {
// Keep the F32 expression order and source dtype of the original model helper.
tensor::DenseTensor rms_norm(const tensor::DenseTensor& value, const tensor::DenseTensor& weight, double eps);
} // namespace tyloi::cuda::attention_ops

tyloi::tensor::DenseTensor qwen_rms_norm(tyloi::tensor::DenseTensor x, const tyloi::tensor::Tensor& weight, double eps,
                                         double weight_offset);

tyloi::tensor::DenseTensor qwen_rms_norm_bf16(bool fused, tyloi::tensor::DenseTensor x,
                                              const tyloi::tensor::Tensor& weight, double eps, double weight_offset);
