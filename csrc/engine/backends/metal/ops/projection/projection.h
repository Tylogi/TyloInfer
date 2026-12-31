#pragma once

#include "engine/tensor/tensor.h"

#include <span>
#include <vector>

namespace tyloi::metal::ops {

tensor::Tensor project(const tensor::Tensor& input, const tensor::Tensor& weight);
tensor::Tensor embedding(const tensor::Tensor& ids, const tensor::Tensor& weight,
                         tensor::ScalarType dtype = tensor::kFloat16);
tensor::Tensor linear(const tensor::Tensor& input, const tensor::Tensor& weight, const tensor::Tensor& bias);
tensor::Tensor affine(const tensor::Tensor& input, const tensor::Tensor& weight, const tensor::Tensor& bias);
tensor::Tensor project(const tensor::Tensor& input, const tensor::Tensor& weight, const tensor::Tensor& ids);
tensor::Tensor head_project(const tensor::Tensor& input, const tensor::Tensor& weight);
bool grouped(std::span<const tensor::Tensor> weights);
tensor::Tensor project_swiglu(const tensor::Tensor& input, std::span<const tensor::Tensor> weights, double limit = 0);
std::optional<tensor::Tensor> project_ffn(const tensor::Tensor& input, std::span<const tensor::Tensor> weights,
                                          const tensor::Tensor& down, const tensor::Tensor& norm = {},
                                          double eps = 1e-6, double offset = 0);
std::vector<tensor::Tensor> project_group_rms(const tensor::Tensor& input, const tensor::Tensor& norm,
                                              std::span<const tensor::Tensor> weights, double eps, double offset,
                                              tensor::Tensor& normalized);
std::vector<tensor::Tensor> prepare_projection_group(std::vector<tensor::Tensor> weights);
std::vector<tensor::Tensor> project_group(const tensor::Tensor& input, std::span<const tensor::Tensor> weights);
std::vector<tensor::Tensor> project_group(const tensor::Tensor& input, std::span<const tensor::Tensor> weights,
                                          std::size_t prefix);

} // namespace tyloi::metal::ops
