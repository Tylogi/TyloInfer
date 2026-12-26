#pragma once

#include "engine/tensor/tensor.h"

#include <span>
#include <vector>

namespace tyloi::metal::ops {

Tensor project(const Tensor& input, const Tensor& weight);
Tensor embedding(const Tensor& ids, const Tensor& weight, ScalarType dtype = kFloat16);
Tensor linear(const Tensor& input, const Tensor& weight, const Tensor& bias);
Tensor affine(const Tensor& input, const Tensor& weight, const Tensor& bias);
Tensor project(const Tensor& input, const Tensor& weight, const Tensor& ids);
Tensor head_project(const Tensor& input, const Tensor& weight);
bool grouped(std::span<const Tensor> weights);
Tensor project_swiglu(const Tensor& input, std::span<const Tensor> weights, double limit = 0);
std::optional<Tensor> project_ffn(const Tensor& input, std::span<const Tensor> weights, const Tensor& down,
                                  const Tensor& norm = {}, double eps = 1e-6, double offset = 0);
std::vector<Tensor> project_group_rms(const Tensor& input, const Tensor& norm, std::span<const Tensor> weights,
                                      double eps, double offset, Tensor& normalized);
std::vector<Tensor> prepare_projection_group(std::vector<Tensor> weights);
std::vector<Tensor> project_group(const Tensor& input, std::span<const Tensor> weights);
std::vector<Tensor> project_group(const Tensor& input, std::span<const Tensor> weights, std::size_t prefix);

} // namespace tyloi::metal::ops
