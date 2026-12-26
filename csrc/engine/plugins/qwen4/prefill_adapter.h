#pragma once
#include "engine/tensor/tensor.h"
#include <span>
#include <vector>
namespace tyloi::optimizations::qwen4 {
Tensor project_tq(const Tensor& input, const Tensor& weight);
std::vector<Tensor> project_tq_group(const Tensor& input, std::span<const Tensor> weights, std::size_t prefix);
Tensor project_tq_decode(const Tensor& input, const Tensor& weight);
Tensor project_tq_prefill(const Tensor& input, const Tensor& weight);
} // namespace tyloi::optimizations::qwen4
