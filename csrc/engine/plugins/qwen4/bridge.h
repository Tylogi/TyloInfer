#pragma once
#include "engine/tensor/tensor.h"
#include <span>
#include <vector>
namespace tyloi::optimizations::qwen4 {
bool available() noexcept;
int decode_scratch_words(int rows, int columns, int count);
bool supports_prefill(int rows, int columns, int major, int minor, int patch);
bool supports_fixed_experts(int input, int hidden, int output, int routes);
bool supports_shared_gate(int width);
tensor::Tensor project_tq(const tensor::Tensor& input, const tensor::Tensor& weight);
std::vector<tensor::Tensor> project_tq_group(const tensor::Tensor& input, std::span<const tensor::Tensor> weights,
                                             std::size_t prefix);
tensor::Tensor project_tq_decode(const tensor::Tensor& input, const tensor::Tensor& weight);
tensor::Tensor project_tq_prefill(const tensor::Tensor& input, const tensor::Tensor& weight);
} // namespace tyloi::optimizations::qwen4
