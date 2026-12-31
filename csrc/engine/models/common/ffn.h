#pragma once

#include "engine/models/common/mlp.h"
#include "engine/models/common/moe.h"

#include <variant>

namespace tyloi::models {

using Ffn = std::variant<Mlp, Moe>;

std::size_t dense_ffn_prefill_bytes(const Mlp& weights, std::int64_t tokens);

tensor::Tensor full_ffn(const Ffn& weights, const tensor::Tensor& norm, const tensor::Tensor& residual,
                        const tensor::Tensor& attention_output, double epsilon, double offset, bool bf16, bool trace,
                        ops::Trace* trace_output = nullptr, bool serial_experts = false);

tensor::Tensor full_ffn(const Mlp& weights, const tensor::Tensor& norm, const tensor::Tensor& residual,
                        const tensor::Tensor& attention_output, double epsilon, double offset, bool bf16, bool trace,
                        ops::Trace* trace_output = nullptr);

tensor::Tensor linear_ffn(const Ffn& weights, const std::array<tensor::Tensor, 2>& prepared,
                          bool serial_experts = false);
tensor::Tensor linear_ffn(const Ffn& weights, const tensor::Tensor& norm, const tensor::Tensor& residual,
                          const tensor::Tensor& attention_output, double epsilon, double offset,
                          bool serial_experts = false);

// Execute one model-owned FFN with optional token routing inputs.
tensor::Tensor feed_forward(const Ffn& weights, const tensor::Tensor& input, const tensor::Tensor& ids = {},
                            const tensor::Tensor& router_bias = {});

} // namespace tyloi::models
