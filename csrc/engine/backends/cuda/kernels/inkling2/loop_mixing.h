#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"

namespace tyloi::cuda::inkling2 {

inline constexpr int max_convolution_rows = 32;

// [rows, states, hidden] and [queries, hidden] -> [rows, queries, hidden].
tensor::DenseTensor residual_depth_mix(const tensor::DenseTensor& states, const tensor::DenseTensor& queries,
                                       float rms_epsilon);

tensor::DenseTensor residual_depth_mix(const std::vector<tensor::DenseTensor>& bank, const tensor::DenseTensor& hidden,
                                       const tensor::DenseTensor& queries, float rms_epsilon);

tensor::DenseTensor normalize_loop_attention_projection(const tensor::DenseTensor& input,
                                                        const tensor::DenseTensor& weights, float threshold_or_epsilon,
                                                        bool clip);
tensor::DenseTensor blend_loop_message(const tensor::DenseTensor& current, const tensor::DenseTensor& message,
                                       const tensor::DenseTensor& gain, const tensor::DenseTensor& forget);

// Causal depthwise convolution with a residual and optional learned taps per head.
// History [batch, taps-1, channels] advances by input.size(1) tokens.
tensor::DenseTensor residual_short_convolution(tensor::DenseTensor& history, const tensor::DenseTensor& input,
                                               const tensor::DenseTensor& weights,
                                               const tensor::DenseTensor& dynamic_taps = {});
tensor::DenseTensor residual_short_convolution(std::span<tensor::DenseTensor* const> histories,
                                               const tensor::DenseTensor& input, const tensor::DenseTensor& weights,
                                               const tensor::DenseTensor& dynamic_taps = {});
tensor::DenseTensor routed_short_convolution_step(std::span<tensor::DenseTensor* const> histories,
                                                  const tensor::DenseTensor& expert_outputs,
                                                  const tensor::DenseTensor& coefficients,
                                                  const tensor::DenseTensor& weights,
                                                  const tensor::DenseTensor& residual);
void retain_convolution_prefix(tensor::DenseTensor& history, const tensor::DenseTensor& previous,
                               const tensor::DenseTensor& inputs, const tensor::DenseTensor& accepted);

} // namespace tyloi::cuda::inkling2
