#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"

namespace tyloi::cuda::inkling2 {

inline constexpr int max_convolution_rows = 32;

// [rows, states, hidden] and [queries, hidden] -> [rows, queries, hidden].
DenseTensor residual_depth_mix(const DenseTensor& states, const DenseTensor& queries, float rms_epsilon);

DenseTensor residual_depth_mix(const std::vector<DenseTensor>& bank, const DenseTensor& hidden,
                               const DenseTensor& queries, float rms_epsilon);

DenseTensor normalize_loop_attention_projection(const DenseTensor& input, const DenseTensor& weights,
                                                float threshold_or_epsilon, bool clip);
DenseTensor blend_loop_message(const DenseTensor& current, const DenseTensor& message, const DenseTensor& gain,
                               const DenseTensor& forget);

// Causal depthwise convolution with a residual and optional learned taps per head.
// History [batch, taps-1, channels] advances by input.size(1) tokens.
DenseTensor residual_short_convolution(DenseTensor& history, const DenseTensor& input, const DenseTensor& weights,
                                       const DenseTensor& dynamic_taps = {});
DenseTensor residual_short_convolution(std::span<DenseTensor* const> histories, const DenseTensor& input,
                                       const DenseTensor& weights, const DenseTensor& dynamic_taps = {});
DenseTensor routed_short_convolution_step(std::span<DenseTensor* const> histories, const DenseTensor& expert_outputs,
                                          const DenseTensor& coefficients, const DenseTensor& weights,
                                          const DenseTensor& residual);
void retain_convolution_prefix(DenseTensor& history, const DenseTensor& previous, const DenseTensor& inputs,
                               const DenseTensor& accepted);

} // namespace tyloi::cuda::inkling2
