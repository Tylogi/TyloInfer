#pragma once
#include "engine/ops/ops.h"

namespace tyloi::ops {
// Loop residual streams remain model-owned; backends only compute numerical operations.
tensor::Tensor depth_mix(std::span<const tensor::Tensor> history, const tensor::Tensor& current,
                         const tensor::Tensor& query, double epsilon);
tensor::Tensor loop_blend(const tensor::Tensor& current, const tensor::Tensor& message, const tensor::Tensor& gain,
                          const tensor::Tensor& forget);
tensor::Tensor loop_clip(const tensor::Tensor& input, const tensor::Tensor& weight, double limit, bool clip);
tensor::Tensor loop_position_scale(const tensor::Tensor& input, const tensor::Tensor& positions, double floor,
                                   double alpha);
tensor::Tensor residual_convolution(std::span<tensor::Tensor* const> histories, const tensor::Tensor& input,
                                    const tensor::Tensor& weight, const tensor::Tensor& dynamic = {});
void retain_convolution(tensor::Tensor& history, const tensor::Tensor& previous, const tensor::Tensor& input,
                        std::int64_t retained);
struct RelativeCache {
    tensor::Tensor key, value;
    std::int64_t window = 0;
    const state::KvView* view = nullptr;
};
tensor::Tensor relative_attention(const tensor::Tensor& query, const tensor::Tensor& key, const tensor::Tensor& value,
                                  const tensor::Tensor& lengths, const tensor::Tensor& bias,
                                  const tensor::Tensor& sinks, std::span<const RelativeCache> caches,
                                  std::span<const RelativeCache> staged, std::span<const std::int64_t> cursors,
                                  const tensor::Tensor& cache_positions);
tensor::Tensor relative_attention_project(const tensor::Tensor& attended, const tensor::Tensor& gate,
                                          const tensor::Tensor& weight);
tensor::Tensor situ(const tensor::Tensor& gate_up, double beta, double linear_beta);
struct LoopControl {
    tensor::Tensor current, message, down, gain, forget, unit;
};
std::vector<tensor::Tensor> loop_controls(std::span<const LoopControl> controls, double epsilon);
RoutedExperts situ_experts(const tensor::Tensor& input, const tensor::Tensor& ids, const tensor::Tensor& coefficients,
                           const tensor::Tensor& gate_up, const tensor::Tensor& down, double beta, double linear_beta,
                           std::int64_t offset, std::int64_t total, std::int64_t visit, std::int64_t visits);
std::optional<tensor::Tensor> routed_residual_convolution(std::span<tensor::Tensor* const> histories,
                                                          const tensor::Tensor& pairs,
                                                          const tensor::Tensor& coefficients,
                                                          const tensor::Tensor& weight, const tensor::Tensor& residual);
struct LoopProjectionNormalization {
    tensor::Tensor input, weight;
    double limit;
    bool clip = true, head_major_half = true, position_scale = false;
};
std::array<tensor::Tensor, 4> normalize_loop_projections(std::span<const LoopProjectionNormalization> inputs,
                                                         const tensor::Tensor& positions, double position_floor,
                                                         double position_alpha);
} // namespace tyloi::ops
