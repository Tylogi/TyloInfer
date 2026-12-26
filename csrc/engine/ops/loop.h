#pragma once
#include "engine/ops/ops.h"

namespace tyloi::ops {
// Loop residual streams remain model-owned; backends only compute numerical operations.
Tensor depth_mix(std::span<const Tensor> history, const Tensor& current, const Tensor& query, double epsilon);
Tensor loop_blend(const Tensor& current, const Tensor& message, const Tensor& gain, const Tensor& forget);
Tensor loop_clip(const Tensor& input, const Tensor& weight, double limit, bool clip);
Tensor loop_position_scale(const Tensor& input, const Tensor& positions, double floor, double alpha);
Tensor residual_convolution(std::span<Tensor* const> histories, const Tensor& input, const Tensor& weight,
                            const Tensor& dynamic = {});
void retain_convolution(Tensor& history, const Tensor& previous, const Tensor& input, std::int64_t retained);
struct RelativeCache {
    Tensor key, value;
    std::int64_t window = 0;
    const state::KvView* view = nullptr;
};
Tensor relative_attention(const Tensor& query, const Tensor& key, const Tensor& value, const Tensor& lengths,
                          const Tensor& bias, const Tensor& sinks, std::span<const RelativeCache> caches,
                          std::span<const RelativeCache> staged, std::span<const std::int64_t> cursors,
                          const Tensor& cache_positions);
Tensor relative_attention_project(const Tensor& attended, const Tensor& gate, const Tensor& weight);
Tensor situ(const Tensor& gate_up, double beta, double linear_beta);
struct LoopControl {
    Tensor current, message, down, gain, forget, unit;
};
std::vector<Tensor> loop_controls(std::span<const LoopControl> controls, double epsilon);
RoutedExperts situ_experts(const Tensor& input, const Tensor& ids, const Tensor& coefficients, const Tensor& gate_up,
                           const Tensor& down, double beta, double linear_beta, std::int64_t offset, std::int64_t total,
                           std::int64_t visit, std::int64_t visits);
std::optional<Tensor> routed_residual_convolution(std::span<Tensor* const> histories, const Tensor& pairs,
                                                  const Tensor& coefficients, const Tensor& weight,
                                                  const Tensor& residual);
struct LoopProjectionNormalization {
    Tensor input, weight;
    double limit;
    bool clip = true, head_major_half = true, position_scale = false;
};
std::array<Tensor, 4> normalize_loop_projections(std::span<const LoopProjectionNormalization> inputs,
                                                 const Tensor& positions, double position_floor, double position_alpha);
} // namespace tyloi::ops
