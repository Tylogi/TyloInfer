#pragma once

#include "engine/ops/ops.h"

namespace tyloi::ops {

struct MoeExecution {
    bool uniform_expert_rows = false;
    bool short_expert_tiles = false;
};

class FusedMoe {
  public:
    virtual ~FusedMoe() = default;
    // A cache budget change may require the caller's ordinary routed path.
    virtual std::optional<tensor::Tensor> forward(const tensor::Tensor& input, MoeExecution execution = {}) const = 0;
};

// Numerical operations borrow their operands for the call; models retain weights.
struct Ffn {
    Ffn() = delete;

    static tensor::Tensor prepare_router(const tensor::Tensor& weight);
    static tensor::Tensor router(const tensor::Tensor& input, const tensor::Tensor& weight);

    static std::shared_ptr<const FusedMoe>
    prepare_moe(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down, const tensor::Tensor& router,
                std::int64_t top_k, const MoeRouting& routing, std::span<const tensor::Tensor> shared_gate_up,
                const tensor::Tensor& shared_down, const tensor::Tensor& shared_gate, const ExpertSpec& spec);

    static tensor::Tensor dense(const tensor::Tensor& input, std::span<const tensor::Tensor> gate_up,
                                const tensor::Tensor& down, MlpActivation activation, double limit);
    static tensor::Tensor bf16(const tensor::Tensor& input, std::span<const tensor::Tensor> gate_up,
                               const tensor::Tensor& down, MlpActivation activation, double limit);
    static std::optional<tensor::Tensor> normalized(const tensor::Tensor& input, const tensor::Tensor& norm, double eps,
                                                    double offset, std::span<const tensor::Tensor> gate_up,
                                                    const tensor::Tensor& down, MlpActivation activation, double limit);
    static tensor::Tensor additive(const tensor::Tensor& input, std::span<const tensor::Tensor> gate_up,
                                   const tensor::Tensor& down, MlpActivation activation, double limit,
                                   std::span<const tensor::Tensor> extra_gate_up, const tensor::Tensor& extra_down,
                                   MlpActivation extra_activation, double extra_limit);
    static std::optional<tensor::Tensor> residual(const tensor::Tensor& input, const tensor::Tensor& residual,
                                                  std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
                                                  MlpActivation activation, double limit, bool recurrent = false);
    static std::optional<tensor::Tensor> residual_rms(const tensor::Tensor& residual, const tensor::Tensor& value,
                                                      const tensor::Tensor& norm, double eps, double offset,
                                                      std::span<const tensor::Tensor> gate_up,
                                                      const tensor::Tensor& down, MlpActivation activation,
                                                      double limit);

    // Select the supported activation dtype without changing the model's input.
    static tensor::ScalarType input_type(const tensor::Tensor& bank, tensor::ScalarType input);
    // Matrix projection with the supplied calibration row geometry.
    static tensor::Tensor project(const tensor::Tensor& input, const tensor::Tensor& weight,
                                  std::int64_t projection_rows = 0);
    // Input is [rows,width]; route weights are F32. The batch supplies selected
    // Gate/Up/Down banks; activation/clamp and F32 route accumulation stay fused.
    static RoutedExperts routed(const tensor::Tensor& input, const tensor::Tensor& route_weights,
                                weights::ExpertBatch& batch, const ExpertSpec& spec);
    // Optional F32 [rows,1] logits sigmoid-gate the shared output; absence means addition.
    static tensor::Tensor combine(const RoutedExperts& experts, const tensor::Tensor& route_weights,
                                  const tensor::Tensor& shared, const tensor::Tensor& shared_logits = {});

    // Selected experts plus a scalar-gated shared MLP. Routing is already resolved.
    // Gate projection uses exactly gate_input's precision on either backend.
    // CUDA fusion requires the same F16 source and zero clamp; other combinations fail explicitly.
    static tensor::Tensor routed_shared(const tensor::Tensor& input, const tensor::Tensor& route_weights,
                                        weights::ExpertBatch& batch, std::span<const tensor::Tensor> shared_gate_up,
                                        const tensor::Tensor& shared_down, const tensor::Tensor& gate_input,
                                        const tensor::Tensor& gate_weight, const ExpertSpec& spec,
                                        std::int64_t projection_rows = 0);
};

} // namespace tyloi::ops
