#pragma once

#include "engine/backends/cuda/executor/residency/mfe.h"
#include "engine/ops/ops.h"
#include "engine/backends/cuda/executor/residency/prepare/dispatch.h"
#include "engine/backends/cuda/ops/ffn/activation.h"
#include "engine/backends/cuda/ops/ffn/experts/routes.h"
#include "engine/backends/cuda/ops/projection/mmq.h"

#include <cstdint>
#include <array>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <span>
#include <unordered_map>
#include <utility>
#include <vector>

void fp8_sq_moe_matmul(const tyloi::encoding::Fp8SqTensor& weight, tyloi::tensor::DenseTensor input,
                       tyloi::tensor::DenseTensor expert_ids, tyloi::tensor::DenseTensor expert_local, int n_experts,
                       int local_experts, int out_per_expert, int neuron_len, tyloi::tensor::DenseTensor output);

struct MixedNintInputPlan {
    tyloi::tensor::DenseTensor weight_ptrs, quantize_descriptors;
    tyloi::tensor::DenseTensor row_metadata_workspace;
    int total_groups = 0;
};

struct MoeOptions {
    bool prefill = true;
    int min_tokens = 9;
    bool nvq_decode = true;
    bool active_decode = false;
    bool nint_decode = true;
    std::optional<bool> row_workspace, direct_pool, group_dot, route_hint;
    std::optional<int> route_warps;
    bool heterogeneous = true;
};

struct MoeScratch {
    std::unordered_map<int, MixedNintInputPlan> nint_input_plans;
    std::unordered_map<int, tyloi::tensor::DenseTensor> nvq_active_plans;
    std::unordered_map<MixedMoeActivationKey, MoeActivationWorkspace, MixedMoeActivationKeyHash> activation_workspaces;
    tyloi::tensor::DenseTensor nint_expert_pool, nint_expert_local;
    tyloi::tensor::DenseTensor nvq_expert_pool, nvq_expert_local;
    std::weak_ptr<MixedNintDispatch> nint_binding;
    std::weak_ptr<MixedNvqDispatch> nvq_binding;

    void bind(const std::shared_ptr<MixedNintDispatch>& dispatch);
    void bind(const std::shared_ptr<MixedNvqDispatch>& dispatch);
    MoeActivationWorkspace activation_workspace(tyloi::tensor::DenseTensor x, int input_rows, int groups, int gs,
                                                MixedMoeTransformKey transform, bool stable = true);
    MoeActivationWorkspace prefill_activation_workspace(tyloi::tensor::DenseTensor x, int input_rows, int groups,
                                                        int gs, MixedMoeTransformKey transform);
};

namespace tyloi::encoding {
class GgmlQuantizedTensor;
}
namespace tyloi::cuda {
class Projector;
class MoeSharedExpert {
  public:
    MoeSharedExpert(tensor::Tensor gate, tensor::Tensor up, tensor::Tensor down, tensor::Tensor scalar_gate);
    bool accepts_indexed_input(const encoding::GgmlQuantizedTensor&, const tensor::DenseTensor&,
                               std::int64_t rows) const;
    tensor::DenseTensor prepare_indexed_input(std::span<const tensor::Tensor> routed_gate_up,
                                              const tensor::DenseTensor& source, std::int64_t rows) const;
    tensor::DenseTensor forward(const Projector&, const tensor::DenseTensor&, std::int64_t rows,
                                const tensor::DenseTensor& indexed_input = {}) const;
    tensor::DenseTensor forward(const tensor::DenseTensor&, std::int64_t rows,
                                const tensor::DenseTensor& indexed_input = {}) const;
    tensor::DenseTensor unscaled(const Projector&, const tensor::DenseTensor& source,
                                 const tensor::DenseTensor& indexed_input) const;
    tensor::DenseTensor scale_output(const Projector&, const tensor::DenseTensor& source,
                                     const tensor::DenseTensor& output, std::int64_t rows = 0) const;
    tensor::DenseTensor gate(const Projector&, const tensor::DenseTensor&) const;
    std::array<tensor::Tensor, 3> projections;
    tensor::Tensor scalar_gate;
    ::tyloi::ops::SharedExpertScale numeric_scale = nullptr;

  private:
    tensor::DenseTensor raw(const Projector&, const tensor::DenseTensor&,
                            const tensor::DenseTensor& indexed_input = {}) const;
    bool tq = false;
};

struct MoeScratchCache {
    std::map<std::weak_ptr<const void>,
             std::map<const void*, std::map<std::pair<int, std::uintptr_t>, std::shared_ptr<MoeScratch>>>,
             std::owner_less<std::weak_ptr<const void>>>
        values;
    mutable std::mutex mutex;

    std::shared_ptr<MoeScratch> get(const std::shared_ptr<const void>& source, tensor::DenseTensor input);
};
} // namespace tyloi::cuda

namespace tyloi::cuda {
tensor::DenseTensor mixed_project(const MfeTensor& weight, MoeScratch& scratch, const MoeOptions& options,
                                  KlMmqState& kl_mmq, tensor::DenseTensor x, const MoeRoutePlan& route,
                                  bool input_prequantized = false, int epilogue_mode = 0);
tensor::DenseTensor mixed_glu(const MfeTensor& weight, MoeScratch& scratch, const MoeOptions& options,
                              KlMmqState& kl_mmq, tensor::DenseTensor x, const MoeRoutePlan& route, bool gelu);
bool supports_clamp(const MfeTensor& weight);
tensor::DenseTensor mixed_clamp(const MfeTensor& weight, MoeScratch& scratch, const MoeOptions& options,
                                KlMmqState& kl_mmq, tensor::DenseTensor gate_up, const MoeRoutePlan& route,
                                double limit);
} // namespace tyloi::cuda
