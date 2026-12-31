#pragma once

#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/ops/ops.h"

#include <cstddef>
#include <optional>

// Default bound on the expert matrices dense_routed_projection gathers at once.
inline constexpr std::size_t kDenseRoutedGatherBudgetBytes = std::size_t(512) << 20;

// Apply a dense [experts,out,in] routed bank to every route of every token.
// `input` is [tokens,in] or [tokens,routes,in]; `ids` is [tokens,routes]. The
// bank keeps its source precision. Each route gathers its whole expert matrix,
// so tokens run in chunks whose gathered matrices fit `gather_budget_bytes`.
tyloi::tensor::DenseTensor dense_routed_projection(const tyloi::tensor::DenseTensor& bank,
                                                   const tyloi::tensor::DenseTensor& input,
                                                   const tyloi::tensor::DenseTensor& ids,
                                                   std::size_t gather_budget_bytes = kDenseRoutedGatherBudgetBytes);

namespace tyloi::cuda {

enum class SwiGluExpression { silu_product, sigmoid_product };

tensor::DenseTensor expert_activation(tyloi::ops::MlpActivation activation, tensor::DenseTensor gate,
                                      tensor::DenseTensor up, double limit,
                                      SwiGluExpression expression = SwiGluExpression::silu_product);

// Read-only projection view; routing, cache leases and branch scheduling stay with the caller.
struct Mlp {
    QuantLinearGroup gate_up;
    const tensor::Tensor& down;
    tyloi::ops::MlpActivation activation;
    bool geglu;
    double swiglu_limit;

    struct Options {
        bool nvq_fusion = true;
        bool gelu_fusion = true;
        bool silu_fusion = true;
    };

    void check(const tensor::DenseTensor& input, int primary) const;
    bool parallel() const;
    tensor::DenseTensor sharded(CudaProfiler& profiler, KlMmqState& mmq, TqExec& tq, Collectives& collectives,
                                int primary, bool peer_first, bool reduce_to_primary, bool fp16_reduce,
                                tensor::DenseTensor input) const;
    tensor::DenseTensor forward(const Projector& project, CudaProfiler& profiler, const Options& options,
                                tensor::DenseTensor input) const;
    tensor::DenseTensor bf16(const Projector& project, CudaProfiler& profiler, bool fused,
                             tensor::DenseTensor input) const;
    tensor::DenseTensor kld(const Projector& project, CudaProfiler& profiler, KlMmqState& mmq,
                            tensor::DenseTensor input) const;
    bool can_fuse(const tensor::DenseTensor& input, const tensor::DenseTensor& residual) const;
    std::optional<tensor::DenseTensor> project_residual(const Projector& project, CudaProfiler& profiler,
                                                        const tensor::DenseTensor& input,
                                                        const tensor::DenseTensor& residual) const;
    tensor::DenseTensor fused(CudaProfiler& profiler, tensor::DenseTensor input, tensor::DenseTensor residual) const;
};

} // namespace tyloi::cuda
