#pragma once

#include "engine/backends/cuda/executor/residency/prepare/pool.h"
#include "engine/backends/cuda/ops/ffn/activation.h"
#include "engine/backends/cuda/ops/ffn/experts/routes.h"

namespace tyloi::cuda {

// Borrowed NINT expert pools; the caller retains scratch and any cache leases.
struct Mfe {
    int n_experts;
    int out_per_expert;
    int neuron_len;
    bool partial_experts;
    const std::shared_ptr<const std::vector<MfePoolWeight>>& pools;

    ::tyloi::DenseTensor forward(MfeScratch& scratch, ::tyloi::DenseTensor input, const MoeRoutePlan& route,
                                 bool prequantized = false, int epilogue = 0) const;
    ::tyloi::DenseTensor clamped(MfeScratch& scratch, ::tyloi::DenseTensor input, const MoeRoutePlan& route,
                                 double limit) const;
};

} // namespace tyloi::cuda
