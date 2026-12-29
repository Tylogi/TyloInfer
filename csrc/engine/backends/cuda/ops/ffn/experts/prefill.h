#pragma once

#include "engine/tensor/tensor.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include <functional>
#include <optional>
#include <span>

namespace tyloi::cuda {

DenseTensor project_prefill_experts(std::span<const Tensor> gate_up, const Tensor& down,
                                    const weights::ExpertRows& rows, const DenseTensor& input,
                                    const std::function<DenseTensor(const DenseTensor&, const DenseTensor&)>& activate,
                                    std::optional<double> fused_swiglu = std::nullopt);

} // namespace tyloi::cuda
