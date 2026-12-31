#pragma once

#include "engine/tensor/tensor.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include <functional>
#include <optional>
#include <span>

namespace tyloi::cuda {

tensor::DenseTensor project_prefill_experts(
    std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down, const weights::ExpertRows& rows,
    const tensor::DenseTensor& input,
    const std::function<tensor::DenseTensor(const tensor::DenseTensor&, const tensor::DenseTensor&)>& activate,
    std::optional<double> fused_swiglu = std::nullopt);

} // namespace tyloi::cuda
