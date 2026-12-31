#pragma once

#include "engine/ops/ops.h"
#include "engine/weights/loader.h"

#include <memory>
#include <vector>

namespace tyloi::models {

struct Mlp {
    std::shared_ptr<weights::DenseProjections> projections = std::make_shared<weights::DenseProjections>();
    ops::MlpActivation activation = ops::MlpActivation::silu_gated;
    double swiglu_limit = 0.0;
    std::unique_ptr<Mlp> important_neurons;

    const std::vector<tensor::Tensor>& gate_up() const noexcept { return projections->gate_up; }
    std::vector<tensor::Tensor>& gate_up() noexcept { return projections->gate_up; }
    const tensor::Tensor& down() const noexcept { return projections->down; }
    tensor::Tensor& down() noexcept { return projections->down; }
};

tensor::Tensor mlp(const Mlp& weights, const tensor::Tensor& input);

} // namespace tyloi::models
