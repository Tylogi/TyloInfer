#pragma once

#include "engine/models/common/mlp.h"
#include "engine/ops/ffn.h"

namespace tyloi::models {

struct Moe {
    // One fused Gate/Up bank or separate Gate and Up banks, in that order.
    std::vector<tensor::Tensor> gate_up;
    tensor::Tensor down, router, router_bias, shared_gate, latent_in, latent_out;
    tensor::Tensor hash_ids;
    Mlp shared;
    ops::MoeRouting routing;
    ops::MlpActivation activation = ops::MlpActivation::silu_gated;
    std::int64_t top_k = 0;
    double swiglu_limit = 0;
    int layer = -1;
    std::shared_ptr<const ops::FusedMoe> fused;
};

void prepare_moe(Moe& weights);

struct RouteRows {
    std::int64_t offset = 0;
    std::int64_t total = 0;
};

tensor::Tensor moe(const Moe& weights, const tensor::Tensor& input, bool serial_experts = false,
                   const tensor::Tensor& ids = {}, const tensor::Tensor& router_bias = {}, RouteRows rows = {});

} // namespace tyloi::models
