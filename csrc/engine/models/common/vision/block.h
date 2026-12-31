#pragma once

#include "engine/ops/ops.h"
#include "engine/weights/loader.h"

#include <cmath>
#include <cstdint>
#include <stdexcept>

namespace tyloi::models::vision {

// SigLIP and RADIO load Q/K/V differently but execute the same pre-norm block.
struct PreNormBlock {
    weights::BiasWeight query, key, value, output, fc1, fc2;
    tensor::Tensor norm1_weight, norm1_bias, norm2_weight, norm2_bias;
    int64_t heads = 0, head_dim = 0;
    double layer_norm_eps = 1e-6;
    bool approximate_gelu = false;

    tensor::Tensor forward(const tensor::Tensor& input, const tensor::Tensor& mask = {}) const {
        if (heads <= 0 || head_dim <= 0)
            throw std::runtime_error("vision block head geometry is invalid");
        const auto batch = input.size(0), tokens = input.size(1);
        const auto dtype = input.scalar_type();
        const auto norm = [&](const tensor::Tensor& x, const tensor::Tensor& weight, const tensor::Tensor& bias) {
            return ops::contiguous(
                ops::cast(ops::layer_norm(x, ops::cast(weight, dtype), ops::cast(bias, dtype), layer_norm_eps), dtype));
        };

        auto normalized = norm(input, norm1_weight, norm1_bias);
        const auto split_heads = [&](const weights::BiasWeight& projection) {
            auto projected = ops::linear(normalized, projection.weight, projection.bias);
            return ops::contiguous(ops::transpose(ops::reshape(projected, {batch, tokens, heads, head_dim}), 1, 2));
        };
        auto q = split_heads(query), k = split_heads(key), v = split_heads(value);
        auto attended = ops::attention(q, k, v, mask, 1.0 / std::sqrt(double(head_dim)));
        auto merged = ops::reshape(ops::transpose(attended, 1, 2), {batch, tokens, heads * head_dim});
        auto branch = ops::linear(merged, output.weight, output.bias);
        auto residual = ops::contiguous(ops::add(input, ops::cast(branch, dtype)));

        normalized = norm(residual, norm2_weight, norm2_bias);
        auto hidden = ops::gelu(ops::linear(normalized, fc1.weight, fc1.bias), approximate_gelu);
        branch = ops::linear(hidden, fc2.weight, fc2.bias);
        return ops::contiguous(ops::add(residual, ops::cast(branch, dtype)));
    }
};

} // namespace tyloi::models::vision
