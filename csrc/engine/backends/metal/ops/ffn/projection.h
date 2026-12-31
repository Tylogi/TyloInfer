#pragma once

#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/native/encoded.h"
#include "backends/metal/runtime/mlx_tensor.h"

#include <stdexcept>

namespace tyloi::metal {
inline MlxLinear ffn_projection(const tensor::Tensor& weight) {
    if (const auto* encoded = weight.representation<encoding::MetalTensor>())
        return encoded->linear();
    if (!weight || !weight.is_metal() || weight.dim() != 2)
        throw std::invalid_argument("invalid Metal FFN projection");
    return MlxLinear(as_array(weight));
}
} // namespace tyloi::metal
