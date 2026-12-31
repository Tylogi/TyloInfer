#pragma once

#include "engine/tensor/tensor.h"

namespace tyloi::metal::ops {
tensor::Tensor layer_norm(const tensor::Tensor& input, const tensor::Tensor& weight, const tensor::Tensor& bias,
                          double epsilon);

} // namespace tyloi::metal::ops
