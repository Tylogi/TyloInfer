#pragma once

#include "engine/tensor/tensor.h"

namespace tyloi::metal::ops {
tensor::Tensor rms_norm(const tensor::Tensor& input, const tensor::Tensor& weight, double eps, double offset,
                        tensor::ScalarType output_type);

} // namespace tyloi::metal::ops
