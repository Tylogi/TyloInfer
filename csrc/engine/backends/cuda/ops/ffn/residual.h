#pragma once

#include "engine/tensor/tensor.h"

#include <array>

namespace tyloi::cuda::ops {

std::array<tensor::DenseTensor, 2> residual_norm(tensor::DenseTensor residual, tensor::DenseTensor value,
                                                 const tensor::Tensor& weight, double eps, double offset, bool bf16);

std::array<tensor::DenseTensor, 2> recurrent_norm(tensor::DenseTensor residual, tensor::DenseTensor value,
                                                  const tensor::Tensor& weight, double eps, double offset);

tensor::DenseTensor residual_add(tensor::DenseTensor residual, tensor::DenseTensor value);

tensor::DenseTensor recurrent_add(tensor::DenseTensor residual, tensor::DenseTensor value);

} // namespace tyloi::cuda::ops
