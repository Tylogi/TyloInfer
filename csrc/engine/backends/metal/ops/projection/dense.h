#pragma once

#include "engine/tensor/tensor.h"

namespace tyloi::metal::ops {

tensor::Tensor dense_project(const tensor::Tensor& input, const tensor::Tensor& weight);
tensor::Tensor dense_embedding(const tensor::Tensor& ids, const tensor::Tensor& weight);

} // namespace tyloi::metal::ops
