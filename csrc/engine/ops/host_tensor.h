#pragma once

#include "engine/tensor/tensor.h"

namespace tyloi::cpu::ops {
tensor::Tensor empty(std::span<const std::int64_t> shape, const tensor::TensorOptions& options);
tensor::Tensor zeros(std::span<const std::int64_t> shape, const tensor::TensorOptions& options);
tensor::Tensor clone(const tensor::Tensor& source);
tensor::Tensor cast(const tensor::Tensor& source, tensor::ScalarType type);
tensor::Tensor cat(std::span<const tensor::Tensor> values, std::int64_t dim);
void copy_into(tensor::Tensor destination, const tensor::Tensor& source);
void fill(tensor::Tensor& value, double fill_value);
} // namespace tyloi::cpu::ops
