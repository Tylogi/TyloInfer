#pragma once

#include "engine/tensor/tensor.h"

#include <mlx/array.h>

namespace tyloi::metal {
struct PreparedProjectionGroup;
struct RecurrentRows {
    std::vector<tensor::Tensor> convolution, recurrent;
    bool transposed = true;
};
tensor::Tensor recurrent_rows(std::shared_ptr<const RecurrentRows> rows);
std::shared_ptr<const RecurrentRows> recurrent_rows(const tensor::Tensor& value);

// Arrays stay lazy; borrowed references live as long as the Tensor representation.
tensor::Tensor tensor(mlx::core::array value);
mlx::core::array detached_copy(const mlx::core::array& source);
// Only the unmodified id tensor produced by top-k carries this domain.
tensor::Tensor topk_ids(mlx::core::array ids, std::int64_t experts);
bool is_topk_ids(const tensor::Tensor& ids, std::int64_t experts);
const mlx::core::array& as_array(const tensor::Tensor& value);
void replace(tensor::Tensor& value, mlx::core::array replacement);
std::shared_ptr<const PreparedProjectionGroup> projection_group(const tensor::Tensor& value);
tensor::Tensor with_projection_group(const tensor::Tensor& value, std::shared_ptr<const PreparedProjectionGroup> group);
mlx::core::Dtype dtype(tensor::ScalarType type);
tensor::ScalarType scalar_type(mlx::core::Dtype dtype);
std::vector<std::shared_ptr<tensor::TensorStorage>> backings(const mlx::core::array& value);
std::vector<std::shared_ptr<tensor::TensorStorage>> backings(std::span<const mlx::core::array> values,
                                                             std::vector<mlx::core::Stream>* streams = nullptr);
tensor::Tensor allocate(std::span<const std::int64_t> shape, tensor::ScalarType type);
tensor::Tensor copy_from_host(const void* data, std::span<const std::int64_t> shape, tensor::ScalarType type);
tensor::Tensor copy(const tensor::Tensor& value, tensor::Device target);

} // namespace tyloi::metal
