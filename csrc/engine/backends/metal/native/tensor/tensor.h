#pragma once

#include "engine/tensor/tensor.h"

#include <mlx/array.h>

namespace tyloi::metal {
struct PreparedProjectionGroup;
struct RecurrentRows {
    std::vector<Tensor> convolution, recurrent;
    bool transposed = true;
};
Tensor recurrent_rows(std::shared_ptr<const RecurrentRows> rows);
std::shared_ptr<const RecurrentRows> recurrent_rows(const Tensor& value);

// Arrays stay lazy; borrowed references live as long as the Tensor representation.
tyloi::Tensor tensor(mlx::core::array value);
mlx::core::array detached_copy(const mlx::core::array& source);
// Only the unmodified id tensor produced by top-k carries this domain.
Tensor topk_ids(mlx::core::array ids, std::int64_t experts);
bool is_topk_ids(const Tensor& ids, std::int64_t experts);
const mlx::core::array& as_array(const tyloi::Tensor& value);
void replace(Tensor& value, mlx::core::array replacement);
std::shared_ptr<const PreparedProjectionGroup> projection_group(const Tensor& value);
Tensor with_projection_group(const Tensor& value, std::shared_ptr<const PreparedProjectionGroup> group);
mlx::core::Dtype dtype(ScalarType type);
ScalarType scalar_type(mlx::core::Dtype dtype);
std::vector<std::shared_ptr<TensorStorage>> backings(const mlx::core::array& value);
std::vector<std::shared_ptr<TensorStorage>> backings(std::span<const mlx::core::array> values,
                                                     std::vector<mlx::core::Stream>* streams = nullptr);
Tensor allocate(std::span<const std::int64_t> shape, ScalarType type);
Tensor copy_from_host(const void* data, std::span<const std::int64_t> shape, ScalarType type);
Tensor copy(const Tensor& value, Device target);

} // namespace tyloi::metal
