#pragma once

#include "engine/tensor/tensor.h"

namespace tyloi::cuda::ops {

/** Read contiguous host float values from a dense tensor. */
std::vector<float> floats(const tensor::DenseTensor& input);
/** Read contiguous host integer values from a dense tensor. */
std::vector<std::int64_t> integers(const tensor::DenseTensor& input);
void decode_commit(tensor::DenseTensor next, tensor::DenseTensor generated, tensor::DenseTensor step,
                   tensor::DenseTensor input, tensor::DenseTensor position, tensor::DenseTensor length);
tensor::DenseTensor tensor(std::span<const float> values, tensor::Device target);
tensor::DenseTensor tensor(std::span<const std::int32_t> values, tensor::Device target);
tensor::DenseTensor tensor(std::span<const std::int64_t> values, tensor::Device target);
tensor::DenseTensor tensor(std::span<const std::uint8_t> values, tensor::Device target);
tensor::DenseTensor from_blob(void* data, std::span<const std::int64_t> shape, const tensor::TensorOptions& options);
tensor::DenseTensor gelu(tensor::DenseTensor input, bool approximate);
tensor::DenseTensor silu(tensor::DenseTensor input);
tensor::DenseTensor relu_squared(tensor::DenseTensor input);
tensor::DenseTensor softcap(tensor::DenseTensor input, double cap);
tensor::DenseTensor scale(tensor::DenseTensor input, double factor);
tensor::DenseTensor divide(tensor::DenseTensor input, double divisor);
tensor::DenseTensor copy(tensor::DenseTensor input, tensor::Device target);
void copy_into(tensor::DenseTensor destination, tensor::DenseTensor source, bool non_blocking = false);
tensor::DenseTensor cast(tensor::DenseTensor input, tensor::ScalarType type);
tensor::DenseTensor cast(tensor::DenseTensor input, tensor::ScalarType type, tensor::Device target);
tensor::DenseTensor contiguous(tensor::DenseTensor input);
tensor::DenseTensor clone(tensor::DenseTensor input);
tensor::DenseTensor cat(std::span<const tensor::DenseTensor> inputs, std::int64_t dim);
tensor::DenseTensor zeros(std::span<const std::int64_t> shape, const tensor::TensorOptions& options);
tensor::DenseTensor index_select(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices);
tensor::DenseTensor where(tensor::DenseTensor condition, tensor::DenseTensor yes, tensor::DenseTensor no);
tensor::DenseTensor sharded_embedding(std::span<const tensor::Tensor> shards, tensor::DenseTensor global_ids,
                                      std::span<const std::int64_t> used_shards, std::int64_t rows);
tensor::DenseTensor sum(tensor::DenseTensor input, std::int64_t dim, bool keepdim);
void index_copy(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices, tensor::DenseTensor source);
tensor::DenseTensor arange(std::int64_t first, std::int64_t last, tensor::Device device);
tensor::DenseTensor full(std::span<const std::int64_t> shape, std::int64_t value, tensor::Device device);
tensor::DenseTensor add(tensor::DenseTensor input, std::int64_t offset);
tensor::DenseTensor add(tensor::DenseTensor left, tensor::DenseTensor right);
tensor::DenseTensor multiply(tensor::DenseTensor left, tensor::DenseTensor right);
tensor::DenseTensor matmul(tensor::DenseTensor left, tensor::DenseTensor right);
tensor::DenseTensor add_residual(tensor::DenseTensor residual, tensor::DenseTensor value, bool configured);
// Numeric conveniences shared with DenseTensor members; thin dispatch to native ops.
tensor::DenseTensor mean(tensor::DenseTensor input, std::int64_t dim, bool keepdim);
tensor::DenseTensor amax(tensor::DenseTensor input, std::int64_t dim, bool keepdim);
tensor::DenseTensor argmax(tensor::DenseTensor input, std::int64_t dim, bool keepdim);
tensor::DenseTensor all(tensor::DenseTensor input, std::int64_t dim, bool keepdim);
tensor::DenseTensor any(tensor::DenseTensor input, std::int64_t dim, bool keepdim);
tensor::DenseTensor abs(tensor::DenseTensor input);
tensor::DenseTensor square(tensor::DenseTensor input);
tensor::DenseTensor exp(tensor::DenseTensor input);
tensor::DenseTensor sqrt(tensor::DenseTensor input);
tensor::DenseTensor logical_not(tensor::DenseTensor input);
tensor::DenseTensor clamp(tensor::DenseTensor input, double minimum, double maximum);
tensor::DenseTensor clamp_min(tensor::DenseTensor input, double minimum);
tensor::DenseTensor clamp_max(tensor::DenseTensor input, double maximum);
tensor::DenseTensor remainder(tensor::DenseTensor input, double divisor);
tensor::DenseTensor eq(tensor::DenseTensor left, tensor::DenseTensor right);
tensor::DenseTensor eq(tensor::DenseTensor input, double other);
tensor::DenseTensor ne(tensor::DenseTensor left, tensor::DenseTensor right);
tensor::DenseTensor ne(tensor::DenseTensor input, double other);
bool equal(const tensor::DenseTensor& left, const tensor::DenseTensor& right);
tensor::DenseTensor masked_select(tensor::DenseTensor input, tensor::DenseTensor mask);
tensor::DenseTensor gather(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices);
tensor::DenseTensor repeat(tensor::DenseTensor input, std::span<const std::int64_t> repeats);
tensor::DenseTensor repeat_interleave(tensor::DenseTensor input, std::int64_t repeats, std::int64_t dim);
tensor::DenseTensor tril(tensor::DenseTensor input, std::int64_t diagonal);
tensor::DenseTensor masked_fill(tensor::DenseTensor input, tensor::DenseTensor mask, double value);
void masked_fill_inplace(tensor::DenseTensor input, tensor::DenseTensor mask, double value);
// CPU and CUDA paths; CUDA requires an execution scope.
void fill(tensor::DenseTensor input, double value);
void scatter_add(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices, tensor::DenseTensor source);
void scatter(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices, tensor::DenseTensor source);
void index_fill(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices, double value);

} // namespace tyloi::cuda::ops
