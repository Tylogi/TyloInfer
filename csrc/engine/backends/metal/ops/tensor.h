#pragma once

#include "engine/tensor/tensor.h"
#include "engine/ops/mhc.h"

#include <span>

namespace tyloi::metal::ops {

tensor::Tensor tensor(std::span<const float> values, tensor::Device target);
tensor::Tensor tensor(std::span<const std::int32_t> values, tensor::Device target);
tensor::Tensor tensor(std::span<const std::int64_t> values, tensor::Device target);
tensor::Tensor tensor(std::span<const std::uint8_t> values, tensor::Device target);
tensor::Tensor arange(std::int64_t first, std::int64_t last, tensor::Device target);
tensor::Tensor full(std::span<const std::int64_t> shape, std::int64_t value, tensor::Device target);
tensor::Tensor empty(std::span<const std::int64_t> shape, const tensor::TensorOptions& options);
tensor::Tensor zeros(std::span<const std::int64_t> shape, const tensor::TensorOptions& options);
void copy_into(tensor::Tensor destination, const tensor::Tensor& source);
void fill(tensor::Tensor& value, double number);

tensor::Tensor copy(const tensor::Tensor& value, tensor::Device target);
tensor::Tensor clone(const tensor::Tensor& value);
tensor::Tensor cast(const tensor::Tensor& value, tensor::ScalarType type);
tensor::Tensor reshape(const tensor::Tensor& value, std::span<const std::int64_t> shape);
tensor::Tensor transpose(const tensor::Tensor& value, std::int64_t first, std::int64_t second);
tensor::Tensor slice(const tensor::Tensor& value, std::int64_t dim, std::int64_t start, std::int64_t end,
                     std::int64_t step = 1);
tensor::Tensor update_slice(const tensor::Tensor& destination, const tensor::Tensor& source, std::int64_t dim,
                            std::int64_t start);
tensor::Tensor contiguous(const tensor::Tensor& value);
tensor::Tensor cat(std::span<const tensor::Tensor> values, std::int64_t dim);
tensor::Tensor index_select(const tensor::Tensor& value, std::int64_t dim, const tensor::Tensor& indices);
void index_copy(tensor::Tensor& value, std::int64_t dim, const tensor::Tensor& indices, const tensor::Tensor& source);

tensor::Tensor add(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor multiply(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor matmul(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor add(const tensor::Tensor& value, std::int64_t offset);
tensor::Tensor divide(const tensor::Tensor& value, double number);
tensor::Tensor scale(const tensor::Tensor& value, double number);
tensor::Tensor softcap(const tensor::Tensor& value, double number);
tensor::Tensor gelu(const tensor::Tensor& value, bool approximate);
tensor::Tensor silu(const tensor::Tensor& value);
tensor::Tensor relu_squared(const tensor::Tensor& value);
tensor::Tensor abs(const tensor::Tensor& value);
tensor::Tensor square(const tensor::Tensor& value);
tensor::Tensor exp(const tensor::Tensor& value);
tensor::Tensor sqrt(const tensor::Tensor& value);
tensor::Tensor logical_not(const tensor::Tensor& value);
tensor::Tensor sum(const tensor::Tensor& value, std::int64_t dim, bool keepdim);
tensor::Tensor mean(const tensor::Tensor& value, std::int64_t dim, bool keepdim);
tensor::Tensor mean_groups(const tensor::Tensor& value, std::int64_t groups, tensor::ScalarType output_type);
tensor::Tensor amax(const tensor::Tensor& value, std::int64_t dim, bool keepdim);
tensor::Tensor argmax(const tensor::Tensor& value, std::int64_t dim, bool keepdim);
tensor::Tensor all(const tensor::Tensor& value, std::int64_t dim, bool keepdim);
tensor::Tensor any(const tensor::Tensor& value, std::int64_t dim, bool keepdim);
tensor::Tensor clamp(const tensor::Tensor& value, double minimum, double maximum);
tensor::Tensor log_negative(const tensor::Tensor& value);
tensor::Tensor clamp_min(const tensor::Tensor& value, double minimum);
tensor::Tensor clamp_max(const tensor::Tensor& value, double maximum);
tensor::Tensor remainder(const tensor::Tensor& value, double divisor);
tensor::Tensor eq(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor eq(const tensor::Tensor& value, double other);
tensor::Tensor ne(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor ne(const tensor::Tensor& value, double other);
bool equal(const tensor::Tensor& left, const tensor::Tensor& right);
tensor::Tensor masked_select(const tensor::Tensor& value, const tensor::Tensor& mask);
tensor::Tensor gather(const tensor::Tensor& value, std::int64_t dim, const tensor::Tensor& indices);
tensor::Tensor repeat(const tensor::Tensor& value, std::span<const std::int64_t> repeats);
tensor::Tensor repeat_interleave(const tensor::Tensor& value, std::int64_t repeats, std::int64_t dim);
tensor::Tensor tril(const tensor::Tensor& value, std::int64_t diagonal);
tensor::Tensor masked_fill(const tensor::Tensor& value, const tensor::Tensor& mask, double number);
void masked_fill_inplace(tensor::Tensor& value, const tensor::Tensor& mask, double number);
void scatter_add(tensor::Tensor& value, std::int64_t dim, const tensor::Tensor& indices, const tensor::Tensor& source);
void scatter(tensor::Tensor& value, std::int64_t dim, const tensor::Tensor& indices, const tensor::Tensor& source);
void index_fill(tensor::Tensor& value, std::int64_t dim, const tensor::Tensor& indices, double number);
tensor::Tensor expand(const tensor::Tensor& value, std::span<const std::int64_t> shape);
tensor::Tensor unsqueeze(const tensor::Tensor& value, std::int64_t dim);
tensor::Tensor select(const tensor::Tensor& value, std::int64_t dim, std::int64_t index);
tyloi::ops::TwoStreamMix mix_two_streams(const tensor::Tensor& streams, const tensor::Tensor& function,
                                         const tensor::Tensor& bias, float pre_scale, int iterations,
                                         bool fixed_identity);
tensor::Tensor merge_two_streams(const tensor::Tensor& streams, const tensor::Tensor& branch,
                                 const tyloi::ops::TwoStreamMix& mix);

} // namespace tyloi::metal::ops
