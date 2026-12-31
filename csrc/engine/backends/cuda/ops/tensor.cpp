#include "engine/backends/cuda/ops/tensor.h"

#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/tensor/inline_values.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/recurrent_copy_batch.h"
#include "engine/backends/cuda/native/collectives.h"
#include "engine/ops/ops.h"
#include "engine/backends/cuda/ops/norm/launch.h"
#include "engine/backends/cuda/ops/activation.h"
#include "engine/backends/cuda/ops/sampling/launch.h"

#include <optional>
#include <cstring>
#include <tuple>
#include <vector>

namespace tyloi::cuda::ops {

tensor::DenseTensor where(tensor::DenseTensor condition, tensor::DenseTensor yes, tensor::DenseTensor no) {
    std::optional<MfqCudaGuard> guard;
    if (yes.device().is_cuda())
        guard.emplace(yes.device().index);
    return ::tyloi::cuda::where(condition, yes, no);
}

tensor::DenseTensor sharded_embedding(std::span<const tensor::Tensor> shards, tensor::DenseTensor ids,
                                      std::span<const std::int64_t> used, std::int64_t rows) {
    std::optional<MfqCudaGuard> guard;
    if (ids.device().is_cuda())
        guard.emplace(ids.device().index);
    tensor::DenseTensor result;
    for (const auto shard : used) {
        if (shard < 0 || static_cast<std::size_t>(shard) >= shards.size())
            throw std::out_of_range("embedding shard index out of range");
        auto mask = (ids >= shard * rows) & (ids < (shard + 1) * rows);
        auto local = ::tyloi::cuda::where(mask, ids - shard * rows, ::tyloi::cuda::zeros_like(ids));
        auto values = ::tyloi::ops::embedding(local, shards[static_cast<std::size_t>(shard)]).dense();
        if (values.sizes().vec() != std::vector<int64_t>({ids.size(0), ids.size(1), ids.size(2),
                                                          shards[static_cast<std::size_t>(shard)].size(1)}))
            throw std::runtime_error("Qwen4 ngram embedding shape mismatch");
        values = values * mask.unsqueeze(-1).to(values.scalar_type());
        result = result.defined() ? result + values : values;
    }
    return result;
}

std::vector<float> floats(const tensor::DenseTensor& input) {
    std::optional<MfqCudaGuard> guard;
    if (input.device().is_cuda())
        guard.emplace(input.device().index);
    auto host = input.to(tensor::kCPU, tensor::kFloat32).contiguous();
    const auto* data = host.data_ptr<float>();
    return {data, data + host.numel()};
}

std::vector<std::int64_t> integers(const tensor::DenseTensor& input) {
    std::optional<MfqCudaGuard> guard;
    if (input.device().is_cuda())
        guard.emplace(input.device().index);
    auto host = input.to(tensor::kCPU, tensor::kInt64).contiguous();
    const auto* data = host.data_ptr<std::int64_t>();
    return {data, data + host.numel()};
}

void decode_commit(tensor::DenseTensor next, tensor::DenseTensor generated, tensor::DenseTensor step,
                   tensor::DenseTensor input, tensor::DenseTensor position, tensor::DenseTensor length) {
    MfqCudaGuard guard(next.device().index);
    decode_graph_commit_cuda(next, generated, step, input, position, length);
}
template <typename Value>
static tensor::DenseTensor tensor_values(std::span<const Value> values, tensor::Device target) {
    const auto options = tensor::TensorOptions().dtype(::tyloi::cuda::scalar_type_for<Value>()).device(target);
    if (target.is_cuda() && values.size_bytes() <= inline_tensor_bytes) {
        auto result = ::tyloi::cuda::empty({static_cast<std::int64_t>(values.size())}, options);
        copy_inline_values(result, std::as_bytes(values));
        return result;
    }
    return ::tyloi::cuda::tensor(values, options);
}
tensor::DenseTensor tensor(std::span<const float> values, tensor::Device target) {
    return tensor_values(values, target);
}
tensor::DenseTensor tensor(std::span<const std::int32_t> values, tensor::Device target) {
    return tensor_values(values, target);
}
tensor::DenseTensor tensor(std::span<const std::int64_t> values, tensor::Device target) {
    return tensor_values(values, target);
}
tensor::DenseTensor tensor(std::span<const std::uint8_t> values, tensor::Device target) {
    return tensor_values(values, target);
}
tensor::DenseTensor from_blob(void* data, std::span<const std::int64_t> shape, const tensor::TensorOptions& options) {
    return ::tyloi::cuda::from_blob(data, shape, options);
}
tensor::DenseTensor gelu(tensor::DenseTensor input, bool approximate) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::gelu(input, approximate ? "tanh" : "none");
}
tensor::DenseTensor silu(tensor::DenseTensor input) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::silu(input);
}
tensor::DenseTensor relu_squared(tensor::DenseTensor input) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    if (input.is_cpu())
        return ::tyloi::cuda::relu(input).square();
    return relu_squared_cuda(::tyloi::cuda::contiguous(input));
}
tensor::DenseTensor softcap(tensor::DenseTensor input, double cap) {
    if (!(cap > 0.0))
        return input;
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    auto scaled = ::tyloi::cuda::scalar_binary_cuda(input, cap, 3);
    return ::tyloi::cuda::scalar_binary_cuda(::tyloi::cuda::tanh(scaled), cap, 2);
}
tensor::DenseTensor scale(tensor::DenseTensor input, double factor) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::scalar_binary_cuda(input, factor, 2);
}
tensor::DenseTensor divide(tensor::DenseTensor input, double divisor) {
    std::optional<MfqCudaGuard> guard;
    if (input.device().is_cuda())
        guard.emplace(input.device().index);
    return input / divisor;
}
tensor::DenseTensor copy(tensor::DenseTensor input, tensor::Device target) {
    return target.is_cuda() ? Executor::current().collectives().copy(input, target.index)
                            : ::tyloi::cuda::copy(input, target);
}
void copy_into(tensor::DenseTensor destination, tensor::DenseTensor source, bool non_blocking) {
    std::optional<MfqCudaGuard> guard;
    if (destination.device().is_cuda())
        guard.emplace(destination.device().index);
    else if (source.device().is_cuda())
        guard.emplace(source.device().index);
    RecurrentCopyBatch::flush_current();
    ::tyloi::cuda::copy_into(destination, source, non_blocking);
}
tensor::DenseTensor cast(tensor::DenseTensor input, tensor::ScalarType type) {
    return ::tyloi::cuda::cast(input, type);
}
tensor::DenseTensor cast(tensor::DenseTensor input, tensor::ScalarType type, tensor::Device target) {
    return ::tyloi::cuda::cast(input, type, target);
}
tensor::DenseTensor contiguous(tensor::DenseTensor input) { return ::tyloi::cuda::contiguous(input); }
tensor::DenseTensor clone(tensor::DenseTensor input) { return ::tyloi::cuda::clone(input); }
tensor::DenseTensor cat(std::span<const tensor::DenseTensor> inputs, std::int64_t dim) {
    std::optional<MfqCudaGuard> guard;
    if (inputs.front().device().is_cuda())
        guard.emplace(inputs.front().device().index);
    return ::tyloi::cuda::cat(inputs, dim);
}
tensor::DenseTensor zeros(std::span<const std::int64_t> shape, const tensor::TensorOptions& options) {
    std::optional<MfqCudaGuard> guard;
    if (options.target_device().is_cuda())
        guard.emplace(options.target_device().index);
    return ::tyloi::cuda::zeros(shape, options);
}
tensor::DenseTensor index_select(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::index_select_cuda(input, dim, indices);
}
tensor::DenseTensor sum(tensor::DenseTensor input, std::int64_t dim, bool keepdim) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::sum(input, dim, keepdim);
}
void index_copy(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices, tensor::DenseTensor source) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    ::tyloi::cuda::index_copy_cuda(input, dim, indices, source);
}
tensor::DenseTensor arange(std::int64_t first, std::int64_t last, tensor::Device device) {
    std::optional<MfqCudaGuard> guard;
    if (device.is_cuda())
        guard.emplace(device.index);
    return ::tyloi::cuda::arange(first, last, tensor::TensorOptions().device(device).dtype(tensor::kInt64));
}
tensor::DenseTensor full(std::span<const std::int64_t> shape, std::int64_t value, tensor::Device device) {
    std::optional<MfqCudaGuard> guard;
    if (device.is_cuda())
        guard.emplace(device.index);
    return ::tyloi::cuda::full(shape, value, tensor::TensorOptions().device(device).dtype(tensor::kInt64));
}
tensor::DenseTensor add(tensor::DenseTensor input, std::int64_t offset) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::scalar_binary_cuda(input, static_cast<double>(offset), 0);
}
tensor::DenseTensor add(tensor::DenseTensor left, tensor::DenseTensor right) {
    std::optional<MfqCudaGuard> guard;
    if (left.is_cuda())
        guard.emplace(left.device().index);
    return ::tyloi::cuda::binary_cuda(left, right, 0);
}
tensor::DenseTensor multiply(tensor::DenseTensor left, tensor::DenseTensor right) {
    std::optional<MfqCudaGuard> guard;
    if (left.is_cuda())
        guard.emplace(left.device().index);
    return ::tyloi::cuda::binary_cuda(left, right, 2);
}
tensor::DenseTensor matmul(tensor::DenseTensor left, tensor::DenseTensor right) {
    std::optional<MfqCudaGuard> guard;
    if (left.is_cuda())
        guard.emplace(left.device().index);
    return ::tyloi::cuda::matmul(left, right);
}
tensor::DenseTensor add_residual(tensor::DenseTensor residual, tensor::DenseTensor value, bool configured) {
    std::optional<MfqCudaGuard> guard;
    if (residual.is_cuda())
        guard.emplace(residual.device().index);
    if (configured) {
        if (Executor::current().fp32_residual()) {
            residual = residual.to(tensor::kFloat32);
            value = value.to(tensor::kFloat32);
        } else if (value.scalar_type() != residual.scalar_type()) {
            value = value.to(residual.scalar_type()).contiguous();
        }
    }
    if (residual.is_cpu())
        return residual + value;
    return acc_cuda(residual, value);
}

tensor::DenseTensor mean(tensor::DenseTensor input, std::int64_t dim, bool keepdim) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::mean(input, dim, keepdim);
}
tensor::DenseTensor amax(tensor::DenseTensor input, std::int64_t dim, bool keepdim) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::reduce_cuda(input, dim, keepdim, 2);
}
tensor::DenseTensor argmax(tensor::DenseTensor input, std::int64_t dim, bool keepdim) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::argmax(input, dim, keepdim);
}
tensor::DenseTensor all(tensor::DenseTensor input, std::int64_t dim, bool keepdim) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::reduce_cuda(input, dim, keepdim, 4);
}
tensor::DenseTensor any(tensor::DenseTensor input, std::int64_t dim, bool keepdim) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::reduce_cuda(input, dim, keepdim, 5);
}
tensor::DenseTensor abs(tensor::DenseTensor input) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::unary_cuda(input, 0);
}
tensor::DenseTensor square(tensor::DenseTensor input) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::unary_cuda(input, 1);
}
tensor::DenseTensor exp(tensor::DenseTensor input) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::exp(input);
}
tensor::DenseTensor sqrt(tensor::DenseTensor input) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::sqrt(input);
}
tensor::DenseTensor logical_not(tensor::DenseTensor input) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::unary_cuda(input, 8);
}
tensor::DenseTensor clamp(tensor::DenseTensor input, double minimum, double maximum) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::clamp(input, minimum, maximum);
}
tensor::DenseTensor clamp_min(tensor::DenseTensor input, double minimum) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::clamp_min(input, minimum);
}
tensor::DenseTensor clamp_max(tensor::DenseTensor input, double maximum) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::clamp_max(input, maximum);
}
tensor::DenseTensor remainder(tensor::DenseTensor input, double divisor) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::remainder(input, divisor);
}
tensor::DenseTensor eq(tensor::DenseTensor left, tensor::DenseTensor right) {
    std::optional<MfqCudaGuard> guard;
    if (left.is_cuda())
        guard.emplace(left.device().index);
    return ::tyloi::cuda::binary_cuda(left, right, 10);
}
tensor::DenseTensor eq(tensor::DenseTensor input, double other) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::scalar_binary_cuda(input, other, 10);
}
tensor::DenseTensor ne(tensor::DenseTensor left, tensor::DenseTensor right) {
    std::optional<MfqCudaGuard> guard;
    if (left.is_cuda())
        guard.emplace(left.device().index);
    return ::tyloi::cuda::binary_cuda(left, right, 11);
}
tensor::DenseTensor ne(tensor::DenseTensor input, double other) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::scalar_binary_cuda(input, other, 11);
}
bool equal(const tensor::DenseTensor& left, const tensor::DenseTensor& right) {
    std::optional<MfqCudaGuard> guard;
    if (left.is_cuda())
        guard.emplace(left.device().index);
    return ::tyloi::cuda::equal(left, right);
}
tensor::DenseTensor masked_select(tensor::DenseTensor input, tensor::DenseTensor mask) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::masked_select_cuda(input, mask);
}
tensor::DenseTensor gather(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::gather_cuda(input, dim, indices);
}
tensor::DenseTensor repeat(tensor::DenseTensor input, std::span<const std::int64_t> repeats) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::repeat_cuda(input, repeats);
}
tensor::DenseTensor repeat_interleave(tensor::DenseTensor input, std::int64_t repeats, std::int64_t dim) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    return ::tyloi::cuda::repeat_interleave_cuda(input, repeats, dim);
}
tensor::DenseTensor tril(tensor::DenseTensor input, std::int64_t diagonal) {
    if (input.dim() < 2)
        throw std::invalid_argument("tril requires at least two dimensions");
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    const auto options = tensor::TensorOptions{}.dtype(tensor::kInt64).device(input.device());
    auto rows = ::tyloi::cuda::arange(input.size(-2), options).unsqueeze(-1);
    auto columns = ::tyloi::cuda::arange(input.size(-1), options).unsqueeze(0);
    return ::tyloi::cuda::where(columns <= rows + diagonal, input, 0.0);
}
tensor::DenseTensor masked_fill(tensor::DenseTensor input, tensor::DenseTensor mask, double value) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    auto result = ::tyloi::cuda::clone(input);
    ::tyloi::cuda::masked_fill_cuda(result, mask, value);
    return result;
}
void masked_fill_inplace(tensor::DenseTensor input, tensor::DenseTensor mask, double value) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    ::tyloi::cuda::masked_fill_cuda(input, mask, value);
}
void fill(tensor::DenseTensor input, double value) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    ::tyloi::cuda::fill_cuda(input, value);
}
void scatter_add(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices, tensor::DenseTensor source) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    ::tyloi::cuda::scatter_cuda(input, dim, indices, source, true);
}
void scatter(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices, tensor::DenseTensor source) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    ::tyloi::cuda::scatter_cuda(input, dim, indices, source, false);
}
void index_fill(tensor::DenseTensor input, std::int64_t dim, tensor::DenseTensor indices, double value) {
    std::optional<MfqCudaGuard> guard;
    if (input.is_cuda())
        guard.emplace(input.device().index);
    ::tyloi::cuda::index_fill_cuda(input, dim, indices, value);
}

} // namespace tyloi::cuda::ops
