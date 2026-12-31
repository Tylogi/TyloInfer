#pragma once
#include "engine/memory/host.h"

#include "engine/tensor/tensor.h"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <functional>
#include <initializer_list>
#include <limits>
#include <memory>
#include <span>
#include <string>
#include <optional>
#include <ostream>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

namespace tyloi::cuda {

// Owned CPU tensors and pinned transfer buffers; tensor views share storage
// and must not double-count it. File/codec buffers and driver memory are
// observed separately through process physical working-set measurements.
using tyloi::memory::charge_tensor_host_bytes;
using tyloi::memory::tensor_host_bytes;
using tyloi::memory::tensor_host_peak_bytes;

class NoGradGuard final {
  public:
    NoGradGuard() = default;
};

tensor::DenseTensor contiguous(const tensor::DenseTensor& input);
tensor::DenseTensor clone(const tensor::DenseTensor& input);
tensor::DenseTensor cast(const tensor::DenseTensor& input, tensor::ScalarType type);
tensor::DenseTensor cast(const tensor::DenseTensor& input, tensor::ScalarType type, tensor::Device target);
tensor::DenseTensor copy(const tensor::DenseTensor& input, tensor::Device target);
void copy_into(tensor::DenseTensor& destination, const tensor::DenseTensor& source, bool non_blocking = false);

tensor::DenseTensor reshape(const tensor::DenseTensor& input, std::span<const std::int64_t> shape);
tensor::DenseTensor transpose(const tensor::DenseTensor& input, std::int64_t first, std::int64_t second);
tensor::DenseTensor permute(const tensor::DenseTensor& input, std::span<const std::int64_t> order);
tensor::DenseTensor squeeze(const tensor::DenseTensor& input, std::int64_t dimension);
tensor::DenseTensor squeeze(const tensor::DenseTensor& input);
tensor::DenseTensor flatten(const tensor::DenseTensor& input, std::int64_t start, std::int64_t end);
tensor::DenseTensor narrow(const tensor::DenseTensor& input, std::int64_t dimension, std::int64_t start,
                           std::int64_t length);
tensor::DenseTensor select(const tensor::DenseTensor& input, std::int64_t dimension, std::int64_t index);
tensor::DenseTensor slice(const tensor::DenseTensor& input, std::int64_t dimension, std::int64_t start,
                          std::int64_t end, std::int64_t step);
tensor::DenseTensor index(const tensor::DenseTensor& input, std::initializer_list<tensor::TensorIndex> indices);
tensor::DenseTensor unfold(const tensor::DenseTensor& input, std::int64_t dimension, std::int64_t window,
                           std::int64_t step);
std::vector<tensor::DenseTensor> split_with_sizes(const tensor::DenseTensor& input,
                                                  std::span<const std::int64_t> sections, std::int64_t dimension);
std::vector<tensor::DenseTensor> chunk(const tensor::DenseTensor& input, std::int64_t chunks, std::int64_t dimension);

tensor::DenseTensor binary_cuda(const tensor::DenseTensor& left, const tensor::DenseTensor& right, int operation);
tensor::DenseTensor scalar_binary_cuda(const tensor::DenseTensor& left, double right, int operation,
                                       bool scalar_first = false);
tensor::DenseTensor unary_cuda(const tensor::DenseTensor& source, int operation, double first = 0.0,
                               double second = 0.0);
tensor::DenseTensor reduce_cuda(const tensor::DenseTensor& source, std::int64_t dimension, bool keep_dimension,
                                int operation);
void fill_cuda(tensor::DenseTensor& destination, double value);
/** Complete host transfers by default; asynchronous callers retain host storage until the stream finishes. */
void copy_cuda(tensor::DenseTensor& destination, const tensor::DenseTensor& source, bool non_blocking = false);
/** Encode one host value using the native FP16 rounding path. */
std::uint16_t encode_float16(float value);
/** Encode one host value using the native BF16 rounding path. */
std::uint16_t encode_bfloat16(float value);
tensor::DenseTensor index_select_cuda(const tensor::DenseTensor& source, std::int64_t dimension,
                                      const tensor::DenseTensor& indices);
tensor::DenseTensor gather_cuda(const tensor::DenseTensor& source, std::int64_t dimension,
                                const tensor::DenseTensor& indices);
tensor::DenseTensor repeat_cuda(const tensor::DenseTensor& source, std::span<const std::int64_t> repeats);
tensor::DenseTensor repeat_interleave_cuda(const tensor::DenseTensor& source, std::int64_t repeats,
                                           std::int64_t dimension);
tensor::DenseTensor masked_select_cuda(const tensor::DenseTensor& source, const tensor::DenseTensor& mask);
void scatter_cuda(tensor::DenseTensor& destination, std::int64_t dimension, const tensor::DenseTensor& index,
                  const tensor::DenseTensor& source, bool add);
void index_copy_cuda(tensor::DenseTensor& destination, std::int64_t dimension, const tensor::DenseTensor& index,
                     const tensor::DenseTensor& source);
void index_fill_cuda(tensor::DenseTensor& destination, std::int64_t dimension, const tensor::DenseTensor& index,
                     double value);
void masked_fill_cuda(tensor::DenseTensor& destination, const tensor::DenseTensor& mask, double value);

tensor::DenseTensor empty(std::span<const std::int64_t> shape, const tensor::TensorOptions& options = {});
tensor::DenseTensor empty(std::initializer_list<std::int64_t> shape, const tensor::TensorOptions& options = {});
tensor::DenseTensor empty_like(const tensor::DenseTensor& source, const tensor::TensorOptions* options = nullptr);
tensor::DenseTensor zeros(std::span<const std::int64_t> shape, const tensor::TensorOptions& options = {});
tensor::DenseTensor zeros(std::initializer_list<std::int64_t> shape, const tensor::TensorOptions& options = {});
tensor::DenseTensor zeros_like(const tensor::DenseTensor& source);
tensor::DenseTensor ones(std::span<const std::int64_t> shape, const tensor::TensorOptions& options = {});
tensor::DenseTensor ones(std::initializer_list<std::int64_t> shape, const tensor::TensorOptions& options = {});
tensor::DenseTensor full(std::span<const std::int64_t> shape, double value, const tensor::TensorOptions& options = {});
tensor::DenseTensor full(std::initializer_list<std::int64_t> shape, double value,
                         const tensor::TensorOptions& options = {});
tensor::DenseTensor full_like(const tensor::DenseTensor& source, double value);
tensor::DenseTensor ones_like(const tensor::DenseTensor& source);
tensor::DenseTensor from_blob(void* data, std::span<const std::int64_t> shape,
                              const tensor::TensorOptions& options = {});
tensor::DenseTensor from_blob(void* data, std::initializer_list<std::int64_t> shape,
                              const tensor::TensorOptions& options = {});

tensor::DenseTensor linear(const tensor::DenseTensor& input, const tensor::DenseTensor& weight,
                           const std::optional<tensor::DenseTensor>& bias = std::nullopt);
tensor::DenseTensor scaled_dot_product_attention(const tensor::DenseTensor& query, const tensor::DenseTensor& key,
                                                 const tensor::DenseTensor& value,
                                                 const std::optional<tensor::DenseTensor>& mask, double dropout,
                                                 bool causal, const std::optional<double>& scale,
                                                 bool enable_grouped_query_attention);

tensor::DenseTensor cat(std::span<const tensor::DenseTensor> tensors, std::int64_t dimension = 0);
tensor::DenseTensor cat(std::initializer_list<tensor::DenseTensor> tensors, std::int64_t dimension = 0);
tensor::DenseTensor cat(const std::vector<tensor::DenseTensor>& tensors, std::int64_t dimension = 0);
tensor::DenseTensor stack(std::span<const tensor::DenseTensor> tensors, std::int64_t dimension = 0);
tensor::DenseTensor stack(std::initializer_list<tensor::DenseTensor> tensors, std::int64_t dimension = 0);
tensor::DenseTensor stack(const std::vector<tensor::DenseTensor>& tensors, std::int64_t dimension = 0);
tensor::DenseTensor arange(std::int64_t end, const tensor::TensorOptions& options = {});
tensor::DenseTensor arange(std::int64_t start, std::int64_t end, const tensor::TensorOptions& options = {});
tensor::DenseTensor arange(std::int64_t start, std::int64_t end, std::int64_t step,
                           const tensor::TensorOptions& options = {});
tensor::DenseTensor randn(std::span<const std::int64_t> shape, const tensor::TensorOptions& options = {});
tensor::DenseTensor randn(std::initializer_list<std::int64_t> shape, const tensor::TensorOptions& options = {});
tensor::DenseTensor randint(std::int64_t high, std::span<const std::int64_t> shape,
                            const tensor::TensorOptions& options = {});
tensor::DenseTensor randint(std::int64_t low, std::int64_t high, std::span<const std::int64_t> shape,
                            const tensor::TensorOptions& options = {});
inline tensor::DenseTensor randint(std::int64_t low, std::int64_t high, std::initializer_list<std::int64_t> shape,
                                   const tensor::TensorOptions& options = {}) {
    return randint(low, high, std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}
tensor::DenseTensor randperm(std::int64_t size, const tensor::TensorOptions& options = {});
void manual_seed(std::int64_t seed);

tensor::DenseTensor matmul(const tensor::DenseTensor& left, const tensor::DenseTensor& right);
tensor::DenseTensor bmm(const tensor::DenseTensor& left, const tensor::DenseTensor& right);
tensor::DenseTensor baddbmm(const tensor::DenseTensor& input, const tensor::DenseTensor& left,
                            const tensor::DenseTensor& right);
tensor::DenseTensor where(const tensor::DenseTensor& condition, const tensor::DenseTensor& yes,
                          const tensor::DenseTensor& no);
tensor::DenseTensor where(const tensor::DenseTensor& condition, const tensor::DenseTensor& yes, double no);
tensor::DenseTensor where(const tensor::DenseTensor& condition, double yes, const tensor::DenseTensor& no);
tensor::DenseTensor silu(const tensor::DenseTensor& input);
tensor::DenseTensor gelu(const tensor::DenseTensor& input, const std::string& approximation = "none");
tensor::DenseTensor relu(const tensor::DenseTensor& input);
tensor::DenseTensor sigmoid(const tensor::DenseTensor& input);
tensor::DenseTensor tanh(const tensor::DenseTensor& input);
tensor::DenseTensor exp(const tensor::DenseTensor& input);
tensor::DenseTensor exp2(const tensor::DenseTensor& input);
tensor::DenseTensor log(const tensor::DenseTensor& input);
tensor::DenseTensor log1p(const tensor::DenseTensor& input);
tensor::DenseTensor log2(const tensor::DenseTensor& input);
tensor::DenseTensor sqrt(const tensor::DenseTensor& input);
tensor::DenseTensor rsqrt(const tensor::DenseTensor& input);
tensor::DenseTensor reciprocal(const tensor::DenseTensor& input);
tensor::DenseTensor sin(const tensor::DenseTensor& input);
tensor::DenseTensor cos(const tensor::DenseTensor& input);
tensor::DenseTensor ceil(const tensor::DenseTensor& input);
tensor::DenseTensor softplus(const tensor::DenseTensor& input);
tensor::DenseTensor pow(const tensor::DenseTensor& input, double exponent);
tensor::DenseTensor pow(const tensor::DenseTensor& input, const tensor::DenseTensor& exponent);
tensor::DenseTensor remainder(const tensor::DenseTensor& input, double divisor);
tensor::DenseTensor clamp(const tensor::DenseTensor& input, double minimum, double maximum);
tensor::DenseTensor clamp_min(const tensor::DenseTensor& input, double minimum);
tensor::DenseTensor clamp_max(const tensor::DenseTensor& input, double maximum);
tensor::DenseTensor softmax(const tensor::DenseTensor& input, std::int64_t dimension);
inline tensor::DenseTensor softmax(const tensor::DenseTensor& input, std::int64_t dimension, tensor::ScalarType dtype) {
    return cast(softmax(input, dimension), dtype);
}
tensor::DenseTensor log_softmax(const tensor::DenseTensor& input, std::int64_t dimension);
tensor::DenseTensor logsumexp(const tensor::DenseTensor& input, std::int64_t dimension, bool keep_dimension = false);
tensor::DenseTensor sum(const tensor::DenseTensor& input, std::int64_t dimension, bool keep_dimension = false);
tensor::DenseTensor mean(const tensor::DenseTensor& input, std::int64_t dimension, bool keep_dimension = false);
tensor::DenseTensor argmax(const tensor::DenseTensor& input, std::int64_t dimension, bool keep_dimension = false);
std::tuple<tensor::DenseTensor, tensor::DenseTensor> max(const tensor::DenseTensor& input, std::int64_t dimension,
                                                         bool keep_dimension = false);
tensor::DenseTensor dot(const tensor::DenseTensor& left, const tensor::DenseTensor& right);
tensor::DenseTensor isfinite(const tensor::DenseTensor& input);
tensor::DenseTensor isneginf(const tensor::DenseTensor& input);
bool equal(const tensor::DenseTensor& left, const tensor::DenseTensor& right);
std::tuple<tensor::DenseTensor, tensor::DenseTensor> topk(const tensor::DenseTensor& input, std::int64_t count,
                                                          std::int64_t dimension = -1, bool largest = true,
                                                          bool sorted = true);
std::tuple<tensor::DenseTensor, tensor::DenseTensor> sort(const tensor::DenseTensor& input, std::int64_t dimension = -1,
                                                          bool descending = false);
tensor::DenseTensor layer_norm(const tensor::DenseTensor& input, std::span<const std::int64_t> normalized_shape,
                               const tensor::DenseTensor& weight, const tensor::DenseTensor& bias, double epsilon);
inline tensor::DenseTensor layer_norm(const tensor::DenseTensor& input,
                                      std::initializer_list<std::int64_t> normalized_shape,
                                      const tensor::DenseTensor& weight, const tensor::DenseTensor& bias,
                                      double epsilon) {
    return layer_norm(input, std::span<const std::int64_t>(normalized_shape.begin(), normalized_shape.size()), weight,
                      bias, epsilon);
}
tensor::DenseTensor constant_pad_nd(const tensor::DenseTensor& input, std::span<const std::int64_t> padding,
                                    double value = 0.0);
inline tensor::DenseTensor constant_pad_nd(const tensor::DenseTensor& input,
                                           std::initializer_list<std::int64_t> padding, double value = 0.0) {
    return constant_pad_nd(input, std::span<const std::int64_t>(padding.begin(), padding.size()), value);
}
tensor::DenseTensor conv1d(const tensor::DenseTensor& input, const tensor::DenseTensor& weight,
                           const tensor::DenseTensor& bias, std::span<const std::int64_t> stride,
                           std::span<const std::int64_t> padding, std::span<const std::int64_t> dilation,
                           std::int64_t groups);
tensor::DenseTensor conv2d(const tensor::DenseTensor& input, const tensor::DenseTensor& weight,
                           const tensor::DenseTensor& bias, std::span<const std::int64_t> stride,
                           std::span<const std::int64_t> padding, std::span<const std::int64_t> dilation,
                           std::int64_t groups);
tensor::DenseTensor avg_pool1d(const tensor::DenseTensor& input, std::span<const std::int64_t> kernel,
                               std::span<const std::int64_t> stride, std::span<const std::int64_t> padding = {});
tensor::DenseTensor cumsum(const tensor::DenseTensor& input, std::int64_t dimension);
tensor::DenseTensor multinomial(const tensor::DenseTensor& probabilities, std::int64_t samples,
                                bool replacement = false);
tensor::DenseTensor einsum(const std::string& equation, std::span<const tensor::DenseTensor> operands);
inline tensor::DenseTensor einsum(const std::string& equation, std::initializer_list<tensor::DenseTensor> operands) {
    return einsum(equation, std::span<const tensor::DenseTensor>(operands.begin(), operands.size()));
}

struct NativeIValue final {
    tensor::DenseTensor value;
    bool isTensor() const noexcept { return value.defined(); }
    tensor::DenseTensor toTensor() const { return value; }
};

std::vector<char> pickle_save(const tensor::DenseTensor& value);
NativeIValue pickle_load(const std::vector<char>& bytes);

template <typename Value> tensor::ScalarType scalar_type_for();

template <> inline tensor::ScalarType scalar_type_for<bool>() { return tensor::kBool; }
template <> inline tensor::ScalarType scalar_type_for<std::uint8_t>() { return tensor::kUInt8; }
template <> inline tensor::ScalarType scalar_type_for<std::int8_t>() { return tensor::kInt8; }
template <> inline tensor::ScalarType scalar_type_for<std::int16_t>() { return tensor::kInt16; }
template <> inline tensor::ScalarType scalar_type_for<std::int32_t>() { return tensor::kInt32; }
template <> inline tensor::ScalarType scalar_type_for<std::int64_t>() { return tensor::kInt64; }
template <> inline tensor::ScalarType scalar_type_for<float>() { return tensor::kFloat32; }
template <> inline tensor::ScalarType scalar_type_for<double>() { return tensor::kFloat64; }

template <typename Value>
tensor::DenseTensor tensor(std::span<const Value> values, tensor::TensorOptions options = {}) {
    if (options.scalar_type() == tensor::kFloat32 && !std::is_same_v<Value, float>) {
        options.dtype(scalar_type_for<Value>());
    }
    auto host_options = options;
    const auto target = options.target_device();
    host_options.device(tensor::kCPU).pinned_memory(target.is_cuda());
    auto host =
        clone(from_blob(const_cast<Value*>(values.data()), {static_cast<std::int64_t>(values.size())}, host_options));
    return target.is_cuda() ? copy(host, target) : host;
}

template <typename Value>
tensor::DenseTensor tensor(const std::vector<Value>& values, tensor::TensorOptions options = {}) {
    return tensor(std::span<const Value>(values.data(), values.size()), options);
}

template <typename Value>
tensor::DenseTensor tensor(std::initializer_list<Value> values, tensor::TensorOptions options = {}) {
    return tensor(std::vector<Value>(values), options);
}

} // namespace tyloi::cuda
