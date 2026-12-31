#include "host.h"
#include "ops_common.cuh"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"

#include <cmath>
#include <limits>

namespace tyloi::cuda {
using namespace native_ops_detail;
namespace {
template <typename Value>
__global__ void unary_kernel(tensor::TensorView output, tensor::TensorView input, std::int64_t elements, int operation,
                             double first, double second) {
    const auto* source = static_cast<const Value*>(input.data);
    auto* destination = static_cast<Value*>(output.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const double value = load_number(source, tensor_offset(input, linear));
        double result = value;
        switch (operation) {
        case 0:
            result = ::fabs(value);
            break;
        case 1:
            result = value * value;
            break;
        case 2:
            result = ::exp(value);
            break;
        case 3:
            result = ::sqrt(value);
            break;
        case 4:
            result = ::fmin(::fmax(value, first), second);
            break;
        case 5:
            result = ::fmax(value, first);
            break;
        case 6:
            result = ::fmin(value, first);
            break;
        case 7:
            result = value - ::floor(value / first) * first;
            break;
        case 9:
            result = ::sin(value);
            break;
        case 10:
            result = ::cos(value);
            break;
        case 11:
            result = 1.0 / (1.0 + ::exp(-value));
            break;
        case 12:
            result = ::tanh(value);
            break;
        case 13:
            result = ::fmax(value, 0.0);
            break;
        case 14:
            result = 1.0 / ::sqrt(value);
            break;
        case 15:
            result = 1.0 / value;
            break;
        case 16:
            result = ::ceil(value);
            break;
        case 17:
            result = value > 20.0 ? value : ::log1p(::exp(value));
            break;
        case 18:
            result = ::log(value);
            break;
        case 19:
            result = ::log1p(value);
            break;
        case 20:
            result = ::log2(value);
            break;
        case 21:
            result = ::exp2(value);
            break;
        case 22:
            result = value / (1.0 + ::exp(-value));
            break;
        case 23: {
            constexpr double inv_sqrt_two = 0.7071067811865475244;
            result = 0.5 * value * (1.0 + ::erf(value * inv_sqrt_two));
            break;
        }
        case 24:
            result = ::pow(value, first);
            break;
        case 27:
            result = 0.5 * value * (1.0 + ::tanh(0.7978845608028654 * (value + 0.044715 * value * value * value)));
            break;
        }
        destination[tensor_offset(output, linear)] = store_number<Value>(result);
    }
}

template <typename Input>
__global__ void unary_bool_kernel(tensor::TensorView output, tensor::TensorView input, std::int64_t elements,
                                  int operation) {
    const auto* source = static_cast<const Input*>(input.data);
    auto* destination = static_cast<bool*>(output.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const double value = load_number(source, tensor_offset(input, linear));
        bool result = false;
        if (operation == 8)
            result = value == 0.0;
        if (operation == 25)
            result = ::isfinite(value);
        if (operation == 26)
            result = ::isinf(value) && value < 0.0;
        destination[tensor_offset(output, linear)] = result;
    }
}

template <typename Value>
__global__ void binary_kernel(tensor::TensorView output, tensor::TensorView left, tensor::TensorView right,
                              std::int64_t elements, int operation) {
    const auto* a = static_cast<const Value*>(left.data);
    const auto* b = static_cast<const Value*>(right.data);
    auto* destination = static_cast<Value*>(output.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const double x = load_number(a, tensor_offset(left, linear));
        const double y = load_number(b, tensor_offset(right, linear));
        double result = 0.0;
        if (operation == 0)
            result = x + y;
        if (operation == 1)
            result = x - y;
        if (operation == 2)
            result = x * y;
        if (operation == 3)
            result = x / y;
        if (operation == 8)
            result = static_cast<double>(static_cast<std::int64_t>(x) & static_cast<std::int64_t>(y));
        if (operation == 9)
            result = static_cast<double>(static_cast<std::int64_t>(x) | static_cast<std::int64_t>(y));
        if (operation == 12)
            result = ::pow(x, y);
        destination[tensor_offset(output, linear)] = store_number<Value>(result);
    }
}

template <typename Value>
__global__ void comparison_kernel(tensor::TensorView output, tensor::TensorView left, tensor::TensorView right,
                                  std::int64_t elements, int operation) {
    const auto* a = static_cast<const Value*>(left.data);
    const auto* b = static_cast<const Value*>(right.data);
    auto* destination = static_cast<bool*>(output.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const double x = load_number(a, tensor_offset(left, linear));
        const double y = load_number(b, tensor_offset(right, linear));
        bool result = false;
        if (operation == 4)
            result = x < y;
        if (operation == 5)
            result = x <= y;
        if (operation == 6)
            result = x > y;
        if (operation == 7)
            result = x >= y;
        if (operation == 10)
            result = x == y;
        if (operation == 11)
            result = x != y;
        destination[tensor_offset(output, linear)] = result;
    }
}

template <typename Value>
__global__ void scalar_binary_kernel(tensor::TensorView output, tensor::TensorView input, std::int64_t elements,
                                     double scalar, int operation, bool scalar_first) {
    const auto* source = static_cast<const Value*>(input.data);
    auto* destination = static_cast<Value*>(output.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const double value = load_number(source, tensor_offset(input, linear));
        const double x = scalar_first ? scalar : value;
        const double y = scalar_first ? value : scalar;
        double result = 0.0;
        if (operation == 0)
            result = x + y;
        if (operation == 1)
            result = x - y;
        if (operation == 2)
            result = x * y;
        if (operation == 3)
            result = x / y;
        if (operation == 8)
            result = static_cast<double>(static_cast<std::int64_t>(x) & static_cast<std::int64_t>(y));
        if (operation == 9)
            result = static_cast<double>(static_cast<std::int64_t>(x) | static_cast<std::int64_t>(y));
        if (operation == 12)
            result = ::pow(x, y);
        destination[tensor_offset(output, linear)] = store_number<Value>(result);
    }
}

// Shared arithmetic for contiguous elementwise kernels.  Direct linear
// indexing removes TensorView coordinate reconstruction while keeping one
// logical element per CUDA thread.  That preserves parallel coverage across
// devices instead of reducing the grid by a dtype-dependent packing factor.
__device__ float apply_arithmetic(float x, float y, int operation) {
    if (operation == 0)
        return x + y;
    if (operation == 1)
        return x - y;
    if (operation == 2)
        return x * y;
    return x / y;
}

template <typename Value> __device__ float to_float_value(Value value) {
    if constexpr (std::is_same_v<Value, __half>) {
        return __half2float(value);
    } else if constexpr (std::is_same_v<Value, __nv_bfloat16>) {
        return __bfloat162float(value);
    } else {
        return value;
    }
}

template <typename Value>
__global__ void contiguous_binary_kernel(Value* destination, const Value* left, const Value* right,
                                         std::int64_t elements, int operation) {
    const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += stride) {
        destination[index] = store_number<Value>(static_cast<double>(
            apply_arithmetic(to_float_value(left[index]), to_float_value(right[index]), operation)));
    }
}

template <typename Value>
__global__ void contiguous_scalar_kernel(Value* destination, const Value* source, std::int64_t elements, double scalar,
                                         int operation, bool scalar_first) {
    const float scalar_value = static_cast<float>(scalar);
    const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += stride) {
        const float value = to_float_value(source[index]);
        destination[index] =
            store_number<Value>(static_cast<double>(scalar_first ? apply_arithmetic(scalar_value, value, operation)
                                                                 : apply_arithmetic(value, scalar_value, operation)));
    }
}

// Unary operations eligible for the contiguous fast path: exp(2), sqrt(3),
// sigmoid(11), tanh(12), relu(13), rsqrt(14), log(18), silu(22). All are
// parameter-free and produce numeric (non-boolean) output. relu is exact;
// the transcendentals carry the usual one-ulp float-to-reduced-precision
// difference covered by the benchmark tolerances.
bool contiguous_unary_operation(int operation) {
    return operation == 2 || operation == 3 || operation == 11 || operation == 12 || operation == 13 ||
           operation == 14 || operation == 18 || operation == 22 || operation == 27;
}

__device__ float apply_unary(float value, int operation) {
    switch (operation) {
    case 2:
        return ::expf(value);
    case 3:
        return ::sqrtf(value);
    case 11:
        return 1.0f / (1.0f + ::expf(-value));
    case 12:
        return ::tanhf(value);
    case 13:
        return ::fmaxf(value, 0.0f);
    case 14:
        return 1.0f / ::sqrtf(value);
    case 18:
        return ::logf(value);
    case 22:
        return value / (1.0f + ::expf(-value));
    case 27:
        return 0.5f * value * (1.0f + ::tanhf(0.7978845608028654f * (value + 0.044715f * value * value * value)));
    default:
        return value;
    }
}

template <typename Value>
__global__ void contiguous_unary_kernel(Value* destination, const Value* source, std::int64_t elements, int operation) {
    const std::int64_t stride = static_cast<std::int64_t>(blockDim.x) * gridDim.x;
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += stride) {
        destination[index] =
            store_number<Value>(static_cast<double>(apply_unary(to_float_value(source[index]), operation)));
    }
}

template <typename Value>
__global__ void scalar_comparison_kernel(tensor::TensorView output, tensor::TensorView input, std::int64_t elements,
                                         double scalar, int operation, bool scalar_first) {
    const auto* source = static_cast<const Value*>(input.data);
    auto* destination = static_cast<bool*>(output.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const double value = load_number(source, tensor_offset(input, linear));
        const double x = scalar_first ? scalar : value;
        const double y = scalar_first ? value : scalar;
        bool result = false;
        if (operation == 4)
            result = x < y;
        if (operation == 5)
            result = x <= y;
        if (operation == 6)
            result = x > y;
        if (operation == 7)
            result = x >= y;
        if (operation == 10)
            result = x == y;
        if (operation == 11)
            result = x != y;
        destination[tensor_offset(output, linear)] = result;
    }
}

} // namespace

tensor::DenseTensor unary_cuda(const tensor::DenseTensor& source, int operation, double first, double second) {
    source.require_dense();
    if (source.is_cpu())
        return host::unary(source, operation, first, second);
    if (!source.is_cuda()) {
        throw std::invalid_argument("native unary CUDA op requires a CUDA tensor");
    }
    const bool boolean_output = operation == 8 || operation == 25 || operation == 26;
    auto options = source.options().dtype(boolean_output ? tensor::kBool : source.scalar_type());
    auto output = empty(source.sizes(), options);
    const auto [blocks, threads] = launch_geometry(source.numel());
    const auto stream = current_stream(source.get_device()).stream();
    const bool contiguous_unary =
        contiguous_unary_operation(operation) &&
        (source.scalar_type() == tensor::kFloat32 || source.scalar_type() == tensor::kFloat16 ||
         source.scalar_type() == tensor::kBFloat16) &&
        source.is_contiguous() && output.is_contiguous();
    auto launch = [&]<typename Value>() {
        if (contiguous_unary) {
            contiguous_unary_kernel<Value><<<blocks, threads, 0, stream>>>(static_cast<Value*>(output.data_ptr()),
                                                                           static_cast<const Value*>(source.data_ptr()),
                                                                           source.numel(), operation);
        } else if (boolean_output) {
            unary_bool_kernel<Value><<<blocks, threads, 0, stream>>>(output.view_descriptor(), source.view_descriptor(),
                                                                     source.numel(), operation);
        } else {
            unary_kernel<Value><<<blocks, threads, 0, stream>>>(output.view_descriptor(), source.view_descriptor(),
                                                                source.numel(), operation, first, second);
        }
    };
    dispatch_numeric(source.scalar_type(), launch);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

tensor::DenseTensor binary_cuda(const tensor::DenseTensor& left_source, const tensor::DenseTensor& right_source,
                                int operation) {
    left_source.require_dense();
    right_source.require_dense();
    if (left_source.device() != right_source.device())
        throw std::invalid_argument("binary tensor devices do not match");
    if (left_source.is_cpu())
        return host::binary(left_source, right_source, operation);
    if (!left_source.is_cuda() || !right_source.is_cuda()) {
        throw std::invalid_argument("native binary CUDA op requires CUDA tensors");
    }
    const auto type = promote(left_source.scalar_type(), right_source.scalar_type());
    auto left = left_source.scalar_type() == type ? left_source : left_source.to(type);
    auto right = right_source.scalar_type() == type ? right_source : right_source.to(type);
    const auto shape = broadcast_shape(left, right);
    const bool comparison = operation >= 4 && operation <= 7 || operation == 10 || operation == 11;
    auto output = empty(shape, left.options().dtype(comparison ? tensor::kBool : type));
    const auto left_view = align_for_broadcast(left, shape);
    const auto right_view = align_for_broadcast(right, shape);
    const auto [blocks, threads] = launch_geometry(output.numel());
    const auto stream = current_stream(left.get_device()).stream();
    const bool contiguous_binary =
        operation >= 0 && operation <= 3 &&
        (type == tensor::kFloat32 || type == tensor::kFloat16 || type == tensor::kBFloat16) &&
        same_shape(left, right) && left.is_contiguous() && right.is_contiguous() && output.is_contiguous();
    auto launch = [&]<typename Value>() {
        if (contiguous_binary) {
            contiguous_binary_kernel<Value><<<blocks, threads, 0, stream>>>(
                static_cast<Value*>(output.data_ptr()), static_cast<const Value*>(left.data_ptr()),
                static_cast<const Value*>(right.data_ptr()), output.numel(), operation);
        } else if (comparison) {
            comparison_kernel<Value><<<blocks, threads, 0, stream>>>(output.view_descriptor(), left_view, right_view,
                                                                     output.numel(), operation);
        } else {
            binary_kernel<Value><<<blocks, threads, 0, stream>>>(output.view_descriptor(), left_view, right_view,
                                                                 output.numel(), operation);
        }
    };
    dispatch_numeric(type, launch);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

tensor::DenseTensor scalar_binary_cuda(const tensor::DenseTensor& left, double right, int operation,
                                       bool scalar_first) {
    left.require_dense();
    if (left.is_cpu())
        return host::scalar(left, right, operation, scalar_first);
    if (!left.is_cuda()) {
        throw std::invalid_argument("native scalar CUDA op requires a CUDA tensor");
    }
    const bool comparison = operation >= 4 && operation <= 7 || operation == 10 || operation == 11;
    auto output = empty(left.sizes(), left.options().dtype(comparison ? tensor::kBool : left.scalar_type()));
    const auto [blocks, threads] = launch_geometry(left.numel());
    const auto stream = current_stream(left.get_device()).stream();
    const bool contiguous_scalar = operation >= 0 && operation <= 3 &&
                                   (left.scalar_type() == tensor::kFloat32 || left.scalar_type() == tensor::kFloat16 ||
                                    left.scalar_type() == tensor::kBFloat16) &&
                                   left.is_contiguous() && output.is_contiguous() &&
                                   static_cast<double>(static_cast<float>(right)) == right;
    auto launch = [&]<typename Value>() {
        if (contiguous_scalar) {
            contiguous_scalar_kernel<Value><<<blocks, threads, 0, stream>>>(
                static_cast<Value*>(output.data_ptr()), static_cast<const Value*>(left.data_ptr()), left.numel(), right,
                operation, scalar_first);
        } else if (comparison) {
            scalar_comparison_kernel<Value><<<blocks, threads, 0, stream>>>(
                output.view_descriptor(), left.view_descriptor(), left.numel(), right, operation, scalar_first);
        } else {
            scalar_binary_kernel<Value><<<blocks, threads, 0, stream>>>(
                output.view_descriptor(), left.view_descriptor(), left.numel(), right, operation, scalar_first);
        }
    };
    dispatch_numeric(left.scalar_type(), launch);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

} // namespace tyloi::cuda

namespace tyloi::tensor {

DenseTensor operator+(const DenseTensor& left, const DenseTensor& right) { return cuda::binary_cuda(left, right, 0); }
DenseTensor operator+(const DenseTensor& left, double right) { return cuda::scalar_binary_cuda(left, right, 0); }
DenseTensor operator+(double left, const DenseTensor& right) { return cuda::scalar_binary_cuda(right, left, 0, true); }
DenseTensor operator-(const DenseTensor& left, const DenseTensor& right) { return cuda::binary_cuda(left, right, 1); }
DenseTensor operator-(const DenseTensor& left, double right) { return cuda::scalar_binary_cuda(left, right, 1); }
DenseTensor operator-(double left, const DenseTensor& right) { return cuda::scalar_binary_cuda(right, left, 1, true); }
DenseTensor operator-(const DenseTensor& value) { return cuda::scalar_binary_cuda(value, -1.0, 2); }
DenseTensor operator*(const DenseTensor& left, const DenseTensor& right) { return cuda::binary_cuda(left, right, 2); }
DenseTensor operator*(const DenseTensor& left, double right) { return cuda::scalar_binary_cuda(left, right, 2); }
DenseTensor operator*(double left, const DenseTensor& right) { return cuda::scalar_binary_cuda(right, left, 2, true); }
DenseTensor operator/(const DenseTensor& left, const DenseTensor& right) { return cuda::binary_cuda(left, right, 3); }
DenseTensor operator/(const DenseTensor& left, double right) { return cuda::scalar_binary_cuda(left, right, 3); }
DenseTensor operator/(double left, const DenseTensor& right) { return cuda::scalar_binary_cuda(right, left, 3, true); }
DenseTensor operator<(const DenseTensor& left, const DenseTensor& right) { return cuda::binary_cuda(left, right, 4); }
DenseTensor operator<(const DenseTensor& left, double right) { return cuda::scalar_binary_cuda(left, right, 4); }
DenseTensor operator<=(const DenseTensor& left, const DenseTensor& right) { return cuda::binary_cuda(left, right, 5); }
DenseTensor operator<=(const DenseTensor& left, double right) { return cuda::scalar_binary_cuda(left, right, 5); }
DenseTensor operator>(const DenseTensor& left, const DenseTensor& right) { return cuda::binary_cuda(left, right, 6); }
DenseTensor operator>(const DenseTensor& left, double right) { return cuda::scalar_binary_cuda(left, right, 6); }
DenseTensor operator>=(const DenseTensor& left, const DenseTensor& right) { return cuda::binary_cuda(left, right, 7); }
DenseTensor operator>=(const DenseTensor& left, double right) { return cuda::scalar_binary_cuda(left, right, 7); }
DenseTensor operator&(const DenseTensor& left, const DenseTensor& right) { return cuda::binary_cuda(left, right, 8); }
DenseTensor operator|(const DenseTensor& left, const DenseTensor& right) { return cuda::binary_cuda(left, right, 9); }
DenseTensor operator~(const DenseTensor& value) { return value.logical_not(); }
DenseTensor operator==(const DenseTensor& left, const DenseTensor& right) { return left.eq(right); }
DenseTensor operator==(const DenseTensor& left, double right) { return left.eq(right); }
DenseTensor operator!=(const DenseTensor& left, const DenseTensor& right) { return left.ne(right); }
DenseTensor operator!=(const DenseTensor& left, double right) { return left.ne(right); }

} // namespace tyloi::tensor

namespace tyloi::cuda {

tensor::DenseTensor sin(const tensor::DenseTensor& input) { return unary_cuda(input, 9); }
tensor::DenseTensor cos(const tensor::DenseTensor& input) { return unary_cuda(input, 10); }
tensor::DenseTensor sigmoid(const tensor::DenseTensor& input) { return unary_cuda(input, 11); }
tensor::DenseTensor tanh(const tensor::DenseTensor& input) { return unary_cuda(input, 12); }
tensor::DenseTensor relu(const tensor::DenseTensor& input) { return unary_cuda(input, 13); }
tensor::DenseTensor rsqrt(const tensor::DenseTensor& input) { return unary_cuda(input, 14); }
tensor::DenseTensor reciprocal(const tensor::DenseTensor& input) { return unary_cuda(input, 15); }
tensor::DenseTensor ceil(const tensor::DenseTensor& input) { return unary_cuda(input, 16); }
tensor::DenseTensor softplus(const tensor::DenseTensor& input) { return unary_cuda(input, 17); }
tensor::DenseTensor log(const tensor::DenseTensor& input) { return unary_cuda(input, 18); }
tensor::DenseTensor log1p(const tensor::DenseTensor& input) { return unary_cuda(input, 19); }
tensor::DenseTensor log2(const tensor::DenseTensor& input) { return unary_cuda(input, 20); }
tensor::DenseTensor exp2(const tensor::DenseTensor& input) { return unary_cuda(input, 21); }
tensor::DenseTensor silu(const tensor::DenseTensor& input) { return unary_cuda(input, 22); }
tensor::DenseTensor gelu(const tensor::DenseTensor& input, const std::string& approximation) {
    if (approximation != "none" && approximation != "tanh")
        throw std::invalid_argument("unknown GELU approximation");
    return unary_cuda(input, approximation == "tanh" ? 27 : 23);
}
tensor::DenseTensor exp(const tensor::DenseTensor& input) { return unary_cuda(input, 2); }
tensor::DenseTensor sqrt(const tensor::DenseTensor& input) { return unary_cuda(input, 3); }
tensor::DenseTensor pow(const tensor::DenseTensor& input, double exponent) { return unary_cuda(input, 24, exponent); }
tensor::DenseTensor pow(const tensor::DenseTensor& input, const tensor::DenseTensor& exponent) {
    return binary_cuda(input, exponent, 12);
}
tensor::DenseTensor remainder(const tensor::DenseTensor& input, double divisor) {
    return unary_cuda(input, 7, divisor);
}
tensor::DenseTensor clamp(const tensor::DenseTensor& input, double minimum, double maximum) {
    return unary_cuda(input, 4, minimum, maximum);
}
tensor::DenseTensor clamp_min(const tensor::DenseTensor& input, double minimum) {
    return unary_cuda(input, 5, minimum);
}
tensor::DenseTensor clamp_max(const tensor::DenseTensor& input, double maximum) {
    return unary_cuda(input, 6, maximum);
}
tensor::DenseTensor isfinite(const tensor::DenseTensor& input) { return unary_cuda(input, 25); }
tensor::DenseTensor isneginf(const tensor::DenseTensor& input) { return unary_cuda(input, 26); }
} // namespace tyloi::cuda
