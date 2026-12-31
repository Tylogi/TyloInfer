#include "host.h"
#include "ops_common.cuh"
#include "engine/backends/cuda/kernels/copy_bytes.cuh"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"

#include <algorithm>
#include <cmath>
#include <random>
#include <stdexcept>
#include <vector>

namespace tyloi::cuda::native_ops_detail {
std::atomic<std::int64_t> native_random_seed{0};
}

namespace tyloi::cuda {
using namespace native_ops_detail;
namespace {
template <typename Value>
__global__ void arange_kernel(Value* output, std::int64_t elements, double start, double step) {
    for (std::int64_t index = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; index < elements;
         index += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        output[index] = store_number<Value>(start + step * static_cast<double>(index));
    }
}

template <typename Value>
__global__ void where_kernel(tensor::TensorView output, tensor::TensorView condition, tensor::TensorView yes,
                             tensor::TensorView no, std::int64_t elements) {
    auto* destination = static_cast<Value*>(output.data);
    const auto* selected = static_cast<const bool*>(condition.data);
    const auto* yes_values = static_cast<const Value*>(yes.data);
    const auto* no_values = static_cast<const Value*>(no.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        destination[linear] = selected[tensor_offset(condition, linear)] ? yes_values[tensor_offset(yes, linear)]
                                                                         : no_values[tensor_offset(no, linear)];
    }
}

// The pointers and byte offsets become graph kernel parameters. Keeping them
// inline avoids a device-side descriptor buffer and a host copy on replay.
struct CatPacket {
    static constexpr std::size_t capacity = 32;
    const unsigned char* inputs[capacity];
    std::size_t offsets[capacity + 1];
};

__global__ void cat_contiguous_kernel(unsigned char* output, CatPacket packet) {
    const auto row = blockIdx.y;
    const auto begin = packet.offsets[row];
    const auto bytes = packet.offsets[row + 1] - begin;
    if (bytes)
        copy_bytes(output + begin, packet.inputs[row], bytes,
                   static_cast<std::size_t>(blockIdx.x) * blockDim.x + threadIdx.x,
                   static_cast<std::size_t>(blockDim.x) * gridDim.x);
}

bool capture_contiguous_cat(tensor::DenseTensor& output, std::span<const tensor::DenseTensor> tensors,
                            std::int64_t dimension) {
    if (!output.is_cuda() || tensors.size() < 2 || !output.numel())
        return false;
    for (std::int64_t axis = 0; axis < dimension; ++axis)
        if (output.size(axis) != 1)
            return false;
    for (const auto& tensor : tensors)
        if (tensor.device() != output.device() || tensor.scalar_type() != output.scalar_type() ||
            !tensor.is_contiguous())
            return false;
    DeviceGuard guard(output.get_device());
    const auto stream = current_stream(output.get_device());
    cudaStreamCaptureStatus capture;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    if (capture == cudaStreamCaptureStatusNone)
        return false;

    const auto address = reinterpret_cast<std::uintptr_t>(stream.stream());
    output.record_stream(address, stream.lifetime());
    std::size_t offset = 0;
    while (!tensors.empty()) {
        const auto count = std::min(tensors.size(), CatPacket::capacity);
        CatPacket packet{};
        packet.offsets[0] = offset;
        std::size_t largest = 0;
        for (std::size_t i = 0; i < count; ++i) {
            const auto& input = tensors[i];
            const std::size_t bytes = input.nbytes();
            if (bytes) {
                input.record_stream(address, stream.lifetime());
                packet.inputs[i] = input.data_ptr<unsigned char>();
                largest = std::max(largest, bytes);
            }
            offset += bytes;
            packet.offsets[i + 1] = offset;
        }
        if (largest) {
            const auto blocks = std::min<std::size_t>((largest - 1) / 4096 + 1, 2147483647u);
            const dim3 grid(static_cast<unsigned>(blocks), static_cast<unsigned>(count));
            cat_contiguous_kernel<<<grid, 256, 0, stream.stream()>>>(output.data_ptr<unsigned char>(), packet);
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
        }
        tensors = tensors.subspan(count);
    }
    return true;
}

} // namespace

void manual_seed(std::int64_t seed) { native_random_seed.store(seed, std::memory_order_relaxed); }

tensor::DenseTensor cat(std::span<const tensor::DenseTensor> tensors, std::int64_t dimension) {
    if (tensors.empty())
        throw std::invalid_argument("cat requires at least one tensor");
    for (const auto& tensor : tensors)
        tensor.require_dense();
    const auto selected = normalize_dimension(dimension, tensors.front().dim());
    auto shape = tensors.front().sizes().vec();
    shape[selected] = 0;
    for (const auto& tensor : tensors) {
        if (tensor.dim() != tensors.front().dim()) {
            throw std::invalid_argument("cat tensor ranks differ");
        }
        for (std::int64_t axis = 0; axis < tensor.dim(); ++axis) {
            if (axis != static_cast<std::int64_t>(selected) && tensor.size(axis) != tensors.front().size(axis)) {
                throw std::invalid_argument("cat non-concatenated extents differ");
            }
        }
        shape[selected] += tensor.size(static_cast<std::int64_t>(selected));
    }
    auto output = empty(shape, tensors.front().options());
    if (capture_contiguous_cat(output, tensors, selected))
        return output;
    std::int64_t offset = 0;
    for (const auto& tensor : tensors) {
        auto value = tensor.device() == output.device() && tensor.scalar_type() == output.scalar_type()
                         ? tensor
                         : tensor.to(output.device(), output.scalar_type());
        output.narrow(static_cast<std::int64_t>(selected), offset, value.size(static_cast<std::int64_t>(selected)))
            .copy_(value);
        offset += value.size(static_cast<std::int64_t>(selected));
    }
    return output;
}

tensor::DenseTensor cat(std::initializer_list<tensor::DenseTensor> tensors, std::int64_t dimension) {
    return cat(std::span<const tensor::DenseTensor>(tensors.begin(), tensors.size()), dimension);
}

tensor::DenseTensor cat(const std::vector<tensor::DenseTensor>& tensors, std::int64_t dimension) {
    return cat(std::span<const tensor::DenseTensor>(tensors), dimension);
}

tensor::DenseTensor stack(std::span<const tensor::DenseTensor> tensors, std::int64_t dimension) {
    if (tensors.empty())
        throw std::invalid_argument("stack requires at least one tensor");
    for (const auto& tensor : tensors)
        tensor.require_dense();
    auto selected = dimension;
    if (selected < 0)
        selected += tensors.front().dim() + 1;
    if (selected < 0 || selected > tensors.front().dim()) {
        throw std::out_of_range("stack dimension is out of range");
    }
    std::vector<tensor::DenseTensor> expanded;
    expanded.reserve(tensors.size());
    for (const auto& tensor : tensors)
        expanded.push_back(tensor.unsqueeze(selected));
    return cat(expanded, selected);
}

tensor::DenseTensor stack(std::initializer_list<tensor::DenseTensor> tensors, std::int64_t dimension) {
    return stack(std::span<const tensor::DenseTensor>(tensors.begin(), tensors.size()), dimension);
}

tensor::DenseTensor stack(const std::vector<tensor::DenseTensor>& tensors, std::int64_t dimension) {
    return stack(std::span<const tensor::DenseTensor>(tensors), dimension);
}

tensor::DenseTensor arange(std::int64_t start, std::int64_t end, std::int64_t step,
                           const tensor::TensorOptions& options) {
    if (step == 0)
        throw std::invalid_argument("arange step cannot be zero");
    const auto distance = end - start;
    const auto elements = distance == 0 || (distance > 0) != (step > 0)
                              ? 0
                              : (std::llabs(distance) + std::llabs(step) - 1) / std::llabs(step);
    auto output = empty({elements}, options);
    if (!output.is_cuda()) {
        for (std::int64_t index = 0; index < elements; ++index) {
            switch (output.scalar_type()) {
            case tensor::kInt64:
                output.data_ptr<std::int64_t>()[index] = start + index * step;
                break;
            case tensor::kInt32:
                output.data_ptr<std::int32_t>()[index] = static_cast<std::int32_t>(start + index * step);
                break;
            case tensor::kFloat32:
                output.data_ptr<float>()[index] = static_cast<float>(start + index * step);
                break;
            case tensor::kFloat64:
                output.data_ptr<double>()[index] = static_cast<double>(start + index * step);
                break;
            default:
                throw std::invalid_argument("CPU arange dtype is unsupported");
            }
        }
        return output;
    }
    const auto [blocks, threads] = launch_geometry(elements);
    const auto stream = current_stream(output.get_device()).stream();
    auto launch = [&]<typename Value>() {
        arange_kernel<Value><<<blocks, threads, 0, stream>>>(output.data_ptr<Value>(), elements,
                                                             static_cast<double>(start), static_cast<double>(step));
    };
    dispatch_numeric(output.scalar_type(), launch);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

tensor::DenseTensor arange(std::int64_t start, std::int64_t end, const tensor::TensorOptions& options) {
    return arange(start, end, 1, options);
}

tensor::DenseTensor arange(std::int64_t end, const tensor::TensorOptions& options) {
    return arange(0, end, 1, options);
}

tensor::DenseTensor randn(std::span<const std::int64_t> shape, const tensor::TensorOptions& options) {
    const auto elements = std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<>());
    std::mt19937_64 generator(static_cast<std::uint64_t>(native_random_seed.fetch_add(1, std::memory_order_relaxed)));
    std::normal_distribution<float> distribution(0.0f, 1.0f);
    std::vector<float> values(static_cast<std::size_t>(elements));
    for (auto& value : values)
        value = distribution(generator);
    auto result = tensor(values, tensor::TensorOptions{}.dtype(tensor::kFloat32).device(options.target_device()));
    return result.to(options.scalar_type()).reshape(shape);
}

tensor::DenseTensor randn(std::initializer_list<std::int64_t> shape, const tensor::TensorOptions& options) {
    return randn(std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}

tensor::DenseTensor randint(std::int64_t low, std::int64_t high, std::span<const std::int64_t> shape,
                            const tensor::TensorOptions& options) {
    if (high <= low)
        throw std::invalid_argument("randint range is empty");
    const auto elements = std::accumulate(shape.begin(), shape.end(), std::int64_t{1}, std::multiplies<>());
    std::mt19937_64 generator(static_cast<std::uint64_t>(native_random_seed.fetch_add(1, std::memory_order_relaxed)));
    std::uniform_int_distribution<std::int64_t> distribution(low, high - 1);
    std::vector<std::int64_t> values(static_cast<std::size_t>(elements));
    for (auto& value : values)
        value = distribution(generator);
    auto result = tensor(values, tensor::TensorOptions{}.dtype(tensor::kInt64).device(options.target_device()));
    return result.to(options.scalar_type()).reshape(shape);
}

tensor::DenseTensor randint(std::int64_t high, std::span<const std::int64_t> shape,
                            const tensor::TensorOptions& options) {
    return randint(0, high, shape, options);
}

tensor::DenseTensor randperm(std::int64_t size, const tensor::TensorOptions& options) {
    std::vector<std::int64_t> values(static_cast<std::size_t>(size));
    std::iota(values.begin(), values.end(), 0);
    std::mt19937_64 generator(static_cast<std::uint64_t>(native_random_seed.fetch_add(1, std::memory_order_relaxed)));
    std::shuffle(values.begin(), values.end(), generator);
    return tensor(values, tensor::TensorOptions{}.dtype(tensor::kInt64).device(options.target_device()))
        .to(options.scalar_type());
}

tensor::DenseTensor where(const tensor::DenseTensor& condition_source, const tensor::DenseTensor& yes_source,
                          const tensor::DenseTensor& no_source) {
    condition_source.require_dense();
    yes_source.require_dense();
    no_source.require_dense();
    if (yes_source.is_cpu())
        return host::where(condition_source, yes_source, no_source);
    auto shape = broadcast_shape(yes_source, no_source);
    // The condition can introduce token or batch axes absent from both
    // alternatives. Expanding is a view; no candidate data is materialized.
    shape = broadcast_shape(yes_source.expand(shape), condition_source);
    auto type = promote(yes_source.scalar_type(), no_source.scalar_type());
    auto yes = yes_source.to(yes_source.device(), type);
    auto no = no_source.to(yes.device(), type);
    auto condition = condition_source.to(yes.device(), tensor::kBool);
    auto output = empty(shape, yes.options());
    const auto yes_view = align_for_broadcast(yes, shape);
    const auto no_view = align_for_broadcast(no, shape);
    const auto condition_view = align_for_broadcast(condition, shape);
    const auto [blocks, threads] = launch_geometry(output.numel());
    const auto stream = current_stream(output.get_device()).stream();
    auto launch = [&]<typename Value>() {
        where_kernel<Value><<<blocks, threads, 0, stream>>>(output.view_descriptor(), condition_view, yes_view, no_view,
                                                            output.numel());
    };
    dispatch_numeric(type, launch);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

tensor::DenseTensor where(const tensor::DenseTensor& condition, const tensor::DenseTensor& yes, double no) {
    condition.require_dense();
    yes.require_dense();
    return where(condition, yes, full_like(yes, no));
}

tensor::DenseTensor where(const tensor::DenseTensor& condition, double yes, const tensor::DenseTensor& no) {
    condition.require_dense();
    no.require_dense();
    return where(condition, full_like(no, yes), no);
}

} // namespace tyloi::cuda
