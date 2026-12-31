#include "host.h"
#include "ops_common.cuh"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/device.h"

#include <cub/cub.cuh>

#include <numeric>
#include <stdexcept>
#include <vector>

namespace tyloi::cuda {
using namespace native_ops_detail;
namespace {
__global__ void upload_decode_positions_kernel(std::int64_t* device, const std::int64_t* packet, std::int64_t rows) {
    for (auto row = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; row < rows;
         row += std::int64_t(blockDim.x) * gridDim.x) {
        const auto position = packet[rows + row];
        device[row] = packet[row];
        device[rows + row] = position;
        device[2 * rows + row] = packet[2 * rows + row];
        if (auto* destination = reinterpret_cast<std::int64_t*>(packet[3 * rows + row]))
            *destination = position;
    }
}

template <typename Index> __device__ std::int64_t load_index(const Index* indices, std::int64_t offset) {
    return static_cast<std::int64_t>(indices[offset]);
}

template <typename Index>
__global__ void index_select_dim0_contiguous_vec16_kernel(uint4* __restrict__ output, const uint4* __restrict__ source,
                                                          const Index* __restrict__ indices, std::int64_t packs_per_row,
                                                          std::int64_t total_packs) {
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < total_packs;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const auto output_row = linear / packs_per_row;
        const auto pack = linear - output_row * packs_per_row;
        const auto source_row = load_index(indices, output_row);
        output[linear] = source[source_row * packs_per_row + pack];
    }
}

template <typename Value, typename Index>
__global__ void index_select_kernel(tensor::TensorView output, tensor::TensorView source, tensor::TensorView indices,
                                    std::int64_t elements, int dimension) {
    auto* destination = static_cast<Value*>(output.data);
    const auto* input = static_cast<const Value*>(source.data);
    const auto* selected = static_cast<const Index*>(indices.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        auto residual = linear;
        std::int64_t source_offset = 0;
        for (std::size_t reverse = output.rank; reverse > 0; --reverse) {
            const auto axis = reverse - 1;
            auto coordinate = residual % output.sizes[axis];
            residual /= output.sizes[axis];
            if (static_cast<int>(axis) == dimension) {
                coordinate = load_index(selected, coordinate);
            }
            source_offset += coordinate * source.strides[axis];
        }
        destination[linear] = input[source_offset];
    }
}

template <typename Value, typename Index>
__global__ void gather_kernel(tensor::TensorView output, tensor::TensorView source, tensor::TensorView indices,
                              std::int64_t elements, int dimension) {
    auto* destination = static_cast<Value*>(output.data);
    const auto* input = static_cast<const Value*>(source.data);
    const auto* selected = static_cast<const Index*>(indices.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        auto residual = linear;
        std::int64_t source_offset = 0;
        for (std::size_t reverse = output.rank; reverse > 0; --reverse) {
            const auto axis = reverse - 1;
            auto coordinate = residual % output.sizes[axis];
            residual /= output.sizes[axis];
            if (static_cast<int>(axis) == dimension) {
                coordinate = load_index(selected, tensor_offset(indices, linear));
            }
            source_offset += coordinate * source.strides[axis];
        }
        destination[linear] = input[source_offset];
    }
}

template <typename Value>
__global__ void repeat_kernel(tensor::TensorView output, tensor::TensorView source, std::int64_t elements) {
    auto* destination = static_cast<Value*>(output.data);
    const auto* input = static_cast<const Value*>(source.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        auto residual = linear;
        std::int64_t source_offset = 0;
        for (std::size_t reverse = output.rank; reverse > 0; --reverse) {
            const auto axis = reverse - 1;
            const auto coordinate = residual % output.sizes[axis];
            residual /= output.sizes[axis];
            source_offset += (coordinate % source.sizes[axis]) * source.strides[axis];
        }
        destination[linear] = input[source_offset];
    }
}

template <typename Value>
__global__ void repeat_interleave_kernel(tensor::TensorView output, tensor::TensorView source, std::int64_t elements,
                                         int dimension, std::int64_t repeats) {
    auto* destination = static_cast<Value*>(output.data);
    const auto* input = static_cast<const Value*>(source.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        auto residual = linear;
        std::int64_t source_offset = 0;
        for (std::size_t reverse = output.rank; reverse > 0; --reverse) {
            const auto axis = reverse - 1;
            auto coordinate = residual % output.sizes[axis];
            residual /= output.sizes[axis];
            if (static_cast<int>(axis) == dimension)
                coordinate /= repeats;
            source_offset += coordinate * source.strides[axis];
        }
        destination[linear] = input[source_offset];
    }
}

template <typename Value> __device__ void atomic_add_16bit(Value* destination, Value value) {
    const auto address = reinterpret_cast<std::uintptr_t>(destination);
    auto* word = reinterpret_cast<unsigned int*>(address & ~std::uintptr_t{3});
    const bool upper = (address & std::uintptr_t{2}) != 0;
    unsigned int observed = *word;
    unsigned int expected = 0;
    do {
        expected = observed;
        const auto bits = static_cast<std::uint16_t>(upper ? expected >> 16 : expected & 0xffffU);
        Value current;
        if constexpr (std::is_same_v<Value, __half>) {
            current = __ushort_as_half(bits);
        } else {
            current = __ushort_as_bfloat16(bits);
        }
        const auto sum = store_number<Value>(load_number(&current, 0) + load_number(&value, 0));
        std::uint16_t sum_bits = 0;
        if constexpr (std::is_same_v<Value, __half>) {
            sum_bits = __half_as_ushort(sum);
        } else {
            sum_bits = __bfloat16_as_ushort(sum);
        }
        const auto replacement = upper ? (expected & 0x0000ffffU) | (static_cast<unsigned int>(sum_bits) << 16)
                                       : (expected & 0xffff0000U) | static_cast<unsigned int>(sum_bits);
        observed = atomicCAS(word, expected, replacement);
    } while (observed != expected);
}

template <typename Value> __device__ void atomic_add_value(Value* destination, Value value) {
    if constexpr (std::is_same_v<Value, float>) {
        atomicAdd(destination, value);
    } else if constexpr (std::is_same_v<Value, double>) {
        atomicAdd(destination, value);
    } else if constexpr (std::is_same_v<Value, int>) {
        atomicAdd(destination, value);
    } else if constexpr (std::is_same_v<Value, unsigned int>) {
        atomicAdd(destination, value);
    } else if constexpr (std::is_same_v<Value, unsigned long long>) {
        atomicAdd(destination, value);
    } else if constexpr (std::is_same_v<Value, std::int64_t>) {
        atomicAdd(reinterpret_cast<unsigned long long*>(destination), static_cast<unsigned long long>(value));
    } else if constexpr (std::is_same_v<Value, __half>) {
#if __CUDA_ARCH__ >= 700
        atomicAdd(destination, value);
#else
        atomic_add_16bit(destination, value);
#endif
    } else if constexpr (std::is_same_v<Value, __nv_bfloat16>) {
#if __CUDA_ARCH__ >= 800
        atomicAdd(destination, value);
#else
        atomic_add_16bit(destination, value);
#endif
    }
}

template <typename Value, typename Index>
__global__ void scatter_kernel(tensor::TensorView destination, tensor::TensorView indices, tensor::TensorView source,
                               std::int64_t elements, int dimension, bool add) {
    auto* output = static_cast<Value*>(destination.data);
    const auto* input = static_cast<const Value*>(source.data);
    const auto* selected = static_cast<const Index*>(indices.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        auto residual = linear;
        std::int64_t destination_offset = 0;
        for (std::size_t reverse = source.rank; reverse > 0; --reverse) {
            const auto axis = reverse - 1;
            auto coordinate = residual % source.sizes[axis];
            residual /= source.sizes[axis];
            if (static_cast<int>(axis) == dimension) {
                coordinate = load_index(selected, tensor_offset(indices, linear));
            }
            destination_offset += coordinate * destination.strides[axis];
        }
        const auto value = input[tensor_offset(source, linear)];
        if (add)
            atomic_add_value(output + destination_offset, value);
        else
            output[destination_offset] = value;
    }
}

template <typename Value, typename Index>
__global__ void index_copy_kernel(tensor::TensorView destination, tensor::TensorView indices, tensor::TensorView source,
                                  std::int64_t elements, int dimension) {
    auto* output = static_cast<Value*>(destination.data);
    const auto* input = static_cast<const Value*>(source.data);
    const auto* selected = static_cast<const Index*>(indices.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        auto residual = linear;
        std::int64_t destination_offset = 0;
        for (std::size_t reverse = source.rank; reverse > 0; --reverse) {
            const auto axis = reverse - 1;
            auto coordinate = residual % source.sizes[axis];
            residual /= source.sizes[axis];
            if (static_cast<int>(axis) == dimension) {
                coordinate = load_index(selected, coordinate);
            }
            destination_offset += coordinate * destination.strides[axis];
        }
        output[destination_offset] = input[tensor_offset(source, linear)];
    }
}

template <typename Value, typename Index>
__global__ void index_fill_kernel(tensor::TensorView destination, tensor::TensorView iteration,
                                  tensor::TensorView indices, std::int64_t elements, int dimension, double fill) {
    auto* output = static_cast<Value*>(destination.data);
    const auto* selected = static_cast<const Index*>(indices.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        auto residual = linear;
        std::int64_t destination_offset = 0;
        for (std::size_t reverse = iteration.rank; reverse > 0; --reverse) {
            const auto axis = reverse - 1;
            auto coordinate = residual % iteration.sizes[axis];
            residual /= iteration.sizes[axis];
            if (static_cast<int>(axis) == dimension) {
                coordinate = load_index(selected, coordinate);
            }
            destination_offset += coordinate * destination.strides[axis];
        }
        output[destination_offset] = store_number<Value>(fill);
    }
}

template <typename Value>
__global__ void masked_fill_kernel(tensor::TensorView destination, tensor::TensorView mask, std::int64_t elements,
                                   double fill) {
    auto* output = static_cast<Value*>(destination.data);
    const auto* selected = static_cast<const bool*>(mask.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        if (selected[tensor_offset(mask, linear)]) {
            output[tensor_offset(destination, linear)] = store_number<Value>(fill);
        }
    }
}

template <typename Function> void dispatch_index_type(tensor::ScalarType type, Function&& function) {
    if (type == tensor::kInt64)
        function.template operator()<std::int64_t>();
    else if (type == tensor::kInt32)
        function.template operator()<std::int32_t>();
    else
        throw std::invalid_argument("index tensor must be int32 or int64");
}

} // namespace

void upload_decode_positions_cuda(std::int64_t* device, const std::int64_t* packet, std::int64_t rows,
                                  cudaStream_t stream) {
    constexpr int threads = 128;
    const auto blocks = std::min<std::int64_t>(65535, (rows - 1) / threads + 1);
    upload_decode_positions_kernel<<<static_cast<unsigned>(blocks), threads, 0, stream>>>(device, packet, rows);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}

tensor::DenseTensor index_select_cuda(const tensor::DenseTensor& source, std::int64_t dimension,
                                      const tensor::DenseTensor& indices_source) {
    source.require_dense();
    indices_source.require_dense();
    if (source.is_cpu())
        return host::index_select(source, dimension, indices_source);
    if (!source.is_cuda() || indices_source.dim() != 1) {
        throw std::invalid_argument("index_select expects CUDA source and one-dimensional indices");
    }
    auto indices = indices_source.device() == source.device() ? contiguous(indices_source)
                                                              : contiguous(copy(indices_source, source.device()));
    const auto selected = normalize_dimension(dimension, source.dim());
    auto shape = source.sizes().vec();
    shape[selected] = indices.numel();
    auto output = empty(shape, source.options());
    const auto stream = current_stream(source.get_device()).stream();
    if (selected == 0 && source.is_contiguous() && source.size(0) > 0) {
        const auto row_bytes = static_cast<std::size_t>(source.numel() / source.size(0)) * source.element_size();
        const auto addresses =
            reinterpret_cast<std::uintptr_t>(source.data_ptr()) | reinterpret_cast<std::uintptr_t>(output.data_ptr());
        if (row_bytes >= sizeof(uint4) && row_bytes % sizeof(uint4) == 0 && (addresses & (alignof(uint4) - 1)) == 0) {
            const auto packs_per_row = static_cast<std::int64_t>(row_bytes / sizeof(uint4));
            const auto total_packs = indices.numel() * packs_per_row;
            const auto [blocks, threads] = launch_geometry(total_packs);
            auto launch_index = [&]<typename Index>() {
                index_select_dim0_contiguous_vec16_kernel<Index><<<blocks, threads, 0, stream>>>(
                    static_cast<uint4*>(output.data_ptr()), static_cast<const uint4*>(source.data_ptr()),
                    indices.data_ptr<Index>(), packs_per_row, total_packs);
            };
            dispatch_index_type(indices.scalar_type(), launch_index);
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
            return output;
        }
    }
    const auto [blocks, threads] = launch_geometry(output.numel());
    auto launch_value = [&]<typename Value>() {
        auto launch_index = [&]<typename Index>() {
            index_select_kernel<Value, Index>
                <<<blocks, threads, 0, stream>>>(output.view_descriptor(), source.view_descriptor(),
                                                 indices.view_descriptor(), output.numel(), static_cast<int>(selected));
        };
        dispatch_index_type(indices.scalar_type(), launch_index);
    };
    dispatch_numeric(source.scalar_type(), launch_value);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

tensor::DenseTensor gather_cuda(const tensor::DenseTensor& source, std::int64_t dimension,
                                const tensor::DenseTensor& indices_source) {
    source.require_dense();
    indices_source.require_dense();
    if (source.is_cpu())
        return host::gather(source, dimension, indices_source);
    if (!source.is_cuda() || source.dim() != indices_source.dim()) {
        throw std::invalid_argument("gather requires matching CUDA tensor ranks");
    }
    auto indices = indices_source.device() == source.device() ? contiguous(indices_source)
                                                              : contiguous(copy(indices_source, source.device()));
    const auto selected = normalize_dimension(dimension, source.dim());
    auto output = empty(indices.sizes(), source.options());
    const auto [blocks, threads] = launch_geometry(output.numel());
    const auto stream = current_stream(source.get_device()).stream();
    auto launch_value = [&]<typename Value>() {
        auto launch_index = [&]<typename Index>() {
            gather_kernel<Value, Index>
                <<<blocks, threads, 0, stream>>>(output.view_descriptor(), source.view_descriptor(),
                                                 indices.view_descriptor(), output.numel(), static_cast<int>(selected));
        };
        dispatch_index_type(indices.scalar_type(), launch_index);
    };
    dispatch_numeric(source.scalar_type(), launch_value);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

tensor::DenseTensor repeat_cuda(const tensor::DenseTensor& source, std::span<const std::int64_t> repeats) {
    source.require_dense();
    if (source.is_cpu())
        return host::repeat(source, repeats);
    if (!source.is_cuda() || repeats.size() < static_cast<std::size_t>(source.dim())) {
        throw std::invalid_argument("repeat geometry is invalid");
    }
    auto aligned = source;
    while (aligned.dim() < static_cast<std::int64_t>(repeats.size()))
        aligned = tensor::unsqueeze(aligned, 0);
    auto shape = aligned.sizes().vec();
    for (std::size_t index = 0; index < repeats.size(); ++index) {
        if (repeats[index] < 0)
            throw std::invalid_argument("repeat count cannot be negative");
        shape[index] *= repeats[index];
    }
    auto output = empty(shape, source.options());
    const auto [blocks, threads] = launch_geometry(output.numel());
    const auto stream = current_stream(source.get_device()).stream();
    auto launch = [&]<typename Value>() {
        repeat_kernel<Value>
            <<<blocks, threads, 0, stream>>>(output.view_descriptor(), aligned.view_descriptor(), output.numel());
    };
    dispatch_numeric(source.scalar_type(), launch);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

tensor::DenseTensor repeat_interleave_cuda(const tensor::DenseTensor& source, std::int64_t repeats,
                                           std::int64_t dimension) {
    source.require_dense();
    if (source.is_cpu())
        return host::repeat_interleave(source, repeats, dimension);
    if (!source.is_cuda() || repeats < 0) {
        throw std::invalid_argument("repeat_interleave geometry is invalid");
    }
    const auto selected = normalize_dimension(dimension, source.dim());
    auto shape = source.sizes().vec();
    shape[selected] *= repeats;
    auto output = empty(shape, source.options());
    const auto [blocks, threads] = launch_geometry(output.numel());
    const auto stream = current_stream(source.get_device()).stream();
    auto launch = [&]<typename Value>() {
        repeat_interleave_kernel<Value><<<blocks, threads, 0, stream>>>(
            output.view_descriptor(), source.view_descriptor(), output.numel(), static_cast<int>(selected), repeats);
    };
    dispatch_numeric(source.scalar_type(), launch);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

void scatter_cuda(tensor::DenseTensor& destination, std::int64_t dimension, const tensor::DenseTensor& index_source,
                  const tensor::DenseTensor& source_value, bool add) {
    destination.require_dense();
    index_source.require_dense();
    source_value.require_dense();
    if (!destination.is_cuda() || destination.scalar_type() != source_value.scalar_type() ||
        index_source.sizes() != source_value.sizes()) {
        throw std::invalid_argument("scatter tensor geometry or dtype mismatch");
    }
    if (add && destination.scalar_type() != tensor::kInt32 && destination.scalar_type() != tensor::kInt64 &&
        destination.scalar_type() != tensor::kFloat16 && destination.scalar_type() != tensor::kBFloat16 &&
        destination.scalar_type() != tensor::kFloat32 && destination.scalar_type() != tensor::kFloat64) {
        throw std::invalid_argument("native scatter_add supports int32, int64, FP16, BF16, FP32, and FP64");
    }
    auto index = contiguous(copy(index_source, destination.device()));
    auto source = contiguous(copy(source_value, destination.device()));
    const auto selected = normalize_dimension(dimension, destination.dim());
    const auto [blocks, threads] = launch_geometry(source.numel());
    const auto stream = current_stream(destination.get_device()).stream();
    auto launch_value = [&]<typename Value>() {
        auto launch_index = [&]<typename Index>() {
            scatter_kernel<Value, Index><<<blocks, threads, 0, stream>>>(
                destination.view_descriptor(), index.view_descriptor(), source.view_descriptor(), source.numel(),
                static_cast<int>(selected), add);
        };
        dispatch_index_type(index.scalar_type(), launch_index);
    };
    dispatch_numeric(destination.scalar_type(), launch_value);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}

void index_copy_cuda(tensor::DenseTensor& destination, std::int64_t dimension, const tensor::DenseTensor& index_source,
                     const tensor::DenseTensor& source_value) {
    destination.require_dense();
    index_source.require_dense();
    source_value.require_dense();
    if (destination.is_cpu())
        return host::index_copy(destination, dimension, index_source, source_value);
    if (!destination.is_cuda() || destination.scalar_type() != source_value.scalar_type()) {
        throw std::invalid_argument("index_copy tensor geometry or dtype mismatch");
    }
    auto index = contiguous(copy(index_source, destination.device()));
    auto source = contiguous(copy(source_value, destination.device()));
    const auto selected = normalize_dimension(dimension, destination.dim());
    if (source.size(static_cast<std::int64_t>(selected)) != index.numel()) {
        throw std::invalid_argument("index_copy source extent does not match indices");
    }
    const auto [blocks, threads] = launch_geometry(source.numel());
    const auto stream = current_stream(destination.get_device()).stream();
    auto launch_value = [&]<typename Value>() {
        auto launch_index = [&]<typename Index>() {
            index_copy_kernel<Value, Index>
                <<<blocks, threads, 0, stream>>>(destination.view_descriptor(), index.view_descriptor(),
                                                 source.view_descriptor(), source.numel(), static_cast<int>(selected));
        };
        dispatch_index_type(index.scalar_type(), launch_index);
    };
    dispatch_numeric(destination.scalar_type(), launch_value);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}

void index_fill_cuda(tensor::DenseTensor& destination, std::int64_t dimension, const tensor::DenseTensor& index_source,
                     double value) {
    destination.require_dense();
    index_source.require_dense();
    if (destination.is_cpu())
        return host::index_fill(destination, dimension, index_source, value);
    if (!destination.is_cuda())
        throw std::invalid_argument("index_fill requires CUDA tensor");
    auto index = contiguous(copy(index_source, destination.device()));
    const auto selected = normalize_dimension(dimension, destination.dim());
    auto indexed_shape = destination.sizes().vec();
    indexed_shape[selected] = index.numel();
    const auto elements =
        std::accumulate(indexed_shape.begin(), indexed_shape.end(), std::int64_t{1}, std::multiplies<>());
    auto indexed_view = tensor::make_contiguous_view(destination.data_ptr(), indexed_shape, destination.scalar_type(),
                                                     destination.device());
    const auto [blocks, threads] = launch_geometry(elements);
    const auto stream = current_stream(destination.get_device()).stream();
    auto launch_value = [&]<typename Value>() {
        auto launch_index = [&]<typename Index>() {
            index_fill_kernel<Value, Index><<<blocks, threads, 0, stream>>>(destination.view_descriptor(), indexed_view,
                                                                            index.view_descriptor(), elements,
                                                                            static_cast<int>(selected), value);
        };
        dispatch_index_type(index.scalar_type(), launch_index);
    };
    dispatch_numeric(destination.scalar_type(), launch_value);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}

void masked_fill_cuda(tensor::DenseTensor& destination, const tensor::DenseTensor& mask_source, double value) {
    destination.require_dense();
    mask_source.require_dense();
    if (destination.is_cpu())
        return host::masked_fill(destination, mask_source, value);
    if (!destination.is_cuda())
        throw std::invalid_argument("masked_fill requires CUDA tensor");
    auto mask = cast(mask_source, tensor::kBool, destination.device());
    const auto aligned = align_for_broadcast(mask, destination.sizes());
    const auto [blocks, threads] = launch_geometry(destination.numel());
    const auto stream = current_stream(destination.get_device()).stream();
    auto launch = [&]<typename Value>() {
        masked_fill_kernel<Value>
            <<<blocks, threads, 0, stream>>>(destination.view_descriptor(), aligned, destination.numel(), value);
    };
    dispatch_numeric(destination.scalar_type(), launch);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}

tensor::DenseTensor masked_select_cuda(const tensor::DenseTensor& source_value, const tensor::DenseTensor& mask_value) {
    source_value.require_dense();
    mask_value.require_dense();
    if (source_value.is_cpu())
        return host::masked_select(source_value, mask_value);
    auto source = contiguous(source_value);
    auto mask = contiguous(tensor::expand(cast(mask_value, tensor::kBool, source.device()), source.sizes()));
    auto mask_host = contiguous(copy(mask, tensor::Device{tensor::kCPU, 0}));
    const auto* flags = mask_host.data_ptr<bool>();
    std::int64_t selected = 0;
    for (std::int64_t index = 0; index < mask_host.numel(); ++index)
        selected += flags[index];
    auto output = empty({selected}, source.options());
    if (selected == 0)
        return output;
    const auto stream = current_stream(source.get_device()).stream();
    auto context = default_context(source.get_device());
    auto launch = [&]<typename Value>() {
        std::size_t temporary_bytes = 0;
        cub::DeviceSelect::Flagged(nullptr, temporary_bytes, source.data_ptr<Value>(), mask.data_ptr<bool>(),
                                   output.data_ptr<Value>(), static_cast<int*>(nullptr), source.numel(), stream);
        Buffer temporary(context, temporary_bytes);
        auto selected_count = empty({1}, tensor::TensorOptions{}.dtype(tensor::kInt32).device(source.device()));
        cub::DeviceSelect::Flagged(temporary.data(), temporary_bytes, source.data_ptr<Value>(), mask.data_ptr<bool>(),
                                   output.data_ptr<Value>(), selected_count.data_ptr<int>(), source.numel(), stream);
    };
    dispatch_numeric(source.scalar_type(), launch);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

} // namespace tyloi::cuda
