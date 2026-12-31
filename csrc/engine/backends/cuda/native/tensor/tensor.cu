#include "tensor.h"
#include "pinned_copy.h"
#include "inline_values.h"
#include "engine/backends/cuda/kernels/copy_bytes.cuh"
#include "engine/weights/memory.h"

#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/memory/host.h"
#include "engine/memory/policy.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/error.h"
#include "engine/backends/cuda/executor/recurrent_copy_kernel.h"

#include <cuda_bf16.h>
#include <cuda_fp16.h>
#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <cstdlib>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <type_traits>

namespace tyloi::cuda {
namespace {
struct InlineValues {
    unsigned char data[inline_tensor_bytes];
};

__global__ void copy_inline_values_kernel(unsigned char* destination, InlineValues values, unsigned bytes) {
    const unsigned i = threadIdx.x;
    if (i < bytes)
        destination[i] = values.data[i];
}

struct StateCopyDescriptor {
    void* destination;
    const void* source;
    std::size_t bytes, first_tile;
};
// Stay within the 4 KiB kernel argument limit of older CUDA devices too.
struct StateCopyPacket {
    static constexpr int capacity = (4096 - 16) / sizeof(StateCopyDescriptor);
    StateCopyDescriptor copies[capacity];
    std::size_t tiles;
    int count;
};
static_assert(sizeof(StateCopyPacket) <= 4096);
constexpr std::size_t state_copy_tile_bytes = 64u << 10;
__global__ void copy_recurrent_state_kernel(const StateCopyPacket packet) {
    for (std::size_t tile = blockIdx.x; tile < packet.tiles; tile += gridDim.x) {
        int low = 0, high = packet.count;
        while (low + 1 < high) {
            const int middle = (low + high) / 2;
            if (packet.copies[middle].first_tile <= tile)
                low = middle;
            else
                high = middle;
        }
        const auto& copy = packet.copies[low];
        const auto begin = (tile - copy.first_tile) * state_copy_tile_bytes;
        const auto end = begin + min(state_copy_tile_bytes, copy.bytes - begin);
        auto* destination = static_cast<unsigned char*>(copy.destination);
        const auto* source = static_cast<const unsigned char*>(copy.source);
        if ((reinterpret_cast<std::uintptr_t>(destination) | reinterpret_cast<std::uintptr_t>(source)) %
                alignof(uint4) ==
            0) {
            for (auto i = begin / sizeof(uint4) + threadIdx.x; i < end / sizeof(uint4); i += blockDim.x)
                reinterpret_cast<uint4*>(destination)[i] = reinterpret_cast<const uint4*>(source)[i];
            for (auto i = end / sizeof(uint4) * sizeof(uint4) + threadIdx.x; i < end; i += blockDim.x)
                destination[i] = source[i];
        } else
            for (auto i = begin + threadIdx.x; i < end; i += blockDim.x)
                destination[i] = source[i];
    }
}
} // namespace
void copy_recurrent_states(const DmaCopy* copies, std::size_t count, cudaStream_t stream) {
    for (std::size_t first = 0; first < count; first += StateCopyPacket::capacity) {
        StateCopyPacket packet{};
        packet.count = int(std::min<std::size_t>(StateCopyPacket::capacity, count - first));
        for (int i = 0; i < packet.count; ++i) {
            const auto& copy = copies[first + i];
            if (!copy.source || !copy.destination || !copy.bytes)
                throw std::invalid_argument("empty recurrent state copy");
            packet.copies[i] = {copy.destination, copy.source, copy.bytes, packet.tiles};
            packet.tiles += copy.bytes / state_copy_tile_bytes + (copy.bytes % state_copy_tile_bytes != 0);
        }
        const int blocks = int(std::min<std::size_t>(packet.tiles, 65535));
        copy_recurrent_state_kernel<<<blocks, 256, 0, stream>>>(packet);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    }
}
namespace {

std::shared_ptr<tensor::TensorStorage> allocate_cuda_storage(std::size_t bytes, const tensor::Device& device,
                                                             bool routed_segment = false) {
    auto context = default_context(device.index);
    const auto allocation_stream = current_stream(device.index);
    struct StreamUses {
        struct Use {
            cudaStream_t stream;
            std::shared_ptr<void> lifetime;
        };
        std::mutex mutex;
        std::vector<Use> streams;
    };
    auto uses = std::make_shared<StreamUses>();
    void* pointer = routed_segment ? context->try_allocate_routed_segment(bytes, allocation_stream.stream()) : nullptr;
    const bool mapped = pointer != nullptr;
    if (!mapped)
        pointer = context->allocate(bytes, allocation_stream.stream());
    auto owner = std::shared_ptr<void>(pointer, [context, allocation_stream, bytes, uses, mapped](void* value) {
        // record_stream registers future consumers, not just work already
        // queued at registration. Fence their last uses when storage dies.
        try {
            DeviceGuard guard(allocation_stream.device_index());
            for (const auto& usage : uses->streams) {
                Event consumed;
                consumed.record(usage.stream);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(allocation_stream.stream(), consumed.get(), 0));
            }
        } catch (...) {
            (void)cudaDeviceSynchronize();
        }
        if (mapped)
            context->retire_routed_segment(value, allocation_stream.stream());
        else
            context->release(value, bytes, allocation_stream.stream());
    });
    auto storage = std::make_shared<tensor::TensorStorage>();
    storage->owner = std::move(owner);
    storage->base = pointer;
    storage->bytes = bytes;
    storage->device = device;
    const auto allocation_stream_value = allocation_stream.stream();
    storage->record_stream = [allocation_stream_value, uses](std::uintptr_t raw_stream,
                                                             std::shared_ptr<void> lifetime) {
        const auto usage_stream = reinterpret_cast<cudaStream_t>(raw_stream);
        if (usage_stream == nullptr || usage_stream == allocation_stream_value)
            return;
        std::lock_guard lock(uses->mutex);
        const auto found = std::find_if(uses->streams.begin(), uses->streams.end(),
                                        [&](const auto& use) { return use.stream == usage_stream; });
        if (found == uses->streams.end())
            uses->streams.push_back({usage_stream, std::move(lifetime)});
        else if (lifetime && !found->lifetime)
            found->lifetime = std::move(lifetime);
    };
    if (storage->device.is_cuda())
        weights::AllocationScope::record(storage);
    return storage;
}

std::shared_ptr<tensor::TensorStorage> allocate_pinned_storage(std::size_t bytes, bool upload = false) {
    void* pointer = nullptr;
    auto source = PinnedHostSource::allocated;
    if (bytes != 0) {
        cudaError_t result;
        {
            const memory::TimingScope timing(memory::TimingOperation::host_allocate);
            result = allocate_pinned_host(&pointer, bytes, cudaHostAllocDefault, upload ? "upload" : "tensor",
                                          upload ? &source : nullptr);
        }
        if (pinned_allocation_rejected(result)) {
            // Allocation rejection is recoverable. Do not leave the driver's
            // last error for an unrelated kernel launch or state restoration.
            (void)cudaGetLastError();
            throw engine::ResourceExhausted("CUDA pinned allocation failed: requested=" + std::to_string(bytes) +
                                            " host_allocated=" + std::to_string(memory::tensor_host_bytes.load()) +
                                            " error=" + cudaGetErrorName(result));
        }
        TYLOINFER_NATIVE_CUDA_CHECK(result);
    }
    auto working_set = [&] {
        const memory::TimingScope timing(memory::TimingOperation::host_retain);
        try {
            return memory::retain_host_working_set(pointer, bytes);
        } catch (...) {
            (void)release_pinned_host(pointer, bytes, source);
            throw;
        }
    }();
    memory::charge_tensor_host_bytes(bytes);
    auto owner =
        std::shared_ptr<void>(pointer, [bytes, source, working_set = std::move(working_set)](void* value) mutable {
            working_set.reset();
            if (value != nullptr) {
                const memory::TimingScope timing(memory::TimingOperation::host_free);
                (void)release_pinned_host(value, bytes, source);
            }
            memory::tensor_host_bytes.fetch_sub(bytes);
        });
    auto storage = std::make_shared<tensor::TensorStorage>();
    storage->owner = std::move(owner);
    storage->base = pointer;
    storage->bytes = bytes;
    storage->device = tensor::Device{tensor::DeviceType::cpu, 0};
    storage->pinned = true;
    return storage;
}

__device__ std::int64_t strided_offset(const tensor::TensorView& view, std::int64_t linear) {
    std::int64_t offset = 0;
    for (std::size_t reverse = view.rank; reverse > 0; --reverse) {
        const auto dimension = reverse - 1;
        const auto coordinate = linear % view.sizes[dimension];
        linear /= view.sizes[dimension];
        offset += coordinate * view.strides[dimension];
    }
    return offset;
}

template <typename Value> __device__ double numeric_value(Value value) {
    if constexpr (std::is_same_v<Value, __half>) {
        return static_cast<double>(__half2float(value));
    } else if constexpr (std::is_same_v<Value, __nv_bfloat16>) {
        return static_cast<double>(__bfloat162float(value));
    } else {
        return static_cast<double>(value);
    }
}

template <typename Destination, typename Source> __device__ Destination convert_value(Source value) {
    // A strided copy must preserve NaN payloads and all 64 integer bits.
    if constexpr (std::is_same_v<Destination, Source>)
        return value;
    const auto promoted = numeric_value(value);
    if constexpr (std::is_same_v<Destination, __half>) {
        return __float2half_rn(static_cast<float>(promoted));
    } else if constexpr (std::is_same_v<Destination, __nv_bfloat16>) {
        return __float2bfloat16_rn(static_cast<float>(promoted));
    } else {
        return static_cast<Destination>(promoted);
    }
}

__global__ void copy_contiguous_bytes_kernel(unsigned char* destination, const unsigned char* source,
                                             std::size_t bytes) {
    const auto worker = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    copy_bytes(destination, source, bytes, worker, std::size_t(blockDim.x) * gridDim.x);
}

template <typename Destination, typename Source>
__global__ void convert_contiguous_kernel(Destination* __restrict__ output, const Source* __restrict__ input,
                                          std::int64_t elements) {
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        output[linear] = convert_value<Destination>(input[linear]);
    }
}

template <typename Destination, typename Source>
__global__ void convert_strided_kernel(tensor::TensorView destination, tensor::TensorView source,
                                       std::int64_t elements) {
    const auto* input = static_cast<const Source*>(source.data);
    auto* output = static_cast<Destination*>(destination.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        const auto source_index = strided_offset(source, linear);
        const auto destination_index = strided_offset(destination, linear);
        output[destination_index] = convert_value<Destination>(input[source_index]);
    }
}

// Copy contiguous inner spans with one outer-index calculation per warp.
// This also handles slices, broadcast outer axes and arbitrary axis orders.
__global__ void copy_strided_inner_kernel(tensor::TensorView source, void* destination, std::int64_t rows,
                                          std::int64_t packs, int outer_rank, int element_bytes) {
    const int lane = threadIdx.x % 32, warp = threadIdx.x / 32;
    auto* output = static_cast<uint4*>(destination);
    for (auto row = std::int64_t(blockIdx.x) * 4 + warp; row < rows; row += std::int64_t(gridDim.x) * 4) {
        std::int64_t offset = 0;
        if (!lane) {
            auto remaining = row;
            for (int d = outer_rank - 1; d >= 0; --d) {
                offset += (remaining % source.sizes[d]) * source.strides[d];
                remaining /= source.sizes[d];
            }
        }
        offset = __shfl_sync(0xffffffffu, offset, 0);
        const auto* input =
            reinterpret_cast<const uint4*>(static_cast<const char*>(source.data) + offset * element_bytes);
        for (auto p = std::int64_t(blockIdx.y) * 32 + lane; p < packs; p += std::int64_t(gridDim.y) * 32)
            output[row * packs + p] = input[p];
    }
}

__global__ void convert_contiguous_bf16_to_f16_kernel(const __nv_bfloat16* __restrict__ input,
                                                      __half* __restrict__ output, std::int64_t elements) {
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        output[linear] = __float2half_rn(__bfloat162float(input[linear]));
    }
}

__global__ void materialize_bf16_head_to_token_d128_kernel(const uint4* source, uint4* destination, std::int64_t tokens,
                                                           std::int64_t heads) {
    constexpr std::int64_t depth_packs = 16;
    const auto head = static_cast<std::int64_t>(blockIdx.x);
    const auto token = static_cast<std::int64_t>(blockIdx.y) * blockDim.y + threadIdx.y;
    const auto batch_index = static_cast<std::int64_t>(blockIdx.z);
    const auto depth_pack = static_cast<std::int64_t>(threadIdx.x);
    if (token >= tokens)
        return;
    const auto source_index = ((batch_index * heads + head) * tokens + token) * depth_packs + depth_pack;
    const auto destination_index = ((batch_index * tokens + token) * heads + head) * depth_packs + depth_pack;
    destination[destination_index] = source[source_index];
}

template <typename Destination>
__global__ void fill_kernel(tensor::TensorView destination, double value, std::int64_t elements) {
    auto* output = static_cast<Destination*>(destination.data);
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        output[strided_offset(destination, linear)] = static_cast<Destination>(value);
    }
}

template <int Threads>
__global__ void row_mean_f32_kernel(const float* __restrict__ input, float* __restrict__ output, std::int64_t rows,
                                    std::int64_t columns) {
    const auto row = static_cast<std::int64_t>(blockIdx.x);
    if (row >= rows)
        return;
    float value = 0.0f;
    for (std::int64_t column = threadIdx.x; column < columns; column += Threads) {
        value += input[row * columns + column];
    }
    __shared__ float partial[Threads];
    partial[threadIdx.x] = value;
    __syncthreads();
    for (int offset = Threads / 2; offset > 0; offset >>= 1) {
        if (threadIdx.x < offset) {
            partial[threadIdx.x] += partial[threadIdx.x + offset];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        output[row] = partial[0] / static_cast<float>(columns);
    }
}

template <> __global__ void fill_kernel<__half>(tensor::TensorView destination, double value, std::int64_t elements) {
    auto* output = static_cast<__half*>(destination.data);
    const auto converted = __float2half_rn(static_cast<float>(value));
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        output[strided_offset(destination, linear)] = converted;
    }
}

template <>
__global__ void fill_kernel<__nv_bfloat16>(tensor::TensorView destination, double value, std::int64_t elements) {
    auto* output = static_cast<__nv_bfloat16*>(destination.data);
    const auto converted = __float2bfloat16_rn(static_cast<float>(value));
    for (std::int64_t linear = static_cast<std::int64_t>(blockIdx.x) * blockDim.x + threadIdx.x; linear < elements;
         linear += static_cast<std::int64_t>(blockDim.x) * gridDim.x) {
        output[strided_offset(destination, linear)] = converted;
    }
}

template <typename Destination, typename Source>
void launch_convert(tensor::DenseTensor& destination, const tensor::DenseTensor& source, cudaStream_t stream) {
    if (source.numel() == 0) {
        return;
    }
    constexpr int threads = 256;
    const auto blocks = static_cast<int>(std::min<std::int64_t>(4096, (source.numel() + threads - 1) / threads));
    if constexpr (std::is_same_v<Destination, __half> && std::is_same_v<Source, __nv_bfloat16>) {
        if (source.is_contiguous() && destination.is_contiguous()) {
            convert_contiguous_bf16_to_f16_kernel<<<blocks, threads, 0, stream>>>(
                reinterpret_cast<const __nv_bfloat16*>(source.data_ptr()),
                reinterpret_cast<__half*>(destination.data_ptr()), source.numel());
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if constexpr (std::is_same_v<Destination, __nv_bfloat16> && std::is_same_v<Source, __nv_bfloat16>) {
        const auto batch = source.dim() == 4 ? source.size(0) : 0;
        const auto tokens = source.dim() == 4 ? source.size(1) : 0;
        const auto heads = source.dim() == 4 ? source.size(2) : 0;
        const auto depth = source.dim() == 4 ? source.size(3) : 0;
        const bool head_to_token_layout =
            source.dim() == 4 && destination.dim() == 4 && destination.size(0) == batch &&
            destination.size(1) == tokens && destination.size(2) == heads && destination.size(3) == depth &&
            destination.is_contiguous() && batch > 0 && tokens > 0 && heads > 0 && batch <= 65535 &&
            heads <= 2147483647 && (tokens + 7) / 8 <= 65535 && depth == 128 && source.stride(3) == 1 &&
            source.stride(1) == depth && source.stride(2) == tokens * depth &&
            source.stride(0) == heads * tokens * depth &&
            reinterpret_cast<std::uintptr_t>(source.data_ptr()) % alignof(uint4) == 0 &&
            reinterpret_cast<std::uintptr_t>(destination.data_ptr()) % alignof(uint4) == 0;
        if (head_to_token_layout) {
            const dim3 block(16, 8);
            const dim3 grid(static_cast<unsigned int>(heads),
                            static_cast<unsigned int>((tokens + block.y - 1) / block.y),
                            static_cast<unsigned int>(batch));
            materialize_bf16_head_to_token_d128_kernel<<<grid, block, 0, stream>>>(
                reinterpret_cast<const uint4*>(source.data_ptr()), reinterpret_cast<uint4*>(destination.data_ptr()),
                tokens, heads);
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
            return;
        }
    }
    if (source.is_contiguous() && destination.is_contiguous()) {
        convert_contiguous_kernel<Destination, Source>
            <<<blocks, threads, 0, stream>>>(static_cast<Destination*>(destination.data_ptr()),
                                             static_cast<const Source*>(source.data_ptr()), source.numel());
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
        return;
    }
    if constexpr (std::is_same_v<Destination, Source>) {
        if (!source.is_contiguous() && destination.is_contiguous() && source.dim() > 0 &&
            source.stride(source.dim() - 1) == 1 &&
            reinterpret_cast<std::uintptr_t>(source.data_ptr()) % alignof(uint4) == 0 &&
            reinterpret_cast<std::uintptr_t>(destination.data_ptr()) % alignof(uint4) == 0) {
            int inner = source.dim() - 1;
            std::int64_t elements = source.size(inner);
            while (inner > 0 && source.stride(inner - 1) == elements) {
                --inner;
                elements *= source.size(inner);
            }
            bool aligned = (elements * sizeof(Source)) % sizeof(uint4) == 0;
            for (int d = 0; d < inner; ++d)
                aligned &= source.size(d) <= 1 || (source.stride(d) * sizeof(Source)) % sizeof(uint4) == 0;
            if (aligned) {
                const auto rows = source.numel() / elements;
                const auto packs = elements * sizeof(Source) / sizeof(uint4);
                // A narrowed cache can have only a handful of rows, each
                // spanning many pages. Split long rows across the idle blocks.
                constexpr unsigned max_blocks = 4096;
                const auto x = unsigned(std::min<std::int64_t>(max_blocks, (rows + 3) / 4));
                const auto y = unsigned(std::min<std::int64_t>(max_blocks / x, (packs + 31) / 32));
                copy_strided_inner_kernel<<<dim3(x, y), 128, 0, stream>>>(
                    source.view_descriptor(), destination.data_ptr(), rows, packs, inner, sizeof(Source));
                TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
    }
    convert_strided_kernel<Destination, Source>
        <<<blocks, threads, 0, stream>>>(destination.view_descriptor(), source.view_descriptor(), source.numel());
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}

template <typename Destination>
void dispatch_source(tensor::DenseTensor& destination, const tensor::DenseTensor& source, cudaStream_t stream) {
    switch (source.scalar_type()) {
    case tensor::ScalarType::boolean:
        launch_convert<Destination, bool>(destination, source, stream);
        break;
    case tensor::ScalarType::uint8:
        launch_convert<Destination, std::uint8_t>(destination, source, stream);
        break;
    case tensor::ScalarType::int8:
        launch_convert<Destination, std::int8_t>(destination, source, stream);
        break;
    case tensor::ScalarType::int16:
        launch_convert<Destination, std::int16_t>(destination, source, stream);
        break;
    case tensor::ScalarType::int32:
        launch_convert<Destination, std::int32_t>(destination, source, stream);
        break;
    case tensor::ScalarType::int64:
        launch_convert<Destination, std::int64_t>(destination, source, stream);
        break;
    case tensor::ScalarType::float16:
        launch_convert<Destination, __half>(destination, source, stream);
        break;
    case tensor::ScalarType::bfloat16:
        launch_convert<Destination, __nv_bfloat16>(destination, source, stream);
        break;
    case tensor::ScalarType::float32:
        launch_convert<Destination, float>(destination, source, stream);
        break;
    case tensor::ScalarType::float64:
        launch_convert<Destination, double>(destination, source, stream);
        break;
    case tensor::ScalarType::float8_e4m3fn:
        throw std::invalid_argument("native Float8 conversion requires a format-specific kernel");
    }
}

void dispatch_convert(tensor::DenseTensor& destination, const tensor::DenseTensor& source, cudaStream_t stream) {
    switch (destination.scalar_type()) {
    case tensor::ScalarType::boolean:
        dispatch_source<bool>(destination, source, stream);
        break;
    case tensor::ScalarType::uint8:
        dispatch_source<std::uint8_t>(destination, source, stream);
        break;
    case tensor::ScalarType::int8:
        dispatch_source<std::int8_t>(destination, source, stream);
        break;
    case tensor::ScalarType::int16:
        dispatch_source<std::int16_t>(destination, source, stream);
        break;
    case tensor::ScalarType::int32:
        dispatch_source<std::int32_t>(destination, source, stream);
        break;
    case tensor::ScalarType::int64:
        dispatch_source<std::int64_t>(destination, source, stream);
        break;
    case tensor::ScalarType::float16:
        dispatch_source<__half>(destination, source, stream);
        break;
    case tensor::ScalarType::bfloat16:
        dispatch_source<__nv_bfloat16>(destination, source, stream);
        break;
    case tensor::ScalarType::float32:
        dispatch_source<float>(destination, source, stream);
        break;
    case tensor::ScalarType::float64:
        dispatch_source<double>(destination, source, stream);
        break;
    case tensor::ScalarType::float8_e4m3fn:
        throw std::invalid_argument("native Float8 conversion requires a format-specific kernel");
    }
}

cudaMemcpyKind copy_kind(const tensor::DenseTensor& destination, const tensor::DenseTensor& source) {
    if (destination.is_cuda() && source.is_cuda())
        return cudaMemcpyDeviceToDevice;
    if (destination.is_cuda() && source.is_cpu())
        return cudaMemcpyHostToDevice;
    if (destination.is_cpu() && source.is_cuda())
        return cudaMemcpyDeviceToHost;
    return cudaMemcpyHostToHost;
}

} // namespace

tensor::DenseTensor empty_cuda(std::span<const std::int64_t> shape, const tensor::TensorOptions& options) {
    if (!options.target_device().is_cuda()) {
        throw std::invalid_argument("empty_cuda requires a CUDA device");
    }
    auto descriptor =
        tensor::make_contiguous_view(reinterpret_cast<void*>(1), shape, options.scalar_type(), options.target_device());
    auto storage = allocate_cuda_storage(descriptor.nbytes(), options.target_device());
    descriptor.data = storage->base;
    return tensor::DenseTensor(std::move(storage), descriptor);
}

tensor::DenseTensor allocate_routed_segment(tensor::Device device, std::size_t bytes) {
    if (!device.is_cuda() || !bytes || bytes > std::size_t(INT64_MAX))
        throw std::invalid_argument("invalid CUDA routed segment geometry");
    const std::array shape{static_cast<std::int64_t>(bytes)};
    const RoutedWeightAllocationScope routed;
    auto storage = allocate_cuda_storage(bytes, device, true);
    auto descriptor = tensor::make_contiguous_view(storage->base, shape, tensor::kUInt8, device);
    return tensor::DenseTensor(std::move(storage), descriptor);
}

tensor::DenseTensor allocate_pinned_upload(std::size_t bytes) {
    if (!bytes || bytes > std::size_t(INT64_MAX))
        throw std::invalid_argument("invalid pinned upload size");
    const std::array shape{static_cast<std::int64_t>(bytes)};
    auto storage = allocate_pinned_storage(bytes, true);
    auto descriptor = tensor::make_contiguous_view(storage->base, shape, tensor::kUInt8, tensor::Device{tensor::kCPU});
    return tensor::DenseTensor(std::move(storage), descriptor);
}

tensor::DenseTensor empty_pinned(std::span<const std::int64_t> shape, const tensor::TensorOptions& options) {
    if (!options.target_device().is_cpu()) {
        throw std::invalid_argument("empty_pinned requires a CPU device");
    }
    auto descriptor =
        tensor::make_contiguous_view(reinterpret_cast<void*>(1), shape, options.scalar_type(), options.target_device());
    auto storage = allocate_pinned_storage(descriptor.nbytes());
    descriptor.data = storage->base;
    return tensor::DenseTensor(std::move(storage), descriptor);
}

namespace {
struct PinnedCopyRange {
    unsigned char* target;
    const unsigned char* source;
    std::size_t bytes;
};

constexpr std::size_t pinned_copy_capacity = 64;
struct PinnedCopyBatch {
    PinnedCopyRange ranges[pinned_copy_capacity];
};

__global__ void copy_pinned_ranges(PinnedCopyBatch batch) {
    const auto& range = batch.ranges[blockIdx.y];
    const auto worker = std::size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto workers = std::size_t(gridDim.x) * blockDim.x;
    copy_bytes(range.target, range.source, range.bytes, worker, workers);
}
} // namespace

void copy_pinned_batch(std::span<tensor::DenseTensor> destinations, std::span<const tensor::DenseTensor> sources) {
    if (sources.empty() || sources.size() > pinned_copy_capacity || destinations.size() != sources.size())
        throw std::invalid_argument("invalid pinned transfer batch");
    const auto device = destinations.front().device();
    const auto stream = current_stream(device.index);
    PinnedCopyBatch batch{};
    std::size_t maximum = 0;
    for (std::size_t i = 0; i < sources.size(); ++i) {
        auto& target = destinations[i];
        const auto& source = sources[i];
        if (!device.is_cuda() || target.device() != device || !source.is_cpu() || !source.is_pinned() ||
            !target.is_contiguous() || !source.is_contiguous() || target.nbytes() != source.nbytes() ||
            target.scalar_type() != source.scalar_type())
            throw std::invalid_argument("invalid pinned transfer tensors");
        void* address = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&address, source.data_ptr(), 0));
        target.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        batch.ranges[i] = {target.data_ptr<unsigned char>(), static_cast<const unsigned char*>(address),
                           source.nbytes()};
        maximum = std::max(maximum, source.nbytes());
    }
    // Keep enough pinned reads in flight while leaving SM capacity for the consumer.
    constexpr std::size_t bytes_per_block = 256u << 10;
    constexpr std::size_t max_blocks_per_range = 8;
    const auto blocks =
        unsigned(std::clamp((maximum + bytes_per_block - 1) / bytes_per_block, std::size_t{1}, max_blocks_per_range));
    copy_pinned_ranges<<<dim3(blocks, unsigned(sources.size())), 256, 0, stream.stream()>>>(batch);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}

void copy_inline_values(tensor::DenseTensor& destination, std::span<const std::byte> values) {
    destination.require_dense();
    if (!destination.is_cuda() || !destination.is_contiguous() || destination.nbytes() != values.size() ||
        values.size() > inline_tensor_bytes)
        throw std::invalid_argument("invalid inline tensor copy");
    if (values.empty())
        return;
    const auto device = destination.device().index;
    auto context = default_context(device);
    const auto stream = current_stream(device);
    DeviceGuard guard(device);
    InlineValues packet{};
    std::memcpy(packet.data, values.data(), values.size());
    destination.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    copy_inline_values_kernel<<<1, inline_tensor_bytes, 0, stream.stream()>>>(destination.data_ptr<unsigned char>(),
                                                                              packet, unsigned(values.size()));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}

void copy_cuda(tensor::DenseTensor& destination, const tensor::DenseTensor& source, bool non_blocking) {
    destination.require_dense();
    source.require_dense();
    if (destination.numel() != source.numel()) {
        throw std::invalid_argument("native tensor copy changes element count");
    }
    if (!destination.is_cuda() && !source.is_cuda()) {
        throw std::invalid_argument("copy_cuda requires at least one CUDA tensor");
    }
    if (source.numel() == 0)
        return;
    const auto device = destination.is_cuda() ? destination.device().index : source.device().index;
    auto context = default_context(device);
    const auto stream = current_stream(device);
    DeviceGuard guard(device);
    if (destination.is_cuda() && source.is_cuda() && destination.device().index != source.device().index) {
        const int source_device = source.device().index;
        const int destination_device = destination.device().index;
        tensor::DenseTensor staged_source;
        StreamHandle source_stream;
        {
            DeviceGuard source_guard(source_device);
            staged_source = source.is_contiguous() ? source : contiguous(source);
            if (staged_source.scalar_type() != destination.scalar_type()) {
                staged_source = contiguous(cast(staged_source, destination.scalar_type()));
            }
            source_stream = current_stream(source_device);
        }
        tensor::DenseTensor staged_destination;
        tensor::DenseTensor* peer_destination = &destination;
        if (!destination.is_contiguous()) {
            staged_destination = empty(destination.sizes(), destination.options());
            peer_destination = &staged_destination;
        }
        staged_source.record_stream(reinterpret_cast<std::uintptr_t>(source_stream.stream()), source_stream.lifetime());
        peer_destination->record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        Event copied;
        bool submitted = false;
        try {
            DeviceGuard source_guard(source_device);
            Event source_ready;
            source_ready.record(source_stream.stream());
            {
                DeviceGuard destination_guard(destination_device);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), source_ready.get(), 0));
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyPeerAsync(peer_destination->data_ptr(), destination_device,
                                                                staged_source.data_ptr(), source_device,
                                                                peer_destination->nbytes(), stream.stream()));
                submitted = true;
                copied.record(stream.stream());
            }
            // The source allocator retires its storage against a stream on
            // the source device after the destination has finished reading.
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(source_stream.stream(), copied.get(), 0));
        } catch (...) {
            if (submitted)
                (void)cudaStreamSynchronize(stream.stream());
            throw;
        }
        if (staged_destination.defined()) {
            copy_cuda(destination, staged_destination);
        }
        return;
    }
    if (destination.is_cuda())
        destination.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    if (source.is_cuda())
        source.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    if (destination.scalar_type() == source.scalar_type() && destination.is_contiguous() && source.is_contiguous()) {
        if (destination.is_cuda() && source.is_cuda()) {
            cudaStreamCaptureStatus capture;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
            if (capture != cudaStreamCaptureStatusNone) {
                // Keep device tensor copies in the graph's compute chain.
                // A copy-engine node introduces a separate driver submission.
                const auto bytes = destination.nbytes();
                const auto blocks = unsigned(std::min<std::size_t>((bytes - 1) / 4096 + 1, 2147483647u));
                copy_contiguous_bytes_kernel<<<blocks, 256, 0, stream.stream()>>>(
                    destination.data_ptr<unsigned char>(), source.data_ptr<unsigned char>(), bytes);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
                return;
            }
        }
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(destination.data_ptr(), source.data_ptr(), destination.nbytes(),
                                                    copy_kind(destination, source), stream.stream()));
        if (!non_blocking && (destination.is_cpu() || source.is_cpu())) {
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        }
        return;
    }
    if (!destination.is_cuda() || !source.is_cuda()) {
        throw std::invalid_argument("strided or dtype-converting host/device copy requires an explicit staging tensor");
    }
    dispatch_convert(destination, source, stream.stream());
}

tensor::DenseTensor copy_or_convert_cuda(const tensor::DenseTensor& source, const tensor::TensorOptions& options) {
    source.require_dense();
    auto destination = empty(source.sizes(), options);
    copy_cuda(destination, source);
    return destination;
}

void fill_cuda(tensor::DenseTensor& destination, double value) {
    destination.require_dense();
    if (!destination.is_cuda()) {
        throw std::invalid_argument("fill_cuda requires a CUDA tensor");
    }
    auto context = default_context(destination.device().index);
    const auto stream = current_stream(destination.device().index);
    DeviceGuard guard(destination.device().index);
    if (destination.numel() == 0) {
        return;
    }
    if (value == 0.0 && destination.is_contiguous()) {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemsetAsync(destination.data_ptr(), 0, destination.nbytes(), stream.stream()));
        return;
    }
    constexpr int threads = 256;
    const auto blocks = static_cast<int>(std::min<std::int64_t>(4096, (destination.numel() + threads - 1) / threads));
    const auto launch = [&](auto tag) {
        using Value = decltype(tag);
        fill_kernel<Value>
            <<<blocks, threads, 0, stream.stream()>>>(destination.view_descriptor(), value, destination.numel());
    };
    switch (destination.scalar_type()) {
    case tensor::ScalarType::boolean:
        launch(bool{});
        break;
    case tensor::ScalarType::uint8:
        launch(std::uint8_t{});
        break;
    case tensor::ScalarType::int8:
        launch(std::int8_t{});
        break;
    case tensor::ScalarType::int16:
        launch(std::int16_t{});
        break;
    case tensor::ScalarType::int32:
        launch(std::int32_t{});
        break;
    case tensor::ScalarType::int64:
        launch(std::int64_t{});
        break;
    case tensor::ScalarType::float16:
        launch(__half{});
        break;
    case tensor::ScalarType::bfloat16:
        launch(__nv_bfloat16{});
        break;
    case tensor::ScalarType::float32:
        launch(float{});
        break;
    case tensor::ScalarType::float64:
        launch(double{});
        break;
    case tensor::ScalarType::float8_e4m3fn:
        throw std::invalid_argument("native Float8 fill is unsupported");
    }
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}

tensor::DenseTensor make_contiguous_cuda(const tensor::DenseTensor& source) {
    source.require_dense();
    if (!source.is_cuda()) {
        throw std::invalid_argument("make_contiguous_cuda requires a CUDA tensor");
    }
    auto destination = empty(source.sizes(), source.options());
    copy_cuda(destination, source);
    return destination;
}

tensor::DenseTensor mean_cuda(const tensor::DenseTensor& source, std::int64_t dimension, bool keep_dimension) {
    source.require_dense();
    if (!source.is_cuda() || !source.is_contiguous() || source.scalar_type() != tensor::ScalarType::float32 ||
        source.dim() == 0) {
        throw std::invalid_argument("native mean currently requires a contiguous CUDA f32 tensor");
    }
    auto normalized = dimension < 0 ? dimension + source.dim() : dimension;
    if (normalized != source.dim() - 1) {
        throw std::invalid_argument("native mean currently reduces only the last dimension");
    }
    const auto columns = source.size(-1);
    if (columns <= 0) {
        throw std::invalid_argument("native mean cannot reduce an empty dimension");
    }
    const auto rows = source.numel() / columns;
    auto shape = source.sizes().vec();
    if (keep_dimension) {
        shape.back() = 1;
    } else {
        shape.pop_back();
    }
    auto output = empty(shape, source.options());
    auto context = default_context(source.device().index);
    const auto stream = current_stream(source.device().index);
    constexpr int threads = 256;
    row_mean_f32_kernel<threads><<<static_cast<unsigned>(rows), threads, 0, stream.stream()>>>(
        source.data_ptr<float>(), output.data_ptr<float>(), rows, columns);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    return output;
}

} // namespace tyloi::cuda
