#include "host.h"
#include "tensor.h"
#include "engine/memory/pool.h"
#include "engine/memory/host.h"

#include <cstdlib>
#include <cstring>
#include <bit>
#include <cmath>
#include <limits>
#include <mutex>
#include <new>
#include <cstdio>
#include <string_view>
#include <unordered_set>

namespace tyloi::cuda {
namespace {

void destroy_host_storage(void*, memory::PageablePool::Block block) noexcept {
    ::operator delete(block.data, std::align_val_t{64});
    memory::tensor_host_bytes.fetch_sub(block.bytes);
}

std::shared_ptr<tensor::TensorStorage> allocate_cpu_storage(std::size_t bytes, bool pinned) {
    if (pinned) {
        throw std::invalid_argument("pinned host allocation is provided by the native CUDA translation unit");
    }
    auto* profile = memory::active_host_allocation_profile;
    const auto allocation_bytes = std::max<std::size_t>(bytes, 1);
    void* pointer = nullptr;
    std::shared_ptr<void> owner;
    if (allocation_bytes >= memory::PageablePool::min_pool_block &&
        allocation_bytes <= memory::PageablePool::max_pool_block) {
        // Keep only a bounded idle working set. SSD expert churn can reuse
        // these pages instead of repeatedly freeing and faulting megabytes.
        // Live views retain the allocation; pinned storage uses its own path.
        static auto pool = [] {
            auto value = std::make_shared<memory::PageablePool>(destroy_host_storage);
            memory::register_host_cache(value);
            return value;
        }();
        const auto capacity = (allocation_bytes + 4095) / 4096 * 4096;
        const auto before_pool =
            profile ? memory::HostAllocationClock::now() : memory::HostAllocationClock::time_point{};
        auto block = pool->acquire(capacity);
        if (profile)
            profile->pool_ms +=
                std::chrono::duration<double, std::milli>(memory::HostAllocationClock::now() - before_pool).count();
        if (!block.data) {
            const auto before_new =
                profile ? memory::HostAllocationClock::now() : memory::HostAllocationClock::time_point{};
            block = {::operator new(capacity, std::align_val_t{64}), capacity};
            if (profile) {
                profile->new_ms +=
                    std::chrono::duration<double, std::milli>(memory::HostAllocationClock::now() - before_new).count();
                ++profile->new_calls;
                profile->new_bytes += capacity;
            }
            memory::charge_tensor_host_bytes(capacity);
        } else {
            static std::atomic<bool> reported{false};
            if (!reported.load(std::memory_order_relaxed) && !reported.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr,
                             "tensor_host_storage_pool scope=first_reuse enabled=1 max_idle_bytes=%zu bytes=%zu\n",
                             memory::PageablePool::default_budget, block.bytes);
        }
        pointer = block.data;
        const auto before_owner =
            profile ? memory::HostAllocationClock::now() : memory::HostAllocationClock::time_point{};
        owner = memory::make_pageable_storage_owner(pool, block);
        if (profile) {
            profile->owner_ms +=
                std::chrono::duration<double, std::milli>(memory::HostAllocationClock::now() - before_owner).count();
            ++profile->owner_calls;
        }
    } else {
        const auto before_new =
            profile ? memory::HostAllocationClock::now() : memory::HostAllocationClock::time_point{};
        pointer = ::operator new(allocation_bytes, std::align_val_t{64});
        if (profile) {
            profile->new_ms +=
                std::chrono::duration<double, std::milli>(memory::HostAllocationClock::now() - before_new).count();
            ++profile->new_calls;
            profile->new_bytes += allocation_bytes;
        }
        memory::charge_tensor_host_bytes(allocation_bytes);
        const auto before_owner =
            profile ? memory::HostAllocationClock::now() : memory::HostAllocationClock::time_point{};
        owner = std::shared_ptr<void>(pointer, [allocation_bytes](void* value) {
            memory::profile_host_release(memory::HostReleaseReason::unpooled, allocation_bytes, [&] {
                ::operator delete(value, std::align_val_t{64});
                memory::tensor_host_bytes.fetch_sub(allocation_bytes);
            });
        });
        if (profile) {
            profile->owner_ms +=
                std::chrono::duration<double, std::milli>(memory::HostAllocationClock::now() - before_owner).count();
            ++profile->owner_calls;
        }
    }
    const auto before_storage =
        profile ? memory::HostAllocationClock::now() : memory::HostAllocationClock::time_point{};
    auto storage = std::make_shared<tensor::TensorStorage>();
    storage->owner = std::move(owner);
    storage->base = pointer;
    storage->bytes = bytes;
    storage->device = tensor::Device{tensor::DeviceType::cpu, 0};
    storage->pinned = false;
    if (profile) {
        profile->owner_ms +=
            std::chrono::duration<double, std::milli>(memory::HostAllocationClock::now() - before_storage).count();
        ++profile->owner_calls;
    }
    return storage;
}

tensor::DenseTensor empty_cpu(std::span<const std::int64_t> shape, const tensor::TensorOptions& options) {
    auto descriptor =
        tensor::make_contiguous_view(reinterpret_cast<void*>(1), shape, options.scalar_type(), options.target_device());
    auto storage = allocate_cpu_storage(descriptor.nbytes(), options.pinned());
    descriptor.data = storage->base;
    return tensor::DenseTensor(std::move(storage), descriptor);
}

} // namespace

std::uint16_t encode_float16(float value) {
    const auto bits = std::bit_cast<std::uint32_t>(value);
    const auto sign = static_cast<std::uint16_t>((bits >> 16) & 0x8000u);
    const auto exponent = static_cast<int>((bits >> 23) & 0xffu) - 127 + 15;
    auto mantissa = bits & 0x007fffffu;
    if (((bits >> 23) & 0xffu) == 0xffu) {
        if (mantissa == 0)
            return static_cast<std::uint16_t>(sign | 0x7c00u);
        return static_cast<std::uint16_t>(sign | 0x7e00u | (mantissa >> 13));
    }
    if (exponent >= 31)
        return static_cast<std::uint16_t>(sign | 0x7c00u);
    if (exponent <= 0) {
        if (exponent < -10)
            return sign;
        mantissa |= 0x00800000u;
        const auto shift = static_cast<unsigned>(14 - exponent);
        auto rounded = mantissa >> shift;
        const auto remainder = mantissa & ((std::uint32_t{1} << shift) - 1);
        const auto halfway = std::uint32_t{1} << (shift - 1);
        if (remainder > halfway || (remainder == halfway && (rounded & 1u)))
            ++rounded;
        return static_cast<std::uint16_t>(sign | rounded);
    }
    auto rounded = mantissa >> 13;
    const auto remainder = mantissa & 0x1fffu;
    if (remainder > 0x1000u || (remainder == 0x1000u && (rounded & 1u))) {
        ++rounded;
        if (rounded == 0x0400u) {
            rounded = 0;
            if (exponent + 1 >= 31)
                return static_cast<std::uint16_t>(sign | 0x7c00u);
            return static_cast<std::uint16_t>(sign | ((exponent + 1) << 10));
        }
    }
    return static_cast<std::uint16_t>(sign | (exponent << 10) | rounded);
}

std::uint16_t encode_bfloat16(float value) {
    auto bits = std::bit_cast<std::uint32_t>(value);
    const auto lsb = (bits >> 16) & 1u;
    bits += 0x7fffu + lsb;
    return static_cast<std::uint16_t>(bits >> 16);
}

namespace {

void copy_contiguous_cpu(tensor::DenseTensor& destination, const tensor::DenseTensor& source) {
    if (!destination.is_cpu() || !source.is_cpu() || destination.numel() != source.numel()) {
        throw std::invalid_argument("CPU copy shape mismatch");
    }
    if (source.numel() == 0)
        return;
    if (destination.scalar_type() == source.scalar_type() && destination.is_contiguous() && source.is_contiguous()) {
        std::memcpy(destination.data_ptr(), source.data_ptr(), destination.nbytes());
        return;
    }
    const auto source_width = tensor::scalar_size(source.scalar_type());
    const auto destination_width = tensor::scalar_size(destination.scalar_type());
    if (destination.scalar_type() == source.scalar_type() && destination.sizes() == source.sizes() &&
        destination.storage() != source.storage()) {
        // Slice copies often have contiguous inner dimensions and different outer strides.
        std::int64_t run = 1;
        for (auto axis = source.dim(); axis-- > 0;) {
            if (source.size(axis) == 1)
                continue;
            if (source.stride(axis) != run || destination.stride(axis) != run)
                break;
            run *= source.size(axis);
        }
        if (run > 1) {
            for (std::int64_t linear = 0; linear < source.numel(); linear += run) {
                const auto from = host::offset(source.view_descriptor(), linear);
                const auto to = host::offset(destination.view_descriptor(), linear);
                std::memcpy(static_cast<std::byte*>(destination.data_ptr()) + to * destination_width,
                            static_cast<const std::byte*>(source.data_ptr()) + from * source_width, run * source_width);
            }
            return;
        }
    }
    for (std::int64_t linear = 0; linear < source.numel(); ++linear) {
        const auto source_offset = host::offset(source.view_descriptor(), linear);
        const auto destination_offset = host::offset(destination.view_descriptor(), linear);
        const auto* input = static_cast<const std::byte*>(source.data_ptr()) + source_offset * source_width;
        auto* output = static_cast<std::byte*>(destination.data_ptr()) + destination_offset * destination_width;
        if (destination.scalar_type() == source.scalar_type()) {
            std::memcpy(output, input, source_width);
        } else {
            host::store<double>(output, destination.scalar_type(), host::load<double>(input, source.scalar_type()));
        }
    }
}

} // namespace

// Implemented in tensor.cu for CUDA allocations and copies.
tensor::DenseTensor empty_cuda(std::span<const std::int64_t> shape, const tensor::TensorOptions& options);
tensor::DenseTensor empty_pinned(std::span<const std::int64_t> shape, const tensor::TensorOptions& options);
tensor::DenseTensor copy_or_convert_cuda(const tensor::DenseTensor& source, const tensor::TensorOptions& options);
tensor::DenseTensor make_contiguous_cuda(const tensor::DenseTensor& source);

tensor::DenseTensor contiguous(const tensor::DenseTensor& input) {
    input.require_dense();
    if (!input.defined())
        return {};
    if (input.is_contiguous())
        return input;
    if (input.is_cuda())
        return make_contiguous_cuda(input);
    auto result = empty(input.sizes(), input.options());
    copy_contiguous_cpu(result, input);
    return result;
}

tensor::DenseTensor clone(const tensor::DenseTensor& input) {
    input.require_dense();
    if (!input.defined())
        return {};
    auto result = empty(input.sizes(), input.options());
    copy_into(result, input);
    return result;
}

tensor::DenseTensor cast(const tensor::DenseTensor& input, tensor::ScalarType type) {
    auto target = input.options().dtype(type);
    if (type == input.scalar_type())
        return input;
    input.require_dense();
    if (input.is_cpu()) {
        auto result = empty(input.sizes(), target);
        copy_contiguous_cpu(result, input);
        return result;
    }
    return copy_or_convert_cuda(input, target);
}

tensor::DenseTensor cast(const tensor::DenseTensor& input, tensor::ScalarType type, tensor::Device target) {
    return copy(cast(input, type), target);
}

tensor::DenseTensor copy(const tensor::DenseTensor& input, tensor::Device target_device) {
    auto target = input.options().device(target_device);
    if (target_device == input.device())
        return input;
    input.require_dense();
    return copy_or_convert_cuda(input, target);
}

void copy_into(tensor::DenseTensor& destination, const tensor::DenseTensor& source, bool non_blocking) {
    destination.require_dense();
    source.require_dense();
    if (!destination.defined() || !source.defined()) {
        throw std::invalid_argument("copy_ requires defined tensors");
    }
    if (non_blocking && destination.is_cuda() != source.is_cuda()) {
        const auto& host = destination.is_cpu() ? destination : source;
        if (!host.options().pinned() || !destination.is_contiguous() || !source.is_contiguous() ||
            destination.scalar_type() != source.scalar_type() || destination.numel() != source.numel())
            throw std::invalid_argument("non-blocking host/device copy requires pinned host storage and contiguous "
                                        "tensors with equal dtype and size");
    }
    if (destination.is_cpu() && source.is_cpu()) {
        copy_contiguous_cpu(destination, source);
    } else {
        copy_cuda(destination, source, non_blocking);
    }
}

tensor::DenseTensor empty(std::span<const std::int64_t> shape, const tensor::TensorOptions& options) {
    if (options.target_device().is_cuda()) {
        return empty_cuda(shape, options);
    }
    return options.pinned() ? empty_pinned(shape, options) : empty_cpu(shape, options);
}

tensor::DenseTensor empty(std::initializer_list<std::int64_t> shape, const tensor::TensorOptions& options) {
    return empty(std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}

tensor::DenseTensor empty_like(const tensor::DenseTensor& source, const tensor::TensorOptions* options) {
    source.require_dense();
    if (options == nullptr)
        return empty(source.sizes(), source.options());
    auto merged = source.options();
    if (options->has_dtype())
        merged.dtype(options->scalar_type());
    if (options->has_device())
        merged.device(options->target_device());
    if (options->has_pinned_memory())
        merged.pinned_memory(options->pinned());
    return empty(source.sizes(), merged);
}

tensor::DenseTensor zeros(std::span<const std::int64_t> shape, const tensor::TensorOptions& options) {
    auto result = empty(shape, options);
    result.zero_();
    return result;
}

tensor::DenseTensor zeros(std::initializer_list<std::int64_t> shape, const tensor::TensorOptions& options) {
    return zeros(std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}

tensor::DenseTensor zeros_like(const tensor::DenseTensor& source) {
    source.require_dense();
    return zeros(source.sizes(), source.options());
}

tensor::DenseTensor ones(std::span<const std::int64_t> shape, const tensor::TensorOptions& options) {
    return full(shape, 1.0, options);
}

tensor::DenseTensor ones(std::initializer_list<std::int64_t> shape, const tensor::TensorOptions& options) {
    return ones(std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}

tensor::DenseTensor full(std::span<const std::int64_t> shape, double value, const tensor::TensorOptions& options) {
    auto result = empty(shape, options);
    result.fill_(value);
    return result;
}

tensor::DenseTensor full(std::initializer_list<std::int64_t> shape, double value,
                         const tensor::TensorOptions& options) {
    return full(std::span<const std::int64_t>(shape.begin(), shape.size()), value, options);
}

tensor::DenseTensor full_like(const tensor::DenseTensor& source, double value) {
    source.require_dense();
    return full(source.sizes(), value, source.options());
}

tensor::DenseTensor ones_like(const tensor::DenseTensor& source) {
    source.require_dense();
    return ones(source.sizes(), source.options());
}

tensor::DenseTensor from_blob(void* data, std::span<const std::int64_t> shape, const tensor::TensorOptions& options) {
    auto descriptor = tensor::make_contiguous_view(data, shape, options.scalar_type(), options.target_device());
    if (data == nullptr && descriptor.nbytes() != 0) {
        throw std::invalid_argument("from_blob requires non-null storage");
    }
    auto storage = std::make_shared<tensor::TensorStorage>();
    storage->base = data;
    storage->bytes = descriptor.nbytes();
    storage->device = options.target_device();
    storage->pinned = options.pinned();
    return tensor::DenseTensor(std::move(storage), descriptor);
}

tensor::DenseTensor from_blob(void* data, std::initializer_list<std::int64_t> shape,
                              const tensor::TensorOptions& options) {
    return from_blob(data, std::span<const std::int64_t>(shape.begin(), shape.size()), options);
}

std::vector<char> pickle_save(const tensor::DenseTensor& value) {
    if (!value.defined())
        throw std::invalid_argument("cannot serialize an undefined tensor");
    const auto host = contiguous(copy(value, tensor::Device{tensor::DeviceType::cpu, 0}));
    constexpr std::string_view magic{"MFQTNSR1", 8};
    const auto header_bytes = std::size_t{16} + static_cast<std::size_t>(host.dim()) * sizeof(std::int64_t);
    std::vector<char> result(header_bytes + host.nbytes());
    std::memcpy(result.data(), magic.data(), magic.size());
    result[8] = static_cast<char>(host.scalar_type());
    result[9] = static_cast<char>(host.dim());
    std::fill(result.begin() + 10, result.begin() + 16, 0);
    for (std::int64_t axis = 0; axis < host.dim(); ++axis) {
        const auto extent = host.size(axis);
        std::memcpy(result.data() + 16 + static_cast<std::size_t>(axis) * sizeof(extent), &extent, sizeof(extent));
    }
    std::memcpy(result.data() + header_bytes, host.data_ptr(), host.nbytes());
    return result;
}

NativeIValue pickle_load(const std::vector<char>& bytes) {
    constexpr std::string_view magic{"MFQTNSR1", 8};
    if (bytes.size() < 16 || std::string_view(bytes.data(), magic.size()) != magic) {
        throw std::invalid_argument("native tensor file is not MFQTNSR1");
    }
    const auto raw_type = static_cast<std::uint8_t>(bytes[8]);
    const auto rank = static_cast<std::uint8_t>(bytes[9]);
    if (raw_type > static_cast<std::uint8_t>(tensor::ScalarType::float8_e4m3fn) || rank > tensor::kMaximumTensorRank) {
        throw std::invalid_argument("native tensor header is invalid");
    }
    const auto header_bytes = std::size_t{16} + static_cast<std::size_t>(rank) * sizeof(std::int64_t);
    if (bytes.size() < header_bytes) {
        throw std::invalid_argument("native tensor header is truncated");
    }
    std::vector<std::int64_t> shape(rank);
    for (std::size_t axis = 0; axis < rank; ++axis) {
        std::memcpy(&shape[axis], bytes.data() + 16 + axis * sizeof(std::int64_t), sizeof(std::int64_t));
        if (shape[axis] < 0)
            throw std::invalid_argument("native tensor shape is invalid");
    }
    auto output =
        empty(shape, tensor::TensorOptions{}.dtype(static_cast<tensor::ScalarType>(raw_type)).device(tensor::kCPU));
    if (bytes.size() != header_bytes + output.nbytes()) {
        throw std::invalid_argument("native tensor payload size does not match its shape");
    }
    std::memcpy(output.data_ptr(), bytes.data() + header_bytes, output.nbytes());
    return NativeIValue{std::move(output)};
}

} // namespace tyloi::cuda
