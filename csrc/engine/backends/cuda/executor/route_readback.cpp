#include "route_readback.h"

#include "engine/error.h"

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <stdexcept>

namespace tyloi::cuda {

struct RouteReadback::Impl {
    enum class Pending { none, publication, event, unrecorded } pending = Pending::none;
    StreamHandle stream;
    Event complete;
    std::unique_ptr<HostBuffer> host;
    std::vector<std::byte> pageable;
    void* mapped = nullptr;
    bool can_map = false;
    std::vector<std::int64_t> shape;
    tensor::ScalarType type = tensor::kInt32;
    tensor::DenseTensor indices;

    explicit Impl(StreamHandle stream) : stream(std::move(stream)) {
        int supported = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(
            cudaDeviceGetAttribute(&supported, cudaDevAttrCanMapHostMemory, this->stream.device_index()));
        can_map = supported != 0;
    }
    void reserve(std::size_t bytes, bool deferred) {
        if (bytes > SIZE_MAX - 64)
            throw std::overflow_error("route readback size overflows");
        const auto required = bytes + 64;
        if (host && host->size() >= required)
            return;
        const auto capacity = host && host->size() <= SIZE_MAX / 2 ? std::max(required, host->size() * 2) : required;
        std::unique_ptr<HostBuffer> next;
        try {
            next = std::make_unique<HostBuffer>(capacity, can_map);
        } catch (const engine::ResourceExhausted&) {
            // Deferred callers may abandon the early copy and retry at the
            // immediate consumer. That retry must not require pinned memory.
            if (deferred)
                throw;
            if (pageable.size() < required)
                pageable.resize(required);
            host.reset();
            mapped = nullptr;
            return;
        }
        void* next_mapped = nullptr;
        if (can_map)
            TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&next_mapped, next->data(), 0));
        host = std::move(next);
        mapped = next_mapped;
        std::vector<std::byte>().swap(pageable);
    }
    void* data() { return host ? host->data() : pageable.data(); }
    std::size_t capacity() const { return host ? host->size() : pageable.size(); }
    void* values() { return static_cast<std::byte*>(data()) + 64; }
};

RouteReadback::RouteReadback(StreamHandle stream) {
    const DeviceGuard guard(stream.device_index());
    impl_ = std::make_unique<Impl>(std::move(stream));
}
RouteReadback::~RouteReadback() { drain(); }

bool RouteReadback::matches(const StreamHandle& stream) const noexcept {
    return impl_->stream.device_index() == stream.device_index() && impl_->stream.stream() == stream.stream();
}

void RouteReadback::submit(const tensor::DenseTensor& ids, bool deferred) {
    if (!ids.is_cuda() || ids.get_device() != impl_->stream.device_index() ||
        (ids.scalar_type() != tensor::kInt32 && ids.scalar_type() != tensor::kInt64))
        throw std::invalid_argument("route readback requires CUDA I32/I64 IDs on its device");
    wait();
    const DeviceGuard guard(ids.get_device());
    const StreamGuard ordered(impl_->stream);
    const auto source = ids.contiguous();
    impl_->reserve(source.nbytes(), deferred);
    impl_->shape = source.sizes().vec();
    impl_->type = source.scalar_type();
    if (!source.numel())
        return;
    source.record_stream(reinterpret_cast<std::uintptr_t>(impl_->stream.stream()), impl_->stream.lifetime());
    impl_->pending = Impl::Pending::unrecorded;
    if (!deferred && impl_->mapped && source.scalar_type() == tensor::kInt32 && source.numel() <= INT_MAX) {
        auto* ready = static_cast<std::uint32_t*>(impl_->host->data());
        *static_cast<volatile std::uint32_t*>(ready) = 0;
        std::atomic_thread_fence(std::memory_order_seq_cst);
        moe_publish_routes(
            nullptr, source.data_ptr<std::int32_t>(), nullptr, reinterpret_cast<std::int32_t*>(impl_->mapped) + 16,
            static_cast<std::uint32_t*>(impl_->mapped), 0, static_cast<int>(source.numel()), impl_->stream.stream());
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
        impl_->pending = Impl::Pending::publication;
    } else {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(impl_->values(), source.data_ptr(), source.nbytes(),
                                                    cudaMemcpyDeviceToHost, impl_->stream.stream()));
        record_use();
    }
}

void RouteReadback::wait() {
    const auto pending = impl_->pending;
    if (pending == Impl::Pending::none)
        return;
    const DeviceGuard guard(impl_->stream.device_index());
    if (pending == Impl::Pending::publication)
        wait_route_publication(static_cast<const std::uint32_t*>(impl_->host->data()), impl_->stream.stream());
    else if (pending == Impl::Pending::event)
        impl_->complete.synchronize();
    else
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(impl_->stream.stream()));
    impl_->pending = Impl::Pending::none;
}

void RouteReadback::drain() noexcept {
    try {
        wait();
    } catch (...) {
        internal::on_device_noexcept(impl_->stream.device_index(),
                                     [&] { (void)cudaStreamSynchronize(impl_->stream.stream()); });
        impl_->pending = Impl::Pending::none;
    }
}

tensor::DenseTensor RouteReadback::host_ids() {
    if (!impl_->capacity())
        throw std::logic_error("route readback was not submitted");
    auto storage = std::make_shared<tensor::TensorStorage>();
    storage->owner = shared_from_this();
    storage->base = impl_->data();
    storage->bytes = impl_->capacity();
    storage->device = tensor::Device(tensor::kCPU);
    storage->pinned = bool(impl_->host);
    return tensor::DenseTensor(
        std::move(storage),
        tensor::make_contiguous_view(impl_->values(), impl_->shape, impl_->type, tensor::Device(tensor::kCPU)), 64);
}

tensor::DenseTensor RouteReadback::host_indices(std::int64_t count) {
    if (count < 0 || count > INT64_MAX / 2)
        throw std::invalid_argument("invalid routed index count");
    if (!impl_->indices.defined() || impl_->indices.size(1) < count)
        impl_->indices = cuda::empty(
            {2, count}, tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt64).pinned_memory(true));
    return impl_->indices;
}

void RouteReadback::begin_use() {
    wait();
    impl_->pending = Impl::Pending::unrecorded;
}

void RouteReadback::record_use() {
    const DeviceGuard guard(impl_->stream.device_index());
    impl_->complete.record(impl_->stream.stream());
    impl_->pending = Impl::Pending::event;
}

std::shared_ptr<RouteReadback> RouteReadbacks::acquire(const StreamHandle& stream) {
    std::lock_guard lock(mutex_);
    for (const auto& buffer : buffers_)
        if (buffer.use_count() == 1 && buffer->matches(stream))
            return buffer;
    auto buffer = std::make_shared<RouteReadback>(stream);
    buffers_.push_back(buffer);
    return buffer;
}

std::vector<std::int64_t> RouteReadbacks::read(const tensor::DenseTensor& ids, RouteReadback* submitted) {
    std::vector<std::int64_t> result(ids.numel());
    if (result.empty())
        return result;
    if (!ids.is_cuda()) {
        const auto host = ids.to(tensor::kInt64).contiguous();
        std::copy_n(host.data_ptr<std::int64_t>(), result.size(), result.data());
        return result;
    }
    std::shared_ptr<RouteReadback> buffer;
    if (!submitted) {
        buffer = acquire(current_stream(ids.get_device()));
        buffer->submit(ids);
        submitted = buffer.get();
    }
    submitted->wait();
    const auto host = submitted->host_ids();
    if (host.sizes() != ids.sizes() || host.scalar_type() != ids.scalar_type())
        throw std::invalid_argument("route readback IDs differ from the submitted geometry");
    if (host.scalar_type() == tensor::kInt32)
        std::copy_n(host.data_ptr<std::int32_t>(), result.size(), result.data());
    else
        std::copy_n(host.data_ptr<std::int64_t>(), result.size(), result.data());
    return result;
}

void RouteReadbacks::drain() {
    std::vector<std::shared_ptr<RouteReadback>> buffers;
    {
        std::lock_guard lock(mutex_);
        buffers = buffers_;
    }
    for (const auto& buffer : buffers)
        buffer->wait();
}

void RouteReadbacks::clear() {
    drain();
    std::lock_guard lock(mutex_);
    buffers_.clear();
}

} // namespace tyloi::cuda
