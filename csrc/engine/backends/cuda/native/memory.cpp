#include "memory.h"
#include "context.h"
#include "device.h"
#include "components/error.h"
#include "engine/backends/cpu/native/host_working_set.h"
#include "engine/memory/operation_timing.h"

#include <stdexcept>
#include <string>
#include <utility>

namespace tyloi::cuda {

Buffer::Buffer(std::shared_ptr<Context> context, std::size_t bytes)
    : context_(std::move(context)), bytes_(bytes) {
    if (!context_) {
        throw std::invalid_argument("CUDA buffer requires a context");
    }
    stream_ = current_stream(context_->device());
    data_ = context_->allocate(bytes_, stream_.stream());
}

Buffer::~Buffer() noexcept {
    reset();
}

Buffer::Buffer(Buffer&& other) noexcept
    : context_(std::move(other.context_)),
      data_(std::exchange(other.data_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)),
      stream_(std::exchange(other.stream_, {})) {}

Buffer& Buffer::operator=(Buffer&& other) noexcept {
    if (this != &other) {
        reset();
        context_ = std::move(other.context_);
        data_ = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        stream_ = std::exchange(other.stream_, {});
    }
    return *this;
}

void Buffer::reset() noexcept {
    if (context_ && data_ != nullptr) {
        context_->release(data_, bytes_, stream_.stream());
    }
    data_ = nullptr;
    bytes_ = 0;
    stream_ = {};
    context_.reset();
}

HostBuffer::HostBuffer(std::size_t bytes, bool mapped) : bytes_(bytes) {
    if (bytes_ == 0) {
        return;
    }
    const auto flags = mapped ? cudaHostAllocMapped : cudaHostAllocDefault;
    cudaError_t allocation;
    {
        const engine::memory_timing::Scope timing(engine::memory_timing::Operation::host_allocate);
        allocation=cudaHostAlloc(&data_,bytes_,flags);
    }
    if(pinned_allocation_rejected(allocation)) {
        (void)cudaGetLastError();
        data_=nullptr;
        throw MfqResourceExhausted("CUDA pinned allocation failed: requested="+std::to_string(bytes_)+
            " error="+cudaGetErrorName(allocation));
    }
    TYLOINFER_NATIVE_CUDA_CHECK(allocation);
    {
        const engine::memory_timing::Scope timing(engine::memory_timing::Operation::host_retain);
        working_set_ = retain_host_working_set(data_, bytes_);
    }
}

HostBuffer::~HostBuffer() noexcept {
    reset();
}

HostBuffer::HostBuffer(HostBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)), working_set_(std::move(other.working_set_)) {}

HostBuffer& HostBuffer::operator=(HostBuffer&& other) noexcept {
    if (this != &other) {
        reset();
        data_ = std::exchange(other.data_, nullptr);
        bytes_ = std::exchange(other.bytes_, 0);
        working_set_ = std::move(other.working_set_);
    }
    return *this;
}

void HostBuffer::reset() noexcept {
    working_set_.reset();
    if (data_ != nullptr) {
        const engine::memory_timing::Scope timing(engine::memory_timing::Operation::host_free);
        (void)cudaFreeHost(data_);
    }
    data_ = nullptr;
    bytes_ = 0;
}

}  // namespace tyloi::cuda
