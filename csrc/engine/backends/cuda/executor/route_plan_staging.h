#pragma once

#include "engine/error.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/memory/host.h"
#include <mutex>
#include <optional>

namespace tyloi::cuda {

// Both live views and in-flight copies prevent reuse or pressure reclamation.
// Physical bytes stay charged by the tensor.
class RoutePlanStaging final : public memory::HostCache {
  public:
    static constexpr std::size_t byte_limit = 1u << 20;
    explicit RoutePlanStaging(int device) : device_(device) {}
    ~RoutePlanStaging() override {
        if (copied_) {
            try {
                copied_->synchronize();
            } catch (const std::exception&) {
            }
        }
    }

    tensor::DenseTensor acquire(std::int64_t elements) {
        if (elements < 0 || std::uint64_t(elements) > std::uint64_t(INT64_MAX) / sizeof(std::int32_t))
            throw std::invalid_argument("route plan size overflows");
        const auto options = tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt32);
        if (!elements || std::uint64_t(elements) > byte_limit / sizeof(std::int32_t))
            return cuda::empty({elements}, options);
        {
            std::lock_guard lock(mutex_);
            if (idle()) {
                if (host_.numel() >= elements)
                    return host_.narrow(0, 0, elements);
                host_ = {}; // release idle capacity before attempting growth
            }
        }
        // Allocation may invoke pressure callbacks. Never hold our mutex here.
        const DeviceGuard guard(device_);
        const auto capacity = (elements + 1023) / 1024 * 1024;
        tensor::DenseTensor next;
        try {
            next = cuda::empty({capacity}, options.pinned_memory(true));
        } catch (const engine::ResourceExhausted&) {
            // Pinning is optional for a blocking upload. Do not turn a small
            // routing workspace into a request failure under host pressure.
            return cuda::empty({elements}, options);
        }
        {
            std::lock_guard lock(mutex_);
            // Concurrent/live leases are not retained as a second idle block.
            if (!host_.defined())
                host_ = next;
        }
        return next.narrow(0, 0, elements);
    }

    // The pool owns just one pinned block. A separate concurrent lease, an
    // oversized plan or a pageable allocation keeps the blocking copy path.
    tensor::DenseTensor upload(const tensor::DenseTensor& host) {
        const tensor::Device device(tensor::kCUDA, device_);
        if (!host.is_pinned())
            return host.to(device);
        const DeviceGuard guard(device_);
        auto target = cuda::empty(host.sizes(), tensor::TensorOptions{}.device(device).dtype(tensor::kInt32));
        const auto stream = current_stream(device_);
        std::unique_lock lock(mutex_);
        if (!host_.defined() || host_.data_ptr() != host.data_ptr() || (copied_ && !copied_->ready())) {
            lock.unlock();
            cuda::copy_into(target, host);
            return target;
        }
        if (!copied_)
            copied_.emplace();
        cuda::copy_into(target, host, true);
        try {
            copied_->record(stream.stream());
        } catch (...) {
            (void)cudaStreamSynchronize(stream.stream());
            throw;
        }
        return target;
    }

    std::size_t reclaim(std::size_t bytes) override {
        if (!bytes)
            return 0;
        tensor::DenseTensor retired;
        {
            std::lock_guard lock(mutex_);
            if (!idle())
                return 0;
            retired = std::move(host_);
        }
        const auto released = retired.nbytes();
        retired = {};
        return released;
    }
    std::size_t reclaim_unused(std::size_t bytes) override { return reclaim(bytes); }

  private:
    bool idle() const {
        return host_.defined() && host_.weak_storage_owner().use_count() == 1 && (!copied_ || copied_->ready());
    }
    int device_;
    std::mutex mutex_;
    tensor::DenseTensor host_;
    std::optional<Event> copied_;
};

} // namespace tyloi::cuda
