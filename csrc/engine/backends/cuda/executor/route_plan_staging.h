#pragma once

#include "components/error.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/memory/host.h"
#include <mutex>

namespace tyloi::cuda {

// Only for synchronous route-plan uploads. A returned tensor is a read/write
// lease: keep it alive until the upload finishes. Outstanding views prevent
// reuse and pressure reclamation. Physical bytes stay charged by the tensor.
class RoutePlanStaging final : public HostCache {
public:
    static constexpr std::size_t byte_limit = 1u << 20;
    explicit RoutePlanStaging(int device) : device_(device) {}

    DenseTensor acquire(std::int64_t elements) {
        if (elements < 0 || std::uint64_t(elements) > std::uint64_t(INT64_MAX) / sizeof(std::int32_t))
            throw std::invalid_argument("route plan size overflows");
        const auto options = TensorOptions{}.device(kCPU).dtype(kInt32);
        if (!elements || std::uint64_t(elements) > byte_limit / sizeof(std::int32_t))
            return cuda::empty({elements}, options);
        {
            std::lock_guard lock(mutex_);
            if (idle()) {
                if (host_.numel() >= elements) return host_.narrow(0, 0, elements);
                host_ = {}; // release idle capacity before attempting growth
            }
        }
        // Allocation may invoke pressure callbacks. Never hold our mutex here.
        const DeviceGuard guard(device_);
        const auto capacity = (elements + 1023) / 1024 * 1024;
        DenseTensor next;
        try { next = cuda::empty({capacity}, options.pinned_memory(true)); }
        catch (const MfqResourceExhausted&) {
            // Pinning is optional for a blocking upload. Do not turn a small
            // routing workspace into a request failure under host pressure.
            return cuda::empty({elements}, options);
        }
        {
            std::lock_guard lock(mutex_);
            // Concurrent/live leases are not retained as a second idle block.
            if (!host_.defined()) host_ = next;
        }
        return next.narrow(0, 0, elements);
    }

    std::size_t reclaim(std::size_t bytes) override {
        if (!bytes) return 0;
        DenseTensor retired;
        {
            std::lock_guard lock(mutex_);
            if (!idle()) return 0;
            retired = std::move(host_);
        }
        const auto released = retired.nbytes();
        retired = {};
        return released;
    }
    std::size_t reclaim_unused(std::size_t bytes) override { return reclaim(bytes); }

private:
    bool idle() const { return host_.defined() && host_.weak_storage_owner().use_count() == 1; }
    int device_;
    std::mutex mutex_;
    DenseTensor host_;
};

} // namespace tyloi::cuda
