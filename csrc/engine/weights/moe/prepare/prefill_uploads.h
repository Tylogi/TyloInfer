#pragma once
#include "engine/backends/cuda/native/memory.h"

#include "engine/backends/cuda/executor/graph/registry.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cpu/native/host_copy.h"
#include "engine/weights/prefetch.h"
#include "components/error.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <limits>
#include <mutex>

namespace tyloi::weights {

class PrefillHostPacket {
  public:
    struct Range {
        std::shared_ptr<const void> owner;
        const std::byte* source;
        std::size_t offset, bytes;
    };

    ~PrefillHostPacket() {
        if (packing_.valid())
            packing_.wait();
        if (uploaded_) {
            try {
                uploaded_->synchronize();
            } catch (const cuda::Error&) {
            }
        }
    }

    bool issue(std::size_t bytes, std::size_t available, std::vector<Range> ranges) {
        const cuda::PinnedReclaimPause optional_ring;
        if (!bytes || ranges.empty())
            return false;
        std::size_t end = 0;
        for (const auto& range : ranges) {
            if (!range.source || range.offset < end || range.offset > bytes || range.bytes > bytes - range.offset)
                throw std::invalid_argument("Invalid prefill host packet range");
            end = range.offset + range.bytes;
        }
        if (packing_.valid())
            packing_.get();
        if (uploaded_) {
            uploaded_->synchronize();
            uploaded_.reset();
        }
        if (bytes > capacity()) {
            if (bytes > available || bytes > std::size_t(std::numeric_limits<std::int64_t>::max()))
                return false;
            const auto limit = std::min(available, std::size_t(std::numeric_limits<std::int64_t>::max()));
            const auto growth = std::min(std::bit_ceil(bytes), limit);
            try {
                packet_ = cuda::empty({static_cast<std::int64_t>(growth)},
                                      TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(true));
            } catch (const ResourceExhausted&) {
                return false;
            }
        }
        auto* data = packet_.data_ptr<std::byte>();
        std::packaged_task<void()> task([data, ranges = std::move(ranges)] {
            std::vector<HostCopy> copies;
            copies.reserve(ranges.size());
            for (const auto& range : ranges) {
                if (!copies.empty()) {
                    auto* end = static_cast<std::byte*>(copies.back().destination) + copies.back().bytes;
                    std::memset(end, 0, data + range.offset - end);
                }
                copies.push_back({data + range.offset, range.source, range.bytes});
            }
            copy_host_ranges(copies);
        });
        auto pending = task.get_future();
        submit_weight_prefetch(std::move(task));
        packing_ = std::move(pending);
        return true;
    }

    std::size_t capacity() const { return packet_.defined() ? packet_.nbytes() : 0; }
    bool idle() const {
        return (!packing_.valid() || packing_.wait_for(std::chrono::seconds(0)) == std::future_status::ready) &&
               (!uploaded_ || uploaded_->ready());
    }

    std::shared_ptr<cuda::Event> upload(const DenseTensor& target, std::size_t bytes,
                                        const cuda::StreamHandle& stream) {
        packing_.get();
        auto ready = std::make_shared<cuda::Event>();
        TYLOINFER_NATIVE_CUDA_CHECK(
            cudaMemcpyAsync(target.data_ptr(), packet_.data_ptr(), bytes, cudaMemcpyHostToDevice, stream.stream()));
        try {
            ready->record(stream.stream());
        } catch (...) {
            (void)cudaStreamSynchronize(stream.stream());
            throw;
        }
        uploaded_ = ready;
        if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
            static std::atomic<bool> reported{false};
            if (!reported.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "native_expert_prefill_host_packet actual_match=1 bytes=%zu\n", bytes);
        }
        return ready;
    }

  private:
    DenseTensor packet_;
    std::future<void> packing_;
    std::shared_ptr<cuda::Event> uploaded_;
};

class PrefillHostPackets {
  public:
    std::shared_ptr<PrefillHostPacket> acquire() {
        std::lock_guard lock(mutex_);
        for (auto& packet : packets_) {
            if (!packet)
                packet = std::make_shared<PrefillHostPacket>();
            if (packet.use_count() == 1 && packet->idle())
                return packet;
        }
        return {};
    }

    std::size_t reclaim(std::size_t bytes) {
        std::lock_guard lock(mutex_);
        auto registration = cuda::try_host_registration();
        if (!registration.owns_lock())
            return 0;
        std::size_t released = 0;
        for (auto& packet : packets_) {
            if (released >= bytes)
                break;
            if (!packet || packet.use_count() != 1 || !packet->idle())
                continue;
            released += packet->capacity();
            packet.reset();
        }
        return released;
    }

  private:
    std::mutex mutex_;
    std::array<std::shared_ptr<PrefillHostPacket>, 2> packets_;
};

class PrefillExpertUploads {
  public:
    static constexpr std::size_t max_buffers = 2;

    explicit PrefillExpertUploads(cuda::StreamHandle compute) : compute_(std::move(compute)) {}

    const cuda::StreamHandle& stream() {
        if (!copy_)
            copy_ = cuda::stream_from_pool(false, compute_.device_index());
        return copy_;
    }

    std::size_t scratch_capacity(std::size_t ordinary) const {
        const auto context = cuda::default_context(compute_.device_index());
        const auto borrowed = context->workspace_available();
        return ordinary + std::min(borrowed, std::numeric_limits<std::size_t>::max() - ordinary);
    }

    struct Waves {
        std::size_t buffers = 0;
        std::size_t experts = 0;
    };

    Waves reserve_waves(std::size_t remaining, std::size_t preferred, std::size_t expert_bytes, std::size_t available,
                        TensorOptions options) {
        if (!remaining || !preferred || !expert_bytes)
            return {};
        preferred =
            std::min({remaining, preferred, std::size_t(std::numeric_limits<std::int64_t>::max()) / expert_bytes});
        if (preferred == remaining && reserve(1, preferred * expert_bytes, available, options))
            return {1, preferred};
        // When the layer needs several waves, try smaller double-buffered
        // waves before serializing uploads through a single slot.
        for (auto count = max_buffers; count; --count) {
            auto wave = std::min(preferred, remaining - 1);
            if (wave && !fits(count, wave * expert_bytes, available)) {
                // The same-size allocations have monotonic fit. Keep the
                // largest fitting wave when just a few images exceed room.
                std::size_t smaller = 0, larger = wave;
                while (larger - smaller > 1) {
                    const auto middle = smaller + (larger - smaller) / 2;
                    if (fits(count, middle * expert_bytes, available))
                        smaller = middle;
                    else
                        larger = middle;
                }
                wave = smaller;
            }
            for (; wave; wave /= 2) {
                if (reserve(count, wave * expert_bytes, available, options))
                    return {count, wave};
            }
        }
        return {};
    }

    // Submit eager compute before the host prepares more weights. A query
    // gives buffered drivers a submission point without waiting for completion.
    void submit_compute() const {
        const auto stream = compute_.stream();
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone)
            return;
        const auto status = cudaStreamQuery(stream);
        if (status != cudaErrorNotReady)
            TYLOINFER_NATIVE_CUDA_CHECK(status);
    }

  private:
    bool fits(std::size_t count, std::size_t bytes, std::size_t ordinary) const {
        const auto context = cuda::default_context(compute_.device_index());
        return context->workspace_allocations_fit(std::vector<std::size_t>(count, bytes), ordinary, compute_.stream());
    }

    bool reserve(std::size_t count, std::size_t bytes, std::size_t ordinary, TensorOptions options) {
        if (!count || count > slots_.size() || !bytes || bytes > std::numeric_limits<std::int64_t>::max())
            return false;
        if (!fits(count, bytes, ordinary))
            return false;

        // Publish both buffers together. A partial allocation releases its
        // backing before the caller retries at the smaller size.
        std::array<DenseTensor, max_buffers> images;
        try {
            for (std::size_t i = 0; i < count; ++i)
                images[i] = cuda::empty({static_cast<std::int64_t>(bytes)}, options.dtype(kUInt8));
        } catch (const ResourceExhausted&) {
            return false;
        }
        const auto& copy = stream();
        cuda::Event allocated;
        allocated.record(compute_.stream());
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(copy.stream(), allocated.get(), 0));
        for (std::size_t i = 0; i < count; ++i) {
            images[i].record_stream(reinterpret_cast<std::uintptr_t>(copy.stream()), copy.lifetime());
            slots_[i].image = std::move(images[i]);
        }
        return true;
    }

  public:
    const DenseTensor& begin(std::size_t slot) const {
        const auto& entry = slots_[slot];
        if (entry.consumed)
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(copy_.stream(), entry.consumed->get(), 0));
        return entry.image;
    }

    // Some clients also reuse host-owned descriptors for the slot.
    void wait_until_consumed(std::size_t slot) const {
        if (const auto& event = slots_[slot].consumed)
            event->synchronize();
    }

    void finish(std::size_t slot) {
        auto& event = slots_[slot].consumed;
        if (!event)
            event.emplace();
        event->record(compute_.stream());
    }

  private:
    struct Slot {
        DenseTensor image;
        std::optional<cuda::Event> consumed;
    };
    cuda::StreamHandle compute_, copy_;
    std::array<Slot, max_buffers> slots_;
};

} // namespace tyloi::weights
