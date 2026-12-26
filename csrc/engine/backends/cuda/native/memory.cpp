#include "memory.h"
#include "context.h"
#include "device.h"
#include "env.h"
#include "components/error.h"
#include "engine/backends/cpu/native/host_working_set.h"
#include "engine/backends/cpu/native/host_parallel.h"
#include "engine/memory/operation_timing.h"

#if defined(__linux__)
#include <sys/mman.h>
#endif
#include <algorithm>
#include <thread>
#include <stdexcept>
#include <atomic>
#include <chrono>
#include <limits>
#include <cstdio>
#include <string>
#include <utility>

namespace tyloi::cuda {

namespace {
thread_local const PinnedAllocationScope* pinned_scope = nullptr;
thread_local unsigned pinned_reclaim_pauses = 0;
thread_local bool pinned_reclaim_running = false;
std::atomic_size_t pinned_live{0}, pinned_proven{std::numeric_limits<std::size_t>::max()};
constexpr auto unknown_pinned_budget = std::numeric_limits<std::size_t>::max();
struct PinnedAllocationTrace {
    using Clock = std::chrono::steady_clock;
    static bool enabled() {
        static const bool value = env_flag("TYLOINFER_TRACE_HOST_ALLOCATION", false);
        return value;
    }
    std::size_t bytes, live;
    const char* role;
    Clock::time_point started;
    explicit PinnedAllocationTrace(std::size_t size, const char* name)
        : bytes(size), live(enabled() ? pinned_live.load(std::memory_order_relaxed) : 0), role(name),
          started(enabled() ? Clock::now() : Clock::time_point{}) {}
    ~PinnedAllocationTrace() {
        if (!enabled())
            return;
        const auto ms = std::chrono::duration<double, std::milli>(Clock::now() - started).count();
        if (ms >= 1.0)
            std::fprintf(stderr,
                         "native_host_allocation role=%s bytes=%zu live_before=%zu live_after=%zu elapsed_ms=%.3f\n",
                         role ? role : "storage", bytes, live, pinned_live.load(std::memory_order_relaxed), ms);
    }
};
} // namespace
PinnedAllocationScope::PinnedAllocationScope(int device, cudaStream_t stream,
                                             std::function<std::size_t(std::size_t)> reclaim)
    : previous_(pinned_scope), device_(device), stream_(stream), reclaim_(std::move(reclaim)) {
    if (device < 0)
        throw std::invalid_argument("pinned allocation scope requires a CUDA device");
    pinned_scope = this;
}
PinnedAllocationScope::PinnedAllocationScope(int device, std::function<std::size_t(std::size_t)> reclaim)
    : PinnedAllocationScope(device, nullptr, std::move(reclaim)) {
    current_stream_ = true;
}
PinnedAllocationScope::~PinnedAllocationScope() noexcept { pinned_scope = previous_; }
PinnedReclaimPause::PinnedReclaimPause() noexcept { ++pinned_reclaim_pauses; }
PinnedReclaimPause::~PinnedReclaimPause() noexcept { --pinned_reclaim_pauses; }
bool pinned_allocation_scope_active() noexcept { return pinned_scope != nullptr; }
std::size_t reclaim_pinned_allocation(std::size_t bytes) {
    if (!bytes || !pinned_scope || pinned_reclaim_pauses || pinned_reclaim_running || !pinned_scope->reclaim_)
        return 0;
    DeviceGuard guard(pinned_scope->device_);
    cudaStreamCaptureStatus capture;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(
        pinned_scope->current_stream_ ? current_stream(pinned_scope->device_).stream() : pinned_scope->stream_,
        &capture));
    if (capture != cudaStreamCaptureStatusNone)
        return 0;
    struct Running {
        Running() { pinned_reclaim_running = true; }
        ~Running() { pinned_reclaim_running = false; }
    } running;
    return pinned_scope->reclaim_(bytes);
}
namespace {
#if defined(__linux__) && defined(MADV_POPULATE_WRITE) && defined(MADV_HUGEPAGE)
// Fault large upload arenas in parallel before registering them. Keep the
// entire arena in one mapping so a replay can address any projection by offset.
cudaError_t register_upload(void** destination, std::size_t bytes) {
    constexpr std::size_t grain = 8u << 20;
    if (bytes < 2 * grain || bytes > std::size_t(INT64_MAX))
        return cudaErrorNotSupported;
    void* base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (base == MAP_FAILED)
        return cudaErrorNotSupported;
    const auto unmap = [bytes](void* address) { munmap(address, bytes); };
    std::unique_ptr<void, decltype(unmap)> owner(base, unmap);
    (void)madvise(base, bytes, MADV_HUGEPAGE);
    std::atomic<bool> failed{false};
    const auto threads = std::clamp(std::thread::hardware_concurrency(), 1u, 16u);
    host_parallel_for(0, 1 + (bytes - 1) / grain, 1, int(threads), [&](auto first, auto end) {
        const auto offset = std::size_t(first) * grain;
        const auto length = std::min(bytes, std::size_t(end) * grain) - offset;
        if (madvise(static_cast<std::byte*>(base) + offset, length, MADV_POPULATE_WRITE))
            failed.store(true, std::memory_order_relaxed);
    });
    if (failed.load(std::memory_order_relaxed))
        return cudaErrorNotSupported;
    const auto result = cudaHostRegister(base, bytes, cudaHostRegisterMapped);
    if (result == cudaSuccess)
        *destination = owner.release();
    else if (result == cudaErrorNotSupported || result == cudaErrorInvalidValue || pinned_allocation_rejected(result))
        (void)cudaGetLastError();
    return result;
}
#endif
} // namespace
cudaError_t allocate_pinned_host(void** destination, std::size_t bytes, unsigned flags, const char* role,
                                 PinnedHostSource* upload) {
    if (!destination)
        return cudaErrorInvalidValue;
    *destination = nullptr;
    if (upload)
        *upload = PinnedHostSource::allocated;
    if (!bytes)
        return cudaSuccess;
    const PinnedAllocationTrace trace(bytes, role);
    const auto charge = [&] {
        const auto live = pinned_live.fetch_add(bytes, std::memory_order_relaxed) + bytes;
        auto prior = pinned_proven.load(std::memory_order_relaxed);
        while (prior != unknown_pinned_budget && prior < live &&
               !pinned_proven.compare_exchange_weak(prior, live, std::memory_order_relaxed)) {
        }
    };
#if defined(__linux__) && defined(MADV_POPULATE_WRITE) && defined(MADV_HUGEPAGE)
    if (upload && flags == cudaHostAllocDefault) {
        const auto status = register_upload(destination, bytes);
        if (status == cudaSuccess) {
            *upload = PinnedHostSource::registered_pages;
            charge();
            return status;
        }
        if (status != cudaErrorNotSupported && status != cudaErrorInvalidValue && !pinned_allocation_rejected(status))
            return status;
    }
#endif
    auto result = cudaHostAlloc(destination, bytes, flags);
    if (result == cudaSuccess) {
        charge();
        return result;
    }
    if (!pinned_allocation_rejected(result))
        return result;
    pinned_proven.store(pinned_live.load(std::memory_order_relaxed), std::memory_order_relaxed);
    (void)cudaGetLastError();
    const auto released = reclaim_pinned_allocation(bytes);
    if (!released)
        return result;
    std::fprintf(stderr,
                 "native_required_pinned_recovery role=%s requested_bytes=%zu released_bytes=%zu allocation_only=1\n",
                 role ? role : "storage", bytes, released);
    result = cudaHostAlloc(destination, bytes, flags);
    if (result == cudaSuccess)
        charge();
    return result;
}
cudaError_t release_pinned_host(void* pointer, std::size_t bytes, PinnedHostSource source) noexcept {
    if (!pointer)
        return cudaSuccess;
#if defined(__linux__)
    if (source == PinnedHostSource::registered_pages) {
        const auto result = cudaHostUnregister(pointer);
        if (result == cudaSuccess) {
            munmap(pointer, bytes);
            pinned_live.fetch_sub(bytes, std::memory_order_relaxed);
        }
        return result;
    }
#endif
    const auto result = cudaFreeHost(pointer);
    if (result == cudaSuccess)
        pinned_live.fetch_sub(bytes, std::memory_order_relaxed);
    return result;
}
PinnedMemoryBudgetStats pinned_memory_budget_stats() noexcept {
    const auto proven = pinned_proven.load(std::memory_order_relaxed);
    return {pinned_live.load(std::memory_order_relaxed), proven == unknown_pinned_budget ? 0 : proven,
            proven != unknown_pinned_budget};
}
std::size_t pinned_headroom_shortage(std::size_t live, std::size_t budget, std::size_t required,
                                     std::size_t margin) noexcept {
    const auto maximum = std::numeric_limits<std::size_t>::max();
    const auto goal = required > maximum - margin ? maximum : required + margin;
    if (live <= budget) {
        const auto free = budget - live;
        return goal > free ? goal - free : 0;
    }
    const auto excess = live - budget;
    return goal > maximum - excess ? maximum : goal + excess;
}
void reserve_pinned_workspace(std::size_t required, std::size_t margin,
                              const std::function<std::size_t(std::size_t)>& reclaim) {
    const auto before = pinned_memory_budget_stats();
    if (!before.proven)
        return;
    const auto shortage = pinned_headroom_shortage(before.live_bytes, before.proven_bytes, required, margin);
    std::size_t released = 0;
    if (shortage && reclaim) {
        const PinnedReclaimPause boundary;
        released = reclaim(shortage);
    }
    const auto after = pinned_memory_budget_stats();
    if (pinned_headroom_shortage(after.live_bytes, after.proven_bytes, required, margin))
        throw ResourceExhausted("CUDA pinned allocation failed: required_headroom=" + std::to_string(required) +
                                " safety_margin=" + std::to_string(margin) +
                                " live_bytes=" + std::to_string(after.live_bytes) +
                                " proven_budget=" + std::to_string(after.proven_bytes) + " before_state_advance=1");
    if (released || env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
        std::fprintf(stderr,
                     "native_pinned_workspace_admission required_bytes=%zu safety_margin_bytes=%zu live_bytes=%zu "
                     "proven_budget_bytes=%zu optional_released_bytes=%zu before_state_advance=1\n",
                     required, margin, after.live_bytes, after.proven_bytes, released);
}

Buffer::Buffer(std::shared_ptr<Context> context, std::size_t bytes) : context_(std::move(context)), bytes_(bytes) {
    if (!context_) {
        throw std::invalid_argument("CUDA buffer requires a context");
    }
    stream_ = current_stream(context_->device());
    data_ = context_->allocate(bytes_, stream_.stream());
}

Buffer::~Buffer() noexcept { reset(); }

Buffer::Buffer(Buffer&& other) noexcept
    : context_(std::move(other.context_)), data_(std::exchange(other.data_, nullptr)),
      bytes_(std::exchange(other.bytes_, 0)), stream_(std::exchange(other.stream_, {})) {}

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
        allocation = allocate_pinned_host(&data_, bytes_, flags, "host_buffer");
    }
    if (pinned_allocation_rejected(allocation)) {
        (void)cudaGetLastError();
        data_ = nullptr;
        throw ResourceExhausted("CUDA pinned allocation failed: requested=" + std::to_string(bytes_) +
                                " error=" + cudaGetErrorName(allocation));
    }
    TYLOINFER_NATIVE_CUDA_CHECK(allocation);
    {
        const engine::memory_timing::Scope timing(engine::memory_timing::Operation::host_retain);
        try {
            working_set_ = retain_host_working_set(data_, bytes_);
        } catch (...) {
            (void)release_pinned_host(data_, bytes_);
            data_ = nullptr;
            bytes_ = 0;
            throw;
        }
    }
}

HostBuffer::~HostBuffer() noexcept { reset(); }

HostBuffer::HostBuffer(HostBuffer&& other) noexcept
    : data_(std::exchange(other.data_, nullptr)), bytes_(std::exchange(other.bytes_, 0)),
      working_set_(std::move(other.working_set_)) {}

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
        (void)release_pinned_host(data_, bytes_);
    }
    data_ = nullptr;
    bytes_ = 0;
}

} // namespace tyloi::cuda
