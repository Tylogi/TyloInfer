#pragma once

#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>

namespace tyloi {
struct HostMemorySample {
    std::uint64_t resident_bytes = 0;
    std::uint64_t available_bytes = 0;
    std::optional<std::uint64_t> commit_available_bytes;
    std::uint64_t total_bytes = 0;
    std::optional<std::uint64_t> footprint_bytes;
    std::uint64_t available_host_bytes() const noexcept {
        return commit_available_bytes && *commit_available_bytes < available_bytes ? *commit_available_bytes
                                                                                   : available_bytes;
    }
    // System/commit availability already excludes live allocations.
    std::size_t headroom(std::uint64_t process_limit = 0) const noexcept {
        auto available = available_host_bytes();
        if (process_limit) {
            const auto remaining = resident_bytes < process_limit ? process_limit - resident_bytes : 0;
            if (remaining < available)
                available = remaining;
        }
        const auto maximum = std::numeric_limits<std::size_t>::max();
        return static_cast<std::size_t>(available > maximum ? maximum : available);
    }
};
// System/commit availability already excludes live allocations. Subtract
// resident bytes only from an explicit process limit.
inline std::size_t host_memory_headroom(const HostMemorySample& sample, std::uint64_t process_limit = 0) noexcept {
    return sample.headroom(process_limit);
}
HostMemorySample sample_host_memory();
std::size_t cuda_managed_kv_bytes() noexcept;
std::size_t cuda_staging_bytes() noexcept;
// Optional replicas must leave room for ordinary allocations and OS file I/O.
inline std::size_t optional_host_cache_reserve(const HostMemorySample& sample, std::uint64_t process_limit,
                                               std::size_t working_bytes) noexcept {
    const auto capacity = process_limit ? std::min(process_limit, sample.total_bytes) : sample.total_bytes;
    return std::max<std::uint64_t>(working_bytes, capacity / 10);
}
inline std::size_t optional_host_cache_room(const HostMemorySample& sample, std::uint64_t process_limit,
                                            std::size_t working_bytes) noexcept {
    const auto reserve = optional_host_cache_reserve(sample, process_limit, working_bytes);
    const auto available = sample.headroom(process_limit);
    return available - std::min<std::uint64_t>(available, reserve);
}
// Returns allocator storage physically released; live cache entries are kept.
std::size_t trim_host_cache() noexcept;
/** Limit an optional cache while allowing another owner to grow into free RAM. */
inline std::size_t shared_host_cache_limit(std::size_t ordinary, std::size_t used, std::size_t available,
                                           std::size_t requested) noexcept {
    if (!requested)
        return ordinary;
    if (available >= requested) {
        const auto retained = std::min(ordinary, used);
        return retained + std::min(ordinary - retained, available - requested);
    }
    return std::min(ordinary, used - std::min(used, requested - available));
}

class HostCache {
  public:
    virtual ~HostCache() = default;
    // Return only released backing bytes; outstanding leases remain valid.
    virtual std::size_t reclaim(std::size_t bytes) = 0;
    virtual std::size_t reclaim_duplicates(std::size_t) { return 0; }
    // Allocator-owned idle blocks have no live consumers. Pressure handling
    // releases these before displacing useful model or session cache entries.
    virtual std::size_t reclaim_unused(std::size_t) { return 0; }
};
void register_host_cache(const std::shared_ptr<HostCache>& cache);
std::size_t reclaim_host_caches(std::size_t bytes) noexcept;
// Reclaim under pressure; the caller's existing admission checks still apply.
std::size_t reclaim_host(std::size_t bytes, std::uint64_t process_limit = 0) noexcept;
std::size_t reclaim_host_duplicates(std::size_t bytes) noexcept;
void restore_host_cache_margin() noexcept;

// Optional CPU working-set residency for a complete, nonoverlapping live
// allocation. The caller must release this lease before freeing its memory.
std::shared_ptr<void> retain_host_working_set(void* allocation, std::size_t bytes) noexcept;

enum class HostReleaseReason : std::size_t {
    byte_full,
    queue_full,
    no_worker,
    no_idle,
    closed,
    oversize,
    unpooled,
    count
};
struct HostReleaseProfile {
    std::size_t calls = 0, bytes = 0;
    double ms = 0;
};

// Optional per-thread host allocation diagnostics. No scheduler or device state.
struct HostAllocationProfile {
    bool release_enabled = false;
    double pinned_ms = 0, pool_ms = 0, pool_wait_ms = 0, pool_locked_ms = 0;
    double new_ms = 0, owner_ms = 0;
    std::array<HostReleaseProfile, static_cast<std::size_t>(HostReleaseReason::count)> release{};
    std::size_t pool_release_calls = 0, pool_release_bytes = 0;
    std::size_t pool_retained_peak = 0, pool_idle_peak = 0, pool_pending_peak = 0;
    std::size_t pool_pending_slots_peak = 0, pool_sync_at_full_queue = 0;
    std::size_t pinned_calls = 0, pool_hits = 0, pool_misses = 0;
    std::size_t new_calls = 0, new_bytes = 0, owner_calls = 0;
};

inline thread_local HostAllocationProfile* active_host_allocation_profile = nullptr;
using HostAllocationClock = std::chrono::steady_clock;

template <class Free> void profile_host_release(HostReleaseReason reason, std::size_t bytes, Free free) noexcept {
    auto* profile = active_host_allocation_profile;
    if (!profile || !profile->release_enabled) {
        free();
        return;
    }
    const auto started = HostAllocationClock::now();
    free();
    auto& entry = profile->release[static_cast<std::size_t>(reason)];
    entry.ms += std::chrono::duration<double, std::milli>(HostAllocationClock::now() - started).count();
    ++entry.calls;
    entry.bytes += bytes;
}

class HostAllocationProbe {
  public:
    explicit HostAllocationProbe(HostAllocationProfile& profile) noexcept : previous_(active_host_allocation_profile) {
        active_host_allocation_profile = &profile;
    }
    ~HostAllocationProbe() { active_host_allocation_profile = previous_; }
    HostAllocationProbe(const HostAllocationProbe&) = delete;
    HostAllocationProbe& operator=(const HostAllocationProbe&) = delete;

  private:
    HostAllocationProfile* previous_;
};

} // namespace tyloi

namespace tyloi {
inline std::atomic<std::size_t> tensor_host_bytes{0}, tensor_host_peak_bytes{0};
inline void charge_tensor_host_bytes(std::size_t bytes) {
    const auto used = tensor_host_bytes.fetch_add(bytes) + bytes;
    auto peak = tensor_host_peak_bytes.load();
    while (peak < used && !tensor_host_peak_bytes.compare_exchange_weak(peak, used)) {
    }
}

} // namespace tyloi
