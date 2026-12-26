#pragma once

#include <chrono>
#include <cstddef>
#include <array>

namespace tyloi {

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

// Optional per-thread host allocation diagnostics. No scheduler or CUDA state.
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

// The callback performs the original free. No clocks or counters are touched
// without an explicit per-thread allocation diagnostic probe.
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
