#pragma once

#include "engine/metrics.h"

#include <array>
#include <atomic>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <string>

namespace tyloi::engine::memory_timing {

enum class Operation : std::size_t {
    workspace,
    workspace_reclaim,
    workspace_weights,
    pin_admission,
    pin_query,
    pin_join,
    pin_reclaim,
    pin_soft_reclaim,
    pin_hard_reclaim,
    host_allocate,
    host_retain,
    host_free,
    host_compact,
    host_demote,
    device_reclaim,
    device_reclaim_wait,
    device_reclaim_segments,
    device_reclaim_trim,
    archive_wait,
    count
};

inline constexpr std::array<const char*, static_cast<std::size_t>(Operation::count)> names{"workspace",
                                                                                           "workspace_reclaim",
                                                                                           "workspace_weights",
                                                                                           "pin_admission",
                                                                                           "pin_query",
                                                                                           "pin_join",
                                                                                           "pin_reclaim",
                                                                                           "pin_soft_reclaim",
                                                                                           "pin_hard_reclaim",
                                                                                           "host_allocate",
                                                                                           "host_retain",
                                                                                           "host_free",
                                                                                           "host_compact",
                                                                                           "host_demote",
                                                                                           "device_reclaim",
                                                                                           "device_reclaim_wait",
                                                                                           "device_reclaim_segments",
                                                                                           "device_reclaim_trim",
                                                                                           "archive_wait"};
struct Counter {
    std::atomic<std::uint64_t> nanoseconds{0}, calls{0};
};
inline std::array<Counter, names.size()> counters;

// CPU wall time only: no device synchronization or request-thread logging.
// Nested operation totals overlap and must not be added together.
class Scope {
  public:
    explicit Scope(Operation operation) noexcept
        : counter_(counters[static_cast<std::size_t>(operation)]), started_(Clock::now()) {}
    ~Scope() {
        const auto elapsed = std::chrono::duration_cast<std::chrono::nanoseconds>(Clock::now() - started_).count();
        counter_.nanoseconds.fetch_add(static_cast<std::uint64_t>(elapsed), std::memory_order_relaxed);
        counter_.calls.fetch_add(1, std::memory_order_relaxed);
    }
    Scope(const Scope&) = delete;
    Scope& operator=(const Scope&) = delete;

  private:
    using Clock = std::chrono::steady_clock;
    Counter& counter_;
    Clock::time_point started_;
};

inline void append_metrics(Metrics& result) {
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto prefix = std::string("memory_operation_") + names[i];
        result.emplace_back(prefix + "_ms", double(counters[i].nanoseconds.load(std::memory_order_relaxed)) / 1e6);
        result.emplace_back(prefix + "_calls", double(counters[i].calls.load(std::memory_order_relaxed)));
    }
}

} // namespace tyloi::engine::memory_timing
