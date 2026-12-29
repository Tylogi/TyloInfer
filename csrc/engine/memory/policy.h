#pragma once

#include "engine/tensor/types.h"

#include <cstddef>
#include <cstdint>
#include <array>
#include <atomic>
#include <chrono>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::memory {

// Conservative defaults for the managed KV arena and host staging window.
inline constexpr std::size_t managed_kv_bytes = std::size_t(4) << 30;
inline constexpr std::size_t staging_bytes = std::size_t(1) << 30;

} // namespace tyloi::memory

namespace tyloi::state {
struct KvOffloadConfig {
    std::size_t gpu_budget_bytes = 0;
    std::size_t ram_budget_bytes = 0;
    std::size_t buffer_bytes = 64ULL << 20;
    std::string directory;
    bool preallocate = false;
    bool ram_preallocated = true;
    bool ssd_enabled = true;
    bool grow_ram = false;
    ::tyloi::Device device{::tyloi::DeviceType::cuda, 0};
    std::size_t gpu_hot_bytes() const { return gpu_budget_bytes - buffer_bytes; }
};

} // namespace tyloi::state
namespace tyloi::engine {
class Budget;

// Placement applies to raw K/V. Indexer and kernel scratch remain device-local.
struct KvOptions {
    std::string placement = "auto";
    bool dynamic = false;
    bool preallocate_context = false;
    bool budget_policy = false, ram_preallocated = true;
    std::size_t gpu_budget = 0;
    std::size_t gpu_limit = 0, ram_limit = 0;
    bool ram_limit_set = false;
    bool additional_request = false;
    std::int64_t auto_stream_threshold = 65536, resident_cells = 32768;
    std::string directory;
    bool relative_kv_int8 = false;
    // Empty selects ordinary KV, zero selects experimental TQ without RAM
    // snapshots, and positive values specify the canonical RAM precision.
    std::optional<int> qsa_ram_bits;
    bool qsa_fixed_precision = false;
    std::string qsa_directory;
};

std::size_t available_kv_ram(const KvOptions&);
std::size_t admit_kv_ram_growth(std::size_t bytes, Budget* budget);

struct KvDemand {
    std::size_t raw = 0, index = 0, reserve = 0, per_cell = 0, metadata = 0, initial_mapped = 0, stream_buffer = 0,
                allocations = 0;
    std::int64_t maximum = 0, cells = 0;
    bool discrete = false, dynamic_available = false, admission = false;
    bool packed_stream = false;
    std::size_t host_index_bytes = 0;
};

struct KvPlacement {
    std::size_t gpu = 0;
    std::int64_t cells = 0;
    bool exclusive = false, raw_host_only = false, automatic_ram = false;
    std::optional<state::KvOffloadConfig> offload;
    std::optional<std::size_t> disk_needed;
};

} // namespace tyloi::engine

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

inline void append_metrics(std::vector<std::pair<std::string, double>>& result) {
    for (std::size_t i = 0; i < names.size(); ++i) {
        const auto prefix = std::string("memory_operation_") + names[i];
        result.emplace_back(prefix + "_ms", double(counters[i].nanoseconds.load(std::memory_order_relaxed)) / 1e6);
        result.emplace_back(prefix + "_calls", double(counters[i].calls.load(std::memory_order_relaxed)));
    }
}

} // namespace tyloi::engine::memory_timing

namespace tyloi::engine::mtp {
inline constexpr int kMaximumDraftDepth = 5;
// A block drafter produces seven proposals plus the target anchor row.
inline constexpr int kMaximumBlockwiseDraftDepth = 7;
inline constexpr int kMaximumReportedDraftDepth = kMaximumBlockwiseDraftDepth;
} // namespace tyloi::engine::mtp

namespace tyloi::engine {
inline constexpr std::size_t max_continuous_batch_sequences = 32;
}
