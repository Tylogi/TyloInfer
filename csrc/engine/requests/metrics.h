#pragma once

#include <array>
#include <cstdint>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::engine {

using Metrics = std::vector<std::pair<std::string, double>>;

namespace mtp {

inline constexpr int kReportedDraftDepth = 7;

struct GenerationStats {
    bool available = false;
    bool used = false;
    std::uint64_t cycles = 0;
    std::uint64_t drafted_tokens = 0;
    std::uint64_t accepted_tokens = 0;
    std::array<std::uint64_t, kReportedDraftDepth + 1> depth_cycles{};
    std::array<std::uint64_t, kReportedDraftDepth> position_drafted{};
    std::array<std::uint64_t, kReportedDraftDepth> position_accepted{};
    std::array<double, kReportedDraftDepth + 1> measured_depth_ms{};
    int selected_depth = 0;
    std::uint64_t standard_tokens = 0;
    std::uint64_t park_count = 0;
    std::uint64_t reentry_probes = 0;
    // Host wall time, including waits observed in each phase; no extra GPU
    // synchronization is inserted for measurement.
    double target_ms = 0;
    double head_ms = 0;
    double rollback_ms = 0;
};

} // namespace mtp

} // namespace tyloi::engine
