#pragma once

#include <cstdint>

namespace tyloi::weights {

// Cumulative execution costs, independent of residency inventories.
struct RoutedTimings {
    std::uint64_t packing_ns = 0;
    std::uint64_t cpu_math_ns = 0;
    std::uint64_t cpu_wait_ns = 0;
    std::uint64_t evacuation_ns = 0;

    RoutedTimings& operator+=(const RoutedTimings& other) {
        packing_ns += other.packing_ns;
        cpu_math_ns += other.cpu_math_ns;
        cpu_wait_ns += other.cpu_wait_ns;
        evacuation_ns += other.evacuation_ns;
        return *this;
    }
};

} // namespace tyloi::weights
