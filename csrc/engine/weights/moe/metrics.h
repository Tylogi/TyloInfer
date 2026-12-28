#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace tyloi::weights {
struct ExpertActivity {
    std::string id;
    int layer = -1, device = -1;
    bool sampled = false;
    std::vector<float> heat;
    // Fraction of each expert's weight bytes currently resident on the device.
    std::vector<std::uint8_t> resident;
};
using ExpertActivitySnapshot = std::vector<ExpertActivity>;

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
