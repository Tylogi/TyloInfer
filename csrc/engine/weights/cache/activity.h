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
} // namespace tyloi::weights
