#pragma once

#include <cstdint>
#include <span>
#include <string>
#include <unordered_map>

namespace tyloi {
struct MoeCacheProfile;
namespace source {
class Source;
}
}

namespace tyloi::weights {

struct ExpertStartupProfile {
    int experts_per_layer = 0;
    std::span<const std::uint16_t> ranks;
    const MoeCacheProfile* explicit_profile = nullptr;
};

ExpertStartupProfile expert_startup_profile(const std::unordered_map<std::string, std::string>& metadata);
ExpertStartupProfile expert_startup_profile(const source::Source& source);

} // namespace tyloi::weights
