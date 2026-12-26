#pragma once

#include "engine/weights/source/checkpoint_identity.h"
#include "engine/weights/source/source.h"

#include <cstdint>
#include <iterator>
#include <span>
#include <string>
#include <string_view>

namespace tyloi {
struct MoeCacheProfile;
}

namespace tyloi::weights {

struct ExpertStartupProfile {
    int experts_per_layer = 0;
    std::span<const std::uint16_t> ranks;
    const MoeCacheProfile* explicit_profile = nullptr;
};

inline ExpertStartupProfile expert_startup_profile(const std::unordered_map<std::string, std::string>& metadata) {
    const auto identity = source::checkpoint_identity(metadata);
    if (!identity)
        return {};
    auto checkpoint = std::string_view(*identity);
    if (const auto slash = checkpoint.find('/'); slash != std::string_view::npos)
        checkpoint.remove_prefix(slash + 1);
    constexpr std::string_view family = "Qwen3.8-Flash-Next";
    if (!checkpoint.starts_with(family) ||
        (checkpoint.size() > family.size() && checkpoint[family.size()] != ' ' && checkpoint[family.size()] != '-'))
        return {};

    // The rank uses the original checkpoint's layer and expert numbering.
    static constexpr std::uint16_t ranks[]{
#include "flash_next_expert_profile.inc"
    };
    constexpr int experts_per_layer = 512;
    static_assert(std::size(ranks) == 48 * experts_per_layer);
    return {experts_per_layer, ranks};
}

inline ExpertStartupProfile expert_startup_profile(const source::Source& source) {
    return expert_startup_profile(source.metadata());
}

} // namespace tyloi::weights
