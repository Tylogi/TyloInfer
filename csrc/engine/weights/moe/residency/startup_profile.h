#pragma once

#include "engine/weights/source/source.h"

#include "nlohmann/json.hpp"

#include <cstdint>
#include <iterator>
#include <span>
#include <string>
#include <string_view>

namespace tyloi::weights {

struct ExpertStartupProfile {
    int experts_per_layer = 0;
    std::span<const std::uint16_t> ranks;
};

inline ExpertStartupProfile expert_startup_profile(const source::Source& source) {
    const auto& metadata = source.metadata();
    std::string checkpoint;
    if (const auto name = metadata.find("general.name"); name != metadata.end()) {
        checkpoint = name->second;
    } else if (const auto found = metadata.find("gguf_metadata"); found != metadata.end()) {
        const auto model = nlohmann::json::parse(found->second, nullptr, false);
        if (model.is_object()) {
            const auto name = model.find("general.name");
            if (name != model.end() && name->is_string()) checkpoint = name->get<std::string>();
        }
    }
    constexpr std::string_view family = "Qwen3.8-Flash-Next";
    if (!checkpoint.starts_with(family) ||
        (checkpoint.size() > family.size() && checkpoint[family.size()] != ' ' &&
         checkpoint[family.size()] != '-')) return {};

    // The rank uses the original checkpoint's layer and expert numbering.
    static constexpr std::uint16_t ranks[]{
#include "flash_next_expert_profile.inc"
    };
    constexpr int experts_per_layer = 512;
    static_assert(std::size(ranks) == 48 * experts_per_layer);
    return {experts_per_layer, ranks};
}

} // namespace tyloi::weights
