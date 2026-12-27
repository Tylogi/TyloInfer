#include "startup_profile.h"
#include "flash_next_expert_profile.h"

#include "engine/weights/source/checkpoint_identity.h"
#include "engine/weights/source/source.h"

#include <string_view>

namespace tyloi::weights {
namespace {

constexpr int flash_next_experts_per_layer = 512;

} // namespace

ExpertStartupProfile expert_startup_profile(const std::unordered_map<std::string, std::string>& metadata) {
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
    return {flash_next_experts_per_layer, flash_next_expert_profile()};
}

ExpertStartupProfile expert_startup_profile(const source::Source& source) {
    return expert_startup_profile(source.metadata());
}

} // namespace tyloi::weights
