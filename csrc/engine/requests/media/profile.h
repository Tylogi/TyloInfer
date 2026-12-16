#pragma once

#include "engine/models/metadata.h"

#include <cctype>
#include <string>

namespace tyloi::media {

// Shared by the host that prepares pixels and the worker that advertises inputs.
enum class Layout { none, qwen35, qwen4, minicpm, deepseek_v4, deepseek_v41, glm5, radio };

struct Profile {
    Layout layout = Layout::none;
    bool video = false;
    bool interleaved_vision = false;
};

inline Profile profile_for(std::string arch) {
    for (char& c : arch) {
        const auto ch = static_cast<unsigned char>(c);
        c = std::isalnum(ch) ? char(std::tolower(ch)) : '_';
    }
    if (arch == "qwen4" || arch.starts_with("qwen4_moe") || arch.starts_with("qwen4_exp"))
        return {Layout::qwen4, true, true};
    if (arch.starts_with("minicpmo")) return {Layout::minicpm, true};
    if (arch.starts_with("qwen3_5") || arch.starts_with("qwen35")) return {Layout::qwen35};
    if (arch.starts_with("qwen3_6") || arch.starts_with("qwen36") ||
        arch.starts_with("qwen3_8") || arch.starts_with("qwen38"))
        return {Layout::qwen4};
    if (arch.starts_with("deepseek_v4") || arch.starts_with("deepseekv4")) {
        const auto suffix = arch.substr(arch.find("v4") + 2);
        return {suffix.starts_with("_1") || suffix.starts_with("1") ? Layout::deepseek_v41 : Layout::deepseek_v4};
    }
    if (arch.starts_with("glm5") || arch.starts_with("glm_5")) return {Layout::glm5};
    if (arch.starts_with("nemotron_h")) return {Layout::radio};
    return {};
}

inline MfqModelCapabilities available_inputs(MfqModelCapabilities loaded, bool multimodal) {
    const auto profile = profile_for(loaded.family);
    loaded.image_input &= multimodal && profile.layout != Layout::none;
    loaded.video_input &= multimodal && profile.video;
    loaded.interleaved_vision = profile.interleaved_vision && loaded.image_input && loaded.video_input;
    return loaded;
}

} // namespace tyloi::media
