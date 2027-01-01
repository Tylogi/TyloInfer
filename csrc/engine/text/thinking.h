#pragma once

#include "engine/requests/chat.h"

#include <string_view>

namespace tyloi::text {

// Keys are the normalized backbones selected in models/load.cpp.
inline engine::ChatTemplateCapabilities thinking_capabilities(std::string_view architecture) {
    if (architecture == "qwen4" || architecture == "qwen4_moe")
        return {{"none", "low", "high", "xhigh"}, "high"};
    if (architecture == "qwen4_exp")
        return {{"none", "low", "medium", "xhigh"}, "xhigh"};
    if (architecture == "inkling2_loop")
        return {{"none", "minimal", "low", "medium", "high", "xhigh", "max"}, "high"};
    if (architecture == "qwen3_5" || architecture == "hy_v4_flash" || architecture == "deepseek_v4" ||
        architecture == "deepseek_v41" || architecture == "glm5_next" || architecture == "glm_dsa" ||
        architecture == "nemotron_h" || architecture == "minicpmo45")
        return {{"none", "on"}, "on"};
    if (architecture == "gemma4")
        return {{"none", "on"}, "none"};
    return {};
}

} // namespace tyloi::text
