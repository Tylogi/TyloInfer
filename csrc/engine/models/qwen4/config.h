#pragma once

#include "engine/models/common/qwen4/config.h"

namespace tyloi::models::qwen4 {

struct Config : common::Qwen4Config<Config> {
    static Config from_json(std::string_view payload);

    static bool validate_family(const std::string& outer_type, const nlohmann::json& text) {
        const bool dense = outer_type == "qwen4" || outer_type == "qwen4_text";
        const bool moe = outer_type == "qwen4_moe" || outer_type == "qwen4_moe_text";
        const auto text_type = dense ? "qwen4_text" : "qwen4_moe_text";
        if ((!dense && !moe) || text.value("model_type", outer_type) != text_type)
            throw std::runtime_error("expected a Qwen4 text config");
        return dense;
    }
};

} // namespace tyloi::models::qwen4
