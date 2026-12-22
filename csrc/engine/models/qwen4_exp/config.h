#pragma once

#include "engine/models/common/qwen4/config.h"

namespace tyloi::models::qwen4_exp {

struct Config : common::Qwen4Config<Config> {
    static Config from_json(std::string_view payload);

    static bool validate_family(const std::string& outer_type, const nlohmann::json& text) {
        constexpr bool dense = false;
        if ((outer_type != "qwen4_exp" && outer_type != "qwen4_exp_text") ||
            text.value("model_type", outer_type) != "qwen4_exp_text")
            throw std::runtime_error("expected a Flash-Next text config");
        return dense;
    }
};

} // namespace tyloi::models::qwen4_exp
