#pragma once

#include "engine/models/common/qwen4/config.h"

namespace tyloi::models::qwen4 {

struct Config : common::Qwen4Config {
    static Config from_json(std::string_view payload);
};

} // namespace tyloi::models::qwen4
