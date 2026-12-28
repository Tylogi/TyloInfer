#include "config.h"

namespace tyloi::models::qwen4 {

Config Config::from_json(std::string_view payload) {
    return {common::parse_qwen4_config(payload, common::Qwen4Family::qwen4)};
}

} // namespace tyloi::models::qwen4
