#include "config.h"

namespace tyloi::models::qwen4_exp {

Config Config::from_json(std::string_view payload) {
    return {common::parse_qwen4_config(payload, common::Qwen4Family::qwen4_exp)};
}

} // namespace tyloi::models::qwen4_exp
