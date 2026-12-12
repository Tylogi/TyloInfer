#include "config.h"

namespace tyloi::models::qwen4 {

Config Config::from_json(std::string_view payload) {
    return parse(nlohmann::json::parse(payload));
}

} // namespace tyloi::models::qwen4
