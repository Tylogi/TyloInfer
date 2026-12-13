#pragma once

#include <string>

#include "nlohmann/json.hpp"

namespace tyloi::engine {

// Expects OpenAI messages with media placeholders already expanded.
std::string render_dsml(const std::string& architecture, const nlohmann::ordered_json& messages,
                        const nlohmann::ordered_json& options);

} // namespace tyloi::engine
