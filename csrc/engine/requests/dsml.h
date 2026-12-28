#pragma once

#include <string>

namespace tyloi::engine {

// Expects OpenAI messages with media placeholders already expanded.
std::string render_dsml(const std::string& architecture, const std::string& messages_json,
                        const std::string& options_json);

} // namespace tyloi::engine
