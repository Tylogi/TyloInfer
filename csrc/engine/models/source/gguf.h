#pragma once

#include <nlohmann/json_fwd.hpp>

#include <string>
#include <string_view>

namespace tyloi::models {

std::string gguf_name(const std::string& name, std::string_view arch = {});
nlohmann::json gguf_config(const nlohmann::json& meta,
                           const nlohmann::json& shapes,
                           const std::string& arch);

} // namespace tyloi::models
