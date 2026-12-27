#pragma once

#include <optional>
#include <string>
#include <unordered_map>

namespace tyloi::source {

// Extract a declared identity from metadata, without consulting a file name or path.
std::optional<std::string> checkpoint_identity(const std::unordered_map<std::string, std::string>& metadata);

} // namespace tyloi::source
