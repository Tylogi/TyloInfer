#pragma once

#include "engine/io/path.h"
#include "engine/models/source/model_config.h"
#include <cstdint>
#include <filesystem>
#include <string>
#include <string_view>

namespace tyloi::models::lfm3::d1 {
inline std::filesystem::path assets(const std::filesystem::path& path) {
    const auto root = io::native_path(path);
    return std::filesystem::is_directory(root) ? root : root.parent_path();
}

std::string read_json(const std::filesystem::path& path, std::uintmax_t limit);
std::string model_config(const std::filesystem::path& path);
bool matches_gguf(std::string_view architecture, std::string_view decision_type);

} // namespace tyloi::models::lfm3::d1
