#pragma once

#include "engine/io/path.h"
#include <nlohmann/json.hpp>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace tyloi::models::lfm3::d1 {
inline std::filesystem::path assets(const std::filesystem::path& path) {
    const auto root = native_path(path);
    return std::filesystem::is_directory(root) ? root : root.parent_path();
}

inline nlohmann::json read_json(const std::filesystem::path& path, std::uintmax_t limit) {
    if (!std::filesystem::is_regular_file(path) || std::filesystem::file_size(path) > limit)
        throw std::invalid_argument("d1 is missing compatible local assets");
    std::ifstream file(path, std::ios::binary);
    return nlohmann::json::parse(file);
}

inline nlohmann::json model_config(const std::filesystem::path& path) {
    return read_json(assets(path) / "config.json", 1u << 20);
}

inline bool matches_gguf(const nlohmann::json& architecture, const nlohmann::json& decision_type) {
    return architecture == "lfm3" && decision_type == "lfm3-d1";
}

inline bool matches_model_config(const nlohmann::json& config) {
    if (!config.is_object())
        return false;
    const auto architectures = config.find("architectures");
    const auto type = config.find("model_type");
    const auto text = config.find("text_config");
    if (architectures == config.end() || !architectures->is_array() || architectures->size() != 1 ||
        architectures->front() != "D1Model" || type == config.end() || !type->is_string() || *type != "lfm3_vl" ||
        text == config.end() || !text->is_object())
        return false;
    const auto nested = text->find("model_type");
    return nested != text->end() && nested->is_string() && *nested == "lfm3";
}

} // namespace tyloi::models::lfm3::d1
