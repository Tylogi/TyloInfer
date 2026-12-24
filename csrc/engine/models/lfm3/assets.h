#pragma once

#include <nlohmann/json.hpp>
#include <cstdint>
#include <filesystem>
#include <fstream>
#include <stdexcept>
#include <string>

namespace tyloi::models::lfm3::d1 {
inline std::filesystem::path assets(const std::filesystem::path& path) {
    return std::filesystem::is_directory(path) ? path : path.parent_path();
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
    return config.is_object() && config.value("architectures", nlohmann::json::array()) == nlohmann::json::array({"D1Model"}) &&
        config.value("model_type", std::string{}) == "lfm3_vl" && config.contains("text_config") &&
        config.at("text_config").is_object() && config.at("text_config").value("model_type", std::string{}) == "lfm3";
}

} // namespace tyloi::models::lfm3::d1
