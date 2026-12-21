#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include <nlohmann/json.hpp>

namespace tyloi::engine { class Engine; }

namespace tyloi::models::lfm3::d1 {
bool matches_model_config(const nlohmann::json& config);
bool has_model_config(const std::filesystem::path& path);
std::unique_ptr<engine::Engine> load_decision_engine(const std::filesystem::path& path,
    std::int64_t context, bool streamed, int device);
}
