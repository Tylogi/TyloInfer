#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include "assets.h"

namespace tyloi::engine {
class Engine;
}

namespace tyloi::models::lfm3::d1 {
bool has_model_config(const std::filesystem::path& path);
std::unique_ptr<engine::Engine> load_decision_engine(const std::filesystem::path& path, std::int64_t context,
                                                     bool streamed, int device);
} // namespace tyloi::models::lfm3::d1
