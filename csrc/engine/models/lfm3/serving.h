#pragma once

#include <cstdint>
#include <filesystem>
#include <memory>
#include "assets.h"
#include "engine/executor.h"

namespace tyloi::engine {
class Engine;
}

namespace tyloi::models::lfm3::d1 {
// The request/response serving layer is shared by CUDA and Metal.  Each
// backend supplies the numerical engine and its execution scope here, so the
// protocol-facing decision assembly never depends on a backend SDK.
std::unique_ptr<::tyloi::Executor> make_executor(int device);

bool has_model_config(const std::filesystem::path& path);
std::unique_ptr<engine::Engine> load_decision_engine(const std::filesystem::path& path, std::int64_t context,
                                                     bool streamed, int device);
} // namespace tyloi::models::lfm3::d1
