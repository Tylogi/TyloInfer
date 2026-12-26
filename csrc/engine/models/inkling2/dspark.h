#pragma once

#include "engine/models/common/mtp.h"

#include <filesystem>

namespace tyloi::weights {
struct Loader;
}

namespace tyloi::models::inkling2 {
struct Config;
std::unique_ptr<Mtp> load_dspark(const CausalModel& target, const Config& config, std::int64_t head_rows,
                                 const weights::Loader& loader, const std::filesystem::path& file);
} // namespace tyloi::models::inkling2
