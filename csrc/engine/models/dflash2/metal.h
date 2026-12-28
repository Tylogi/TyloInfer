#pragma once

#include "engine/models/common/mtp.h"
#include <filesystem>

namespace tyloi::metal {
std::unique_ptr<models::Mtp> load_dflash2(const models::CausalModel& target, const std::filesystem::path& directory,
                                          std::int64_t hidden, std::int64_t vocabulary, std::int64_t target_layers,
                                          std::string_view feature_key = {});
}
