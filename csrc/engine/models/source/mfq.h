#pragma once

#include "engine/weights/source/formats.h"

#include <filesystem>
#include <vector>

namespace tyloi::models {

void engram_shards(weights::archive::Shards& parts);
void check_engram(const std::filesystem::path& path, const std::vector<weights::archive::Record>& records);

} // namespace tyloi::models
