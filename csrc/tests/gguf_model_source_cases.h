#pragma once

#include <filesystem>

namespace tyloi::test {
void require(bool ok, const char* message);
void qwen35_nextn_companion_source(const std::filesystem::path& directory);
} // namespace tyloi::test
