#pragma once
#include <filesystem>
#include <nlohmann/json.hpp>

namespace tyloi::host {
nlohmann::json hardware();
nlohmann::json inspect(const std::string& path, const std::vector<std::filesystem::path>& companions,
                       const std::string& config = {});
int serve(const std::string& engine);
} // namespace tyloi::host
