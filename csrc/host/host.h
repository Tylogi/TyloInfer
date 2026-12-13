#pragma once
#include <filesystem>
#include <nlohmann/json.hpp>

namespace tyloi { class ModelSource; }

namespace tyloi::host {
nlohmann::json hardware();
nlohmann::json inspect(const ModelSource& source, const std::string& config);
void analyze(const ModelSource& source, nlohmann::json& inspection);
int serve(const std::string& engine);
} // namespace tyloi::host
