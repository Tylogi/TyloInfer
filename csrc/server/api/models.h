#pragma once

#include "models/catalog.h"
#include "models/instances.h"

#include <cstdint>
#include <nlohmann/json.hpp>
#include <string>

namespace tyloi::server {

class RuntimePolicies;
LoadOptions model_load_options(const ModelCatalog::Artifact& artifact, const RuntimePolicies& policies,
    const nlohmann::json& requirements, const std::string& backend, const std::filesystem::path& ssd_kv_directory);
// Submits the model.load job both load routes finish with, and returns the operation ID.
std::string submit_model_load(Jobs& jobs, EngineInstances& instances, const std::string& artifact_id,
    const LoadOptions& options, const LoadPolicy& policy, const nlohmann::json& payload);
}
