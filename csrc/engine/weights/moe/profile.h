#pragma once

#include <limits>
#include <string>
#include <unordered_map>
#include <vector>

namespace tyloi {

// A profile belongs to one exact checkpoint entry, not every model in a folder.
// Explicit CLI selection wins; absent sidecars preserve ordinary placement.
std::string resolve_moe_cache_profile_path(const std::string& explicit_path, const std::string& model_path,
                                           bool automatic = true);

struct MoeCacheLayerProfile {
    std::vector<int> ranking;
    std::unordered_map<int, double> frequencies;
};

struct MoeCacheProfile {
    std::string path;
    std::unordered_map<int, MoeCacheLayerProfile> layers;
};

struct MoeProfileCandidate {
    int layer = -1;
    int expert = -1;
    bool has_frequency = false;
    double frequency = 0.0;
    int rank = std::numeric_limits<int>::max();
};

MoeCacheProfile load_moe_cache_profile(const std::string& path);
void validate_moe_cache_profile(const MoeCacheProfile& profile, const std::unordered_map<int, int>& layer_experts);
std::vector<MoeProfileCandidate> order_moe_profile_candidates(const MoeCacheProfile& profile, bool cold_to_hot);

} // namespace tyloi
