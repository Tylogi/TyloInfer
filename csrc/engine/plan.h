#pragma once

#include "engine/requests/result.h"

namespace tyloi::planning {
std::optional<CacheProfile> cache_profile(const Model& model, bool cuda);
std::optional<WeightMemory> decision_weight_memory(const Model& model);
YarnLimits yarn_limits(const Model& model);
Bytes fixed_kv_bytes(const FixedComponent& item, double bits, std::optional<int> context = {});
Bytes raw_kv_row_bytes(const CacheComponent& item, double bits);
Tier tier(int context, Bytes indexer, Bytes raw, std::optional<Bytes> gpu = {});
Tier checkpoint(const CacheProfile& profile, int context, const Settings& settings);
Tier qsa(const Model& model, int context, const Settings& settings, const std::string& mode);
std::string cache_mode(const Model& model, const Settings& settings, bool cuda);
bool validate_kv(const Model& model, const Settings& settings, bool cuda);
bool supported_bits(const Model& model, double bits, bool cuda);
Result plan(Request request);
} // namespace tyloi::planning
