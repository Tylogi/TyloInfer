#pragma once

#include <cstdint>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::planning {
using Bytes = std::uint64_t;

struct Error : std::runtime_error {
    std::string code;
    Error(std::string code, const std::string& message) : std::runtime_error(message), code(std::move(code)) {}
};

struct FixedComponent {
    std::string group, name;
    Bytes layers = 0, bytes = 0;
    std::optional<Bytes> int8_bytes, max_rows;
};

struct CacheComponent {
    std::string group, name;
    Bytes layers = 0, bytes_per_row = 0, tokens_per_row = 1;
    std::string allocation = "exact";
    Bytes minimum_rows = 0;
    std::string row_rounding = "ceil";
    Bytes active_after = 0;
    std::string subgroup;
    std::optional<Bytes> head_dimension, kv_heads, max_read_rows_per_token, int8_bytes_per_row;
};

struct WeightMemory {
    Bytes stream_vram_bytes = 0, stream_ram_bytes = 0, resident_vram_bytes = 0;
};
struct TransientAttention {
    Bytes projection = 0, score = 0, tile = 0, ffn = 0, output = 0;
};
struct CacheProfile {
    int max_context = 0;
    Bytes fixed_bytes = 0;
    std::vector<FixedComponent> fixed_components;
    std::vector<CacheComponent> components;
    std::optional<Bytes> packed_kv_group;
    std::optional<TransientAttention> transient_attention;
    std::optional<WeightMemory> weight_memory;
};
struct Tensor {
    std::string name;
    Bytes nbytes = 0;
    std::string dtype;
    std::vector<std::int64_t> shape;
};
struct Model {
    std::string architecture, config_json = "{}";
    std::vector<std::string> paths;
    std::vector<Tensor> tensors;
    int default_context_size = 0;
    bool sparse_attention = false, structured_decisions = false;
    bool decision_vocabulary_readout = false, vision_resident = false;
    std::map<std::string, Bytes> qsa_cache_layout;
    std::optional<CacheProfile> profile;
};
struct Settings {
    std::optional<int> context_size, max_context_size;
    bool automatic_context = false, yarn = false;
    std::optional<double> yarn_factor;
    std::optional<int> yarn_original_max_tokens;
    std::vector<std::string> device_ids;
    std::vector<double> split_ratios;
    int reserve_percent = 10, max_concurrent_requests = 4;
    std::optional<Bytes> resident_memory_bytes;
    Bytes moe_gpu_cache_bytes = 0, prefix_cache_ram_bytes = 0;
    std::optional<double> kv_quantization_bits;
    std::string kv_placement = "auto", kv_allocation;
    std::optional<std::string> qsa_mode;
    std::optional<bool> kv_ram_preallocated;
    std::optional<Bytes> kv_gpu_budget_bytes, kv_ram_budget_bytes;
    std::optional<Bytes> workspace_bytes, expert_host_limit;
    bool stream_experts = true, stream_layers = true, raw_int8 = false;
};
struct Device {
    std::string id;
    std::optional<Bytes> available_bytes;
    Bytes reserved_bytes = 0;
    bool unified = false;
};
struct Hardware {
    std::string backend;
    bool unified = false;
    std::optional<Bytes> available_ram_bytes, commit_available_bytes, ssd_available_bytes;
    Bytes reserved_ram_bytes = 0, reserved_ssd_bytes = 0;
    std::optional<Bytes> managed_kv_bytes, staging_bytes;
    std::vector<Device> devices;
};
struct Request {
    Model model;
    std::optional<Model> draft, paired;
    Settings settings, paired_settings;
    Hardware hardware;
};
struct YarnLimits {
    bool supported = false;
    int native = 0, maximum = 0;
    double factor = 1;
};
struct Tier {
    Bytes indexer_bytes = 0, raw_bytes = 0, gpu_budget_bytes = 0, ram_required_bytes = 0;
    double fraction = 1;
    std::string cache_mode = "legacy";
    Bytes ram_working_set_bytes = 0, ssd_capacity_bytes = 0;
};
struct Breakdown {
    std::string id;
    Bytes weight_bytes = 0, kv_bytes = 0, qsa_bytes = 0, workspace_bytes = 0, overhead_bytes = 0;
    Bytes total_required_bytes = 0, available_bytes = 0;
};
struct Adjustment {
    std::string field_path, requested, effective, reason;
};
struct Result {
    Settings settings;
    std::optional<CacheProfile> profile;
    YarnLimits yarn;
    std::vector<Breakdown> devices;
    std::vector<Adjustment> adjustments;
    std::vector<std::string> blocking_reasons, warnings;
    std::vector<std::pair<std::string, Bytes>> components;
    std::optional<int> context_size, max_context, paired_context_size;
    double precision = 16, bytes_per_kv_token = 0;
    std::string cache_mode = "legacy";
    bool relative = false;
    std::optional<Bytes> weights_bytes, expert_ram_bytes, expert_ssd_bytes, kv_bytes;
    std::optional<Bytes> ram_budget_bytes;
    std::optional<Bytes> ssd_required_bytes, ssd_available_bytes, resident_bytes, available_bytes;
    Bytes required_ram_bytes = 0;
    std::optional<Tier> tier;
};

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
