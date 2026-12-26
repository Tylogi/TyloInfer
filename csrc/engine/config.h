#pragma once

#include "requests/policy.h"
#include "state/session/snapshot.h"
#include "tensor/tensor.h"
#include "state/kv/layout.h"
#include "state/kv/precision.h"

#include <cstdint>
#include <filesystem>
#include <string>
#include <unordered_set>
#include <vector>

namespace tyloi::engine {

state::KvQuantization kv_quantization();
state::KvPrecisionPolicy kv_precision_policy(std::optional<double> key_bits = {},
                                             std::optional<double> value_bits = {});
std::string kv_quantization_tag();

struct SessionCacheConfig {
    SessionSnapshotCacheConfig snapshots;
    bool trace = false;
};

struct PrefixCacheConfig {
    std::filesystem::path directory;
    std::uint64_t block_tokens = 256;
    std::uint64_t disk_bytes = 100ULL * 1024ULL * 1024ULL * 1024ULL;
    std::uint64_t hot_bytes = 2ULL * 1024ULL * 1024ULL * 1024ULL;
    std::uint64_t ram_bytes = 2ULL << 30;
    std::size_t pending_writes = 64;
    std::uint64_t pending_bytes = 512ULL * 1024ULL * 1024ULL;
    bool enabled = true;
};

inline constexpr std::size_t max_continuous_batch_sequences = 32;
inline constexpr int default_concurrent_requests = 4;

struct ContinuousBatchConfig {
    std::size_t max_sequences = 0;
    std::int64_t prefill_token_budget = 2048;
    bool greedy = true;
    bool cuda_graph = true;
    bool paged_kv = true;
    /** Preserve the configured storage policy when creating model-owned batches. */
    bool preallocate = false, cpu_offload = false;
    /** Minimum routed expert slots available to one numerical row. */
    int cached_slots = 0;
    /** Pack independent prompt spans into one numerical operation when supported. */
    bool packed_prefill = true;
    /** Maximum tokens admitted to one packed numerical operation. */
    std::int64_t packed_tokens = prefill_token_budget;
    std::int32_t cuda_graph_minimum_tokens = 16;
};

struct GraphConfig {
    bool enabled = true;
    bool trace = false;
    std::int32_t minimum_generation_tokens = 16;
};

/** Control early host-token row prefetch during generation. */
struct PrefetchConfig {
    bool decode = true;
    bool mtp = true;
    bool draft = true;
    bool publication = true;
};

struct Config {
    Device device;
    std::vector<Device> devices;
    std::unordered_set<std::int64_t> stop_token_ids;
    std::uint64_t resident_budget_bytes = 0;
    bool online_budget = true;
    bool preallocate_kv = false;
    GenerationConfig generation;
    SessionCacheConfig session_cache;
    PrefixCacheConfig prefix_cache;
    bool prefill_chunk_auto = true;
    bool profile_decode = false;
    bool profile_mtp = false;
    bool trace_moe = false;
    /** Expert workspace requested before large batched prompt operations. */
    std::size_t workspace_reserve = std::size_t(4) << 30;
    PrefetchConfig prefetch;
    GraphConfig decode_graph;
    ContinuousBatchConfig continuous_batch;
};

struct EngineOptions;
Config resolve_config(const EngineOptions& options);

/** Read a runtime option using the active backend's configuration lifetime. */
const char* environment_value(const char* name);
std::uint64_t environment_uint64(const char* name, std::uint64_t fallback);
bool environment_enabled(const char* name, bool fallback = true);
/** Resolve runtime settings; zero prefill size selects automatic chunking. */
Config resolve_config(std::int64_t prefill_chunk_size = 0, int continuous_batching = default_concurrent_requests);
ContinuousBatchConfig resolve_batch_config(int capacity, std::int64_t prefill_chunk_size);

} // namespace tyloi::engine
