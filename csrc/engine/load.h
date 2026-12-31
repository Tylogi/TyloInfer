#pragma once

#include "engine/state/kv/precision.h"
#include "engine/weights/layout/placement.h"
#include "engine/weights/loader.h"

#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <memory>
#include <optional>
#include <string>
#include <unordered_set>
#include <vector>

namespace tyloi::engine {
class Engine;
}

namespace tyloi::engine {

struct LoadOptions {
    tensor::Device device{};
    std::string model_path, config_path, tokenizer_model;
    std::vector<std::filesystem::path> gguf_companions;
    std::string moe_cache_profile_path;
    std::unordered_set<int> cpu_offload_layers;
    weights::ParallelConfig tensor_parallel, expert_parallel;
    weights::LayerPlacementConfig layer_placement;
    double moe_gpu_cache_gb = 0.0;
    std::optional<std::size_t> moe_host_cache_bytes;
    std::optional<bool> ssd_streaming;
    int cpu_threads = 0;
    int64_t context_size = 0;
    bool yarn_context_extension = false;
    bool n_gpu_layers_set = false;
    bool cpu_threads_set = false;
    int n_gpu_layers = -1;
    std::string dflash2_draft_path;
    std::optional<bool> jev_full_vram;
};

enum class QsaCacheMode { automatic, legacy, fp16, affine8, tq4, adaptive };
enum class KvAllocationMode { safe, streaming };

struct KvLoadOptions {
    std::optional<KvAllocationMode> allocation;
    std::optional<std::string> placement;
    std::optional<bool> dynamic, ram_preallocated, vram_preallocated;
    std::optional<std::size_t> gpu_budget_bytes, ram_budget_bytes;
    std::optional<std::size_t> qsa_gpu_budget_bytes, qsa_ram_budget_bytes;
    state::KvPrecisionPolicy precision;
    std::optional<QsaCacheMode> qsa_mode;
    std::string ssd_directory;
};

struct EngineOptions : LoadOptions {
    weights::LoadProgress load_progress;
    struct PrefixCacheOptions {
        std::optional<std::filesystem::path> directory;
        std::optional<std::uint64_t> disk_bytes, ram_bytes, hot_bytes, block_tokens;
        std::optional<bool> enabled;
    } prefix_cache;
    KvLoadOptions kv;
    std::optional<bool> stream_layer_weights, native_mtp, cuda_graph, packed_prefill, online_budget;
    std::optional<std::size_t> workspace_bytes;
    std::optional<std::uint64_t> resident_budget_bytes;
    // An omitted limit selects automatic admission; zero retains serial compatibility.
    int continuous_batching = -1;
    // Zero selects Auto; the resolved runtime limit is always positive.
    int64_t prefill_chunk_size = 0;
};

/** Load and publish an engine after model, cache and execution preparation succeeds. */
std::unique_ptr<Engine> load(EngineOptions options);
/** Replace dependencies while the engine's reload owner holds the scheduler quiescent. */
void reload(Engine& engine, EngineOptions options);

} // namespace tyloi::engine
