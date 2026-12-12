#pragma once

#include "engine/load.h"
#include "engine/device_info.h"

#include <filesystem>
#include <functional>
#include <memory>
#include <string>
#include <cstdint>
#include <vector>

namespace tyloi { class ModelSource; namespace engine { class Engine; } }

namespace tyloi::server {
struct LoadOptions {
    // Zero leaves the context default to the native factory.
    std::int64_t context_size = 0;
    std::int64_t prefill_chunk_size = 0;
    int continuous_batching = -1;
    bool yarn_context_extension = false;
    int device_index = 0;
    std::vector<std::filesystem::path> gguf_companions;
    std::filesystem::path dflash2_draft;
    std::string dflash2_name;
    std::optional<bool> jev_full_vram;
    bool jev_priority = false;
    engine::KvLoadOptions kv;
    engine::EngineOptions::PrefixCacheOptions prefix_cache;
    weights::LoadProgress load_progress;
};
struct EngineFactory {
    using DeviceMemory = DeviceMemoryInfo;
    std::string backend;
    std::function<std::vector<DeviceMemory>()> device_memory;
    bool d1_decisions = false;
    std::function<std::string(const ModelSource&)> unavailable_reason;
    // Loads own independent engines; another instance's failure or close must not invalidate them.
    std::function<std::unique_ptr<engine::Engine>(const std::filesystem::path&, const LoadOptions&)> load;
};
}
