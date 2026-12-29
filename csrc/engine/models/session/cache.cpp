#include "engine/models/session/cache.h"

#include "engine/memory/host.h"
#include "engine/config.h"
#include "engine/models/session/codec.h"
#include "engine/models/qwen4/session_codec.h"
#include "engine/state/session/prefix_cache.h"
#include "engine/state/session/paged.h"
#include "engine/state/session/cache.h"
#include "engine/models/source/model.h"

#include <algorithm>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>

namespace tyloi::models {

std::shared_ptr<tyloi::cache::PagedPrefixCache>
make_paged_prefix_cache(const tyloi::ModelSource& source, int64_t max_position_embeddings,
                        bool supports_paged_text_session_state, const tyloi::engine::PrefixCacheConfig& config,
                        tensor::Device device, bool separate, std::string_view kv_fingerprint) {
    if (!config.enabled || !supports_paged_text_session_state || config.directory.empty())
        return {};
    const auto* checkpoint = source.checkpoint_metadata();
    tyloi::cache::PrefixBlockStoreConfig cache;
    cache.cache_dir = config.directory;
    if (checkpoint)
        cache.model_path = checkpoint->root;
    else if (!source.source_paths().empty())
        cache.model_path = source.source_paths().front();
    cache.block_size_tokens = static_cast<size_t>(config.block_tokens);
    // Older identities record only the primary path and assume the default page size.
    const bool default_pages = config.block_tokens == engine::PrefixCacheConfig{}.block_tokens;
    const bool legacy = !checkpoint && default_pages && source.source_paths().size() == 1;
    std::string legacy_key;
    cache.compatibility_key = prefix_cache_compatibility_key(source, max_position_embeddings, device, kv_fingerprint,
                                                             legacy ? &legacy_key : nullptr);
    if (legacy)
        cache.legacy_namespace = tyloi::cache::sha256(legacy_key);
    if (!default_pages)
        cache.compatibility_key += "block_tokens=" + std::to_string(config.block_tokens) + '\n';
    // A longer block may lack the local/rolling state of a shorter exact
    // checkpoint. Retain those boundaries under the existing byte-budget LRU.
    cache.retain_tail_versions = 0;
    cache.max_disk_bytes = config.disk_bytes;
    cache.max_hot_bytes = separate ? config.ram_bytes : config.hot_bytes;
    cache.spill_hot_on_eviction = separate;
    if (separate)
        cache.available_ram_bytes = []() -> std::uint64_t {
            // The background writer must trim conservatively if sampling fails.
            try {
                return tyloi::memory::sample_host_memory().available_host_bytes();
            } catch (const std::runtime_error&) {
                return 0;
            }
        };
    cache.max_pending_writes = config.pending_writes;
    cache.max_pending_bytes = config.pending_bytes;
    return std::make_shared<tyloi::cache::PagedPrefixCache>(std::move(cache));
}

std::unique_ptr<tyloi::state::Sessions> make_sessions(const tyloi::ModelSource& source,
                                                      const tyloi::engine::SessionCacheConfig& session_config,
                                                      const tyloi::engine::PrefixCacheConfig& prefix_config,
                                                      std::int64_t maximum_context, bool supported, bool paged,
                                                      tensor::Device device, bool separate_memory,
                                                      std::string_view kv_fingerprint, bool host_snapshots) {
    auto cache =
        make_paged_prefix_cache(source, maximum_context, paged, prefix_config, device, separate_memory, kv_fingerprint);
    const bool host = separate_memory && !cache && host_snapshots;
    tyloi::engine::SessionCache::PrefixDecoder decoder = nullptr;
    if (source.architecture() == "qwen4" || source.architecture() == "qwen4_text") {
        // The source fingerprint already validates model identity. Older dense
        // checkpoints used the same storage schema with the previous tag.
        decoder = [](tyloi::cache::PrefixBlockStore& blocks, std::vector<tyloi::cache::BlockHash>& hashes,
                     const std::vector<std::int64_t>& prompt, bool) -> TextSessionState {
            return qwen4::decode_prefix(qwen4::Variant::released, blocks, hashes, prompt);
        };
    }
    return std::make_unique<tyloi::engine::SessionCache>(session_config, prefix_config, std::move(cache), supported,
                                                         supported ? 0 : 1, separate_memory, host, decoder);
}

} // namespace tyloi::models
