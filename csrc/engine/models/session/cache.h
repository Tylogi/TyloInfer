#pragma once

#include "engine/models/session/snapshot.h"
#include "engine/state/session/prefix_blocks.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tyloi {
class ModelSource;
namespace cache {
class PagedPrefixCache;
}
} // namespace tyloi

namespace tyloi::engine {
struct PrefixCacheConfig;
struct SessionCacheConfig;
} // namespace tyloi::engine
namespace tyloi::state {
class Sessions;
}

namespace tyloi::models {

struct SessionOps {
    using Snapshot = TextSessionState;

    static TextSessionState decode(const std::vector<SessionBlockPayload>& payloads,
                                   const std::vector<std::int64_t>& tokens, std::size_t block_size);
    static TextSessionState load_prefix(tyloi::cache::PrefixBlockStore& cache,
                                        std::vector<tyloi::cache::BlockHash>& blocks,
                                        const std::vector<std::int64_t>& prompt, bool borrow);
    static SessionBlockPayload encode(const Snapshot& state, std::size_t block_size, std::size_t index);
    static bool paged_mtp(const Snapshot& state);
    static bool partial_blocks(const Snapshot& state);
    static bool paged_media(const Snapshot& state);
    static bool checkpoint_needs_update(const SessionBlockPayload& payload, const Snapshot& state);
    static std::size_t decodable_blocks(const std::vector<SessionBlockPayload>& payloads, bool predictor = false);
    static std::size_t token_count(const SessionBlockPayload& payload);
};

std::shared_ptr<tyloi::cache::PagedPrefixCache>
make_paged_prefix_cache(const tyloi::ModelSource& source, std::int64_t max_position_embeddings,
                        bool supports_paged_text_session_state, const tyloi::engine::PrefixCacheConfig& config,
                        tensor::Device device, bool separate_memory, std::string_view kv_fingerprint);

std::unique_ptr<tyloi::state::Sessions> make_sessions(const tyloi::ModelSource& source,
                                                      const tyloi::engine::SessionCacheConfig& session_config,
                                                      const tyloi::engine::PrefixCacheConfig& prefix_config,
                                                      std::int64_t maximum_context, bool supported, bool paged,
                                                      tensor::Device device, bool separate_memory,
                                                      std::string_view kv_fingerprint, bool host_snapshots = false);

} // namespace tyloi::models
