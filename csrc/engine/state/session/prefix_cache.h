#pragma once

#include "engine/state/session/prefix_blocks.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string_view>
#include <vector>

namespace tyloi::cache {

struct PrefixMatch {
    std::size_t matched_tokens = 0;
    std::vector<BlockHash> blocks;
};

struct PagedPrefixCacheMetrics : PrefixBlockStoreMetrics {
    std::uint64_t queries = 0;
    std::uint64_t hits = 0;
    std::uint64_t hit_tokens = 0;
};

// Prefix identity and matching use the session block store for byte ownership.
class PagedPrefixCache {
public:
    explicit PagedPrefixCache(PrefixBlockStoreConfig config);
    ~PagedPrefixCache();

    PagedPrefixCache(const PagedPrefixCache&) = delete;
    PagedPrefixCache& operator=(const PagedPrefixCache&) = delete;

    std::size_t block_size_tokens() const noexcept;
    const BlockHash& compatibility_hash() const noexcept;
    BlockHash block_hash(
        const BlockHash& parent,
        const std::int64_t* token_ids,
        std::size_t token_count,
        std::string_view extra_key = {}) const;

    PrefixMatch match(
        const std::vector<std::int64_t>& token_ids,
        std::string_view extra_key = {},
        bool record_query = true);
    // Select the longest matched prefix whose final page is a checkpoint.
    // Only endpoints with more tokens than better_than are probed.
    PrefixMatch match_checkpoint(
        const std::vector<std::int64_t>& token_ids, std::string_view extra_key,
        std::size_t better_than, const std::function<bool(const BlockHash&)>& is_checkpoint);
    void record_match(std::size_t matched_tokens);

    BlockHash store(
        const BlockHash& parent,
        const std::int64_t* token_ids,
        std::size_t token_count,
        PagedPrefixPayload payload,
        std::string_view extra_key = {});
    BlockHash replace(
        const BlockHash& parent,
        const std::int64_t* token_ids,
        std::size_t token_count,
        PagedPrefixPayload payload,
        std::string_view extra_key = {});

    PagedPrefixCacheMetrics metrics() const;

    PrefixBlockStore blocks;

private:
    PrefixMatch match_full(const std::vector<std::int64_t>& token_ids, std::string_view extra_key);
    bool append_tail(PrefixMatch& match, const std::vector<std::int64_t>& token_ids,
        std::string_view extra_key, std::size_t better_than,
        const std::function<bool(const BlockHash&)>& is_checkpoint = {});
    std::atomic<std::uint64_t> queries_{0};
    std::atomic<std::uint64_t> hits_{0};
    std::atomic<std::uint64_t> hit_tokens_{0};
};

// Disposable RAM payloads yield to active KV before its precision is reduced.
// The callback does not extend the cache's lifetime or capture its engine.
std::function<std::uint64_t(std::uint64_t)> make_ram_prefix_reclaimer(
    std::weak_ptr<PagedPrefixCache> cache);

} // namespace tyloi::cache
