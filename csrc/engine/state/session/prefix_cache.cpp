#include "prefix_cache.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace tyloi::cache {

PagedPrefixCache::PagedPrefixCache(PrefixBlockStoreConfig config) : blocks(std::move(config)) {}

PagedPrefixCache::~PagedPrefixCache() = default;

std::size_t PagedPrefixCache::block_size_tokens() const noexcept { return blocks.block_size_tokens(); }

const BlockHash& PagedPrefixCache::compatibility_hash() const noexcept { return blocks.compatibility_hash(); }

BlockHash PagedPrefixCache::block_hash(const BlockHash& parent, const std::int64_t* token_ids, std::size_t token_count,
                                       std::string_view extra_key) const {
    return prefix_block_hash(compatibility_hash(), block_size_tokens(), parent, token_ids, token_count, extra_key);
}

PrefixMatch PagedPrefixCache::match_full(const std::vector<std::int64_t>& token_ids, std::string_view extra_key) {
    PrefixMatch result;
    BlockHash parent{};
    const auto block_size = block_size_tokens();
    for (std::size_t index = 0; index < token_ids.size() / block_size; ++index) {
        const auto hash = block_hash(parent, token_ids.data() + index * block_size, block_size, extra_key);
        if (!blocks.contains(hash, parent, block_size))
            break;
        parent = hash;
        result.blocks.push_back(hash);
        result.matched_tokens += block_size;
    }
    return result;
}

bool PagedPrefixCache::append_tail(PrefixMatch& result, const std::vector<std::int64_t>& token_ids,
                                   std::string_view extra_key, std::size_t better_than,
                                   const std::function<bool(const BlockHash&)>& is_checkpoint) {
    if (token_ids.size() <= result.matched_tokens)
        return false;
    const auto parent = result.blocks.empty() ? BlockHash{} : result.blocks.back();
    const auto maximum = std::min(block_size_tokens() - 1, token_ids.size() - result.matched_tokens);
    if (result.matched_tokens + maximum <= better_than)
        return false;
    for (const auto count : blocks.tail_lengths(parent, maximum)) {
        if (result.matched_tokens + count <= better_than)
            break;
        const auto hash = block_hash(parent, token_ids.data() + result.matched_tokens, count, extra_key);
        if (!blocks.contains(hash, parent, count) || (is_checkpoint && !is_checkpoint(hash)))
            continue;
        result.blocks.push_back(hash);
        result.matched_tokens += count;
        return true;
    }
    return false;
}

PrefixMatch PagedPrefixCache::match(const std::vector<std::int64_t>& token_ids, std::string_view extra_key,
                                    bool record_query) {
    if (record_query)
        ++queries_;
    auto result = match_full(token_ids, extra_key);
    append_tail(result, token_ids, extra_key, 0);
    if (record_query && result.matched_tokens) {
        ++hits_;
        hit_tokens_ += result.matched_tokens;
    }
    return result;
}

PrefixMatch PagedPrefixCache::match_checkpoint(const std::vector<std::int64_t>& token_ids, std::string_view extra_key,
                                               std::size_t better_than,
                                               const std::function<bool(const BlockHash&)>& is_checkpoint) {
    if (token_ids.size() <= better_than)
        return {};
    auto result = match_full(token_ids, extra_key);
    for (;;) {
        if (append_tail(result, token_ids, extra_key, better_than, is_checkpoint))
            return result;
        if (result.matched_tokens <= better_than)
            return {};
        if (is_checkpoint(result.blocks.back()))
            return result;
        // A full transfer page can hide a shorter tail that owns the exact state.
        result.blocks.pop_back();
        result.matched_tokens -= block_size_tokens();
    }
}

void PagedPrefixCache::record_match(std::size_t matched_tokens) {
    ++queries_;
    if (matched_tokens) {
        ++hits_;
        hit_tokens_ += matched_tokens;
    }
}

BlockHash PagedPrefixCache::store(const BlockHash& parent, const std::int64_t* token_ids, std::size_t token_count,
                                  PagedPrefixPayload payload, std::string_view extra_key) {
    if (!payload) {
        throw std::invalid_argument("paged prefix payload is null");
    }
    const auto hash = block_hash(parent, token_ids, token_count, extra_key);
    return blocks.store(hash, parent, token_ids, token_count, std::move(payload), extra_key, false);
}

BlockHash PagedPrefixCache::replace(const BlockHash& parent, const std::int64_t* token_ids, std::size_t token_count,
                                    PagedPrefixPayload payload, std::string_view extra_key) {
    if (!payload) {
        throw std::invalid_argument("paged prefix payload is null");
    }
    const auto hash = block_hash(parent, token_ids, token_count, extra_key);
    return blocks.store(hash, parent, token_ids, token_count, std::move(payload), extra_key, true);
}

PagedPrefixCacheMetrics PagedPrefixCache::metrics() const {
    PagedPrefixCacheMetrics result;
    static_cast<PrefixBlockStoreMetrics&>(result) = blocks.metrics();
    result.queries = queries_;
    result.hits = hits_;
    result.hit_tokens = hit_tokens_;
    return result;
}

// Disposable RAM payloads yield to active KV before its precision is reduced.
std::function<std::uint64_t(std::uint64_t)> make_ram_prefix_reclaimer(std::weak_ptr<PagedPrefixCache> cache) {
    if (cache.expired())
        return {};
    return [cache = std::move(cache)](std::uint64_t bytes) -> std::uint64_t {
        if (!bytes)
            return 0;
        const auto owner = cache.lock();
        if (!owner)
            return 0;
        const auto hot = owner->metrics().hot_bytes;
        return hot ? owner->blocks.trim_hot(hot > bytes ? hot - bytes : 0) : 0;
    };
}

} // namespace tyloi::cache
