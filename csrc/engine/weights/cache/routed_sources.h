#pragma once

#include "engine/weights/cache/lru.h"
#include "engine/backends/cpu/native/host_copy.h"
#include "engine/memory/pageable_storage_pool.h"

#include <iterator>
#include <cstdint>
#include <stdexcept>
#include <memory>
#include <span>
#include <unordered_set>
#include <unordered_map>
#include <vector>

namespace tyloi::weights {

// Keep every source and reserved destination alive until the complete phase
// copy succeeds. Aliased projection views share one replacement and copy.
template <class Image> class RoutedPinnedSources {
  public:
    using Owner = std::shared_ptr<const Image>;
    struct Change {
        std::uint64_t key;
        Owner before, after;
    };
    explicit RoutedPinnedSources(std::size_t count) {
        changes_.reserve(count);
        copies_.reserve(count);
        views_.reserve(count);
    }
    bool alias(std::uint64_t key, Owner& view) {
        for (std::size_t i = 0; i < changes_.size(); ++i)
            if (changes_[i].key == key) {
                if (view != changes_[i].before)
                    throw std::logic_error("pinned source alias has a different owner");
                views_.emplace_back(&view, i);
                return true;
            }
        return false;
    }
    void add(std::uint64_t key, Owner before, Owner after, HostCopy copy, Owner& view) {
        if (copy.bytes > SIZE_MAX - bytes_)
            throw std::overflow_error("pinned phase size overflows");
        const auto index = changes_.size();
        changes_.push_back({key, std::move(before), std::move(after)});
        copies_.push_back(copy);
        views_.emplace_back(&view, index);
        bytes_ += copy.bytes;
    }
    std::size_t bytes() const noexcept { return bytes_; }
    std::size_t size() const noexcept { return changes_.size(); }
    void retire_old_sources() noexcept {
        for (auto& change : changes_)
            change.before.reset();
    }
    // The cache writer lock protects the single cache reference. Only count
    // owners that will lose every other known reference after publication.
    template <class Cached, class Storage> std::size_t prepare_returns(Cached cached, Storage storage) const noexcept {
        if (changes_.empty())
            return 0;
        try {
            PageableReturnBatch batch(changes_.size());
            struct References {
                std::size_t held = 0, views = 0;
            };
            std::unordered_map<const Image*, References> references;
            references.reserve(changes_.size());
            for (const auto& change : changes_)
                if (change.before)
                    ++references[change.before.get()].held;
            std::unordered_set<const Owner*> seen;
            seen.reserve(views_.size());
            for (const auto& view : views_)
                if (seen.insert(view.first).second)
                    if (const auto found = references.find(view.first->get()); found != references.end())
                        ++found->second.views;
            for (const auto& change : changes_) {
                if (!change.before || !cached(change))
                    continue;
                const auto& count = references.at(change.before.get());
                if (static_cast<std::size_t>(change.before.use_count()) != count.held + 1 + count.views)
                    continue;
                const auto& allocation = storage(*change.before);
                if (!allocation || allocation.use_count() != 1 || allocation->owner.use_count() != 1)
                    continue;
                batch.add(allocation.get(), allocation->owner);
            }
            batch.prepare();
            return batch.bytes();
        } catch (const std::bad_alloc&) {
            // No hints are submitted until every pool total is prepared.
            return 0;
        }
    }
    template <class Publish, class Copy = decltype(&copy_host_ranges)>
    void complete(Publish publish, Copy copy = &copy_host_ranges) {
        if (changes_.empty())
            return;
        // A throwing copier must have retired its workers before returning.
        // No new cache entry or snapshot is visible after a partial copy.
        copy(copies_);
        for (const auto& change : changes_)
            publish(change);
        for (const auto& [view, index] : views_)
            *view = changes_[index].after;
    }

  private:
    std::vector<Change> changes_;
    std::vector<HostCopy> copies_;
    std::vector<std::pair<Owner*, std::size_t>> views_;
    std::size_t bytes_ = 0;
};

template <class HostImage> struct RoutedSourceSnapshot {
    std::vector<std::shared_ptr<HostImage>> host;
    std::vector<std::size_t> missing;
};

// Device images are retained by the consumer. Only host sources and absent
// images remain to be prepared outside the cache lock.
template <class HostImage, class Resident, class Host>
RoutedSourceSnapshot<HostImage> snapshot_routed_sources(std::size_t count, Resident resident, Host lookup) {
    RoutedSourceSnapshot<HostImage> snapshot;
    for (std::size_t i = 0; i < count; ++i) {
        if (resident(i))
            continue;
        if (snapshot.host.empty())
            snapshot.host.resize(count);
        snapshot.host[i] = lookup(i);
        if (!snapshot.host[i])
            snapshot.missing.push_back(i);
    }
    return snapshot;
}

template <class Bytes> std::size_t routed_source_bytes(std::span<const std::size_t> missing, Bytes bytes) {
    std::size_t total = 0;
    for (const auto index : missing) {
        const auto size = bytes(index);
        if (size > SIZE_MAX - total)
            throw std::overflow_error("routed source size overflows");
        total += size;
    }
    return total;
}

// Release only redundant images needed to admit additional distinct sources.
template <class Key, class Image, class Hash, class IsResident>
void reserve_distinct_routed_sources(Lru<Key, Image, Hash>& host, std::size_t bytes, IsResident is_resident) {
    for (auto it = host.keys().end(); it != host.keys().begin() && host.available() < bytes;) {
        const auto key = *--it;
        if (!is_resident(key))
            continue;
        it = std::next(it);
        host.evict(key);
    }
}

template <class Key, class Image, class Hash, class Resident, class ImageKey>
void index_distinct_routed_sources(Lru<Key, Image, Hash>& host, const Resident& resident, ImageKey image_key) {
    host.prefer_eviction(&resident, resident.revision(), [&] {
        std::unordered_set<Key, Hash> keys;
        keys.reserve(resident.entries().size());
        for (const auto& [key, entry] : resident.entries())
            keys.insert(image_key(key));
        return keys;
    });
}

// The index follows resident placement revisions, including removals. A RAM
// insertion or LRU touch alone does not rescan all cached expert images.
template <class Key, class Image, class Hash, class Resident, class ImageKey>
void reserve_distinct_routed_sources(Lru<Key, Image, Hash>& host, std::size_t bytes, const Resident& resident,
                                     ImageKey image_key) {
    if (host.available() >= bytes)
        return;
    index_distinct_routed_sources(host, resident, image_key);
    host.reserve_preferred(bytes);
}

// Preserve newly read sources when unused capacity or redundant device
// mirrors make room. A prefill scan never replaces the only decode source.
// Logical eviction does not increase the physical headroom snapshot: a DMA
// packet may still retain the removed image until its upload completes.
template <class Reserve, class Reclaim>
bool prepare_routed_host_sources(std::size_t working_bytes, std::size_t available, bool scratch_upload,
                                 Reserve reserve_duplicates, Reclaim reclaim_duplicates) {
    const bool retain = reserve_duplicates();
    if (scratch_upload && working_bytes <= available)
        return !retain;
    if (working_bytes > available)
        reclaim_duplicates(working_bytes - available);
    return false;
}

template <class Key, class Image, class Hash, class Resident, class ImageKey, class Reclaim>
bool prepare_routed_host_sources(Lru<Key, Image, Hash>& host, const Resident& resident, std::size_t bytes,
                                 std::size_t working_bytes, std::size_t available, bool scratch_upload,
                                 ImageKey image_key, Reclaim reclaim) {
    return prepare_routed_host_sources(
        working_bytes, available, scratch_upload,
        [&] {
            reserve_distinct_routed_sources(host, std::min(bytes, *host.limit()), resident, image_key);
            return bytes <= host.available();
        },
        reclaim);
}

template <class Key, class Image, class Hash, class Resident, class ImageKey, class SourceKey, class SourceImage,
          class SourceSize>
void cache_routed_host_sources(Lru<Key, Image, Hash>& host, const Resident& resident,
                               std::span<const std::size_t> indices, ImageKey image_key, SourceKey source_key,
                               SourceImage source_image, SourceSize source_size, bool preserve_sources = false) {
    const auto limit = *host.limit();
    std::size_t requested = 0;
    for (const auto index : indices) {
        const auto bytes = source_size(index);
        if (bytes > limit || host.find(source_key(index)))
            continue;
        requested += std::min(limit - requested, bytes);
    }
    reserve_distinct_routed_sources(host, requested, resident, image_key);
    for (const auto index : indices) {
        const auto key = source_key(index);
        const auto bytes = source_size(index);
        // Other reads may have consumed the capacity while this batch was
        // outside the lock. Keep its live source transient in that case.
        if (bytes <= limit && (!preserve_sources || bytes <= host.available()) && !host.find(key))
            host.put(key, source_image(index), bytes);
    }
}

// This releases cache handles, not physical RAM. Callers measure allocation
// counters and trim idle arenas before claiming any physical headroom.
template <class Key, class Image, class Hash, class Resident, class ImageKey>
std::size_t trim_distinct_routed_sources(Lru<Key, Image, Hash>& host, std::size_t bytes, const Resident& resident,
                                         ImageKey image_key) {
    if (!bytes)
        return 0;
    index_distinct_routed_sources(host, resident, image_key);
    return host.trim_preferred(bytes);
}

template <class Key, class Image, class Hash, class Resident, class ImageKey>
void limit_routed_host(Lru<Key, Image, Hash>& host, std::size_t limit, const Resident& resident, ImageKey image_key) {
    if (host.used() > limit)
        trim_distinct_routed_sources(host, host.used() - limit, resident, image_key);
    host.limit(limit);
}

// Keep this transaction's sources and victim backups. Other resident images
// already have an immutable device copy, so exchanging them needs no SSD read.
template <class Key, class Image, class Hash, class Protected, class IsResident>
void reserve_routed_backup_room(Lru<Key, Image, Hash>& host, std::size_t bytes, const Protected& protected_keys,
                                IsResident is_resident) {
    for (auto it = host.keys().end(); it != host.keys().begin() && host.available() < bytes;) {
        const auto key = *--it;
        if (protected_keys.contains(key) || !is_resident(key))
            continue;
        it = std::next(it);
        host.evict(key);
    }
}

template <class Used, class ReleaseIdle, class EvictIndependentDuplicates, class EvictArenaDuplicates, class Compact,
          class EvictDistinct>
std::size_t reclaim_routed_host(std::size_t bytes, bool duplicates_only, Used used, ReleaseIdle release_idle,
                                EvictIndependentDuplicates evict_independent_duplicates,
                                EvictArenaDuplicates evict_arena_duplicates, Compact compact,
                                EvictDistinct evict_distinct) {
    if (!bytes)
        return 0;
    const auto before = used();
    const auto released = [&] { return before - std::min(before, used()); };
    release_idle(bytes);
    // Reclaim independent mirrors before removing images from pinned arenas.
    // The latter can leave a hole without freeing memory for the caller.
    if (released() < bytes)
        evict_independent_duplicates(bytes - released());
    while (released() < bytes) {
        const auto previous = released();
        // Removing a mirror can make progress inside an arena before any
        // whole allocation is released. Continue while entries were actually
        // removed; this is bounded by the remaining duplicate entries.
        const auto removed = evict_arena_duplicates(bytes - previous);
        release_idle(bytes - previous);
        if (released() < bytes)
            compact(bytes - released());
        if (released() == previous && !removed)
            break;
    }
    if (!duplicates_only && released() < bytes) {
        const auto remaining = bytes - released();
        evict_distinct(remaining);
        release_idle(remaining);
    }
    return released();
}

template <class Key, class Image, class Hash, class Resident, class ImageKey, class Physical, class CanFreeIndividually,
          class ReleaseEmpty, class Compact>
std::size_t reclaim_routed_host(Lru<Key, Image, Hash>& host, const Resident& resident, std::size_t bytes,
                                bool duplicates_only, ImageKey image_key, Physical physical,
                                CanFreeIndividually can_free, ReleaseEmpty release_empty, Compact compact) {
    return reclaim_routed_host(
        bytes, duplicates_only, physical, release_empty,
        [&](std::size_t deficit) {
            index_distinct_routed_sources(host, resident, image_key);
            host.trim_preferred(deficit, can_free);
        },
        [&](std::size_t deficit) { return trim_distinct_routed_sources(host, deficit, resident, image_key); }, compact,
        [&](std::size_t deficit) { host.trim(deficit); });
}

} // namespace tyloi::weights
