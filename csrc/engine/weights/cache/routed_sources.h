#pragma once

#include "engine/weights/cache/lru.h"

#include <iterator>
#include <unordered_set>

namespace tyloi::weights {

// Release only redundant images needed to admit additional distinct sources.
template<class Key, class Image, class Hash, class IsResident>
void reserve_distinct_routed_sources(Lru<Key, Image, Hash>& host,
        std::size_t bytes, IsResident is_resident) {
    for (auto it = host.keys().end(); it != host.keys().begin() && host.available() < bytes;) {
        const auto key = *--it;
        if (!is_resident(key)) continue;
        it = std::next(it);
        host.evict(key);
    }
}

template<class Key, class Image, class Hash, class Resident, class ImageKey>
void index_distinct_routed_sources(Lru<Key, Image, Hash>& host,
        const Resident& resident, ImageKey image_key) {
    host.prefer_eviction(&resident, resident.revision(), [&] {
        std::unordered_set<Key, Hash> keys;
        keys.reserve(resident.entries().size());
        for (const auto& [key, entry] : resident.entries()) keys.insert(image_key(key));
        return keys;
    });
}

// The index follows resident placement revisions, including removals. A RAM
// insertion or LRU touch alone does not rescan all cached expert images.
template<class Key, class Image, class Hash, class Resident, class ImageKey>
void reserve_distinct_routed_sources(Lru<Key, Image, Hash>& host,
        std::size_t bytes, const Resident& resident, ImageKey image_key) {
    if (host.available() >= bytes) return;
    index_distinct_routed_sources(host, resident, image_key);
    host.reserve_preferred(bytes);
}

// This releases cache handles, not physical RAM. Callers measure allocation
// counters and trim idle arenas before claiming any physical headroom.
template<class Key, class Image, class Hash, class Resident, class ImageKey>
std::size_t trim_distinct_routed_sources(Lru<Key, Image, Hash>& host,
        std::size_t bytes, const Resident& resident, ImageKey image_key) {
    if (!bytes) return 0;
    index_distinct_routed_sources(host, resident, image_key);
    return host.trim_preferred(bytes);
}

template<class Key, class Image, class Hash, class Resident, class ImageKey>
void limit_routed_host(Lru<Key, Image, Hash>& host, std::size_t limit,
        const Resident& resident, ImageKey image_key) {
    if (host.used() > limit)
        trim_distinct_routed_sources(host, host.used() - limit, resident, image_key);
    host.limit(limit);
}

// Keep this transaction's sources and victim backups. Other resident images
// already have an immutable device copy, so exchanging them needs no SSD read.
template<class Key, class Image, class Hash, class Protected, class IsResident>
void reserve_routed_backup_room(Lru<Key, Image, Hash>& host, std::size_t bytes,
        const Protected& protected_keys, IsResident is_resident) {
    for (auto it = host.keys().end(); it != host.keys().begin() && host.available() < bytes;) {
        const auto key = *--it;
        if (protected_keys.contains(key) || !is_resident(key)) continue;
        it = std::next(it);
        host.evict(key);
    }
}

template<class Key, class Image, class Hash, class Resident, class ImageKey,
        class Physical, class CanFreeIndividually, class ReleaseEmpty, class Compact>
std::size_t reclaim_routed_host(Lru<Key, Image, Hash>& host, const Resident& resident,
        std::size_t bytes, bool duplicates_only, ImageKey image_key,
        Physical physical, CanFreeIndividually can_free, ReleaseEmpty release_empty, Compact compact) {
    if (!bytes) return 0;
    const auto before = physical();
    const auto released = [&] { return before - std::min(before, physical()); };
    release_empty(bytes);
    // Reclaim independent mirrors before removing images from pinned arenas.
    // The latter can leave a hole without freeing memory for the caller.
    if (released() < bytes) {
        index_distinct_routed_sources(host, resident, image_key);
        host.trim_preferred(bytes - released(), can_free);
    }
    while (released() < bytes) {
        const auto previous = released();
        trim_distinct_routed_sources(host, bytes - previous, resident, image_key);
        release_empty(bytes - previous);
        if (released() < bytes) compact(bytes - released());
        if (released() == previous) break;
    }
    if (!duplicates_only && released() < bytes) {
        const auto remaining = bytes - released();
        host.trim(remaining);
        release_empty(remaining);
    }
    return released();
}

} // namespace tyloi::weights
