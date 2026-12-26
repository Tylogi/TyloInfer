#pragma once

#include "engine/weights/cache/lru.h"

#include <cstddef>
#include <vector>

namespace tyloi::weights {

// Snapshot keys once because evicting one expert can remove several LRU
// entries. Recheck live ownership before each action, without restarting
// the search at the oldest entry for every unbacked victim.
template <class Key, class Value, class Hash, class Backed, class Protected, class Evict>
void trim_routed_lru(Lru<Key, Value, Hash>& cache, std::size_t limit, Backed backed, Protected is_protected,
                     Evict evict) {
    if (cache.used() <= limit)
        return;
    std::vector<Key> candidates(cache.keys().rbegin(), cache.keys().rend());
    std::size_t deferred = 0;
    for (const auto key : candidates) {
        if (!cache.entries().contains(key) || is_protected(key))
            continue;
        if (backed(key))
            evict(key);
        else
            candidates[deferred++] = key;
        if (cache.used() <= limit)
            return;
    }
    for (std::size_t i = 0; i < deferred && cache.used() > limit; ++i) {
        const auto key = candidates[i];
        if (cache.entries().contains(key) && !is_protected(key))
            evict(key);
    }
}

// One device eviction batch only removes GPU owners. New RAM backups belong
// to those outgoing images, so they must not become later mirror victims.
// Keep a lazy cursor over the original RAM LRU and never rescan rejected keys.
template <class Key> class RoutedBackupPlan {
    std::vector<Key> candidates_;
    std::size_t next_ = 0;
    bool initialized_ = false;

  public:
    template <class Value, class Hash, class Protected, class Resident>
    void reserve(Lru<Key, Value, Hash>& host, std::size_t bytes, const Protected& protected_keys, Resident resident) {
        if (host.available() >= bytes)
            return;
        if (!initialized_) {
            candidates_.assign(host.keys().rbegin(), host.keys().rend());
            initialized_ = true;
        }
        while (next_ < candidates_.size() && host.available() < bytes) {
            const auto key = candidates_[next_++];
            if (!host.entries().contains(key) || protected_keys.contains(key) || !resident(key))
                continue;
            host.evict(key);
        }
    }
};

} // namespace tyloi::weights
