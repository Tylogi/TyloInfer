#pragma once

#include <cassert>
#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <iterator>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
#if defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
#include <xmmintrin.h>
#endif

namespace tyloi::weights {

// Owns byte admission, lookup and recency; payload owners retain in-flight backing.
template <class Key, class Value, class Hash = std::hash<Key>> class Lru {
    struct Entry {
        Value value;
        std::size_t bytes;
        typename std::list<Key>::iterator recent;
        typename std::list<Key>::iterator preferred;
        bool prefer = false;
        std::int64_t order;
    };
    std::list<Key> recent_;
    std::list<Key> preferred_;
    std::unordered_set<Key, Hash> preferred_keys_;
    const void* preference_owner_ = nullptr;
    std::optional<std::size_t> preference_revision_;
    std::unordered_map<Key, Entry, Hash> entries_;
    std::optional<std::size_t> limit_;
    std::size_t used_ = 0, evictions_ = 0;
    std::size_t revision_ = 0;
    std::int64_t newest_order_ = 0, coldest_order_ = 0;

    std::int64_t next_order(bool cold = false) {
        if (newest_order_ == std::numeric_limits<std::int64_t>::max() ||
            coldest_order_ == std::numeric_limits<std::int64_t>::min()) {
            newest_order_ = coldest_order_ = 0;
            for (auto it = recent_.rbegin(); it != recent_.rend(); ++it)
                entries_.at(*it).order = ++newest_order_;
        }
        return cold ? --coldest_order_ : ++newest_order_;
    }

    void evict() {
        const auto entry = entries_.find(recent_.back());
        assert(entry != entries_.end() && entry->second.bytes <= used_);
        used_ -= entry->second.bytes;
        if (entry->second.prefer)
            preferred_.erase(entry->second.preferred);
        entries_.erase(entry);
        recent_.pop_back();
        ++evictions_;
        ++revision_;
    }

  public:
    // Retain a lookup only while this cache's membership revision is unchanged.
    // The handle cannot outlive its cache; recency updates do not invalidate it.
    class Lookup {
        friend class Lru;
        const Lru* owner_ = nullptr;
        Entry* entry_ = nullptr;
        std::optional<Key> key_;
        std::size_t revision_ = 0;
    };

    explicit Lru(std::optional<std::size_t> limit) : limit_(limit) {}
    Lru(const Lru&) = delete;
    Lru& operator=(const Lru&) = delete;

    std::size_t used() const noexcept { return used_; }
    std::size_t evictions() const noexcept { return evictions_; }
    std::size_t revision() const noexcept { return revision_; }
    std::size_t available() const noexcept { return limit_.value_or(std::numeric_limits<std::size_t>::max()) - used_; }
    std::optional<std::size_t> limit() const noexcept { return limit_; }
    bool empty() const noexcept { return entries_.empty(); }
    const auto& entries() const noexcept { return entries_; }
    const auto& keys() const noexcept { return recent_; }
    void reserve_entries(std::size_t count) { entries_.reserve(count); }

    Value* find(const Key& key) {
        const auto entry = entries_.find(key);
        return entry == entries_.end() ? nullptr : &entry->second.value;
    }
    Value& at(const Key& key) { return entries_.at(key).value; }
    const Value& at(const Key& key) const { return entries_.at(key).value; }

    // Key pointers remain valid until their entry is erased.
    const Key* oldest() const noexcept { return recent_.empty() ? nullptr : &recent_.back(); }
    // Walk the current recency order without changing it. The next key stays
    // safe to check even if the cache removes its entry between probes.
    const Key* next_recent(std::optional<Key>& cursor) const {
        if (recent_.empty()) {
            cursor.reset();
            return nullptr;
        }
        auto position = recent_.begin();
        if (cursor) {
            const auto entry = entries_.find(*cursor);
            if (entry != entries_.end())
                position = entry->second.recent;
        }
        const auto next = std::next(position);
        if (next == recent_.end())
            cursor.reset();
        else
            cursor = *next;
        return &*position;
    }
    template <class Protected> const Key* oldest_unless(Protected is_protected) const {
        for (auto key = recent_.rbegin(); key != recent_.rend(); ++key)
            if (!is_protected(*key))
                return &*key;
        return nullptr;
    }

    bool erase(const Key& key) {
        const auto entry = entries_.find(key);
        if (entry == entries_.end())
            return false;
        assert(entry->second.bytes <= used_);
        used_ -= entry->second.bytes;
        if (entry->second.prefer)
            preferred_.erase(entry->second.preferred);
        recent_.erase(entry->second.recent);
        entries_.erase(entry);
        ++revision_;
        return true;
    }

    void evict(const Key& key) {
        if (erase(key))
            ++evictions_;
    }

    void clear() noexcept {
        entries_.clear();
        recent_.clear();
        preferred_.clear();
        preferred_keys_.clear();
        preference_owner_ = nullptr;
        preference_revision_.reset();
        used_ = 0;
        newest_order_ = coldest_order_ = 0;
        ++revision_;
    }

    Value* get(const Key& key) {
        const auto entry = entries_.find(key);
        if (entry == entries_.end())
            return nullptr;
        return touch(entry->second);
    }

    Value* get(const Key& key, Lookup& lookup) {
        const auto entry = lookup_entry(key, lookup);
        return entry ? touch(*entry) : nullptr;
    }

    struct Touch {
        Key key;
        Lookup* lookup;
    };

    // Resolve and prefetch independent entries ahead of their ordered touches.
    // No membership changes occur inside this operation, so all pointers stay
    // valid and duplicates preserve the same order as individual get calls.
    void touch_all(std::span<const Touch> requests) {
        if (requests.empty())
            return;
        constexpr std::size_t ahead = 32;
        std::array<Entry*, ahead> pending{};
        for (std::size_t step = 0; step < requests.size() + ahead; ++step) {
            if (step >= ahead) {
                if (auto* entry = pending[step % ahead])
                    touch(*entry);
            }
            if (step < requests.size()) {
                const auto& request = requests[step];
                assert(request.lookup);
                auto* entry = lookup_entry(request.key, *request.lookup);
                pending[step % ahead] = entry;
                if (entry)
                    prefetch(&entry->recent);
            }
            if (step >= ahead / 2 && step - ahead / 2 < requests.size()) {
                if (const auto* entry = pending[(step - ahead / 2) % ahead]) {
                    prefetch(std::addressof(*entry->recent));
                    if (entry->prefer)
                        prefetch(std::addressof(*entry->preferred));
                }
            }
        }
    }

  private:
    static void prefetch(const void* address) {
#if defined(__GNUC__) || defined(__clang__)
        __builtin_prefetch(address, 1, 3);
#elif defined(_MSC_VER) && (defined(_M_X64) || defined(_M_IX86))
        _mm_prefetch(static_cast<const char*>(address), _MM_HINT_T0);
#else
        (void)address;
#endif
    }
    Entry* lookup_entry(const Key& key, Lookup& lookup) {
        if (lookup.owner_ != this || lookup.revision_ != revision_ || !lookup.key_ || *lookup.key_ != key) {
            const auto entry = entries_.find(key);
            lookup.entry_ = entry == entries_.end() ? nullptr : &entry->second;
            lookup.owner_ = this;
            lookup.revision_ = revision_;
            lookup.key_ = key;
        }
        return lookup.entry_;
    }

    Value* touch(Entry& entry) {
        entry.order = next_order();
        recent_.splice(recent_.begin(), recent_, entry.recent);
        if (entry.prefer)
            preferred_.splice(preferred_.begin(), preferred_, entry.preferred);
        return &entry.value;
    }

  public:
    // Placement changes rebuild this index once. Ordinary host insertions and
    // touches preserve its order without another cache-wide scan.
    template <class Keys> void prefer_eviction(const void* owner, std::size_t revision, Keys keys) {
        if (preference_owner_ == owner && preference_revision_ == revision)
            return;
        auto next_keys = keys();
        std::vector<std::pair<const Key*, Entry*>> candidates;
        candidates.reserve(std::min(next_keys.size(), entries_.size()));
        for (const auto& key : next_keys) {
            const auto entry = entries_.find(key);
            if (entry != entries_.end())
                candidates.emplace_back(&key, &entry->second);
        }
        std::sort(candidates.begin(), candidates.end(),
                  [](const auto& a, const auto& b) { return a.second->order > b.second->order; });
        std::list<Key> next;
        for (const auto& [key, entry] : candidates)
            next.push_back(*key);
        for (const auto& key : preferred_)
            entries_.at(key).prefer = false;
        for (auto it = next.begin(); it != next.end(); ++it) {
            auto& entry = entries_.at(*it);
            entry.preferred = it;
            entry.prefer = true;
        }
        preferred_.swap(next);
        preferred_keys_.swap(next_keys);
        preference_owner_ = owner;
        preference_revision_ = revision;
    }

    void reserve_preferred(std::size_t bytes) {
        while (!preferred_.empty() && available() < bytes)
            evict(preferred_.back());
    }

    std::size_t trim_preferred(std::size_t bytes) {
        const auto before = used_;
        while (!preferred_.empty() && before - used_ < bytes)
            evict(preferred_.back());
        return before - used_;
    }

    template <class Eligible> void trim_preferred(std::size_t bytes, Eligible eligible) {
        const auto before = used_;
        for (auto it = preferred_.end(); it != preferred_.begin() && before - used_ < bytes;) {
            const auto key = *--it;
            if (!eligible(at(key)))
                continue;
            it = std::next(it);
            evict(key);
        }
    }

    // Free cached handles before the caller allocates a new physical payload.
    bool reserve(std::size_t bytes) {
        if (limit_) {
            while (!recent_.empty() && (used_ > *limit_ || bytes > *limit_ - used_))
                evict();
            return bytes <= *limit_ - used_;
        }
        if (bytes > std::numeric_limits<std::size_t>::max() - used_)
            throw std::overflow_error("weight cache byte count overflows");
        return true;
    }

    void put(const Key& key, Value value, std::size_t bytes, bool cold = false) {
        if (entries_.count(key))
            throw std::logic_error("duplicate weight cache entry");
        if (!reserve(bytes))
            return;
        const auto order = next_order(cold);
        const auto position = recent_.insert(cold ? recent_.end() : recent_.begin(), key);
        auto preferred = preferred_.end();
        try {
            const bool prefer = preferred_keys_.contains(key);
            if (prefer)
                preferred = preferred_.insert(cold ? preferred_.end() : preferred_.begin(), key);
            entries_.emplace(key, Entry{std::move(value), bytes, position, preferred, prefer, order});
        } catch (...) {
            if (preferred != preferred_.end())
                preferred_.erase(preferred);
            recent_.erase(position);
            throw;
        }
        used_ += bytes;
        ++revision_;
        assert(!limit_ || used_ <= *limit_);
    }

    std::size_t trim(std::size_t bytes) {
        const auto before = used_;
        while (!recent_.empty() && before - used_ < bytes)
            evict();
        return before - used_;
    }

    void limit(std::size_t bytes) {
        limit_ = bytes;
        reserve(0);
    }
};

} // namespace tyloi::weights
