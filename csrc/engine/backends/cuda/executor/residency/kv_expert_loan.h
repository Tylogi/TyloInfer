#pragma once
#include "backend.h"
#include "context.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/copy_batch.h"
#include "engine/weights/moe/policy.h"
#include <algorithm>
#include <array>
#include <bitset>
#include <list>
#include <map>
#include <mutex>
#include <condition_variable>
#include <chrono>
#include <cstdio>
#include <unordered_map>
#include <functional>
#include <memory>
#include <limits>
#include <utility>

namespace tyloi::cuda {
// Cache immutable expert fields in pages of KV storage that have never held
// live KV. Ordinary consumers copy into fixed decode staging addresses. The
// phased decode window may read a pinned field directly until the following
// route publication; next_packet() is called only after that reader boundary.
// KV growth is prepared before a window or at its ordered KV service boundary.
class KvExpertLoan {
    struct Entry;
    using SpeculativeMask = std::bitset<tyloi::engine::RouteHistory::max_speculative_rows>;
    struct ProjectionLayout {
        std::array<std::size_t, 8> bytes{}, offsets{};
        int fields = 0;
        std::size_t logical_bytes = 0;
    };

  public:
    void set_reuse_learning(bool enabled) {
        std::lock_guard lock(mutex_);
        reuse_learning_ = enabled;
    }
    using Key = std::array<int64_t, 3>; // source, expert, field
    struct ReuseStats {
        uint64_t promotions = 0, protected_hits = 0, probation_evictions = 0, forecast_eviction_skips = 0,
                 protected_trims = 0;
        uint64_t protected_accesses = 0, accepted_row_promotions = 0;
        std::size_t protected_pages = 0, capacity_pages = 0, protected_limit_pages = 0;
        bool enabled = false;
    };
    void set_reuse_priority(bool enabled);
    ReuseStats reuse_stats() const;
    class ExchangeReadGuard {
        friend class KvExpertLoan;
        KvExpertLoan* owner_;
        bool all_;
        std::vector<Entry*> pins_;
        explicit ExchangeReadGuard(KvExpertLoan* owner, bool all, std::size_t reserve) : owner_(owner), all_(all) {
            pins_.reserve(reserve);
        }

      public:
        ExchangeReadGuard(const ExchangeReadGuard&) = delete;
        ExchangeReadGuard(ExchangeReadGuard&& other) noexcept
            : owner_(std::exchange(other.owner_, nullptr)), all_(other.all_), pins_(std::move(other.pins_)) {}
        ~ExchangeReadGuard() {
            if (owner_)
                owner_->release_exchange_reads(*this);
        }
    };
    // Concurrent predictor packets may reclaim unrelated pages. Only addresses
    // retained by an exchange (or an explicit whole-cache guard) stay pinned.
    ExchangeReadGuard retain_exchange_reads(bool all = true, std::size_t reserve = 0);
    struct SpeculativeStats {
        uint64_t windows = 0, kept = 0, reverted_hits = 0, cold_insertions = 0, cancels = 0, disabled = 0;
    };
    static constexpr std::size_t page = 64 << 10;
    void begin_speculative(int rows);
    void speculative_packet(const std::array<int64_t, 3>& sources, const int32_t* ids, int rows, int routes,
                            int experts, int row_offset = 0, int row_total = 0) {
        std::lock_guard<std::mutex> lock(mutex_);
        speculative_packet_locked(sources, ids, rows, routes, experts, row_offset, row_total);
    }
    void commit_speculative(std::span<const std::uint8_t> keep);
    void discard_speculative() noexcept;
    SpeculativeStats speculative_stats() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return speculative_stats_;
    }
    std::size_t add(::tyloi::DenseTensor owner, int64_t capacity, std::size_t row_bytes, bool prefix, int64_t ratio = 1,
                    bool manual = false, bool external = false);
    // Called at a completed request/window boundary. Revoke published expert
    // addresses and drain their uploads before returning this allocation.
    void remove(std::size_t region);
    void ensure(int64_t tokens);
    void protect(std::size_t region, int64_t rows);
    void next_packet();
    // Pin every known member of this packet before an allocation can evict a
    // later routed projection. Actual pin() calls still update LRU recency.
    std::size_t protect_packet_fields(const std::vector<Key>& keys, bool forecast = false);
    using ProjectionFill = std::function<void(void*, const std::array<std::size_t, 8>&)>;
    using ProjectionObserver = std::function<void(int64_t, const void*, const std::array<std::size_t, 8>&)>;
    // RAM eviction may use only repeatedly consumed GPU images. One-use
    // transfer pages are too short-lived to replace a protected RAM image.
    void observe_projections(int64_t source, ProjectionObserver observer, std::shared_ptr<void> owner = {},
                             bool reuse_only = false);
    // Route publication has fenced the previous readers. Check complete hits
    // before acquiring RAM expert slices or reserving transfer-stage slots.
    const void* pin_existing_projection(int64_t source, int64_t expert, const std::vector<int64_t>& sizes,
                                        std::array<std::size_t, 8>& offsets, std::size_t& logical_bytes);
    const void* pin_projection(int64_t source, int64_t expert, const std::vector<int64_t>& sizes, cudaStream_t stream,
                               bool& hit, const ProjectionFill& populate);
    void retire_expert(int64_t source, int64_t expert, int fields);
    // Residency exchange holds the completed window and joins before the next
    // packet/KV growth. It may reuse these bytes until that exchange finishes.
    bool contains_projection(int64_t source, int64_t expert, const std::vector<int64_t>& sizes) const;
    const void* find_for_exchange(const Key& key, std::size_t bytes, ExchangeReadGuard* guard = nullptr) const;
    const void* pin(const Key& key, const void* source, std::size_t bytes, cudaStream_t stream, bool& hit,
                    std::vector<DmaCopy>* batch = nullptr, const std::function<const void*()>& stage_source = {}) {
        std::lock_guard<std::mutex> lock(mutex_);
        return pin_locked(key, source, bytes, stream, hit, batch, stage_source);
    }
    bool copy(const Key& key, const void* source, void* destination, std::size_t bytes, cudaStream_t stream, bool& hit);
    std::size_t bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return bytes_;
    }
    std::size_t external_bytes() const;
    std::size_t hits() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return hits_;
    }
    std::size_t retired_bytes() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return retired_bytes_;
    }
    double lookup_us() const {
        std::lock_guard<std::mutex> lock(mutex_);
        return lookup_us_;
    }
    std::size_t region_bytes(std::size_t region) const;

  private:
    void validate_speculative_keep(std::span<const std::uint8_t> keep) const;
    void speculative_packet_locked(const std::array<int64_t, 3>& sources, const int32_t* ids, int rows, int routes,
                                   int experts, int row_offset, int row_total);
    struct Region {
        ::tyloi::DenseTensor owner;
        int64_t capacity = 0, ratio = 1, manual_live = -1;
        std::size_t row_bytes = 0, begin = 0, end = 0, largest_free = 0;
        bool prefix = false, external = false;
        std::map<std::size_t, std::size_t> free;
    };
    struct Entry {
        Key key;
        std::size_t region, first, pages, bytes;
        uint64_t packet = 0;
        bool retired = false, published = false;
        uint64_t forecast_packet = 0;
        uint64_t order = 0, prior_order = 0, epoch = 0, last_use_packet = 0, prior_use_packet = 0;
        SpeculativeMask used_rows{};
        bool reused = false, reuse_eligible = false, reuse_linked = false;
        Entry* reuse_prev = nullptr;
        Entry* reuse_next = nullptr;
        std::unique_ptr<ProjectionLayout> projection{};
        std::size_t exchange_pins = 0;
    };
    void disable_speculative();
    void note_access(Entry& entry, bool fresh = false);
    void finish_speculative(std::span<const std::uint8_t> keep, bool cancelled);
    struct KeyHash {
        std::size_t operator()(const Key& key) const noexcept {
            std::size_t hash = 0;
            for (const auto value : key)
                hash ^= std::hash<int64_t>{}(value) + 0x9e3779b9 + (hash << 6) + (hash >> 2);
            return hash;
        }
    };
    const void* pin_locked(const Key& key, const void* source, std::size_t bytes, cudaStream_t stream, bool& hit,
                           std::vector<DmaCopy>* batch = nullptr, const std::function<const void*()>& stage_source = {},
                           const ProjectionLayout* projection = nullptr, const ProjectionFill& populate = {});

    static std::pair<std::size_t, std::size_t> bounds(const Region& r, int64_t high_water, int64_t manual = -2);
    void release_exchange_reads(const ExchangeReadGuard& guard) noexcept;
    bool update_bounds();
    void set_reused(Entry& entry, bool value);
    void reuse_unlink(Entry& entry);
    void reuse_touch(Entry& entry);
    void rebuild_reuse_queues();
    void trim_reused(Entry* recent = nullptr);
    void revoke();
    std::pair<std::size_t, std::size_t> find(std::size_t pages);
    void* pointer(const Entry& e) const {
        return static_cast<uint8_t*>(regions_[e.region].owner.data_ptr()) + e.first * page;
    }
    void notify_projection(const Entry& entry, bool valid, bool reuse_change = false);
    void erase(std::list<Entry>::iterator it);
    mutable std::mutex mutex_;
    std::condition_variable exchange_finished_;
    std::size_t exchange_readers_ = 0, exchange_freezes_ = 0;
    std::vector<Region> regions_;
    std::list<Entry> lru_, retired_;
    std::unordered_map<Key, std::list<Entry>::iterator, KeyHash> entries_;
    struct Observer {
        ProjectionObserver callback;
        std::weak_ptr<void> owner;
        bool managed = false, reuse_only = false;
    };
    std::unordered_map<int64_t, std::vector<Observer>> observers_;
    std::vector<Key> pending_publications_;
    uint64_t packet_ = 1;
    int speculative_rows_ = 0;
    uint64_t speculative_epoch_ = 0, access_order_ = 0;
    std::array<int64_t, 3> packet_sources_{};
    bool packet_sources_valid_ = false;
    std::vector<SpeculativeMask> packet_masks_;
    std::vector<Key> speculative_keys_;
    SpeculativeStats speculative_stats_;
    bool reuse_priority_ = false, reuse_learning_ = true;
    std::array<Entry*, 2> reuse_heads_{}, reuse_tails_{};
    std::size_t reuse_pages_ = 0, reuse_capacity_pages_ = 0;
    ReuseStats reuse_stats_;
    bool speculative_reported_ = false, token_order_reported_ = false;
    std::size_t bytes_ = 0, hits_ = 0, retired_bytes_ = 0;
    double lookup_us_ = 0;
    int64_t high_water_ = 0;
    cudaStream_t copy_stream_ = nullptr;
    bool initialization_waited_ = false, best_fit_reported_ = false;
    Event initialized_, released_;
};
} // namespace tyloi::cuda
