#pragma once

#include "engine/memory/policy.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <list>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tyloi {
struct MoeCacheKey {
    int source = -1;
    int cohort = -1;
    int expert = -1;
    bool operator==(const MoeCacheKey& other) const noexcept {
        return source == other.source && cohort == other.cohort && expert == other.expert;
    }
};
struct MoeCacheKeyHash {
    size_t operator()(const MoeCacheKey& key) const noexcept {
        size_t value = static_cast<size_t>(static_cast<uint32_t>(key.source));
        value = value * 1315423911u + static_cast<size_t>(static_cast<uint32_t>(key.cohort));
        value = value * 1315423911u + static_cast<size_t>(static_cast<uint32_t>(key.expert));
        return value;
    }
};
struct MoeCacheSlotLease {
    int slot = -1;
    uint64_t generation = 0;
    bool hit = false;
    std::optional<MoeCacheKey> replaced;
};
class MoeCacheSlotBook {
  public:
    explicit MoeCacheSlotBook(int capacity);
    int capacity() const noexcept { return static_cast<int>(slots_.size()); }
    void prepare_resize(int capacity);
    // Request boundary only. The caller retains evicted payloads before shrinking.
    void resize(int capacity);
    int size() const noexcept { return static_cast<int>(by_key_.size()); }
    // Phase hints affect victim selection only; keys, addresses and in-flight
    // leases retain their normal lifetime and generation checks.
    void set_low_priority_sources(std::vector<int> sources);
    int slot_for(const MoeCacheKey& key) const noexcept;
    const std::optional<MoeCacheKey>& key_for(int slot) const { return checked(slot).key; }
    MoeCacheSlotLease acquire(const MoeCacheKey& key);
    uint64_t generation(int slot) const { return checked(slot).generation; }
    size_t pins(int slot) const { return checked(slot).pins; }
    bool pin(int slot, uint64_t generation);
    bool unpin(int slot, uint64_t generation);
    bool detach(const MoeCacheKey& key, int slot, uint64_t generation);
    void touch(int slot);
    void mark_inflight(int slot);
    void clear_inflight(int slot) { checked(slot).inflight = false; }
    bool discard(const MoeCacheKey& key, int slot, uint64_t generation);
    bool inflight(int slot) const { return checked(slot).inflight; }
    bool replace(int slot, const MoeCacheKey& expected, const MoeCacheKey& replacement);
    struct Replacement {
        int slot = -1;
        MoeCacheKey expected{}, replacement{};
        uint64_t generation = 0;
        bool committed = false;
        std::unordered_map<MoeCacheKey, int, MoeCacheKeyHash>::node_type incoming, original;
    };
    Replacement prepare_replace(int slot, const MoeCacheKey& expected, const MoeCacheKey& replacement);
    bool replacement_valid(const Replacement& change) const;
    bool commit_replace(Replacement& change);
    void rollback_replace(Replacement& change);
  private:
    struct Slot {
        std::optional<MoeCacheKey> key;
        uint64_t generation = 0;
        bool inflight = false;
        size_t pins = 0;
        bool listed = false;
        std::list<int>::iterator position;
    };
    Slot& checked(int slot);
    const Slot& checked(int slot) const;
    void erase_index(const MoeCacheKey& key, int slot);
    void erase_lru(int slot);
    void append_lru(int slot);
    std::vector<Slot> slots_;
    std::vector<int> low_priority_sources_;
    std::vector<int> free_;
    std::list<int> lru_;
    std::unordered_map<MoeCacheKey, int, MoeCacheKeyHash> by_key_;
};
struct MoeArenaDemand {
    std::string signature;
    int64_t slot_bytes = 0;
    int minimum_slots = 0;
    int registered_experts = 0;
};
std::unordered_map<std::string, int> plan_moe_arena_slots(int64_t budget_bytes,
                                                          const std::vector<MoeArenaDemand>& demands);
} // namespace tyloi

namespace tyloi::engine {
inline constexpr std::uint64_t expert_usage_interval = 4;
inline constexpr float expert_usage_retention = .7f;
inline constexpr float expert_replacement_margin = 1.5f;
inline constexpr float expert_min_admission_heat = 2.f;
inline constexpr std::size_t expert_replacements_per_window = 96;
} // namespace tyloi::engine

namespace tyloi {
class MoeResidencyRanker {
  public:
    struct Expert {
        int bundle = 0, expert = 0, projection = -1;
    };
    struct Pair {
        Expert incoming, outgoing;
        float gain = 0;
    };
    class Round {
      public:
        void begin() {
            pairs_.clear();
            cold_.clear();
            hot_.clear();
        }
        // Placement: 1 fully resident, 0 available from host, -1 ineligible.
        void add(Expert expert, float heat, int placement) {
            if (placement == 1)
                hot_.push_back({expert, heat});
            else if (placement == 0 && heat >= engine::expert_min_admission_heat)
                cold_.push_back({expert, heat});
        }
        template <class Compatible, class Waste> void finish_group(Compatible compatible, Waste waste) {
            if (!cold_.empty() && !hot_.empty()) {
                std::sort(cold_.begin(), cold_.end(), [](const Item& a, const Item& b) { return colder(b, a); });
                std::sort(hot_.begin(), hot_.end(), colder);
                std::size_t first = 0;
                for (const auto& incoming : cold_) {
                    while (first < hot_.size() && hot_[first].selected)
                        ++first;
                    Item* selected = nullptr;
                    std::size_t best = std::numeric_limits<std::size_t>::max();
                    for (auto i = first; i < hot_.size(); ++i) {
                        auto& outgoing = hot_[i];
                        if (outgoing.selected)
                            continue;
                        if (selected && outgoing.heat > selected->heat)
                            break;
                        const float gain = incoming.heat - outgoing.heat;
                        if (gain < engine::expert_replacement_margin)
                            break;
                        if (!compatible(incoming.expert, outgoing.expert))
                            continue;
                        const auto unused = waste(incoming.expert, outgoing.expert);
                        if (!selected || unused < best) {
                            selected = &outgoing;
                            best = unused;
                        }
                        if (!best)
                            break;
                    }
                    if (selected) {
                        pairs_.push_back({incoming.expert, selected->expert, incoming.heat - selected->heat});
                        selected->selected = true;
                    }
                }
            }
            cold_.clear();
            hot_.clear();
        }
        void finish_group() {
            finish_group([](const Expert&, const Expert&) { return true; },
                         [](const Expert&, const Expert&) { return std::size_t{0}; });
        }
        std::vector<Pair>& finish() {
            std::sort(pairs_.begin(), pairs_.end(), [](const Pair& a, const Pair& b) { return a.gain > b.gain; });
            return pairs_;
        }
      private:
        struct Item {
            Expert expert;
            float heat;
            bool selected = false;
        };
        std::vector<Item> cold_, hot_;
        std::vector<Pair> pairs_;
        static bool colder(const Item& a, const Item& b) {
            return a.heat != b.heat ? a.heat < b.heat
                                    : std::tie(a.expert.bundle, a.expert.expert, a.expert.projection) <
                                          std::tie(b.expert.bundle, b.expert.expert, b.expert.projection);
        }
    };
    explicit MoeResidencyRanker(std::vector<std::vector<Expert>> layout) : groups_(std::move(layout)) {
        for (const auto& entries : groups_) {
            for (const auto& e : entries)
                if (e.bundle < 0 || e.expert < 0 || e.projection < -1 || e.projection > 2)
                    throw std::invalid_argument("invalid expert ranking topology");
        }
    }
    // state: 1 fully resident, 0 fully in RAM, -1 split across tiers.
    // Partial bundles participate through projection entries only.
    template <class Heat, class State> std::vector<Pair>& rank(Heat heat, State state) {
        round_.begin();
        for (const auto& group : groups_) {
            for (const auto& expert : group)
                round_.add(expert, heat(expert), state(expert));
            round_.finish_group();
        }
        return round_.finish();
    }
  private:
    std::vector<std::vector<Expert>> groups_;
    Round round_;
};
} // namespace tyloi

namespace tyloi::weights {
struct ExpertRetention {
    std::uint64_t key;
    int device;
    std::size_t bytes;
    float heat;
    bool retained;
};
// Source IDs are assigned by the cache. Each projection of a routed expert
// refers to the same retention decision.
class ExpertRetentionIndex {
  public:
    struct ImageLocation {
        std::size_t expert, role;
    };
    template <class Sources> void reserve(const Sources& sources) {
        const auto last = *std::ranges::max_element(sources);
        if (last >= ranges_.size())
            ranges_.resize(static_cast<std::size_t>(last) + 1);
    }
    template <class Sources> void bind(const Sources& sources, std::size_t first, std::size_t count) noexcept {
        std::size_t role = 0;
        for (auto it = sources.begin(); it != sources.end(); ++it)
            if (*it && std::find(sources.begin(), it, *it) == it) {
                assert(*it < ranges_.size());
                ranges_[*it] = {first, count, role++};
            }
    }
    std::optional<ImageLocation> find(std::uint64_t image) const noexcept;
    bool contains(std::uint64_t image, std::span<const ExpertRetention> experts) const noexcept;
  private:
    struct Range {
        std::size_t first = 0, count = 0, role = 0;
    };
    std::vector<Range> ranges_;
};
// Items belong to one budget and have finite heat. Only retained flags change.
void select_expert_retention(std::span<ExpertRetention> items, std::size_t budget, bool rebuild);

struct Segment {
    std::string tensor;
    std::uint64_t offset = 0;
    std::size_t expert_bytes = 0;
    std::vector<std::uint64_t> expert_offsets;
    std::vector<std::size_t> expert_sizes;
    std::uint64_t begin(int expert) const noexcept {
        return expert_offsets.empty() ? offset + std::uint64_t(expert) * expert_bytes : expert_offsets[expert];
    }
    std::size_t size(int expert) const noexcept { return expert_sizes.empty() ? expert_bytes : expert_sizes[expert]; }
};
struct Segments {
    int experts = 0;
    std::vector<Segment> fields;
};
class SegmentLayout {
  public:
    SegmentLayout(Segments& source, std::span<const std::size_t> extents, std::size_t page);
    std::size_t entry_size(int expert) const noexcept {
        return entry_sizes_.empty() ? entry_bytes_ : entry_sizes_[expert];
    }
    std::size_t payload_size(int expert) const noexcept {
        return payload_sizes_.empty() ? payload_bytes_ : payload_sizes_[expert];
    }
    std::size_t field_offset(std::size_t field, int expert) const noexcept {
        return field_offsets_.empty() ? offsets_[field] : field_offsets_[field][expert];
    }
    std::size_t max_entry() const noexcept { return entry_bytes_; }
    std::size_t backing() const noexcept { return backing_; }
    long double layer_bytes() const noexcept { return layer_bytes_; }
  private:
    std::vector<std::size_t> offsets_, entry_sizes_, payload_sizes_;
    std::vector<std::vector<std::size_t>> field_offsets_;
    std::size_t entry_bytes_ = 0, payload_bytes_ = 0, backing_ = 0;
    long double layer_bytes_ = 0;
};
} // namespace tyloi::weights

namespace tyloi::engine {
inline float expert_usage_decay(std::uint64_t windows) {
    return windows == expert_usage_interval
               ? expert_usage_retention
               : std::pow(expert_usage_retention, float(windows) / float(expert_usage_interval));
}
inline float expert_prefill_usage(std::uint64_t uses, std::size_t rows) noexcept {
    return rows ? float(uses) * float(expert_usage_interval) / ((1.f - expert_usage_retention) * float(rows)) : 0.f;
}
class RouteHistory {
  public:
    // A verification mask tracks the anchor and each draft independently.
    static constexpr int max_speculative_rows =
        static_cast<int>(max_continuous_batch_sequences) * (mtp::kMaximumReportedDraftDepth + 1);
    enum class HeatMode { count, unique, normalized, executed };
    struct Bundle {
        int experts;
        bool verified;
    };
    struct Route {
        std::size_t bundle;
        int32_t expert;
    };
    struct Stats {
        std::uint64_t observed = 0, windows = 0, committed = 0, discarded = 0, cancels = 0, heat_routes = 0;
    };
    struct Accepted {
        std::uint64_t routes = 0, heat_routes = 0;
    };
    RouteHistory(const std::vector<Bundle>& layout, HeatMode mode, float retention);
    void add_bundle(Bundle bundle);
    void begin(int rows);
    bool pending() const noexcept { return pending_rows_ != 0; }
    void observe(std::size_t bundle, std::span<const int32_t> ids, int rows, bool independent_sequences = false,
                 int row_offset = 0, int row_total = 0, bool learning = true);
    // Return accepted routes in token order for the host cache transaction.
    std::span<const Route> selected(std::span<const std::uint8_t> keep);
    // A successful single-sequence verification retains recency for the
    // executed experts. A batched commit publishes only its kept rows.
    template <class Touch> void publish_recency(std::span<const std::uint8_t> keep, bool single_sequence, Touch touch) {
        validate_keep(keep);
        if (!pending() || std::ranges::none_of(keep, [](auto row) { return row != 0; }))
            return;
        for (std::size_t bundle = 0; bundle < histories_.size(); ++bundle) {
            const auto& history = histories_[bundle];
            recency_seen_.assign(history.seen.size(), std::uint64_t(0));
            recency_.clear();
            // Only the last touch of each expert affects the resulting LRU
            // order. Heat and accepted-token counts still use every route.
            for (int row = history.rows - 1; row >= 0; --row) {
                if ((!single_sequence && !keep[row]) || !history.published[row] || !history.learning[row])
                    continue;
                for (int route = history.routes - 1; route >= 0; --route) {
                    const auto expert = history.ids[std::size_t(row) * history.routes + route];
                    auto& word = recency_seen_[unsigned(expert) / 64];
                    const auto bit = std::uint64_t(1) << (unsigned(expert) % 64);
                    if (word & bit)
                        continue;
                    word |= bit;
                    recency_.push_back(expert);
                }
            }
            for (auto expert = recency_.rbegin(); expert != recency_.rend(); ++expert)
                touch(bundle, *expert);
        }
    }
    Accepted commit(std::span<const std::uint8_t> keep, bool executed = false, bool learning = true);
    void discard() noexcept;
    void prefill(std::size_t bundle, std::span<const int32_t> ids, int rows, int routes);
    void seed(std::size_t bundle, std::span<const float> heat);
    void prefill_counts(std::size_t bundle, std::span<const int32_t> counts, int rows, int routes,
                        std::span<const float> recent = {}, bool seed_decode = true);
    // Accepted chunks and separate requests share a refill until the next
    // decode restores residency. Keep raw counts and each request's tail so
    // this gives the same scores as one packed prompt journal.
    void accept_prefill_counts(std::size_t bundle, std::span<const int32_t> counts, int rows, int routes,
                               std::span<const float> recent, bool seed_decode);
    void stage_prefill(std::size_t bundle, std::span<const int32_t> ids, int rows);
    void flush();
    void decay() { decay(retention_); }
    void decay(float retention);
    float heat(std::size_t bundle, int expert) const { return histories_.at(bundle).heat.at(std::size_t(expert)); }
    std::span<const float> heat(std::size_t bundle) const { return histories_.at(bundle).heat; }
    float total_heat(std::size_t bundle, int expert) const;
    float refill_heat(std::size_t bundle, int expert) const;
    float refill_margin(std::size_t bundle) const { return histories_.at(bundle).refill_margin; }
    bool has_accepted_prefill(std::size_t bundle) const { return histories_.at(bundle).accepted_prefill.rows > 0; }
    void clear_refill_heat(std::size_t bundle);
    Stats stats() const noexcept;
  private:
    struct AcceptedPrefill {
        std::vector<std::uint64_t> counts;
        std::vector<float> recent;
        int rows = 0;
        bool seed_decode = false;
        void clear() noexcept {
            counts.clear();
            recent.clear();
            rows = 0;
        }
    };
    struct History {
        bool verified;
        std::vector<float> heat, observations;
        std::vector<int32_t> ids;
        std::vector<std::uint64_t> seen;
        std::vector<std::uint8_t> published, learning;
        std::vector<float> refill;
        int rows = 0, routes = 0;
        bool prefill_reset = false;
        float refill_margin = 0.f;
        AcceptedPrefill accepted_prefill;
    };
    static void validate_prefill_counts(const History& history, std::span<const int32_t> counts, int rows, int routes,
                                        std::span<const float> recent);
    template <class Count>
    static void set_prefill_heat(History& history, std::span<const Count> counts, int rows,
                                 std::span<const float> recent, bool seed_decode) {
        auto& scores = seed_decode ? history.heat : history.refill;
        scores.resize(counts.size());
        for (std::size_t expert = 0; expert < counts.size(); ++expert)
            scores[expert] = expert_prefill_usage(std::uint64_t(counts[expert]), std::size_t(rows));
        for (std::size_t expert = 0; expert < recent.size(); ++expert)
            scores[expert] += recent[expert];
        // Use the same replacement margin for vacant slots after either a
        // cold or warm prompt. Cold scores already reside in decode heat.
        history.refill_margin = expert_replacement_margin * expert_prefill_usage(1, rows);
        if (!seed_decode)
            return;
        history.refill.clear();
        std::fill(history.observations.begin(), history.observations.end(), 0.0f);
        history.prefill_reset = false;
    }
    static void prefill_values(std::vector<float>& values, std::span<const int32_t> ids, int rows);
    static void validate_experts(const History& history, std::span<const int32_t> ids);
    void validate_keep(std::span<const std::uint8_t> keep) const;
    std::vector<History> histories_;
    std::vector<Route> selected_;
    std::vector<std::uint64_t> recency_seen_;
    std::vector<std::int32_t> recency_;
    HeatMode mode_;
    float retention_;
    int pending_rows_ = 0;
    std::atomic<std::uint64_t> observed_{0}, windows_{0}, committed_{0}, discarded_{0}, cancels_{0}, heat_routes_{0};
};
} // namespace tyloi::engine

namespace tyloi::weights {
class PrefillRouteJournal {
  public:
    using Images = std::unordered_set<std::uint64_t>;
    struct Displacements {
        std::unordered_map<int, Images> devices;
        std::vector<std::uint8_t> bundles;
    };
    struct RefillHeat {
        std::vector<float> scores;
        float margin = 0.f;
    };
    explicit PrefillRouteJournal(std::span<const int> request_rows);
    bool empty() const noexcept { return offsets_.size() == 1; }
    void displace(int device, std::uint64_t key) noexcept;
    Displacements take_displacements() noexcept { return std::move(displacements_); }
    void inherit_displacements(PrefillRouteJournal& preceding) noexcept;
    void observe(std::size_t bundle, std::size_t experts, std::span<const std::int32_t> ids, int rows, int offset,
                 int total, std::int64_t visit = 0, std::int64_t visits = 1);
    // Read the completed prompt before commit aggregates accepted requests in place.
    RefillHeat refill_heat(std::size_t bundle, bool include_tail = true) const;
    bool commit(engine::RouteHistory& history, std::span<const std::uint8_t> accepted, bool seed_decode);
  private:
    struct Sample {
        std::vector<std::int32_t> counts;
        std::vector<float> recent;
        std::vector<int> covered;
        std::size_t width = 0, experts = 0;
        bool invalid = false;
    };
    bool complete(const Sample& sample) const noexcept;
    std::vector<int> offsets_{0};
    std::vector<Sample> samples_;
    Displacements displacements_;
};

} // namespace tyloi::weights

// Complete preload keeps a host image of every routed expert, including the
// experts mirrored in the GPU cache, so the RAM tier must fit the whole set.
// Both the server budget check and the native preload guard use this rule.
[[nodiscard]] constexpr bool moe_preload_fits_host(std::size_t expert_fields_bytes,
                                                   std::size_t host_cache_bytes) noexcept {
    return expert_fields_bytes <= host_cache_bytes;
}
