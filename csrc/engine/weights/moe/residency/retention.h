#pragma once

#include "engine/weights/moe/residency/heat.h"

#include <algorithm>
#include <cassert>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <tuple>
#include <vector>

namespace tyloi::weights {

// A prefill miss can fill space already available to experts. Any eviction
// needed for prefill is decided by the shared workspace budget beforehand.
class PrefillExpertResidency {
  public:
    explicit PrefillExpertResidency(bool enabled = true) noexcept : previous_(active_) { active_ = enabled; }
    ~PrefillExpertResidency() { active_ = previous_; }
    PrefillExpertResidency(const PrefillExpertResidency&) = delete;
    PrefillExpertResidency& operator=(const PrefillExpertResidency&) = delete;

    static bool active() noexcept { return active_; }

  private:
    bool previous_;
    inline static thread_local bool active_ = false;
};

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

    std::optional<ImageLocation> find(std::uint64_t image) const noexcept {
        const auto source = image >> 32;
        if (source >= ranges_.size())
            return std::nullopt;
        const auto& range = ranges_[source];
        const auto expert = std::uint32_t(image);
        return expert < range.count ? std::optional{ImageLocation{range.first + expert, range.role}} : std::nullopt;
    }

    bool contains(std::uint64_t image, std::span<const ExpertRetention> experts) const noexcept {
        const auto index = find(image);
        return index && experts[index->expert].retained;
    }

  private:
    struct Range {
        std::size_t first = 0, count = 0, role = 0;
    };
    std::vector<Range> ranges_;
};

// Items belong to one budget and have finite heat. Only retained flags change.
inline void select_expert_retention(std::span<ExpertRetention> items, std::size_t budget, bool rebuild) {
    const auto hotter = [](const ExpertRetention* a, const ExpertRetention* b) {
        return a->heat != b->heat ? a->heat > b->heat : std::tie(a->key, a->device) < std::tie(b->key, b->device);
    };
    std::size_t used = 0, candidate_count = 0, victim_count = 0, minimum_bytes = SIZE_MAX;
    const ExpertRetention* hottest = nullptr;
    const ExpertRetention* coldest = nullptr;
    for (auto& item : items) {
        // A route may be observed while every role is fixed outside VRAM.
        if (!item.bytes) {
            item.retained = false;
            continue;
        }
        if (item.retained) {
            if (item.bytes > budget - used)
                rebuild = true;
            else
                used += item.bytes;
            ++victim_count;
            if (!coldest || item.heat < coldest->heat)
                coldest = &item;
        } else if (item.heat >= engine::expert_min_admission_heat) {
            ++candidate_count;
            minimum_bytes = std::min(minimum_bytes, item.bytes);
            if (!hottest || item.heat > hottest->heat)
                hottest = &item;
        }
    }

    // A stable placement needs no sorted candidate or victim storage. With
    // nonnegative heat, every larger eviction costs at least the coldest one.
    if (!rebuild &&
        (!hottest ||
         (budget - used < minimum_bytes &&
          (!coldest || (coldest->heat >= 0 && hottest->heat < coldest->heat + engine::expert_replacement_margin)))))
        return;

    std::vector<ExpertRetention*> candidates, victims;
    if (rebuild) {
        candidates.reserve(items.size());
        for (auto& item : items) {
            if (item.bytes && item.heat >= engine::expert_replacement_margin)
                candidates.push_back(&item);
            else
                item.retained = false;
        }
        std::stable_sort(candidates.begin(), candidates.end(), hotter);
        used = 0;
        for (auto* item : candidates) {
            item->retained = item->bytes <= budget - used;
            if (item->retained)
                used += item->bytes;
        }
        return;
    }

    candidates.reserve(candidate_count);
    victims.reserve(victim_count);
    for (auto& item : items) {
        if (!item.bytes)
            continue;
        if (item.retained)
            victims.push_back(&item);
        else if (item.heat >= engine::expert_min_admission_heat)
            candidates.push_back(&item);
    }

    // Extract candidates only as needed. Index order preserves stable ties.
    const auto cooler = [&](const auto* a, const auto* b) {
        if (hotter(a, b))
            return false;
        if (hotter(b, a))
            return true;
        return a > b;
    };
    std::make_heap(candidates.begin(), candidates.end(), cooler);
    const auto warmer = [&](const auto* a, const auto* b) {
        if (hotter(a, b))
            return true;
        if (hotter(b, a))
            return false;
        return a > b;
    };
    std::make_heap(victims.begin(), victims.end(), warmer);
    // Only rank victims needed to free room for the current candidates. Keep
    // the visited prefix so a rejected candidate leaves the same next victim.
    std::vector<ExpertRetention*> ordered;
    std::size_t first = 0, admitted = 0;
    while (!candidates.empty() && admitted < engine::expert_replacements_per_window) {
        const auto* coldest = first < ordered.size() ? ordered[first] : victims.empty() ? nullptr : victims.front();
        // If every remaining candidate needs a victim and cannot pay even
        // the coldest nonnegative heat, later candidates cannot be admitted.
        if (budget - used < minimum_bytes &&
            (!coldest ||
             (coldest->heat >= 0 && candidates.front()->heat < coldest->heat + engine::expert_replacement_margin)))
            break;
        std::pop_heap(candidates.begin(), candidates.end(), cooler);
        auto* candidate = candidates.back();
        candidates.pop_back();
        std::size_t available = budget - used, end = first;
        float heat = 0;
        while (available < candidate->bytes) {
            if (end == ordered.size()) {
                if (victims.empty())
                    break;
                std::pop_heap(victims.begin(), victims.end(), warmer);
                ordered.push_back(victims.back());
                victims.pop_back();
            }
            const auto* victim = ordered[end++];
            heat += victim->heat;
            available += victim->bytes;
        }
        if (available < candidate->bytes || candidate->heat < heat + engine::expert_replacement_margin)
            continue;
        while (first < end) {
            ordered[first]->retained = false;
            used -= ordered[first++]->bytes;
        }
        candidate->retained = true;
        used += candidate->bytes;
        assert(used <= budget);
        ++admitted;
    }
}

} // namespace tyloi::weights
