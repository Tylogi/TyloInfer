#pragma once
#include "engine/weights/moe/residency/heat.h"
#include <algorithm>
#include <cstddef>
#include <limits>
#include <stdexcept>
#include <tuple>
#include <utility>
#include <vector>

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
