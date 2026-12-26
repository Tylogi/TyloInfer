#pragma once

#include "engine/weights/moe/residency/routes.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <new>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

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
    explicit PrefillRouteJournal(std::span<const int> request_rows) {
        for (const auto rows : request_rows) {
            if (rows <= 0 || rows > std::numeric_limits<int>::max() - offsets_.back())
                throw std::invalid_argument("invalid prefill route row count");
            offsets_.push_back(offsets_.back() + rows);
        }
    }

    bool empty() const noexcept { return offsets_.size() == 1; }

    void displace(int device, std::uint64_t key) noexcept {
        if (empty())
            return;
        try {
            displacements_.devices[device].insert(key);
        } catch (const std::bad_alloc&) { /* Ordinary displacement tracking still applies. */
        }
    }
    Displacements take_displacements() noexcept { return std::move(displacements_); }
    void inherit_displacements(PrefillRouteJournal& preceding) noexcept {
        if (empty())
            return;
        try {
            auto displaced = preceding.take_displacements();
            for (auto& [device, images] : displaced.devices)
                displacements_.devices[device].merge(images);
        } catch (const std::bad_alloc&) { /* Ordinary displacement tracking still applies. */
        }
    }

    void observe(std::size_t bundle, std::size_t experts, std::span<const std::int32_t> ids, int rows, int offset,
                 int total, std::int64_t visit = 0, std::int64_t visits = 1) {
        if (empty())
            return;
        if (samples_.size() <= bundle)
            samples_.resize(bundle + 1);
        auto& sample = samples_[bundle];
        if (sample.invalid)
            return;
        const auto expected = offsets_.back();
        const auto width = rows > 0 ? ids.size() / std::size_t(rows) : 0;
        constexpr auto max_count = std::numeric_limits<std::int32_t>::max();
        if (!experts || total != expected || !width || ids.size() % std::size_t(rows) || visit < 0 || visit >= visits ||
            std::uint64_t(visits) > std::uint64_t(max_count / expected) / width ||
            (sample.width &&
             (width != sample.width || std::size_t(visits) != sample.covered.size() || experts != sample.experts))) {
            sample.invalid = true;
            return;
        }
        if (!sample.width) {
            sample.width = width;
            sample.experts = experts;
            sample.covered.resize(std::size_t(visits));
        }
        auto& covered = sample.covered[std::size_t(visit)];
        if (offset != covered || rows > expected - covered) {
            sample.invalid = true;
            return;
        }
        if (sample.counts.empty()) {
            if (experts > sample.counts.max_size() / (offsets_.size() - 1))
                throw std::overflow_error("prefill route count storage overflows");
            sample.counts.resize((offsets_.size() - 1) * experts);
            sample.recent.resize(sample.counts.size());
        }
        static const auto tail = [] {
            std::vector<float> weights;
            const auto decay = engine::expert_usage_decay(1);
            for (float weight = 1.f; weight >= .01f; weight *= decay)
                weights.push_back(weight);
            return weights;
        }();
        const auto end = offset + rows;
        auto request = std::size_t(std::upper_bound(offsets_.begin(), offsets_.end(), offset) - offsets_.begin() - 1);
        for (auto row = offset; row < end; ++request) {
            const auto request_end = offsets_[request + 1];
            const auto next = std::min(end, request_end);
            for (const auto id : ids.subspan(std::size_t(row - offset) * width, std::size_t(next - row) * width)) {
                if (id < 0 || std::size_t(id) >= experts)
                    throw std::out_of_range("invalid prefill route expert ID");
                ++sample.counts[request * experts + std::size_t(id)];
            }
            for (auto recent = std::max(row, request_end - static_cast<int>(tail.size())); recent < next; ++recent) {
                const auto weight = tail[std::size_t(request_end - 1 - recent)];
                for (const auto id : ids.subspan(std::size_t(recent - offset) * width, width))
                    sample.recent[request * experts + std::size_t(id)] += weight;
            }
            row = next;
        }
        covered = end;
    }

    // Read the completed prompt before commit aggregates accepted requests in place.
    RefillHeat refill_heat(std::size_t bundle, bool include_tail = true) const {
        if (bundle >= samples_.size() || !complete(samples_[bundle]))
            return {};
        const auto& sample = samples_[bundle];
        const auto rows = std::size_t(offsets_.back());
        RefillHeat heat{std::vector<float>(sample.experts),
                        engine::expert_replacement_margin * engine::expert_prefill_usage(1, rows)};
        for (std::size_t expert = 0; expert < sample.experts; ++expert) {
            std::uint64_t count = 0;
            float recent = 0.f;
            for (std::size_t index = expert; index < sample.counts.size(); index += sample.experts) {
                count += sample.counts[index];
                if (include_tail)
                    recent += sample.recent[index];
            }
            heat.scores[expert] = engine::expert_prefill_usage(count, rows) + recent;
        }
        return heat;
    }

    bool commit(engine::RouteHistory& history, std::span<const std::uint8_t> accepted, bool seed_decode) {
        if (empty())
            return false;
        if (accepted.size() != offsets_.size() - 1)
            throw std::invalid_argument("prefill acceptance count differs from its requests");
        int rows = 0;
        for (std::size_t i = 0; i < accepted.size(); ++i)
            if (accepted[i])
                rows += offsets_[i + 1] - offsets_[i];
        if (!rows)
            return false;
        const auto first =
            std::size_t(std::find_if(accepted.begin(), accepted.end(), [](std::uint8_t keep) { return keep != 0; }) -
                        accepted.begin());
        if (!displacements_.devices.empty())
            displacements_.bundles.resize(samples_.size());
        bool published = false;
        for (std::size_t bundle = 0; bundle < samples_.size(); ++bundle) {
            auto& sample = samples_[bundle];
            if (!complete(sample))
                continue;
            const auto total = std::span(sample.counts).subspan(first * sample.experts, sample.experts);
            auto recent = std::span(sample.recent).subspan(first * sample.experts, sample.experts);
            for (std::size_t request = first + 1; request < accepted.size(); ++request) {
                if (!accepted[request])
                    continue;
                const auto* selected = sample.counts.data() + request * sample.experts;
                for (std::size_t expert = 0; expert < sample.experts; ++expert)
                    total[expert] += selected[expert];
                const auto* selected_tail = sample.recent.data() + request * sample.experts;
                for (std::size_t expert = 0; expert < sample.experts; ++expert)
                    recent[expert] += selected_tail[expert];
            }
            history.accept_prefill_counts(bundle, total, rows, static_cast<int>(sample.width * sample.covered.size()),
                                          recent, seed_decode);
            if (!displacements_.bundles.empty())
                displacements_.bundles[bundle] = true;
            published = true;
        }
        return published;
    }

  private:
    struct Sample {
        std::vector<std::int32_t> counts;
        std::vector<float> recent;
        std::vector<int> covered;
        std::size_t width = 0, experts = 0;
        bool invalid = false;
    };
    bool complete(const Sample& sample) const noexcept {
        return !sample.invalid && !sample.covered.empty() &&
               std::all_of(sample.covered.begin(), sample.covered.end(),
                           [this](int covered) { return covered == offsets_.back(); });
    }

    std::vector<int> offsets_{0};
    std::vector<Sample> samples_;
    Displacements displacements_;
};

} // namespace tyloi::weights
