#pragma once

#include "engine/backends/cuda/executor/residency/admission.h"

#include <algorithm>
#include <array>
#include <bit>
#include <chrono>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <memory>
#include <optional>
#include <ranges>
#include <span>
#include <stdexcept>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>
namespace tyloi::weights {
template <class InspectVictim>
const std::vector<MoeResidencyRanker::Pair>& RoutedAdmission::rank_swaps(std::span<Candidate> candidates,
                                                                         InspectVictim inspect_victim,
                                                                         DecisionProfile* diagnostic) {
    ranked_candidates_.clear();
    inspected_victims_.assign(candidates.size(), false);
    for (std::size_t i = 0; i < candidates.size(); ++i) {
        const auto& candidate = candidates[i];
        const auto& images = candidate.images;
        if (selected_[i] || images.empty())
            continue;
        if (std::ranges::any_of(
                images, [](const Image& image) { return !image.ready || (!image.resident && !image.source); })) {
            if (diagnostic) {
                diagnostic->not_ready_candidates +=
                    std::ranges::any_of(images, [](const Image& image) { return !image.ready; });
                diagnostic->missing_source_candidates +=
                    std::ranges::any_of(images, [](const Image& image) { return !image.resident && !image.source; });
            }
            continue;
        }
        const auto resident = std::ranges::count_if(images, &Image::resident);
        const bool hot = std::size_t(resident) == images.size();
        if (!hot && (resident || candidate.heat < weights::expert_min_admission_heat))
            continue;
        // Encoded images share paid slots across layers when their capacities fit.
        RankedCandidate entry{{0, images.size(), 0, 0, 0}, i, hot ? 1 : 0};
        ranked_candidates_.push_back(entry);
    }
    const auto earlier = [](const RankedCandidate& a, const RankedCandidate& b) {
        return std::tie(a.key, a.index) < std::tie(b.key, b.index);
    };
    if (!std::ranges::is_sorted(ranked_candidates_, earlier))
        std::ranges::sort(ranked_candidates_, earlier);
    const auto compatible = [&](const auto& incoming, const auto& outgoing) {
        const auto& source = candidates[incoming.bundle];
        auto& target = candidates[outgoing.bundle];
        if (source.bundle != target.bundle && (!source.retained || target.retained))
            return false;
        if (!role_slot_mapping(source, target)) {
            if (diagnostic)
                ++diagnostic->capacity_pair_rejections;
            return false;
        }
        // Check actual copy costs before consuming a donor. Later incoming
        // experts reuse its inspected backup state within this round.
        if (!inspected_victims_[outgoing.bundle]) {
            for (auto& image : target.images)
                inspect_victim(image);
            inspected_victims_[outgoing.bundle] = true;
        }
        const auto gain = source.heat - target.heat;
        const bool compatible = gain >= exchange_margin(source, target);
        if (diagnostic && !compatible && gain >= weights::expert_replacement_margin)
            ++diagnostic->copy_margin_pair_rejections;
        return compatible;
    };
    const auto waste = [&](const auto& incoming, const auto& outgoing) {
        const auto capacity = [&](const auto& expert) {
            std::size_t total = 0;
            for (const auto& image : candidates[expert.bundle].images)
                total += image.capacity;
            return total;
        };
        return capacity(outgoing) - capacity(incoming);
    };
    ranking_.begin();
    const RankedCandidate* previous = nullptr;
    for (const auto& entry : ranked_candidates_) {
        if (previous && previous->key != entry.key)
            ranking_.finish_group(compatible, waste);
        ranking_.add({static_cast<int>(entry.index), 0}, candidates[entry.index].heat, entry.placement);
        previous = &entry;
    }
    ranking_.finish_group(compatible, waste);
    return ranking_.finish();
}

template <class InspectVictim>
const std::vector<RoutedAdmission::Job>&
RoutedAdmission::plan(std::span<Candidate> candidates, std::size_t available, std::size_t backup_free,
                      std::size_t host_free, std::size_t packet_capacity, std::size_t group_limit, bool allow_exchange,
                      std::size_t reusable_backup, InspectVictim inspect_victim, const RefillOrder* refill,
                      DecisionProfile* diagnostic) {
    constexpr std::size_t packet_limit = std::size_t(64) << 20;
    // Live exchanges can defer a candidate to the next decode window.
    // Grow an existing packet only when a single expert cannot fit.
    const auto batch_limit = allow_exchange && packet_capacity ? std::min(packet_limit, packet_capacity) : packet_limit;
    auto& jobs = jobs_;
    jobs.clear();
    auto& selected = selected_;
    selected.assign(candidates.size(), false);
    std::size_t pageable = 0, backup_bytes = 0, recovery_bytes = 0;
    const auto accept = [&](std::size_t bytes, std::size_t backup = 0, std::size_t recovery = 0) {
        if (bytes > SIZE_MAX - pageable)
            return false;
        if (backup > backup_free - backup_bytes) {
            if (diagnostic)
                ++diagnostic->backup_limit_rejections;
            return false;
        }
        const auto backup_total = backup_bytes + backup;
        // A victim without a RAM source may need a pageable backup.
        // Its reverse copy shares the pinned packet with incoming data.
        // Price both directions before choosing a live exchange batch.
        if (backup_total > SIZE_MAX - (pageable + bytes))
            return false;
        const auto total = pageable + bytes;
        const auto growth = total - std::min(total, packet_capacity);
        const auto backup_growth = backup_total - std::min(backup_total, reusable_backup);
        if (recovery > host_free - recovery_bytes) {
            if (diagnostic)
                ++diagnostic->host_limit_rejections;
            return false;
        }
        const auto spare = host_free - (recovery + recovery_bytes);
        if (backup_growth > spare || growth > spare - backup_growth) {
            if (diagnostic)
                ++diagnostic->host_limit_rejections;
            return false;
        }
        const auto previous = pageable + backup_bytes;
        const auto staged = total + backup_total;
        const bool fits = staged == previous || previous == 0 || staged <= batch_limit;
        if (diagnostic && !fits)
            ++diagnostic->packet_limit_rejections;
        return fits;
    };
    if (!refill && available)
        order_refill_slots(candidates, order_, available);
    const auto order = available ? std::span(refill ? refill->slots : order_) : std::span<const std::size_t>{};
    for (const auto index : order) {
        if (jobs.size() == group_limit)
            break;
        const auto& candidate = candidates[index];
        if (!candidate.retained && !candidate.displaced)
            continue;
        std::size_t capacity = 0, packet = 0, recovery = 0;
        bool valid = !candidate.images.empty();
        for (const auto& image : candidate.images) {
            valid &= image.ready && (image.resident || image.source);
            if (image.resident)
                continue;
            if (image.capacity > SIZE_MAX - capacity || image.bytes > SIZE_MAX - packet ||
                image.recovery_bytes > SIZE_MAX - recovery) {
                valid = false;
                break;
            }
            capacity += image.capacity;
            if (!image.mapped)
                packet += image.bytes;
            recovery += image.recovery_bytes;
        }
        if (!valid || !capacity || capacity > available || !accept(packet, 0, recovery))
            continue;
        jobs.push_back({index, {}});
        selected[index] = true;
        available -= capacity;
        pageable += packet;
        recovery_bytes += recovery;
    }
    if (!allow_exchange) {
        if (std::ranges::any_of(jobs, [&](const Job& job) { return candidates[job.incoming].refill_slot; })) {
            if (refill)
                replace_refill_jobs(candidates, *refill);
            else
                replace_refill_jobs(candidates, refill_order(candidates));
        }
        std::stable_sort(jobs.begin(), jobs.end(), [&](const Job& a, const Job& b) {
            return std::tie(candidates[a.incoming].bundle, candidates[a.incoming].expert) <
                   std::tie(candidates[b.incoming].bundle, candidates[b.incoming].expert);
        });
        return jobs;
    }
    const auto& pairs = rank_swaps(candidates, inspect_victim, diagnostic);
    for (const auto& pair : pairs) {
        if (jobs.size() == group_limit)
            break;
        const auto incoming = std::size_t(pair.incoming.bundle), outgoing = std::size_t(pair.outgoing.bundle);
        std::size_t packet = 0, backup = 0;
        for (const auto& image : candidates[incoming].images) {
            if (!image.mapped)
                packet += image.bytes;
        }
        for (const auto& image : candidates[outgoing].images) {
            if (!image.source)
                backup += image.bytes;
        }
        // Charge packing and reverse copies in units of a normal upload.
        // A pinned source with a backed victim pays only the base margin.
        if (pair.gain < exchange_margin(candidates[incoming], candidates[outgoing]))
            continue;
        if (!accept(packet, backup))
            continue;
        jobs.push_back({incoming, outgoing});
        pageable += packet;
        backup_bytes += backup;
    }
    std::stable_sort(jobs.begin(), jobs.end(), [&](const Job& a, const Job& b) {
        return std::tie(candidates[a.incoming].bundle, candidates[a.incoming].expert) <
               std::tie(candidates[b.incoming].bundle, candidates[b.incoming].expert);
    });
    return jobs;
}

} // namespace tyloi::weights
