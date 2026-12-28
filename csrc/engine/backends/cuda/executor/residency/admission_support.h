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
template <class Measure>
std::size_t RoutedAdmission::device_headroom(std::span<const Candidate> candidates, std::size_t logical,
                                             Measure measure) {
    // The allocator reserves the missing projections together. Leave the
    // driver query out of exchanges when only an individual role fits.
    if (!logical ||
        std::ranges::none_of(candidates, [&](const auto& candidate) { return fits_new_slots(candidate, logical); }))
        return 0;
    return std::min(logical, measure());
}

template <class Entries, class ImageKey, class ImageValue>
std::span<const RoutedAdmission::ResidentRoles>
RoutedAdmission::resident_roles(const ExpertRetentionIndex& index, std::size_t revision, std::size_t count,
                                const Entries& entries, ImageKey image_key, ImageValue image_value) {
    if (resident_index_ == &index && resident_revision_ == revision && resident_roles_.size() == count)
        return resident_roles_;
    resident_roles_.assign(count, {});
    for (const auto& [key, entry] : entries) {
        const auto image = image_key(key);
        if (!image)
            continue;
        if (const auto location = index.find(*image)) {
            auto& expert = resident_roles_[location->expert];
            expert.slots[location->role] = &image_value(entry);
            ++expert.count;
        }
    }
    resident_index_ = &index;
    resident_revision_ = revision;
    return resident_roles_;
}

template <class FindSlot>
void RoutedAdmission::resident_changed(const ExpertRetentionIndex& index, std::size_t revision, std::uint64_t image,
                                       FindSlot find_slot) {
    if (!resident_index_)
        return;
    if (resident_index_ != &index || revision - resident_revision_ != 1) {
        resident_index_ = nullptr;
        return;
    }
    if (const auto at = index.find(image)) {
        auto& roles = resident_roles_[at->expert];
        auto& previous = roles.slots[at->role];
        const auto* slot = find_slot();
        roles.count += (slot != nullptr);
        roles.count -= (previous != nullptr);
        previous = slot;
    }
    resident_revision_ = revision;
}

template <class Sources> std::size_t RoutedAdmission::role_count(const Sources& sources) {
    std::size_t count = 0;
    for (auto it = sources.begin(); it != sources.end(); ++it)
        if (*it && std::find(sources.begin(), it, *it) == it)
            ++count;
    return count;
}

template <class History> bool RoutedAdmission::due(const History& history, std::size_t budget) {
    if (history.pending())
        return false;
    if (std::exchange(sampled_, false)) {
        ++windows_;
        if (warmup_remaining_)
            --warmup_remaining_;
    }
    return budget_ != budget || forced_ || windows_ >= interval_;
}

template <class History, class Groups>
bool RoutedAdmission::update(History& history, std::span<ExpertRetention> items, std::size_t budget,
                             const Groups& groups) {
    if (!due(history, budget))
        return false;
    const bool rebuild = budget_ != budget;
    const bool profile = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
    const auto started = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    history.flush();
    for (std::size_t bundle = 0; bundle < groups.size(); ++bundle) {
        const auto scores = history.heat(bundle);
        auto experts = items.subspan(groups[bundle].first, groups[bundle].count);
        if (experts.size() != scores.size())
            throw std::logic_error("inconsistent routed heat geometry");
        for (std::size_t expert = 0; expert < experts.size(); ++expert)
            experts[expert].heat = scores[expert];
    }
    const auto heat_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    select_expert_retention(items, budget, rebuild);
    const auto selected_at = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (windows_)
        history.decay(retention_.value_or(engine::expert_usage_decay(windows_)));
    if (profile) {
        const auto finished = std::chrono::steady_clock::now();
        std::fprintf(stderr,
                     "runtime_routed_heat_update items=%zu bundles=%zu windows=%llu rebuild=%d "
                     "heat_update_ms=%.3f heat_copy_ms=%.3f retention_select_ms=%.3f heat_decay_ms=%.3f\n",
                     items.size(), groups.size(), static_cast<unsigned long long>(windows_), int(rebuild),
                     std::chrono::duration<double, std::milli>(finished - started).count(),
                     std::chrono::duration<double, std::milli>(heat_at - started).count(),
                     std::chrono::duration<double, std::milli>(selected_at - heat_at).count(),
                     std::chrono::duration<double, std::milli>(finished - selected_at).count());
    }
    windows_ = 0;
    forced_ = false;
    budget_ = budget;
    return true;
}


} // namespace tyloi::weights
