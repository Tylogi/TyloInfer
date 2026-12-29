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
template <class Retain, class VictimSlot, class Publish, class Rollback>
std::size_t RoutedAdmission::exchange_prefill(std::span<Candidate> candidates, Device device,
                                              std::span<const std::int64_t> ordered_ids,
                                              std::span<const std::size_t> route_counts, std::size_t prompt_rows,
                                              Retain retain, VictimSlot victim_slot, Publish publish,
                                              Rollback rollback) {
    if (ordered_ids.empty())
        return 0;
    if (std::ranges::any_of(ordered_ids, [&](auto id) { return id < 0 || std::size_t(id) >= candidates.size(); }))
        return 0;
    const cuda::DeviceGuard guard(device.index);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(cuda::current_stream(device.index).stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
        return 0;
    const auto bundle = candidates[ordered_ids.front()].bundle;
    const auto present = [](const Candidate& candidate) {
        return !candidate.images.empty() && std::ranges::all_of(candidate.images, &Image::resident);
    };
    const auto resident_count = static_cast<std::size_t>(std::ranges::count_if(candidates, present));
    const auto quota = std::min(ordered_ids.size(), resident_count);
    if (!quota)
        return 0;
    const bool warm = has_decode_history() && prompt_rows && route_counts.size() == candidates.size();
    const auto prompt_unit = warm ? engine::expert_prefill_usage(1, prompt_rows) : 1.f;
    const auto score = [&](std::size_t index) {
        return warm ? static_cast<float>(route_counts[index]) + candidates[index].heat / prompt_unit
                    : candidates[index].heat;
    };
    std::vector<bool> protected_experts(candidates.size(), false);
    for (const auto index : ordered_ids)
        if (candidates[index].bundle != bundle)
            throw std::invalid_argument("prefill exchanges require one layer");
    std::vector<std::size_t> prompted;
    if (warm) {
        for (std::size_t i = 0; i < route_counts.size(); ++i)
            if (route_counts[i])
                prompted.push_back(i);
        const auto keep = std::min(resident_count, prompted.size());
        std::partial_sort(prompted.begin(), prompted.begin() + keep, prompted.end(), [&](auto a, auto b) {
            return route_counts[a] != route_counts[b] ? route_counts[a] > route_counts[b] : a < b;
        });
        for (const auto index : std::span(prompted).first(keep))
            protected_experts[index] = true;
    } else {
        for (const auto index : ordered_ids)
            protected_experts[index] = true;
    }
    std::vector<bool> selected(candidates.size(), false);
    std::vector<Job> jobs;
    jobs.reserve(quota);
    const auto complete = [](const Candidate& candidate) {
        return !candidate.images.empty() && std::ranges::all_of(candidate.images, [](const Image& image) {
            return image.resident && image.ready && image.source && image.bytes && image.capacity >= image.bytes;
        });
    };
    std::vector<std::size_t> donors;
    donors.reserve(candidates.size());
    for (std::size_t i = 0; i < candidates.size(); ++i)
        if (!protected_experts[i] && candidates[i].bundle == bundle && complete(candidates[i]))
            donors.push_back(i);
    if (donors.empty())
        return 0;
    const auto order = [&](auto index) { return std::pair{score(index), candidates[index].expert}; };
    std::ranges::sort(donors, [&](auto a, auto b) { return order(a) < order(b); });
    const auto compatible = [&](const Candidate& incoming, const Candidate& donor) {
        const auto mapping = role_slot_mapping(incoming, donor);
        if (!mapping)
            return false;
        const TensorStorage* backing = nullptr;
        std::array<std::uintptr_t, 3> begins{}, ends{};
        for (std::size_t role = 0; role < incoming.images.size(); ++role) {
            const auto& source = incoming.images[role];
            const auto& old = donor.images[(*mapping)[role]];
            if (source.capacity > old.capacity || source.bytes > old.capacity)
                return false;
            const auto target = victim_slot(old);
            if (!target.defined() || target.device() != device || !target.is_contiguous() ||
                target.nbytes() < old.capacity || !target.storage())
                return false;
            const auto* storage = target.storage().get();
            const auto begin = reinterpret_cast<std::uintptr_t>(target.data_ptr());
            const auto base = reinterpret_cast<std::uintptr_t>(storage->base);
            if (begin < base || begin - base > storage->bytes || old.capacity > storage->bytes - (begin - base))
                return false;
            if (backing && storage != backing)
                return false;
            if (old.capacity > UINTPTR_MAX - begin)
                return false;
            const auto end = begin + old.capacity;
            for (std::size_t other = 0; other < role; ++other)
                if (begin < ends[other] && begins[other] < end)
                    return false;
            backing = storage;
            begins[role] = begin;
            ends[role] = end;
        }
        return true;
    };
    std::vector<std::int64_t> ranked;
    auto incoming_ids = ordered_ids.first(quota);
    if (warm) {
        ranked.assign(ordered_ids.begin(), ordered_ids.end());
        std::ranges::stable_sort(ranked, [&](auto a, auto b) { return score(a) > score(b); });
        incoming_ids = ranked;
    }
    for (const auto id : incoming_ids) {
        if (jobs.size() == quota)
            break;
        const auto index = static_cast<std::size_t>(id);
        if (selected[index])
            continue;
        selected[index] = true;
        const auto& incoming = candidates[index];
        if (incoming.images.empty() || !std::ranges::all_of(incoming.images, [](const Image& image) {
                return !image.resident && image.ready && image.source && image.mapped && image.bytes &&
                       image.capacity && image.bytes <= image.capacity;
            }))
            continue;
        std::optional<std::size_t> victim;
        for (const auto donor : donors) {
            const auto& candidate = candidates[donor];
            if (selected[donor])
                continue;
            if (warm && score(index) < score(donor) + engine::expert_replacement_margin)
                break;
            if (compatible(incoming, candidate)) {
                victim = donor;
                break;
            }
        }
        if (!victim)
            continue;
        selected[*victim] = true;
        jobs.push_back({index, *victim});
    }
    if (jobs.empty())
        return 0;
    const auto bytes = admit(
        candidates, device, 0, 0, 0, 0, retain, victim_slot, [](const Image&) { return Backup{}; }, publish, rollback,
        jobs.size(), true, 0, 0, [](std::size_t, const auto&) { return std::array<std::size_t, 3>{}; }, [](Image&) {},
        nullptr, nullptr, jobs);
    if (bytes && cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
        std::fprintf(stderr, "runtime_routed_prefill_swap layer=%zu bytes=%zu\n", bundle, bytes);
    return bytes;
}

template <class Space, class Retain, class VictimSlot, class AllocateBackup, class Publish, class Rollback,
          class Consume>
std::size_t RoutedAdmission::restore(std::vector<Candidate>& candidates, Device device, Space space, Retain retain,
                                     VictimSlot victim_slot, AllocateBackup allocate_backup, Publish publish,
                                     Rollback rollback, Consume consume) {
    std::size_t total = 0;
    std::size_t replaced_count = 0;
    std::vector<std::size_t> replaced;
    // Copy packets change eligibility and capacity. Their route scores
    // stay fixed until this prefill boundary has been fully restored.
    const auto order = refill_order(candidates);
    if (order.slots.empty())
        return 0;
    std::unordered_map<std::uint64_t, Image*> images;
    for (auto& candidate : candidates)
        for (auto& image : candidate.images)
            images.emplace(image.key, &image);
    for (;;) {
        const auto [logical, physical, backup, host, reusable] = space();
        if (!logical || !physical)
            break;
        const auto bytes = admit(
            candidates, device, logical, physical, backup, host, retain, victim_slot, allocate_backup,
            [&](const auto& changes) {
                publish(changes);
                for (const auto& change : changes)
                    images.at(change.incoming)->resident = true;
            },
            rollback, SIZE_MAX, false, reusable, backup,
            [](std::size_t, const auto&) { return std::array<std::size_t, 3>{}; }, [](Image&) {}, &replaced, &order);
        if (!bytes)
            break;
        for (const auto index : replaced) {
            auto& prior = candidates[index];
            std::array<std::uint64_t, 3> keys{};
            std::size_t count = 0;
            for (const auto& image : prior.images)
                keys[count++] = image.key;
            consume(std::span{keys}.first(count));
            prior.displaced = prior.retained = prior.refill_slot = false;
            prior.refill_margin = 0;
        }
        replaced_count += replaced.size();
        replaced.clear();
        if (bytes > SIZE_MAX - total)
            throw std::overflow_error("restored expert bytes overflow");
        total += bytes;
    }
    if (cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false)) {
        const auto eligible = std::ranges::count_if(candidates, &Candidate::refill_slot);
        if (total)
            std::fprintf(stderr, "runtime_routed_prefill_refill eligible_slots=%zu replacements=%zu bytes=%zu\n",
                         static_cast<std::size_t>(eligible) + replaced_count, replaced_count, total);
    }
    return total;
}

template <class Retain, class VictimSlot, class AllocateBackup, class Publish, class Rollback, class ReserveBackup,
          class InspectVictim>
std::size_t
RoutedAdmission::exchange_prompt_residents(std::span<Candidate> candidates, Device device, std::size_t backup_free,
                                           std::size_t host_free, std::size_t reusable_backup,
                                           std::size_t host_capacity, Retain retain, VictimSlot victim_slot,
                                           AllocateBackup allocate_backup, Publish publish, Rollback rollback,
                                           ReserveBackup reserve_backup, InspectVictim inspect_victim) {
    // Prompt scores can exchange paid slots after restoring displaced
    // experts. Only the regular refill pass can allocate new device slots.
    return admit(candidates, device, 0, 0, backup_free, host_free, retain, victim_slot, allocate_backup, publish,
                 rollback, engine::expert_replacements_per_window, true, reusable_backup, host_capacity, reserve_backup,
                 inspect_victim);
}


} // namespace tyloi::weights
