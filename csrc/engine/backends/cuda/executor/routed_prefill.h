#pragma once

#include "engine/generation/prefill/budget.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/prepare/prefill_uploads.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/backends/cuda/executor/residency/routed_groups.h"

#include <numeric>

namespace tyloi::cuda {

inline std::vector<std::size_t> routed_prefill_order(std::span<const weights::ExpertRows::Group> groups) {
    std::vector<std::size_t> order(groups.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return groups[a].count > groups[b].count; });
    return order;
}

inline std::span<const std::size_t> routed_prefill_tile(std::span<const weights::ExpertRows::Group> groups,
                                                        std::span<const std::size_t> order, std::size_t capacity) {
    if (order.empty())
        return {};
    const auto tokens = groups[order.front()].count;
    auto end = std::min(order.size(), capacity);
    for (std::size_t i = 1; i < end; ++i)
        if (groups[order[i]].count < tokens / 2 + tokens % 2) {
            end = i;
            break;
        }
    return order.first(end);
}

struct RoutedPrefillWave {
    std::size_t first;
    std::span<const std::size_t> indices;
    std::span<const std::int64_t> experts;
};

struct RoutedPrefillStats {
    std::size_t waves = 0, buffers = 0, capacity = 0;
};

// The operator supplies arithmetic scratch costs and consumes prepared byte
// images. Residency admission, upload waves and stream lifetimes are shared.
template <class Scratch, class PrepareWave, class GateUp, class Down>
bool run_routed_prefill(weights::RoutedBanks banks, const weights::ExpertRows& rows, std::span<const std::size_t> order,
                        tensor::TensorOptions options, std::span<const std::size_t> tile_ends, Scratch scratch,
                        PrepareWave prepare_wave, GateUp gate_up, Down down, RoutedPrefillStats& stats) {
    if (banks.empty() || banks.size() > 3 || !banks.front() || order.empty())
        return false;
    const auto cache = banks.front()->cache;
    if (!cache || std::any_of(banks.begin(), banks.end(), [&](auto* bank) {
            return !bank || bank->cache != cache || bank->target != options.target_device() ||
                   bank->experts != rows.experts;
        }))
        return false;
    const auto device = banks.front()->target.index;
    const DeviceGuard device_guard(device);
    const auto context = default_context(device);
    const auto compute = current_stream(device);
    weights::PrefillExpertUploads transfers(compute);
    const auto last = banks.size() - 1;
    auto strides = weights::routed_upload_strides(banks);
    std::size_t encoded = 0, largest_image = 0;
    for (std::size_t role = 0; role < banks.size(); ++role) {
        largest_image = std::max(largest_image, banks[role]->peak_bytes());
        if (banks[role]->resident.defined())
            strides[role] = 0;
        else
            encoded = engine::prefill_budget_add(encoded, banks[role]->peak_bytes());
    }
    const auto image_bytes = weights::routed_upload_row_bytes(strides);
    std::vector<std::int64_t> ids;
    std::vector<std::size_t> route_counts(rows.experts);
    ids.reserve(order.size());
    for (auto index : order) {
        const auto& group = rows.groups[index];
        ids.push_back(group.expert);
        route_counts[group.expert] = group.count;
    }
    auto admission = cache->refine_startup_prefill(banks, ids, route_counts, rows.tokens);
    if (!tile_ends.empty() && admission) {
        const auto end = std::upper_bound(tile_ends.begin(), tile_ends.end(), admission);
        admission = end == tile_ends.begin() ? 0 : *std::prev(end);
    }
    bool checked_arena = false;
    for (std::size_t begin = 0; begin < order.size();) {
        const auto tokens = rows.groups[order[begin]].count;
        const auto per_expert = engine::prefill_budget_add(encoded, scratch(tokens));
        const auto ordinary = stats.buffers ? 0
                                            : engine::prefill_budget_add(context->available_memory(),
                                                                         context->reusable_workspace_bytes());
        const auto capacity_for = [&](std::size_t available) {
            return std::min(per_expert ? available / 2 / per_expert : order.size() - begin,
                            weights::routed_prefill_group_capacity(order.size() - begin, largest_image, available));
        };
        auto capacity = stats.buffers ? std::min(stats.capacity, order.size() - begin)
                                      : capacity_for(encoded ? ordinary : transfers.scratch_capacity(ordinary));
        if (begin < admission)
            capacity = std::min(capacity, admission - begin);
        if (!checked_arena && begin >= admission && encoded) {
            const auto budget = cache->budget();
            const auto room = budget - std::min(budget, cache->resident_bytes());
            const auto remaining = order.size() - begin;
            if (context->workspace_loan_active() || room / encoded < remaining) {
                checked_arena = true;
                const auto reserved = transfers.reserve_waves(
                    remaining, capacity_for(transfers.scratch_capacity(ordinary)), image_bytes, ordinary / 2, options);
                if (reserved.buffers) {
                    stats.buffers = reserved.buffers;
                    stats.capacity = capacity = reserved.experts;
                }
            }
        }
        if (!capacity)
            return false;
        const auto slot = stats.buffers ? stats.waves % stats.buffers : 0;
        const auto& arena = transfers.begin(slot);
        const auto boundary = std::upper_bound(tile_ends.begin(), tile_ends.end(), begin);
        if (boundary != tile_ends.end() && *boundary <= begin + capacity) {
            const auto end = std::upper_bound(boundary, tile_ends.end(), begin + capacity);
            capacity = *std::prev(end) - begin;
        }
        const auto indices = order.subspan(begin, capacity);
        ids.clear();
        for (auto index : indices)
            ids.push_back(rows.groups[index].expert);
        const RoutedPrefillWave wave{begin, indices, ids};
        prepare_wave(wave);
        const auto staged_down = arena.defined() ? banks[last]->cache->stage_prefill(*banks[last], ids)
                                                 : weights::RoutedExpertCache::StagedPrefill{};
        const auto prepare = [&](std::size_t role) {
            const auto& bank = *banks[role];
            // Admission can include a cold image. Ordinary preparation creates
            // an upload stream on a miss and preserves pending copy events.
            if (!arena.defined() && (!encoded || admission == order.size()))
                return bank.cache->prepare(bank, ids);
            tensor::DenseTensor slice;
            if (arena.defined() && strides[role]) {
                const auto offset = std::accumulate(strides.begin(), strides.begin() + role, std::size_t{});
                slice = arena.narrow(0, offset * stats.capacity, strides[role] * stats.capacity);
            }
            const auto& transfer = transfers.stream();
            return role == last && staged_down.packet && slice.defined()
                       ? bank.cache->prepare_on_stream(bank, ids, slice, transfer, staged_down.packet.get(),
                                                       staged_down.packed)
                       : bank.cache->prepare_on_stream(bank, ids, slice, transfer);
        };
        std::array<weights::RoutedImages, 3> images;
        try {
            for (std::size_t role = 0; role < last; ++role)
                images[role] = prepare(role);
            for (std::size_t role = 0; role < last; ++role)
                images[role].wait();
            gate_up(wave, std::span{images}.first(last));
            for (std::size_t role = 0; role < last; ++role) {
                images[role].retire();
                images[role].clear();
            }
            transfers.submit_compute();
            images[last] = prepare(last);
            images[last].wait();
            down(wave, images[last]);
            images[last].retire();
        } catch (...) {
            for (auto& image : images)
                image.retire();
            throw;
        }
        if (arena.defined())
            transfers.finish(slot);
        begin += indices.size();
        if (begin < order.size())
            transfers.submit_compute();
        ++stats.waves;
    }
    return true;
}

} // namespace tyloi::cuda
