#pragma once

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/executor/residency/bank.h"

namespace tyloi::cuda {

struct RoutedGraphRequirements {
    std::vector<std::pair<Device, std::size_t>> tables;
    std::vector<std::pair<Device, std::size_t>> pinned_growth;
    std::size_t peak_images = 0;

    void add(Device device, std::size_t bytes, std::size_t count = 1) {
        add_graph_growth(tables, device, bytes, count);
    }
    void add_pinned(Device device, std::size_t bytes, std::size_t count = 1) {
        add_graph_pinned_growth(&pinned_growth, device, bytes, count);
        add(Device{kCPU}, bytes, count);
    }
};

inline std::size_t routed_copy_descriptors(bool direct, std::size_t routes, std::size_t projections) {
    return direct ? std::max(std::size_t{2}, routes * projections) : 2;
}

inline std::array<std::int64_t, 4> routed_graph_upload_offsets(std::span<const weights::RoutedExpertBank* const> banks,
                                                               std::int64_t slots) {
    if (banks.size() < 2 || banks.size() > 3 || slots <= 0)
        throw std::invalid_argument("invalid routed graph image geometry");
    std::array<std::int64_t, 4> offsets{};
    for (std::size_t role = 0; role < banks.size(); ++role) {
        if (!banks[role] || banks[role]->experts <= 0)
            throw std::invalid_argument("missing routed graph image bank");
        const auto& bank = *banks[role];
        offsets[role + 1] = offsets[role];
        if (bank.resident_addresses.defined())
            continue;
        const auto count = std::min(slots, bank.experts);
        const auto stride = weights::routed_upload_stride(bank.peak_bytes());
        if (stride > std::size_t(INT64_MAX - offsets[role]) / count)
            throw std::overflow_error("routed graph image storage overflows");
        offsets[role + 1] += count * stride;
    }
    return offsets;
}

// Operator adapters add only their activation and descriptor storage. The
// mailbox, transfers, residency snapshot and image workspace share this plan.
inline void routed_stage_requirements(Device device, std::span<const weights::RoutedExpertBank* const> banks,
                                      std::int64_t slots, std::size_t route_bytes, std::size_t tiles, bool allow_fixed,
                                      std::size_t resident_view_bytes, bool raw_resident_views,
                                      RoutedGraphRequirements& result, bool consumes_stream_addresses = true) {
    if (!options::routed_resident_overlap()) {
        resident_view_bytes = 0;
        raw_resident_views = false;
    }
    if (allow_fixed && std::ranges::all_of(banks, [](auto* bank) { return bank->resident_addresses.defined(); }))
        return;
    const auto offsets = routed_graph_upload_offsets(banks, slots);
    result.peak_images = std::max(result.peak_images, std::size_t(offsets[banks.size()]));
    const auto host = Device(kCPU);
    const auto add = [&](Device target, std::size_t bytes) { result.add(target, bytes, tiles); };
    const bool shared =
        banks[0]->cache && std::ranges::all_of(banks, [&](auto* bank) { return bank->cache == banks[0]->cache; });
    const bool masked_fixed = resident_view_bytes && raw_resident_views && shared;
    for (const auto* bank : banks)
        if (!bank->resident_addresses.defined() || masked_fixed) {
            const auto bytes = std::size_t(bank->experts) * sizeof(std::uint64_t);
            if (consumes_stream_addresses)
                add(device, bytes);
            if (consumes_stream_addresses)
                result.add_pinned(device, bytes, tiles);
            else
                add(host, bytes);
        }
    result.add_pinned(device, std::size_t(slots) * route_bytes, tiles);
    const auto descriptors = routed_copy_descriptors(options::moe_direct_ram(), slots, banks.size() - 1);
    const auto packet = moe_copy_packet_bytes(descriptors);
    result.add_pinned(device, 2 * packet, tiles);
    add(device, moe_staged_copy_plan_bytes(descriptors));
    if (resident_view_bytes && shared) {
        const auto experts = std::size_t(banks[0]->experts);
        const auto readiness = (experts * (resident_view_bytes + 1) + 7) & ~std::size_t{7};
        result.add_pinned(device, readiness + (experts + std::size_t(raw_resident_views)) * sizeof(std::uint64_t),
                          tiles);
        // Raw snapshots always hold three tables; a two-role layer duplicates Down.
        if (raw_resident_views)
            add(device, 4 * experts * sizeof(std::uint64_t));
    }
    std::vector<std::pair<Device, std::size_t>> pinned;
    for (const auto& [target, bytes] : DecodeWindow::fixed_growth(device, false, false, 2, &pinned))
        add(target, bytes);
    for (const auto& [target, bytes] : pinned)
        add_graph_pinned_growth(&result.pinned_growth, target, bytes, tiles);
}

} // namespace tyloi::cuda
