#pragma once

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/cache/routed_images.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/moe/routed_groups.h"
#include "engine/weights/moe/residency/startup_profile.h"

#include <array>
#include <atomic>
#include <cstring>
#include <iostream>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::cuda::test {
namespace routed_transfer_phase_detail {

inline void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

struct Environment {
    std::array<const char*, 2> names{"TYLOINFER_MOE_DIRECT_RAM", "TYLOINFER_MOE_NATIVE_DMA_BATCH"};
    std::array<std::optional<std::string>, 2> values;
    Environment() {
        for (std::size_t i = 0; i < names.size(); ++i)
            values[i] = env_value(names[i]);
    }
    ~Environment() {
        for (std::size_t i = 0; i < names.size(); ++i)
            if (values[i])
                env_set(names[i], values[i]->c_str());
            else
                env_clear(names[i]);
    }
};

inline std::byte value(int role, std::int64_t expert, std::size_t offset) {
    return std::byte((role * 31 + expert * 13 + offset * 7) & 255);
}

struct ReaderState {
    std::array<std::atomic<std::size_t>, 3> reads{};
    std::atomic<bool> gate_ready{false}, fail_down{false};
};

inline std::shared_ptr<weights::RoutedExpertBank> bank(const std::shared_ptr<weights::RoutedExpertCache>& cache,
                                                       Device device, const std::shared_ptr<ReaderState>& state,
                                                       int role, int roles) {
    auto image = std::make_shared<weights::RoutedExpertBank>();
    image->cache = cache;
    image->target = device;
    image->experts = 7;
    image->name = "phase." + std::to_string(role);
    image->image_offsets = {0};
    for (const auto bytes : {17, 31, 257, 511, 64, 1023, 129})
        image->image_offsets.push_back(image->image_offsets.back() + (role == roles - 1 ? 5 * bytes + 3 : bytes));
    const auto offsets = image->image_offsets;
    image->source_id = cache->register_source(
        image,
        [state, offsets, role, roles](std::uint64_t offset, std::byte* target, std::size_t bytes) {
            if (role == roles - 1) {
                require(state->gate_ready.load(), "Down read began before Gate/Up was published and consumable");
                if (state->fail_down.exchange(false))
                    throw std::runtime_error("injected phased Down read failure");
            }
            const auto found = std::lower_bound(offsets.begin(), offsets.end(), offset);
            require(found != offsets.end() - 1 && found != offsets.end() && *found == offset &&
                        std::size_t(found[1] - *found) == bytes,
                    "phased source read crossed an expert boundary");
            const auto expert = std::int64_t(found - offsets.begin());
            for (std::size_t i = 0; i < bytes; ++i)
                target[i] = value(role, expert, i);
            ++state->reads[role];
        },
        {});
    return image;
}

inline void check_image(const DenseTensor& image, int role, std::int64_t expert) {
    const auto host = image.cpu();
    for (std::size_t i = 0; i < host.nbytes(); ++i)
        require(host.data_ptr<std::byte>()[i] == value(role, expert, i),
                "phased expert transfer changed its bytes or router identity");
}

inline void phases(Executor& executor, int roles, bool pinned, int native, bool cached_down = false) {
    const Device device(kCUDA, mfq_current_cuda_device());
    env_set("TYLOINFER_MOE_DIRECT_RAM", pinned ? "1" : "0");
    env_set("TYLOINFER_MOE_NATIVE_DMA_BATCH", native ? "2" : "0");
    auto cache = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
    auto state = std::make_shared<ReaderState>();
    std::vector<std::shared_ptr<weights::RoutedExpertBank>> owners(roles);
    std::vector<const weights::RoutedExpertBank*> banks(roles);
    if (cached_down) {
        // Startup keeps pageable mirrors of GPU placements. Keep the old
        // Down mirror and let Gate/Up subsequently open the pinned arena.
        const auto down = roles - 1;
        owners[down] = bank(cache, device, state, down, roles);
        state->gate_ready = true;
        std::size_t capacity = 0;
        for (std::int64_t expert = 0; expert < owners[down]->experts; ++expert)
            capacity += weights::routed_upload_stride(owners[down]->bytes(expert));
        cache->resize(capacity);
        cache->prime_sources(device, 0, {});
        executor.drain();
        require(cache->resident_bytes() == capacity, "phased pin fixture did not seed the full Down bank");
        cache->resize(0);
    }
    for (int role = 0; role < roles; ++role) {
        if (!owners[role])
            owners[role] = bank(cache, device, state, role, roles);
        banks[role] = owners[role].get();
    }
    const std::array<std::int64_t, 3> ids{6, 1, 4};
    if (pinned) {
        // Open the shared pinned host tier through ordinary eager preparation.
        for (int role = 0; role < roles - 1; ++role) {
            auto warm = cache->prepare(*banks[role], ids, nullptr, false);
            warm.wait_for_uploads();
            warm.retire();
        }
        executor.drain();
    }
    constexpr std::size_t guard = 256;
    std::array<std::size_t, 3> offsets{}, capacities{};
    std::size_t total = 0;
    for (int role = 0; role < roles; ++role) {
        offsets[role] = total + guard;
        for (const auto expert : ids)
            capacities[role] += weights::routed_upload_stride(banks[role]->bytes(expert));
        total += capacities[role] + 2 * guard;
    }
    weights::RoutedUploadPacket packet;
    packet.reserve(total, TensorOptions{}.device(device));
    std::array<std::array<std::uint64_t, 7>, 3> addresses{};
    std::array<std::vector<HostCopy>, 3> packing;
    std::array<std::optional<weights::RoutedUpload>, 3> upload;
    std::array<const weights::RoutedUpload*, 3> uploads{};
    for (int role = 0; role < roles; ++role) {
        upload[role].emplace(
            weights::RoutedUpload{{packet.host.data_ptr<std::byte>() + offsets[role], capacities[role]},
                                  {packet.device.data_ptr<std::byte>() + offsets[role], capacities[role]},
                                  addresses[role],
                                  packet.mapped_host() + offsets[role],
                                  packing[role],
                                  nullptr,
                                  0,
                                  packet.device.narrow(0, offsets[role], capacities[role])});
        uploads[role] = &*upload[role];
    }
    const auto transfer = stream_from_pool(false, device.index);
    std::array<weights::RoutedImages, 3> prepared;
    int gate_phases = 0, down_phases = 0;
    bool saw_pinned = false;
    const auto down_pageable = [&](std::int64_t expert) {
        std::size_t bytes = 0;
        const auto owners = cache->retain_ram_expert(banks, expert, bytes);
        require(std::all_of(owners.begin(), owners.end(), [](const auto& owner) { return bool(owner); }),
                "phased pin fixture lost a RAM source");
        return bytes;
    };
    if (cached_down)
        for (const auto expert : ids)
            require(down_pageable(expert) == banks.back()->bytes(expert),
                    "phased pin fixture did not start with an existing pageable Down source");
    const auto reset = [&] {
        for (int role = 0; role < roles; ++role) {
            prepared[role].clear();
            packing[role].clear();
            addresses[role].fill(0);
        }
        packet.device.fill_(0xcd);
        packet.host.fill_(0x7d);
        executor.drain();
        state->gate_ready = false;
    };
    const auto publish = [&](weights::RoutedPhase phase) {
        const auto first = phase == weights::RoutedPhase::gate_up ? 0 : roles - 1;
        const auto last = phase == weights::RoutedPhase::gate_up ? roles - 1 : roles;
        if (!first) {
            if (cached_down && !down_phases)
                for (const auto expert : ids)
                    require(down_pageable(expert) == banks.back()->bytes(expert),
                            "cached Down was copied into pinned memory before Gate/Up publication");
            // Snapshot planning sizes all role vectors before publishing either
            // phase. Only defined images, copy descriptors and addresses are ready.
            const auto& down = prepared[roles - 1];
            require(std::none_of(down.images.begin(), down.images.end(),
                                 [](const auto& image) { return image.defined(); }) &&
                        down.graph_copies.empty() && packing[roles - 1].empty() &&
                        std::all_of(addresses[roles - 1].begin(), addresses[roles - 1].end(),
                                    [](auto x) { return x == 0; }),
                    "Gate/Up publication waited for or published Down storage");
            ++gate_phases;
        } else {
            if (cached_down)
                for (const auto expert : ids)
                    require(down_pageable(expert) == 0, "Down did not reuse the available pinned interval");
            ++down_phases;
        }
        std::vector<DmaCopy> copies;
        std::vector<std::pair<const void*, CUdeviceptr>> aliases;
        for (int role = first; role < last; ++role) {
            require(prepared[role].images.size() == ids.size(), "phase published an incomplete expert image set");
            if (!pinned)
                require(prepared[role].graph_copies.size() == 1,
                        "contiguous pageable expert images did not share one transfer descriptor");
            copy_host_ranges(packing[role]);
            for (const auto& copy : prepared[role].graph_copies) {
                copies.push_back({copy.destination, copy.source, copy.bytes});
                aliases.emplace_back(copy.source, reinterpret_cast<CUdeviceptr>(copy.mapped));
                const auto source = reinterpret_cast<std::uintptr_t>(copy.source);
                const auto packet_begin = reinterpret_cast<std::uintptr_t>(packet.host.data_ptr());
                saw_pinned |= source < packet_begin || source >= packet_begin + packet.host.nbytes();
            }
        }
        weights::submit_routed_copies(
            copies, transfer.stream(), native ? 2 : 0, [&](const void* source, std::size_t) -> CUdeviceptr {
                const auto found = std::find_if(aliases.begin(), aliases.end(),
                                                [&](const auto& alias) { return alias.first == source; });
                return found == aliases.end() ? 0 : found->second;
            });
        Event ready;
        ready.record(transfer.stream());
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(mfq_current_cuda_stream(), ready.get(), 0));
        for (int role = first; role < last; ++role) {
            for (std::size_t i = 0; i < ids.size(); ++i) {
                require(addresses[role][ids[i]] ==
                            reinterpret_cast<std::uintptr_t>(prepared[role].images[i].data_ptr()),
                        "phase address table lost the original expert identity");
                check_image(prepared[role].images[i], role, ids[i]);
            }
            prepared[role].retire();
        }
        if (!first)
            state->gate_ready = true;
    };
    int attempt = 0;
    const auto prepare = [&] {
        ++attempt;
        try {
            cache->prepare_graph_layer(banks, ids, {}, std::span{uploads}.first(roles),
                                       std::span{prepared}.first(roles), publish);
        } catch (const std::exception& error) {
            // Keep the injected provider exception intact for the recovery check.
            if (std::string_view(error.what()) == "injected phased Down read failure")
                throw;
            throw std::runtime_error("routed phase roles=" + std::to_string(roles) +
                                     " pinned=" + std::to_string(pinned) + " native=" + std::to_string(native) +
                                     " attempt=" + std::to_string(attempt) + ": " + error.what());
        }
    };
    const bool inject = roles == 3 && !pinned && !native;
    reset();
    state->fail_down = inject;
    if (inject) {
        bool rejected = false;
        try {
            prepare();
        } catch (const std::runtime_error& error) {
            rejected = std::string_view(error.what()) == "injected phased Down read failure";
        }
        require(rejected && gate_phases == 1 && down_phases == 0,
                "Down failure suppressed ready Gate/Up or published an incomplete Down phase");
        reset();
    }
    prepare();
    reset();
    prepare();
    require(gate_phases == 2 + int(inject) && down_phases == 2,
            "public image preparation published a phase more than once");
    for (int role = 0; role < roles; ++role) {
        const auto reads = cached_down && role + 1 == roles ? std::size_t(banks.back()->experts) : ids.size();
        require(state->reads[role] == reads, "paired phases or replay reread a cached expert source");
    }
    require(!pinned || saw_pinned, "pinned phase fixture did not use retained direct host images");
    const auto final = packet.device.cpu();
    for (int role = 0; role < roles; ++role)
        for (std::size_t i = 0; i < guard; ++i)
            require(final.data_ptr<std::uint8_t>()[offsets[role] - guard + i] == 0xcd &&
                        final.data_ptr<std::uint8_t>()[offsets[role] + capacities[role] + i] == 0xcd,
                    "phased expert copy crossed a role arena boundary");
}

inline void shared_completion(Executor& executor) {
    const Device device(kCUDA, mfq_current_cuda_device());
    auto state = std::make_shared<ReaderState>();
    std::weak_ptr<weights::RoutedExpertCache> lifetime;
    const std::array<std::int64_t, 4> ids{4, 1, 6, 4};
    std::array<DenseTensor, ids.size()> consumed;
    {
        auto cache = std::make_shared<weights::RoutedExpertCache>(0, 8 << 20, 0);
        lifetime = cache;
        auto source = bank(cache, device, state, 0, 2);
        auto prepared = cache->prepare(*source, ids, nullptr, false);
        require(prepared.uploads_pending(), "shared completion fixture did not submit asynchronous images");
        prepared.wait();
        for (std::size_t i = 0; i < ids.size(); ++i)
            consumed[i] = prepared.images[i].clone();
        require(prepared.images.front().data_ptr() == prepared.images.back().data_ptr() && state->reads[0] == 3,
                "a duplicate expert acquired a second payload or upload owner");
        prepared.retire();
        prepared.clear();
    }
    executor.drain();
    require(lifetime.expired(), "image completion fences retained a destroyed cache");
    for (std::size_t i = 0; i < ids.size(); ++i)
        check_image(consumed[i], 0, ids[i]);
}

} // namespace routed_transfer_phase_detail

inline void verify_routed_transfer_phases(Executor& executor) {
    routed_transfer_phase_detail::Environment restore;
    for (const int roles : {2, 3})
        for (const bool pinned : {false, true})
            for (const int native : {0, 2})
                routed_transfer_phase_detail::phases(executor, roles, pinned, native);
    routed_transfer_phase_detail::phases(executor, 3, true, 0, true);
    routed_transfer_phase_detail::shared_completion(executor);
    std::cout << "public routed transfer phases: two/three roles, partial readiness, pinned/pageable merged copies, "
                 "guards, source reuse, failure recovery and shared completion lifetime PASS\n";
}

} // namespace tyloi::cuda::test
