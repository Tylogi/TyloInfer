#include "routed_expert_cases.h"
#include "engine/backends/cuda/executor/residency/routed_groups.h"
#include "engine/backends/cuda/executor/residency/host/sources.h"

#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/ggml_bank.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cmath>
#include <cstring>
#include <iostream>
#include <mutex>
#include <string>
#include <utility>
#include <vector>

#include "routed_host_evacuation_cases.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/weights/moe/policy.h"
#include "engine/backends/cuda/executor/graph/routed_profile.h"
#include "engine/backends/cuda/executor/residency/host/arena.h"

namespace tyloi::cuda::test {

void verify_routed_pinned_publication() {
    using routed_evacuation_detail::require;
    struct Image {
        std::array<std::byte, 64> data;
        explicit Image(std::byte value) { data.fill(value); }
    };
    using Batch = weights::RoutedPinnedSources<Image>;
    using Owner = Batch::Owner;
    auto first = std::make_shared<Image>(std::byte{17}), second = std::make_shared<Image>(std::byte{29});
    auto first_slot = std::make_shared<Image>(std::byte{0}), second_slot = std::make_shared<Image>(std::byte{0});
    Owner view = first, alias = first, other = second;
    std::array<Owner, 2> cached{first, second};
    Batch batch(3);
    batch.add(0, first, first_slot, {first_slot->data.data(), first->data.data(), 64}, view);
    require(batch.alias(0, alias), "pin batch did not reuse its aliased source reservation");
    batch.add(1, second, second_slot, {second_slot->data.data(), second->data.data(), 64}, other);
    require(batch.size() == 2 && batch.bytes() == 128 && view == first && alias == first && other == second,
            "pin batch duplicated a copy or published before copying");
    std::weak_ptr<Image> reserved = first_slot;
    const auto* target = first_slot.get();
    first_slot.reset();
    second_slot.reset();
    std::mutex cache_lock;
    std::promise<void> copying, release;
    const auto allowed = release.get_future().share();
    std::atomic<unsigned> copy_calls{0}, publications{0};
    auto worker = std::async(std::launch::async, [&] {
        std::lock_guard lock(cache_lock);
        batch.complete(
            [&](const auto& change) {
                cached.at(change.key) = change.after;
                ++publications;
            },
            [&](const auto& copies) {
                ++copy_calls;
                copying.set_value();
                allowed.wait();
                copy_host_ranges(copies);
            });
    });
    copying.get_future().wait();
    const bool unpublished = !reserved.expired() && publications == 0 && view == first && alias == first;
    const bool held_lock = !cache_lock.try_lock();
    if (!held_lock)
        cache_lock.unlock();
    release.set_value();
    worker.get();
    require(unpublished && held_lock && copy_calls == 1 && publications == 2 && view.get() == target && alias == view &&
                cached[0] == view && cached[1] == other && view->data == first->data && other->data == second->data,
            "pin batch lost an owner, exposed a partial copy, or published aliased slots twice");

    // A copier may fail after touching a reserved destination. Sources and
    // snapshots must remain original even when destination bytes have changed.
    Owner failed_view = first, failed_alias = first;
    auto partial = std::make_shared<Image>(std::byte{0});
    Batch failed(2);
    failed.add(0, first, partial, {partial->data.data(), first->data.data(), 64}, failed_view);
    require(failed.alias(0, failed_alias), "failing pin batch did not retain its alias");
    unsigned failed_publications = 0;
    bool rejected = false;
    try {
        failed.complete([&](const auto&) { ++failed_publications; },
                        [&](const auto& copies) {
                            copy_host_range(copies.front());
                            throw std::bad_alloc();
                        });
    } catch (const std::bad_alloc&) {
        rejected = true;
    }
    require(rejected && !failed_publications && failed_view == first && failed_alias == first &&
                partial->data == first->data,
            "partial pin copy failure published an incomplete cache replacement");
}

void verify_routed_pinned_reuse(Device device) {
    using routed_evacuation_detail::metric;
    using routed_evacuation_detail::require;
    using routed_evacuation_detail::Setting;
    verify_routed_pinned_publication();
    int mapped = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device.index));
    if (!mapped) {
        std::cout << "Routed pinned reuse unavailable on a device without host mapping\n";
        return;
    }
    const Setting direct("TYLOINFER_MOE_DIRECT_RAM", "1");
    const Setting reserve("TYLOINFER_MOE_RAM_PIN_RESERVE_GIB", "0");
    constexpr std::size_t bytes = 4096;
    {
        MoePinnedExpertArena arena(bytes);
        require(arena.largest_free_bytes() == bytes, "new pinned arena capacity differs");
        auto first = arena.allocate(1024), second = arena.allocate(1024), last = arena.allocate(2048);
        require(first && second && last && arena.largest_free_bytes() == 0,
                "full pinned arena reported reusable capacity");
        std::memset(last->data(), 73, last->bytes());
        first.reset();
        require(arena.largest_free_bytes() == 1024, "released pinned range is unavailable");
        second.reset();
        require(arena.largest_free_bytes() == 2048, "adjacent pinned ranges did not merge");
        last->retain_range(512, 1024);
        require(arena.largest_free_bytes() == 2560, "trimmed pinned range has stale capacity");
        require(last->compact_left() == 1024 && arena.largest_free_bytes() == 3072 &&
                    std::all_of(last->data(), last->data() + last->bytes(), [](auto value) { return value == 73; }),
                "compacted pinned range changed payload or capacity");
        last.reset();
        require(arena.largest_free_bytes() == bytes && arena.used_bytes() == 0,
                "released pinned arena did not restore capacity");
    }
    struct Measured {
        RoutedReplayProfile* previous;
        explicit Measured(RoutedReplayProfile& value) : previous(std::exchange(routed_replay_profile, &value)) {}
        ~Measured() { routed_replay_profile = previous; }
    };
    constexpr std::int64_t donor = 0, blocker = 1;
    enum class Case { unique, leased_donor, older_pageable, older_size, older_lease, larger_donor };
    for (const auto scenario : {Case::unique, Case::leased_donor, Case::older_pageable, Case::older_size,
                                Case::older_lease, Case::larger_donor}) {
        const bool duplicate = scenario != Case::unique;
        const bool trims_donor = scenario == Case::larger_donor;
        const bool has_blocker =
            scenario == Case::older_pageable || scenario == Case::older_size || scenario == Case::older_lease;
        const auto blocker_bytes = has_blocker ? (scenario == Case::older_size ? bytes / 2 : bytes) : 0;
        const auto target_bytes = trims_donor ? bytes / 2 - 7 : bytes;
        const auto pin_bytes = scenario == Case::older_size || scenario == Case::older_lease ? 2 * bytes : bytes;
        const Setting pin_limit("TYLOINFER_MOE_RAM_PIN_GIB",
                                pin_bytes == bytes ? "0.000003814697265625" : "0.00000762939453125");
        const auto target = has_blocker ? std::int64_t(2) : std::int64_t(1);
        const auto tail = target + 1;
        auto cache = std::make_shared<weights::RoutedExpertCache>(bytes + blocker_bytes, 16 * bytes, 0);
        auto bank = std::make_shared<weights::RoutedExpertBank>();
        bank->cache = cache;
        bank->target = device;
        bank->experts = tail + trims_donor;
        bank->image_offsets = {0, bytes};
        if (has_blocker)
            bank->image_offsets.push_back(bytes + blocker_bytes);
        bank->image_offsets.push_back(bank->image_offsets.back() + target_bytes);
        if (trims_donor)
            bank->image_offsets.push_back(bank->image_offsets.back() + bytes / 2);
        bank->name = "pinned_reuse";
        const auto byte = [](std::size_t offset) { return std::byte((offset * 13 + offset / bytes) % 251); };
        bank->source_id = cache->register_source(bank,
                                                 [byte](std::uint64_t offset, std::byte* out, std::size_t count) {
                                                     for (std::size_t i = 0; i < count; ++i)
                                                         out[i] = byte(offset + i);
                                                 },
                                                 {});
        const auto eager = [&](std::int64_t id, bool admit) {
            auto images = cache->prepare(*bank, {&id, 1}, nullptr, admit);
            images.wait_for_uploads();
            images.retire();
        };
        eager(donor, false);
        const std::array<const weights::RoutedExpertBank*, 1> banks{bank.get()};
        std::size_t pageable = 0;
        auto retained = cache->retain_ram_expert(banks, donor, pageable);
        require(retained[0] && !pageable && metric(*cache, "ram_expert_pinned_reserved_bytes") == pin_bytes,
                "pinned reuse fixture did not retain the first pinned image");
        const auto* donor_address = retained[0].get();
        decltype(retained) older_lease;
        if (has_blocker) {
            retained = {};
            eager(blocker, false);
            auto older = cache->retain_ram_expert(banks, blocker, pageable);
            require(older[0] && pageable == (scenario == Case::older_pageable ? blocker_bytes : 0),
                    "pinned reuse fixture assigned the wrong memory type to the older image");
            if (scenario == Case::older_lease)
                older_lease = std::move(older);
            eager(blocker, true);
        }
        // GPU admission touches each RAM source in this order.
        if (duplicate)
            eager(donor, true);
        eager(target, false);
        if (trims_donor)
            eager(tail, false);
        // Make the blocker the most recent device image without touching its
        // RAM copy. The second probe must move on to the usable donor.
        if (duplicate)
            eager(donor, true);
        if (has_blocker)
            eager(blocker, true);
        require(cache->resident_bytes() == (duplicate ? bytes + blocker_bytes : 0) &&
                    cache->uncovered_bytes(device) == 0,
                "pinned reuse fixture started with different device or unique RAM coverage");
        cache->require_resident(device);
        const auto reads = metric(*cache, "ssd_expert_read_count");
        weights::RoutedUploadPacket packet;
        packet.reserve(bytes, TensorOptions{}.device(device));
        const auto check_payload = [&](const DenseTensor& image, std::int64_t expert) {
            const auto buffer = image.cpu();
            require(buffer.nbytes() == bank->bytes(expert), "pinned reuse reported the wrong payload size");
            for (std::size_t i = 0; i < buffer.nbytes(); ++i)
                require(buffer.data_ptr<std::byte>()[i] == byte(bank->offset(expert) + i),
                        "pinned reuse changed the expert image bytes");
        };
        const auto stage = [&](std::int64_t expert, const std::byte* mapped_source) {
            std::array<std::uint64_t, 3> addresses{};
            std::vector<HostCopy> packing;
            const weights::RoutedUpload upload{{packet.host.data_ptr<std::byte>(), bytes},
                                               {packet.device.data_ptr<std::byte>(), bytes},
                                               std::span{addresses}.first(bank->experts),
                                               packet.mapped_host(),
                                               packing,
                                               nullptr,
                                               0,
                                               packet.device};
            auto images = cache->prepare(*bank, {&expert, 1}, &upload);
            require(images.graph_copies.size() == 1 && packing.empty() == bool(mapped_source) &&
                        images.graph_copies[0].source ==
                            (mapped_source ? mapped_source : packet.host.data_ptr<std::byte>()) &&
                        images.graph_copies[0].bytes == bank->bytes(expert),
                    "pinned reuse selected the wrong source or overwrote an active lease");
            copy_host_ranges(packing);
            const auto& copy = images.graph_copies.front();
            const auto stream = current_stream(device.index);
            TYLOINFER_NATIVE_CUDA_CHECK(
                cudaMemcpyAsync(copy.destination, copy.source, copy.bytes, cudaMemcpyHostToDevice, stream.stream()));
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
            check_payload(images.images.front(), expert);
            images.retire();
        };
        stage(target, nullptr);
        if (retained[0])
            require(retained[0].get()[0] == byte(0) && retained[0].get()[bytes - 1] == byte(bytes - 1),
                    "pinned reuse modified the retained donor bytes");
        retained = {};
        const auto* mapped_target = duplicate ? donor_address + (trims_donor ? bytes / 2 : 0) : nullptr;
        if (trims_donor) {
            const std::array<std::int64_t, 2> selected{target, tail};
            std::array<std::uint64_t, 3> addresses{};
            std::vector<HostCopy> packing;
            const weights::RoutedUpload upload{{packet.host.data_ptr<std::byte>(), bytes},
                                               {packet.device.data_ptr<std::byte>(), bytes},
                                               std::span{addresses}.first(bank->experts),
                                               packet.mapped_host(),
                                               packing,
                                               nullptr,
                                               0,
                                               packet.device};
            RoutedReplayProfile profile;
            const std::array<const weights::RoutedExpertBank*, 3> phase_banks{bank.get(), bank.get(), bank.get()};
            const std::array<const weights::RoutedUpload*, 3> phase_uploads{&upload, &upload, nullptr};
            std::array<weights::RoutedImages, 3> phase_images;
            bool gate_up_published = false;
            {
                Measured measured(profile);
                cache->prepare_graph_layer(
                    phase_banks, selected, {}, phase_uploads, phase_images, [&](weights::RoutedPhase phase) {
                        if (phase != weights::RoutedPhase::gate_up)
                            return;
                        gate_up_published = true;
                        require(profile.source_pin_images == 2 && profile.source_pin_batches == 1 && packing.empty() &&
                                    phase_images[0].graph_copies.size() == 2 &&
                                    phase_images[1].graph_copies.size() == 2 &&
                                    phase_images[0].graph_copies[0].source == phase_images[1].graph_copies[0].source &&
                                    phase_images[0].graph_copies[1].source == phase_images[1].graph_copies[1].source,
                                "Gate/Up published before all aliased pin copies completed");
                    });
            }
            auto images = std::move(phase_images[0]);
            require(profile.source_pin_images == 2 && profile.source_pin_batches == 1 &&
                        profile.source_pin_bytes == target_bytes + bytes / 2 && profile.source_pin_donor_probes == 1 &&
                        gate_up_published && packing.empty() && images.graph_copies.size() == 2 &&
                        images.graph_copies[0].source == mapped_target &&
                        images.graph_copies[1].source == donor_address,
                    "phase pinning did not batch its donor replacement and released tail exactly once");
            const auto stream = current_stream(device.index);
            for (const auto& copy : images.graph_copies)
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(copy.destination, copy.source, copy.bytes,
                                                            cudaMemcpyHostToDevice, stream.stream()));
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
            for (std::size_t i = 0; i < selected.size(); ++i)
                check_payload(images.images[i], selected[i]);
            images.retire();
        } else
            stage(target, mapped_target);
        if (trims_donor)
            stage(tail, donor_address);
        stage(target, mapped_target);
        if (older_lease[0])
            require(older_lease[0].get()[0] == byte(bytes) && older_lease[0].get()[bytes - 1] == byte(2 * bytes - 1),
                    "pinned reuse modified the earlier retained image");
        require(cache->uncovered_bytes(device) == 0 && metric(*cache, "ssd_expert_read_count") == reads &&
                    metric(*cache, "ram_expert_pinned_reserved_bytes") == pin_bytes &&
                    metric(*cache, "gguf_graph_pageable_pack_bytes") == (duplicate ? target_bytes : 3 * target_bytes),
                "pinned reuse changed coverage, source reads, locked pages or packing cost");
        if (duplicate) {
            auto images = cache->prepare(*bank, {&donor, 1}, nullptr, false);
            images.wait_for_uploads();
            check_payload(images.images.front(), donor);
            images.retire();
        }
        require(metric(*cache, "ssd_expert_read_count") == reads,
                "pinned duplicate reuse invalidated its device image");
    }
    {
        constexpr std::size_t small = 1024, large = bytes - small;
        const Setting pin_limit("TYLOINFER_MOE_RAM_PIN_GIB", "0.000003814697265625");
        auto cache = std::make_shared<weights::RoutedExpertCache>(bytes, 16 * bytes, 0);
        auto bank = std::make_shared<weights::RoutedExpertBank>();
        bank->cache = cache;
        bank->target = device;
        bank->experts = 4;
        bank->image_offsets = {0, small, bytes, bytes + small, 2 * bytes};
        bank->name = "pinned_batch_match";
        const auto value = [](std::size_t offset) { return std::byte((offset * 7 + offset / 127) % 251); };
        bank->source_id =
            cache->register_source(bank,
                                   [value](std::uint64_t offset, std::byte* destination, std::size_t count) {
                                       for (std::size_t i = 0; i < count; ++i)
                                           destination[i] = value(offset + i);
                                   },
                                   {});
        const auto preload = [&](std::int64_t id, bool admit) {
            auto images = cache->prepare(*bank, {&id, 1}, nullptr, admit);
            images.wait_for_uploads();
            images.retire();
        };
        const std::array<const weights::RoutedExpertBank*, 1> single{bank.get()};
        std::array<const std::byte*, 2> donor_addresses{};
        for (const std::int64_t id : {0, 1}) {
            preload(id, false);
            std::size_t pageable = 0;
            const auto source = cache->retain_ram_expert(single, id, pageable);
            require(source[0] && pageable == 0, "fit fixture did not preload a pinned donor");
            donor_addresses[id] = source[0].get();
        }
        preload(0, true);
        preload(1, true);
        // The incoming small expert is first, but the most recent donor is
        // large. The large request cannot fit the first donor's trimmed tail.
        preload(2, false);
        preload(3, false);
        require(cache->resident_bytes() == bytes && cache->uncovered_bytes(device) == 0 &&
                    metric(*cache, "ram_expert_pinned_reserved_bytes") == bytes,
                "fit fixture did not fill its physical pinned and resident capacities");
        cache->require_resident(device);
        const auto reads = metric(*cache, "ssd_expert_read_count");
        const auto packed = metric(*cache, "gguf_graph_pageable_pack_bytes");
        weights::RoutedUploadPacket packet;
        packet.reserve(bytes, TensorOptions{}.device(device));
        std::array<std::uint64_t, 4> addresses{};
        std::vector<HostCopy> packing;
        const weights::RoutedUpload upload{{packet.host.data_ptr<std::byte>(), bytes},
                                           {packet.device.data_ptr<std::byte>(), bytes},
                                           addresses,
                                           packet.mapped_host(),
                                           packing,
                                           nullptr,
                                           0,
                                           packet.device};
        const std::array<std::int64_t, 2> selected{2, 3};
        {
            RoutedReplayProfile busy;
            Measured measure(busy);
            auto images = cache->prepare(*bank, selected, &upload);
            if (busy.source_pin_donor_busy != 2 || packing.size() != 2)
                std::cerr << "unobserved donors: copy groups " << images.graph_copies.size() << ", packed images "
                          << packing.size() << ", busy " << busy.source_pin_donor_busy << ", missing "
                          << busy.source_pin_donor_missing << '\n';
            require(busy.source_pin_donor_probes == 2 && busy.source_pin_donor_busy == 2 &&
                        busy.source_pin_images == 0 && packing.size() == 2 && images.graph_copies.size() == 1 &&
                        images.graph_copies.front().source == packet.host.data_ptr<std::byte>(),
                    "pinned matching reused a donor before its cached completion was observed");
            images.retire();
        }
        // Synchronizing the returned uploads leaves completion in the cache.
        // A normal resident hit observes the event and drops that dependency.
        preload(0, false);
        preload(1, false);
        const auto packed_after_busy = metric(*cache, "gguf_graph_pageable_pack_bytes");
        require(packed_after_busy - packed == bytes, "busy donors did not use one pageable transfer");
        addresses.fill(0);
        packing.clear();
        RoutedReplayProfile pin;
        auto images = [&] {
            Measured measure(pin);
            return cache->prepare(*bank, selected, &upload);
        }();
        const bool matched = images.graph_copies.size() == 2 && packing.empty() &&
                             images.graph_copies[0].source == donor_addresses[0] &&
                             images.graph_copies[1].source == donor_addresses[1];
        if (!matched) {
            std::cerr << "ready donors: copy groups " << images.graph_copies.size() << ", packed images "
                      << packing.size() << ", probes " << pin.source_pin_donor_probes << ", busy "
                      << pin.source_pin_donor_busy << ", missing " << pin.source_pin_donor_missing << ", capacity "
                      << pin.source_pin_donor_capacity << ", pinned images " << pin.source_pin_images << '\n';
            for (const auto& copy : images.graph_copies)
                std::cerr << "  " << copy.bytes << " bytes from "
                          << (copy.source == donor_addresses[0]   ? "small donor"
                              : copy.source == donor_addresses[1] ? "large donor"
                                                                  : "other source")
                          << '\n';
        }
        require(matched && pin.source_pin_donor_probes == 2 && pin.source_pin_images == 2,
                "pinned batch assigned a large donor to a smaller request and lost the remaining fit");
        const auto stream = current_stream(device.index);
        for (const auto& copy : images.graph_copies)
            TYLOINFER_NATIVE_CUDA_CHECK(
                cudaMemcpyAsync(copy.destination, copy.source, copy.bytes, cudaMemcpyHostToDevice, stream.stream()));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        const auto check_payload = [&](const DenseTensor& image, std::int64_t id) {
            const auto payload = image.cpu();
            require(payload.nbytes() == bank->bytes(id), "batch matched payload has the wrong length");
            for (std::size_t i = 0; i < payload.nbytes(); ++i)
                require(payload.data_ptr<std::byte>()[i] == value(bank->offset(id) + i),
                        "batch matching overwrote a donor or uploaded the wrong expert");
        };
        for (std::size_t i = 0; i < selected.size(); ++i)
            check_payload(images.images[i], selected[i]);
        images.retire();
        for (const std::int64_t id : {0, 1}) {
            auto resident = cache->prepare(*bank, {&id, 1}, nullptr, false);
            resident.wait_for_uploads();
            check_payload(resident.images.front(), id);
            resident.retire();
        }
        require(cache->resident_bytes() == bytes && cache->uncovered_bytes(device) == 0 &&
                    metric(*cache, "ram_expert_pinned_reserved_bytes") == bytes &&
                    metric(*cache, "ssd_expert_read_count") == reads &&
                    metric(*cache, "gguf_graph_pageable_pack_bytes") == packed_after_busy,
                "size matching changed resident coverage, allocated pinned capacity, or recharged a read");
    }
    std::cout
        << "Public pinned expert reuse: lease protection, variable payloads, interval reuse and zero SSD reads PASS\n";
}

} // namespace tyloi::cuda::test
