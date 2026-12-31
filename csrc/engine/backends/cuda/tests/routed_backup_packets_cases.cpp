#include "routed_backup_fixture.h"
#include "engine/backends/cuda/executor/residency/admission_support.h"
#include "engine/backends/cuda/executor/residency/admission_exchange.h"
#include "engine/backends/cuda/executor/residency/admission_plan.h"
#include "engine/memory/host.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/graph/registry.h"

#include <algorithm>
#include <cstring>

namespace tyloi::cuda::test::routed_backup_detail {
using Admission = weights::RoutedAdmission;

struct PacketUpload {
    tensor::Device device;
    std::shared_ptr<tensor::DenseTensor> source = std::make_shared<tensor::DenseTensor>(host(8192, 73));
    std::uint64_t layer = 0;
    const std::byte* mapped = nullptr;
    std::size_t host_room = 0;
    Admission admission{};
    std::vector<Admission::Change> published{};
    std::size_t retained = 0;

    std::size_t submit(std::size_t bytes, bool deferred = false, std::size_t group_limit = 1) {
        std::array<Admission::Candidate, 1> candidates;
        candidates[0] = {0, layer ? 0 : bytes, 10.f, true, {}};
        candidates[0].images.push_back({layer ? layer << 32 : bytes, bytes, bytes, true, mapped != nullptr});
        return admission.admit(
            candidates, device, bytes, bytes, 0, host_room,
            [&](const auto&) {
                ++retained;
                return Admission::Source{source->data_ptr<std::byte>(), mapped, source};
            },
            [](const auto&) { return tensor::DenseTensor{}; }, [](const auto&) { return Admission::Backup{}; },
            [&](std::span<const Admission::Change> changes) { published.assign(changes.begin(), changes.end()); },
            [](const auto&) {}, group_limit, false, 0, 0,
            [](auto, const auto&) { return std::array<std::size_t, 3>{}; }, [](auto&) {}, nullptr, nullptr, {},
            deferred);
    }
};

void idle_packet_admission(tensor::Device device) {
    PacketUpload upload{device};
    auto small = host(4096, 0, true);
    auto small_alias = small;
    const std::weak_ptr<tensor::TensorStorage> small_owner = small.storage();
    require(upload.admission.reuse_upload_packet(small), "idle fixture could not install its small packet");
    auto large = host(8192, 0, true);
    auto large_alias = large;
    const std::weak_ptr<tensor::TensorStorage> large_owner = large.storage();
    // The small alias sends this already paid allocation to another slot.
    require(upload.admission.reuse_upload_packet(large), "idle fixture could not install its larger donor packet");
    require(!large.defined(), "installing an idle donor unexpectedly displaced the small packet");
    small_alias = {};
    // Initialize the selected slot's landing words independently of packet
    // reuse, so the following accounting check measures packet storage only.
    require(upload.submit(4096) == 4096, "idle fixture could not warm its smaller upload slot");
    upload.published.front().ready->wait();
    upload.admission.collect([](const auto&) { return true; });
    const auto charged = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
    const auto old_retained = upload.retained;
    require(upload.submit(8192) == 0 && upload.retained == old_retained,
            "an aliased idle donor bypassed zero host headroom");
    require(!large_owner.expired() && !small_owner.expired() &&
                cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged,
            "rejecting an aliased donor changed paid packet storage");
    large_alias = {};
    require(upload.submit(8192) == 8192 && upload.published.size() == 1,
            "planning rejected a larger idle packet despite zero additional host demand");
    upload.published.front().ready->wait();
    require(all(upload.published.front().target, 73) && !large_owner.expired() && !small_owner.expired() &&
                cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged,
            "idle packet admission allocated, repinned or lost one of its paid packets");
    upload.admission.collect([](const auto&) { return true; });
    require(upload.admission.reclaim_idle_packets(1) == 8192 && large_owner.expired() && !small_owner.expired(),
            "the reused large packet did not occupy the selected slot or its old packet left the donor");
    require(upload.admission.reclaim_idle_packets(1) == 4096 && small_owner.expired(),
            "the donor did not retain the selected slot's old packet");
}

void reclaim_completed_upload_source(tensor::Device device, bool mapped) {
    constexpr std::size_t bytes = 4096;
    constexpr std::array<std::uint64_t, 1> source_ids{1};
    auto source = std::make_shared<tensor::DenseTensor>(host(bytes, 73, mapped));
    const std::weak_ptr source_owner = source;
    void* mapped_source = nullptr;
    if (mapped)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped_source, source->data_ptr(), 0));
    PacketUpload upload{device, std::move(source), source_ids[0], static_cast<const std::byte*>(mapped_source),
                        mapped ? 0 : bytes};
    WorkerGate gate;
    const auto uploaded = upload.submit(bytes, true);
    require(uploaded == bytes && upload.published.size() == 1, "pressure fixture did not submit its deferred upload");
    const auto target = upload.published.front().target;
    upload.published.clear();
    const auto graph_dependency = upload.admission.graph_upload(device.index, source_ids);
    require(graph_dependency && !graph_dependency->ready(), "deferred upload was not available to Graph");
    upload.source.reset();
    require(upload.admission.reclaim_idle_packets(bytes) == 0 && !source_owner.expired(),
            "host pressure retired a source used by an in-flight upload");

    gate.open();
    graph_dependency->wait();
    DecodeWindow narrow(false), wide(false);
    auto first = cuda::empty({1, std::int64_t(bytes)}, target.options());
    auto expanded = cuda::empty({4, std::int64_t(bytes)}, target.options());
    const auto capture = [&](DecodeWindow& window, tensor::DenseTensor& output, bool pressure) {
        const auto required = std::size_t(output.size(0)) * bytes;
        tensor::DenseTensor warm;
        auto recording = record_forward(
            window, warm,
            [&] {
                auto scratch = cuda::empty_like(output);
                for (std::int64_t row = 0; row < output.size(0); ++row)
                    scratch.select(0, row).copy_(target);
                output.copy_(scratch);
            },
            [] {}, {}, {}, required);
        int pressure_calls = 0;
        while (auto step = recording.next()) {
            if (!pressure || !step.graph || step.graph->phase != GraphPhase::before_discovery)
                continue;
            require(std::ranges::any_of(
                        step.graph->growth,
                        [&](const auto& growth) { return growth.first.is_cpu() && growth.second == required; }),
                    "wider routed upload did not request CPU growth before discovery");
            ++pressure_calls;
            if (mapped) {
                require(upload.admission.reclaim_idle_packets(required) == 0 && source_owner.expired(),
                        "graph growth retained a completed mapped source without a packet");
            } else {
                await([&] { return upload.admission.reclaim_idle_packets(required) == bytes; },
                      "graph growth did not release a completed pageable upload packet");
                require(source_owner.expired(), "graph growth retained a completed pageable upload source");
            }
        }
        require(window.valid() && pressure_calls == int(pressure), "routed upload growth graph did not record");
    };
    capture(narrow, first, false);
    narrow.run();
    require(all(first, 73), "narrow graph did not use the uploaded bytes before growth");
    {
        const HostRegistrationBlock active_window;
        const auto charged = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
        require(upload.admission.reclaim_idle_packets(bytes) == 0 && !source_owner.expired() &&
                    cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged,
                "host pressure changed upload ownership or its RAM charge during an active graph window");
    }
    wide.share_pool(narrow);
    capture(wide, expanded, true);
    wide.run();
    require(all(expanded, 73), "wider graph did not use the uploaded bytes after host reclamation");
    narrow.run();
    require(graph_dependency->ready() && all(first, 73),
            "host reclamation invalidated the existing graph or its upload dependency");
}

void idle_packet_completion(tensor::Device device) {
    struct PacketSlot {
        tensor::DenseTensor packet;
        std::shared_ptr<const weights::RoutedLayerUpload> ready;
        std::shared_ptr<weights::RoutedBackupHostCopy> host_copy;
        int device = -1;
    };
    std::array<PacketSlot, 2> slots;
    slots[0].packet = host(4096, 0, true);
    slots[1].packet = host(8192, 37, true);
    slots[1].device = device.index;
    const auto* small = slots[0].packet.data_ptr();
    const auto* large = slots[1].packet.data_ptr();
    const auto charged = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
    const auto unchanged = [&] {
        require(slots[0].packet.data_ptr() == small && slots[1].packet.data_ptr() == large &&
                    cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged,
                "an unfinished or incompatible donor packet was borrowed");
    };
    auto progress = std::make_shared<weights::RoutedResidentUpload>(1);
    slots[1].ready = std::make_shared<weights::RoutedLayerUpload>(weights::RoutedLayerUpload{progress, 0});
    const auto attempt = [&](std::size_t required = 8192) {
        auto lease = weights::lease_routed_idle_packet(slots[0], std::span{slots}, device.index);
        return weights::reuse_routed_idle_packet(slots[0], lease, required, device.index);
    };
    attempt();
    unchanged();
    progress->record(0, current_stream(device.index).stream());
    progress->wait(0);
    require(!attempt(0) && !attempt(4096), "a mapped or small upload borrowed the larger idle packet");
    unchanged();
    require(slots[0].device < 0 && slots[1].device == device.index,
            "an unused donor lease changed the slot's CUDA context tag");
    // A recorded GPU fence alone is insufficient: the retained packet is
    // still a CPU-copy source, followed by a queued task retirement ticket.
    auto target = host(8192, 0xa5);
    slots[1].host_copy = std::make_shared<weights::RoutedBackupHostCopy>(
        slots[1].ready, std::vector<weights::RoutedBackupHostCopy::Copy>{{slots[1].packet, target, {}}});
    WorkerGate gate;
    weights::submit_routed_backup_host_copy(slots[1].host_copy);
    // target allocation is outside packet ownership; compare the same live
    // storage charge before and after each attempted packet move.
    const auto charged_with_target = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
    const auto still_small = [&] {
        require(slots[0].packet.data_ptr() == small && slots[1].packet.data_ptr() == large &&
                    cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged_with_target,
                "an unfinished CPU tail moved or changed the charged packet storage");
    };
    attempt();
    still_small();
    slots[1].host_copy->finish();
    require(slots[1].host_copy->ready() && !slots[1].host_copy->reusable() && all(target, 37),
            "idle donor fixture did not retain its queued retirement ticket");
    attempt();
    still_small();
    gate.open();
    await([&] { return slots[1].host_copy->reusable(); }, "idle donor's CPU task did not acknowledge completion");
    // An incompatible context tag exercises eligibility without allocating
    // or executing anything on a second physical device.
    slots[1].device = device.index + 1;
    attempt();
    still_small();
    slots[1].device = device.index;
    auto selected_alias = slots[0].packet;
    attempt();
    still_small();
    selected_alias = {};
    attempt();
    require(slots[0].packet.data_ptr() == large && slots[1].packet.data_ptr() == small &&
                slots[0].device == device.index && slots[1].device == device.index &&
                cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged_with_target,
            "a fully retired exclusive donor did not exchange paid packet ownership");
}

void idle_packet_small_then_large(tensor::Device device) {
    PacketUpload upload{device};
    auto small = host(4096, 0, true);
    auto alias = small;
    const std::weak_ptr<tensor::TensorStorage> small_owner = small.storage();
    require(upload.admission.reuse_upload_packet(small), "two-step fixture could not install its small packet");
    auto large = host(8192, 0, true);
    const std::weak_ptr<tensor::TensorStorage> large_owner = large.storage();
    require(upload.admission.reuse_upload_packet(large), "two-step fixture could not install its larger packet");
    alias = {};
    WorkerGate gate;
    const auto charged = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
    require(upload.submit(4096, false, 0) == 0 && upload.published.empty() && !small_owner.expired() &&
                !large_owner.expired() && cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged,
            "an empty admission plan moved, allocated or released a paid packet");
    require(upload.submit(4096, true) == 4096 && upload.published.size() == 1,
            "two-step fixture did not admit its smaller deferred upload");
    const auto first = upload.published.front();
    require(!first.ready->ready(), "the blocked deferred upload recorded its completion too soon");
    // Both prefetch workers remain gated. The small packet is busy, while
    // the next synchronous upload must still fit the already paid large one.
    require(upload.submit(8192) == 8192 && upload.published.size() == 1,
            "a small in-flight upload occupied the only packet that fits the next zero-headroom upload");
    upload.published.front().ready->wait();
    require(all(upload.published.front().target, 73) && !large_owner.expired() && !small_owner.expired(),
            "two-step packet selection reallocated paid storage or changed the larger upload");
    // Each slot may create its own landing words; packet identity, rather
    // than that separate allocation, proves that neither packet was repinned.
    gate.open();
    first.ready->wait();
    require(all(first.target, 73), "deferred small upload lost its packet during the larger upload");
    await([&] { return small_owner.use_count() == 1 && large_owner.use_count() == 1; },
          "completed deferred upload did not release its packet task owner");
    upload.admission.collect([](const auto&) { return true; });
    require(upload.admission.reclaim_idle_packets(1) == 4096 && small_owner.expired() && !large_owner.expired(),
            "small-first admission changed the original packet placement");
    require(upload.admission.reclaim_idle_packets(1) == 8192 && large_owner.expired(),
            "large-second admission lost its original packet owner");
}

void backup_packet_capacity(tensor::Device device, BackupTarget kind, bool enough_room) {
    const bool pinned_backup = kind == BackupTarget::pinned;
    const bool padded = kind == BackupTarget::padded;
    const std::size_t payload = padded ? (256u << 10) + 1 : 4096;
    const auto capacity = (payload + 4095) / 4096 * 4096;
    Admission admission;
    auto packet = host(padded ? 1u << 20 : 4096, 0, true);
    std::weak_ptr<tensor::TensorStorage> old_packet = packet.storage();
    require(admission.reuse_upload_packet(packet), "backup capacity fixture could not install its old packet");
    auto incoming = std::make_shared<tensor::DenseTensor>(host(payload, 73));
    std::shared_ptr<tensor::DenseTensor> target;
    if (!padded)
        target = std::make_shared<tensor::DenseTensor>(host(payload, 0xa5, pinned_backup));
    if (pinned_backup) {
        void* alias = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&alias, target->data_ptr(), 0));
        require(alias != nullptr, "direct pinned backup has no actual CUDA mapping");
    }
    auto slot = cuda::full({static_cast<std::int64_t>(payload)}, 65,
                           tensor::TensorOptions{}.device(device).dtype(tensor::kUInt8));
    require(all(slot, 65), "backup capacity fixture did not initialize its resident weight");
    std::array<Admission::Candidate, 2> candidates;
    candidates[0] = {0, 2, 10.f, true, {}};
    candidates[0].images.push_back({2, payload, payload, true, false});
    candidates[1] = {0, 1, 0.f, false, {}};
    candidates[1].images.push_back({1, payload, payload, false, false, true, true});
    // Fail one byte short of the rounded target or the enlarged staging packet.
    std::size_t host_room = 0;
    if (padded)
        host_room = capacity - std::size_t(!enough_room);
    else if (!pinned_backup)
        host_room = enough_room ? (1u << 20) : 2 * payload - 1;
    std::size_t allocation_charge = 0;
    std::vector<Admission::Change> published;
    WorkerGate gate;
    if (padded)
        (void)memory::trim_host_cache(); // Measure a fresh allocation.
    const auto submitted = admission.admit(
        candidates, device, 0, 0, 1u << 20, host_room,
        [&](const auto&) { return Admission::Source{incoming->data_ptr<std::byte>(), nullptr, incoming}; },
        [&](const auto&) { return slot; },
        [&](const Admission::Image& image) {
            if (padded) {
                // Allocate during preparation so admission sees the physical rounding charge.
                const auto before = memory::tensor_host_bytes.load();
                target = std::make_shared<tensor::DenseTensor>(
                    cuda::empty({static_cast<std::int64_t>(image.bytes)},
                                tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kUInt8)));
                allocation_charge = memory::tensor_host_bytes.load() - before;
                std::memset(target->data_ptr(), 0xa5, target->nbytes());
            } else if (!pinned_backup) {
                allocation_charge += image.bytes;
            }
            return Admission::Backup{image.key, *target, target, {}, pinned_backup};
        },
        [&](std::span<const Admission::Change> changes) { published.assign(changes.begin(), changes.end()); },
        [](const auto&) {}, 1, true, pinned_backup ? 4096 : 0, 1u << 20,
        [&](auto, const auto&) {
            return std::array<std::size_t, 3>{1u << 20, host_room - std::min(host_room, allocation_charge),
                                              pinned_backup ? 4096u : 0u};
        },
        [](auto&) {});
    if (padded) {
        require(target && allocation_charge == capacity,
                "padding fixture did not observe a fresh rounded pageable allocation");
        require(!old_packet.expired(), "padding check unnecessarily replaced a sufficient pinned packet");
    }
    if (!pinned_backup && !enough_room) {
        require(!submitted && published.empty() && admission.backup_images().empty(),
                "insufficient pinned staging room published an optional exchange");
        require(!old_packet.expired() && all(slot, 65) && all(*target, 0xa5),
                "insufficient staging room changed old weights, packet ownership or backup bytes");
    } else {
        require(submitted == payload && published.size() == 1,
                "sufficient pinned staging room did not submit the selected exchange");
        published.front().ready->wait();
        require(all(slot, 73) && admission.backup_images().size() == 1,
                "staged exchange changed incoming bytes or lost its backup owner");
        const auto& backup = admission.backup_images().front();
        if (pinned_backup) {
            require(!old_packet.expired() && !backup.staging.defined() && !backup.host_copy && all(*target, 65),
                    "an already pinned backup grew the packet or entered the pageable CPU tail");
        } else {
            if (!padded)
                require(old_packet.expired() && backup.staging.defined() && backup.staging.nbytes() == 4096 &&
                            backup.staging.backing_nbytes() == 8192,
                        "4096-byte incoming and backup did not grow the old packet into asynchronous pinned staging");
            require(backup.host_copy && !backup.host_copy->ready() && all(*target, 0xa5),
                    "pageable backup bypassed asynchronous pinned staging");
            const auto owner = admission.backup_source(1, nullptr);
            require(owner && all(*target, 65), "staged backup did not preserve the outgoing weight");
        }
    }
    gate.open();
}

} // namespace tyloi::cuda::test::routed_backup_detail
