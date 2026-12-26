#include "routed_backup_fixture.h"
#include "engine/weights/cache/routed_admission.h"
#include "engine/memory/host.h"

namespace tyloi::cuda::test::routed_backup_detail {
void idle_packet_completion(Device device) {
    struct PacketSlot {
        DenseTensor packet;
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

void idle_packet_small_then_large(Device device) {
    using Admission = weights::RoutedAdmission;
    Admission admission;
    auto small = host(4096, 0, true);
    auto alias = small;
    const std::weak_ptr<TensorStorage> small_owner = small.storage();
    require(admission.reuse_upload_packet(small), "two-step fixture could not install its small packet");
    auto large = host(8192, 0, true);
    const std::weak_ptr<TensorStorage> large_owner = large.storage();
    require(admission.reuse_upload_packet(large), "two-step fixture could not install its larger packet");
    alias = {};
    const auto source = std::make_shared<DenseTensor>(host(8192, 73));
    std::vector<Admission::Change> published;
    WorkerGate gate;
    const auto submit = [&](std::size_t bytes, bool deferred, bool empty_plan = false) {
        std::array<Admission::Candidate, 1> candidates;
        candidates[0] = {0, bytes, 10.f, true, {}};
        candidates[0].images.push_back({bytes, bytes, bytes, true, false});
        return admission.admit(
            candidates, device, bytes, bytes, 0, 0,
            [&](const auto&) { return Admission::Source{source->data_ptr<std::byte>(), nullptr, source}; },
            [](const auto&) { return DenseTensor{}; }, [](const auto&) { return Admission::Backup{}; },
            [&](std::span<const Admission::Change> changes) { published.assign(changes.begin(), changes.end()); },
            [](auto) {}, empty_plan ? 0 : 1, false, 0, 0,
            [](auto, const auto&) { return std::array<std::size_t, 3>{0, 0, 0}; }, [](auto&) {}, nullptr, nullptr, {},
            deferred);
    };
    const auto charged = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
    require(submit(4096, false, true) == 0 && published.empty() && !small_owner.expired() && !large_owner.expired() &&
                cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged,
            "an empty admission plan moved, allocated or released a paid packet");
    require(submit(4096, true) == 4096 && published.size() == 1,
            "two-step fixture did not admit its smaller deferred upload");
    const auto first = published.front();
    require(!first.ready->ready(), "the blocked deferred upload recorded its completion too soon");
    // Both prefetch workers remain gated. The small packet is busy, while
    // the next synchronous upload must still fit the already paid large one.
    require(submit(8192, false) == 8192 && published.size() == 1,
            "a small in-flight upload occupied the only packet that fits the next zero-headroom upload");
    published.front().ready->wait();
    require(all(published.front().target, 73) && !large_owner.expired() && !small_owner.expired(),
            "two-step packet selection reallocated paid storage or changed the larger upload");
    // Each slot may create its own landing words; packet identity, rather
    // than that separate allocation, proves that neither packet was repinned.
    gate.open();
    first.ready->wait();
    require(all(first.target, 73), "deferred small upload lost its packet during the larger upload");
    await([&] { return small_owner.use_count() == 1 && large_owner.use_count() == 1; },
          "completed deferred upload did not release its packet task owner");
    admission.collect([](const auto&) { return true; });
    require(admission.reclaim_idle_packets(1) == 4096 && small_owner.expired() && !large_owner.expired(),
            "small-first admission changed the original packet placement");
    require(admission.reclaim_idle_packets(1) == 8192 && large_owner.expired(),
            "large-second admission lost its original packet owner");
}
} // namespace tyloi::cuda::test::routed_backup_detail
