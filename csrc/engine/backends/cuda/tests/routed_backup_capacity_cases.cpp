#include "routed_backup_fixture.h"
#include "engine/weights/cache/routed_admission.h"
#include "engine/memory/host.h"

namespace tyloi::cuda::test::routed_backup_detail {
void backup_packet_capacity(Device device, bool pinned_backup, bool enough_room) {
    using Admission = weights::RoutedAdmission;
    Admission admission;
    auto packet = host(4096, 0, true);
    std::weak_ptr<TensorStorage> old_packet = packet.storage();
    require(admission.reuse_upload_packet(packet), "backup capacity fixture could not install its old packet");
    auto incoming = std::make_shared<DenseTensor>(host(4096, 73));
    auto target = std::make_shared<DenseTensor>(host(4096, 0xa5, pinned_backup));
    if (pinned_backup) {
        void* alias = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&alias, target->data_ptr(), 0));
        require(alias != nullptr, "direct pinned backup has no actual CUDA mapping");
    }
    auto slot = cuda::full({4096}, 65, TensorOptions{}.device(device).dtype(kUInt8));
    require(all(slot, 65), "backup capacity fixture did not initialize its resident weight");
    std::array<Admission::Candidate, 2> candidates;
    candidates[0] = {0, 2, 10.f, true, {}};
    candidates[0].images.push_back({2, 4096, 4096, true, false});
    candidates[1] = {0, 1, 0.f, false, {}};
    candidates[1].images.push_back({1, 4096, 4096, false, false, true, true});
    // After paying the 4096-byte pageable target and releasing the old packet,
    // the failing transaction is exactly one byte short of its 8192-byte packet.
    const std::size_t host_room = pinned_backup ? 0 : enough_room ? (1u << 20) : 8191;
    std::size_t newly_allocated = 0;
    std::vector<Admission::Change> published;
    WorkerGate gate;
    const auto submitted = admission.admit(
        candidates, device, 0, 0, 1u << 20, host_room,
        [&](const auto&) { return Admission::Source{incoming->data_ptr<std::byte>(), nullptr, incoming}; },
        [&](const auto&) { return slot; },
        [&](const Admission::Image& image) {
            // The direct pinned allocation was charged before the transaction,
            // just like an existing expert arena interval reused in production.
            if (!pinned_backup)
                newly_allocated += image.bytes;
            return Admission::Backup{image.key, *target, target, {}, pinned_backup};
        },
        [&](std::span<const Admission::Change> changes) { published.assign(changes.begin(), changes.end()); },
        [](auto) {}, 1, true, pinned_backup ? 4096 : 0, 1u << 20,
        [&](auto, const auto&) {
            return std::array<std::size_t, 3>{1u << 20, host_room - std::min(host_room, newly_allocated),
                                              pinned_backup ? 4096u : 0u};
        },
        [](auto&) {});
    if (!pinned_backup && !enough_room) {
        require(!submitted && published.empty() && admission.backup_images().empty(),
                "insufficient pinned staging room published an optional exchange");
        require(!old_packet.expired() && all(slot, 65) && all(*target, 0xa5),
                "insufficient staging room changed old weights, packet ownership or backup bytes");
    } else {
        require(submitted == 4096 && published.size() == 1,
                "sufficient pinned staging room did not submit the selected exchange");
        published.front().ready->wait();
        require(all(slot, 73) && admission.backup_images().size() == 1,
                "staged exchange changed incoming bytes or lost its backup owner");
        const auto& backup = admission.backup_images().front();
        if (pinned_backup) {
            require(!old_packet.expired() && !backup.staging.defined() && !backup.host_copy && all(*target, 65),
                    "an already pinned backup grew the packet or entered the pageable CPU tail");
        } else {
            require(old_packet.expired() && backup.staging.defined() && backup.staging.nbytes() == 4096 &&
                        backup.staging.backing_nbytes() == 8192 && backup.host_copy && !backup.host_copy->ready() &&
                        all(*target, 0xa5),
                    "4096-byte incoming and backup did not grow the old packet into asynchronous pinned staging");
            const auto owner = admission.backup_source(1, nullptr);
            require(owner && all(*target, 65), "grown pinned packet did not preserve the outgoing weight");
        }
    }
    gate.open();
}

void backup_allocation_padding(Device device, bool enough_room) {
    using Admission = weights::RoutedAdmission;
    constexpr std::size_t payload = (256u << 10) + 1;
    constexpr std::size_t capacity = (payload + 4095) / 4096 * 4096;
    Admission admission;
    // This packet already fits both payloads. The final physical check must
    // still reject a new rounded allocation that exceeds headroom by one byte.
    auto packet = host(1u << 20, 0, true);
    std::weak_ptr<TensorStorage> old_packet = packet.storage();
    require(admission.reuse_upload_packet(packet), "padding fixture could not install its old packet");
    const auto incoming = std::make_shared<DenseTensor>(host(payload, 73));
    auto slot = cuda::full({static_cast<std::int64_t>(payload)}, 65, TensorOptions{}.device(device).dtype(kUInt8));
    require(all(slot, 65), "padding fixture did not initialize its resident image");
    std::array<Admission::Candidate, 2> candidates;
    candidates[0] = {0, 2, 10.f, true, {}};
    candidates[0].images.push_back({2, payload, payload, true, false});
    candidates[1] = {0, 1, 0.f, false, {}};
    candidates[1].images.push_back({1, payload, payload, false, false, true, true});
    const auto room = capacity - std::size_t(!enough_room);
    std::shared_ptr<DenseTensor> target;
    std::size_t allocation_charge = 0;
    std::vector<Admission::Change> published;
    WorkerGate gate;
    // Remove idle matches and finish pending frees before observing the actual
    // allocation charge. Live incoming/packet/slot owners remain untouched.
    (void)trim_host_cache();
    const auto submitted = admission.admit(
        candidates, device, 0, 0, 1u << 20, room,
        [&](const auto&) { return Admission::Source{incoming->data_ptr<std::byte>(), nullptr, incoming}; },
        [&](const auto&) { return slot; },
        [&](const Admission::Image& image) {
            const auto before = tensor_host_bytes.load();
            // Allocate inside preparation; a preallocated target would conceal
            // the physical padding from the production before/after counter.
            target = std::make_shared<DenseTensor>(
                cuda::empty({static_cast<std::int64_t>(image.bytes)}, TensorOptions{}.device(kCPU).dtype(kUInt8)));
            allocation_charge = tensor_host_bytes.load() - before;
            std::memset(target->data_ptr(), 0xa5, target->nbytes());
            return Admission::Backup{image.key, *target, target, {}, false};
        },
        [&](std::span<const Admission::Change> changes) { published.assign(changes.begin(), changes.end()); },
        [](auto) {}, 1, true, 0, 1u << 20,
        [&](auto, const auto&) {
            return std::array<std::size_t, 3>{1u << 20, room - std::min(room, allocation_charge), 0};
        },
        [](auto&) {});
    require(target && allocation_charge == capacity,
            "padding fixture did not observe a fresh rounded pageable allocation");
    require(!old_packet.expired(), "padding check unnecessarily replaced a sufficient pinned packet");
    if (!enough_room) {
        require(!submitted && published.empty() && admission.backup_images().empty() && all(slot, 65) &&
                    all(*target, 0xa5),
                "one byte of unbudgeted physical padding published or overwrote resident weights");
    } else {
        require(submitted == payload && published.size() == 1,
                "exact physical headroom rejected an already funded pinned packet");
        published.front().ready->wait();
        require(all(slot, 73) && all(*target, 0xa5), "rounded backup bypassed asynchronous pinned staging");
        require(bool(admission.backup_source(1, nullptr)) && all(*target, 65),
                "rounded backup did not preserve its outgoing resident bytes");
    }
    gate.open();
}
} // namespace tyloi::cuda::test::routed_backup_detail
