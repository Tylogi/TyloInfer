#include "routed_backup_fixture.h"
#include "engine/weights/cache/routed_bank.h"
#include "engine/weights/cache/routed_admission.h"
#include "engine/memory/host.h"
#include <string_view>

namespace tyloi::cuda::test::routed_backup_detail {
void role_slot_permutation(Device device, unsigned backed, bool identity, bool fail_publish) {
    using Admission = weights::RoutedAdmission;
    Admission admission;
    constexpr std::array<std::size_t, 3> capacities{512, 1024, 768};
    constexpr std::array<std::size_t, 3> old_bytes{257, 901, 603};
    constexpr std::array<std::size_t, 3> charges{501, 1003, 751};
    const std::array<std::size_t, 3> new_bytes =
        identity ? std::array<std::size_t, 3>{451, 777, 699} : std::array<std::size_t, 3>{1001, 451, 699};
    const std::array<std::size_t, 3> expected =
        identity ? std::array<std::size_t, 3>{0, 1, 2} : std::array<std::size_t, 3>{1, 0, 2};
    std::array<DenseTensor, 3> slots, backups;
    std::array<std::shared_ptr<DenseTensor>, 3> incoming;
    std::array<Admission::Candidate, 2> candidates;
    candidates[0] = {0, 1, 20.f, true, {}};
    candidates[1] = {0, 0, 0.f, false, {}};
    for (std::size_t role = 0; role < 3; ++role) {
        slots[role] = cuda::full({static_cast<std::int64_t>(capacities[role])}, int(31 + role * 17),
                                 TensorOptions{}.device(device).dtype(kUInt8));
        incoming[role] = std::make_shared<DenseTensor>(host(new_bytes[role], int(119 + role * 23)));
        candidates[0].images.push_back(
            {200 + role, new_bytes[role], weights::routed_upload_stride(new_bytes[role]), true, false});
        Admission::Image old{100 + role, old_bytes[role], capacities[role], bool(backed & (1u << role)), false, true,
                             true};
        old.charge = charges[role];
        candidates[1].images.push_back(old);
    }
    const auto mapping = Admission::role_slot_mapping(candidates[0], candidates[1]);
    require(mapping && *mapping == expected, "role-slot matching changed identity priority or its capacity bijection");
    std::size_t backup_calls = 0, rollback_calls = 0;
    std::vector<Admission::Change> published;
    const auto retain = [&](const Admission::Image& image) {
        const auto owner = incoming.at(image.key - 200);
        return Admission::Source{owner->data_ptr<std::byte>(), nullptr, owner};
    };
    const auto allocate_backup = [&](const Admission::Image& image) {
        const auto old = image.key - 100;
        require(old < 3 && image.bytes == old_bytes[old] && !(backed & (1u << old)),
                "role-slot backup lost its original victim role/extent");
        ++backup_calls;
        auto owner = std::make_shared<DenseTensor>(host(image.bytes, 0xa5));
        backups[old] = *owner;
        return Admission::Backup{image.key, *owner, owner, {}, false};
    };
    const auto publish = [&](std::span<const Admission::Change> changes) {
        published.assign(changes.begin(), changes.end());
        std::size_t charge = 0;
        require(changes.size() == 3, "role-slot exchange split a whole expert");
        for (std::size_t role = 0; role < 3; ++role) {
            const auto old = expected[role];
            require(changes[role].incoming == 200 + role && changes[role].outgoing == 100 + old &&
                        changes[role].target.storage() == slots[old].storage() &&
                        changes[role].target.data_ptr() == slots[old].data_ptr() &&
                        changes[role].target.nbytes() == capacities[old] && changes[role].charge == charges[old],
                    "role-slot publication changed source keys, full slot views or actual charge");
            charge += changes[role].charge;
        }
        require(charge == charges[0] + charges[1] + charges[2], "role-slot exchange changed its paid device footprint");
        if (fail_publish)
            throw std::runtime_error("injected role-slot publish failure");
    };
    bool failed = false;
    try {
        const auto bytes = admission.admit(
            candidates, device, 0, 0, 1u << 20, 1u << 20, retain,
            [&](const auto& image) { return slots.at(image.key - 100); }, allocate_backup, publish,
            [&](auto) { ++rollback_calls; }, 1, true, 0, 1u << 20,
            [](auto, const auto&) { return std::array<std::size_t, 3>{1u << 20, 1u << 20, 0}; }, [](auto&) {});
        require(!fail_publish && bytes == new_bytes[0] + new_bytes[1] + new_bytes[2],
                "role-slot exchange did not upload all incoming projection payloads");
    } catch (const std::runtime_error& error) {
        if (!fail_publish || std::string_view(error.what()) != "injected role-slot publish failure")
            throw;
        failed = true;
    }
    require(failed == fail_publish && rollback_calls == std::size_t(fail_publish),
            "pre-submit role-slot failure bypassed the existing rollback contract");
    for (std::size_t old = 0; old < 3; ++old) {
        if (fail_publish) {
            require(all(slots[old], std::uint8_t(31 + old * 17)),
                    "failed role-slot publication overwrote old GPU payload");
            require(!admission.backup_source(100 + old, nullptr),
                    "failed role-slot publication retained an unpublished backup");
        } else if (!(backed & (1u << old))) {
            const auto owner = std::static_pointer_cast<const DenseTensor>(admission.backup_source(100 + old, nullptr));
            require(owner && owner->nbytes() == old_bytes[old] && all(*owner, std::uint8_t(31 + old * 17)),
                    "role-slot exchange backed up a new address or the wrong old projection bytes");
        }
    }
    if (!fail_publish) {
        published.front().ready->wait();
        for (std::size_t role = 0; role < 3; ++role)
            require(all(slots[expected[role]].narrow(0, 0, new_bytes[role]), std::uint8_t(119 + role * 23)),
                    "role-slot exchange changed the incoming payload or numerical bank base");
    }
    require(backup_calls == 3 - std::size_t(std::popcount(backed)),
            "role-slot exchange duplicated existing RAM backups");
}

void prefill_nonmonotonic_slots(Device device, bool overlap) {
    using Admission = weights::RoutedAdmission;
    Admission admission;
    constexpr std::array<std::size_t, 3> capacities{512, 1024, 768};
    constexpr std::array<std::size_t, 3> lengths{451, 777, 699};
    // A prior role permutation preserves whole slots but reverses address order.
    const std::array<std::size_t, 3> offsets{overlap ? 512u : 1024u, 0, 1536};
    auto backing = cuda::zeros({2304}, TensorOptions{}.device(device).dtype(kUInt8));
    std::array<DenseTensor, 3> slots;
    std::array<std::shared_ptr<DenseTensor>, 3> sources;
    std::array<const std::byte*, 3> mapped{};
    std::array<Admission::Candidate, 2> candidates;
    candidates[0] = {0, 0, 10.f, true, {}};
    candidates[1] = {0, 1, 0.f, false, {}};
    for (std::size_t role = 0; role < 3; ++role) {
        slots[role] = backing.narrow(0, offsets[role], capacities[role]);
        sources[role] = std::make_shared<DenseTensor>(host(lengths[role], int(61 + role * 13), true));
        void* alias = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&alias, sources[role]->data_ptr(), 0));
        mapped[role] = static_cast<const std::byte*>(alias);
        candidates[0].images.push_back({200 + role, lengths[role], capacities[role], true, true});
        candidates[1].images.push_back({100 + role, lengths[role], capacities[role], true, false, true, true});
    }
    std::vector<Admission::Change> published;
    const auto bytes = admission.exchange_prefill(
        candidates, device, std::array<std::int64_t, 1>{0}, {}, 0,
        [&](const auto& image) {
            const auto role = image.key - 200;
            return Admission::Source{sources[role]->template data_ptr<std::byte>(), mapped[role], sources[role]};
        },
        [&](const auto& image) { return slots.at(image.key - 100); },
        [&](auto changes) { published.assign(changes.begin(), changes.end()); }, [](auto) {});
    require(bytes == (overlap ? 0 : lengths[0] + lengths[1] + lengths[2]),
            "prefill role slots rejected safe nonmonotonic ranges or accepted overlap");
    if (overlap)
        require(published.empty(), "overlapping prefill slots were published");
    else {
        require(published.size() == 3, "nonmonotonic prefill exchange lost a physical role");
        published.front().ready->wait();
        for (std::size_t role = 0; role < 3; ++role)
            require(published[role].target.storage() == backing.storage() &&
                        published[role].target.data_ptr() == slots[role].data_ptr() &&
                        all(slots[role].narrow(0, 0, lengths[role]), std::uint8_t(61 + role * 13)),
                    "nonmonotonic prefill slot changed its address, owner or incoming bytes");
    }
}
} // namespace tyloi::cuda::test::routed_backup_detail
