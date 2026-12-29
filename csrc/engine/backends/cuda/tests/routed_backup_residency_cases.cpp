#include "routed_backup_fixture.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/executor/residency/admission_support.h"
#include "engine/backends/cuda/executor/residency/admission_exchange.h"
#include "engine/backends/cuda/executor/residency/admission_plan.h"
#include "engine/memory/host.h"
#include "engine/backends/cuda/executor/residency/bank.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/native/env.h"

#include <atomic>
#include <bit>
#include <string_view>

namespace tyloi::cuda::test::routed_backup_detail {
using Admission = weights::RoutedAdmission;

void readable_before_gpu_retirement(Device device, bool staged) {
    constexpr std::size_t bytes = 4096;
    auto payload = cuda::full({std::int64_t(bytes)}, 53, TensorOptions{}.device(device).dtype(kUInt8));
    auto owner = std::make_shared<DenseTensor>(host(bytes, 0xa5, !staged));
    auto staging = staged ? host(bytes, 0xa5, true) : *owner;
    auto packet = staged ? staging : host(bytes, 0, true);
    auto signals = std::make_shared<weights::RoutedResidentSignals>(device, 1);
    signals->reset(1);
    auto progress = std::make_shared<weights::RoutedResidentUpload>(1, signals);
    auto ready = std::make_shared<weights::RoutedLayerUpload>(weights::RoutedLayerUpload{progress, 0});
    std::weak_ptr<const weights::RoutedLayerUpload> lifetime = ready;
    Stream stream(device.index);
    Event initialized;
    initialized.record(current_stream(device.index).stream());
    stream.wait(initialized);
    // Open the gate before releasing any event owner, including on failure.
    struct Gate {
        DenseTensor flag;
        Stream& stream;
        ~Gate() { finish(); }
        void open() noexcept { publish_mapped_flag(static_cast<std::uint32_t*>(flag.data_ptr())); }
        void finish() noexcept {
            open();
            try {
                stream.synchronize();
            } catch (...) {
            }
        }
    } gate{host(sizeof(std::uint32_t), 0, true), stream};
    void* mapped = nullptr;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, gate.flag.data_ptr(), 0));
    TYLOINFER_NATIVE_CUDA_CHECK(
        cudaMemcpyAsync(staging.data_ptr(), payload.data_ptr(), bytes, cudaMemcpyDeviceToHost, stream.get()));
    signals->record(0, stream.get());
    // Separate the real D2H landing from its transaction event deterministically.
    // record() repeats the same landing after this gate, then records the event.
    wait_mapped_flag(static_cast<const std::uint32_t*>(mapped), stream.get());
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    progress->record(0, stream.get());
    await([&] { return ready->landed(); }, "backup D2H did not publish its landing before the event gate");
    require(!ready->ready(), "backup transaction event passed its closed gate");

    struct Slot {
        DenseTensor packet;
        std::shared_ptr<const weights::RoutedLayerUpload> ready;
        std::shared_ptr<weights::RoutedBackupHostCopy> host_copy;
        std::vector<std::shared_ptr<const void>> owners;
        std::vector<std::pair<std::uint64_t, std::size_t>> sources;
        std::vector<std::shared_ptr<const weights::RoutedLayerUpload>> groups;
        int device = -1;
    };
    std::array<Slot, 1> slots;
    auto& slot = slots.front();
    slot.packet = std::move(packet);
    slot.ready = ready;
    slot.groups.push_back(ready);
    slot.device = device.index;
    std::vector<Admission::Backup> backups{{9, *owner, owner, ready, !staged}};
    std::shared_ptr<weights::RoutedBackupHostCopy> copy;
    // Keep the actual queued task unacknowledged while a foreground reader
    // completes its CPU copy. The same collect code runs in production.
    std::unique_ptr<WorkerGate> workers;
    if (staged) {
        backups.front().staging = staging;
        copy = std::make_shared<weights::RoutedBackupHostCopy>(
            ready, std::vector<weights::RoutedBackupHostCopy::Copy>{{staging, *owner, owner}});
        backups.front().host_copy = slot.host_copy = copy;
        workers = std::make_unique<WorkerGate>();
        weights::submit_routed_backup_host_copy(copy);
    }
    staging = {};
    std::unordered_map<std::uint64_t, std::shared_ptr<const void>> completed;
    struct OpenBeforeOwners {
        Gate& gate;
        ~OpenBeforeOwners() { gate.finish(); }
    } open_before_owners{gate};
    int publications = 0;
    const auto collect = [&](bool accept) {
        weights::routed_admission_detail::collect_backups(slots, backups, completed, [&](const auto& image) {
            ++publications;
            require(all(image.target, 53), "backup collect exposed bytes before the CPU target was ready");
            return accept;
        });
    };
    if (staged) {
        collect(true);
        require(!publications && completed.empty() && backups.size() == 1 && all(*owner, 0xa5),
                "landed DMA published an unfinished CPU backup");
        require(!weights::routed_idle_packet_available(slot, device.index), "pending CPU backup allowed packet reuse");
        copy->finish();
        require(copy->ready() && !copy->reusable(), "foreground copy lost its queued retirement ticket");
    }
    collect(false);
    require(publications == 1 && completed.contains(9) && backups.size() == 1 && !ready->ready(),
            "readable backup waited for its GPU transaction event or was not indexed");
    collect(true);
    require(publications == 2 && backups.empty() && completed.empty(),
            "readable backup was not transferred to its RAM owner exactly once per collect");
    ready.reset();
    progress.reset();
    require(lifetime.use_count() == 2 && slot.ready && slot.groups.size() == 1,
            "publishing RAM dropped the slot's last GPU event/group owners");
    require(!weights::routed_idle_packet_available(slot, device.index),
            "readable RAM backup prematurely reused a GPU-pending packet");
    gate.open();
    slot.ready->wait();
    if (staged) {
        collect(true);
        require(slot.ready && slot.groups.size() == 1 && !copy->reusable(),
                "GPU completion retired a slot before its queued CPU task acknowledged");
        require(!weights::routed_idle_packet_available(slot, device.index),
                "unacknowledged CPU task allowed packet reuse");
        workers->open();
        await([&] { return copy->reusable(); }, "queued backup did not acknowledge its completed foreground copy");
    }
    collect(true);
    require(lifetime.expired() && !slot.ready && slot.groups.empty() &&
                weights::routed_idle_packet_available(slot, device.index),
            "completed transaction retained its event or failed to release its packet");
}

void cpu_lease_after_backup(Device device) {
    struct PageableSources {
        decltype(env_value("TYLOINFER_MOE_DIRECT_RAM")) saved = env_value("TYLOINFER_MOE_DIRECT_RAM");
        PageableSources() { env_set("TYLOINFER_MOE_DIRECT_RAM", "0"); }
        ~PageableSources() {
            if (saved)
                env_set("TYLOINFER_MOE_DIRECT_RAM", saved->c_str());
            else
                env_clear("TYLOINFER_MOE_DIRECT_RAM");
        }
    } pageable_sources;
    constexpr std::size_t bytes = 4096;
    const std::array<std::int64_t, 1> outgoing{0}, incoming{1};
    auto cache = std::make_shared<weights::RoutedExpertCache>(2 * bytes, 4u << 20, 0);
    std::array<std::shared_ptr<weights::RoutedExpertBank>, 2> banks;
    const std::array names{"gate", "down"};
    std::atomic_int reads{0};
    const auto payload = [](std::size_t role, std::size_t offset) {
        return std::byte((29 * role + offset * 13 + offset / bytes * 7) % 251);
    };
    for (std::size_t role = 0; role < banks.size(); ++role) {
        auto& bank = banks[role];
        bank = std::make_shared<weights::RoutedExpertBank>();
        bank->cache = cache;
        bank->target = device;
        bank->name = std::string("model.block.0.moe.") + names[role] + ".weight";
        bank->experts = 2;
        bank->expert_bytes = bytes;
        bank->source_id = cache->register_source(bank,
                                                 [&, role](std::uint64_t offset, std::byte* target, std::size_t count) {
                                                     require(offset <= 2 * bytes && count <= 2 * bytes - offset,
                                                             "CPU lease source read out of range");
                                                     ++reads;
                                                     for (std::size_t i = 0; i < count; ++i)
                                                         target[i] = payload(role, offset + i);
                                                 },
                                                 {});
        cache->prepare(*bank, outgoing).wait_for_uploads();
    }
    const auto metric = [&](std::string_view name) {
        for (const auto& [key, value] : cache->metrics())
            if (key == name)
                return value;
        throw std::runtime_error("missing routed CPU backup lease metric");
    };
    // Idle upload packets can satisfy the first request before any mirror is freed.
    while (metric("ram_expert_payload_bytes") != 0)
        require(cache->reclaim_duplicates(2 * bytes) > 0, "CPU backup lease could not release its RAM mirrors");
    require(cache->resident_bytes() == 2 * bytes && metric("ram_expert_payload_bytes") == 0,
            "CPU backup lease requires resident roles without RAM mirrors");
    for (const auto& bank : banks)
        cache->prepare(*bank, incoming, nullptr, false).wait_for_uploads();
    require(reads.load() == 4 && metric("ram_expert_payload_bytes") == 2 * bytes,
            "CPU backup lease requires both incoming roles already in RAM");
    const std::array roles{banks[0].get(), banks[1].get()};
    const std::array<std::uint64_t, 2> sources{banks[0]->source_id, banks[1]->source_id};
    auto sample = cuda::full({16, 1}, 1, TensorOptions{}.device(kCPU).dtype(kInt32));
    cache->observe_routes(roles, sample, 0, 16, false, 0, 1);

    weights::RoutedResidentSnapshot snapshot;
    std::array<std::uint64_t, 4> resident{};
    cache->refresh_resident(roles, resident, snapshot);
    require(resident[0] && !resident[1] && resident[2] && !resident[3],
            "CPU backup lease fixture did not begin with both outgoing roles resident");
    const auto previous = resident;
    const auto exchanged = metric("gguf_graph_expert_exchange_bytes");
    WorkerGate workers;
    cache->admit_routes(device, 0);
    require(metric("gguf_graph_expert_exchange_bytes") == exchanged + 2 * bytes,
            "CPU backup lease fixture did not exchange both routed expert roles");
    auto receipt = cache->graph_upload(device.index, sources);
    // graph_upload is an outstanding GPU dependency, not an exchange receipt:
    // a small transfer can already have landed while CPU backup workers wait.
    if (receipt)
        await([&] { return receipt->ready(); }, "CPU backup lease D2H did not finish with the worker gate closed");
    await(
        [&] {
            cache->refresh_resident(roles, resident, snapshot);
            return resident[1] && resident[3];
        },
        "CPU backup lease incoming roles did not become resident");
    require(!resident[0] && !resident[2] && resident[1] == previous[0] && resident[3] == previous[2] &&
                cache->resident_bytes() == 2 * bytes,
            "CPU backup lease exchange changed the wrong expert or failed to reuse its paid role slots");

    // Leave no ordinary RAM cache room so collect must retain the finished
    // host image under its admission owner. The queued CPU copy stays gated.
    cache->share_host(SIZE_MAX);
    require(metric("ram_expert_cache_budget_bytes") == 0 && metric("ram_expert_payload_bytes") == 0,
            "CPU backup lease fixture still has ordinary RAM cache room or payload");
    cache->restore_decode(device, 0, false);
    std::size_t pageable = 0;
    const auto pending = cache->retain_ram_expert(roles, outgoing.front(), pageable);
    require(!pending[0] && !pending[1] && pageable == 0 && reads.load() == 4,
            "CPU selection read, waited for or fetched a queued backup");

    workers.open();
    std::array<std::shared_ptr<const std::byte>, 3> result;
    await(
        [&] {
            cache->restore_decode(device, 0, false);
            pageable = 0;
            result = cache->retain_ram_expert(roles, outgoing.front(), pageable);
            return bool(result[0]);
        },
        "CPU selection did not find a completed backup outside the RAM cache");
    require(result[0] && result[1] && !result[2] && pageable == 2 * bytes && reads.load() == 4 &&
                metric("ram_expert_payload_bytes") == 0,
            "CPU selection lost role leases, reread the file or charged completed backup bytes to RAM cache");

    const std::weak_ptr<weights::RoutedExpertCache> cache_owner = cache;
    const std::array retired{std::weak_ptr{result[0]}, std::weak_ptr{result[1]}};
    receipt.reset();
    banks = {};
    cache.reset();
    require(cache_owner.expired(), "CPU backup lease retained the cache");
    for (std::size_t role = 0; role < retired.size(); ++role) {
        for (std::size_t i = 0; i < bytes; ++i)
            require(result[role].get()[i] == payload(role, i), "CPU backup lease lost bytes after cache teardown");
        result[role].reset();
        require(retired[role].expired(), "CPU backup image retained an owner after the final lease");
    }
}

void role_slot_permutation(Device device, unsigned backed, bool identity, bool fail_publish) {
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
        const auto& owner = incoming.at(image.key - 200);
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
            [&](const auto&) { ++rollback_calls; }, 1, true, 0, 1u << 20,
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
            require(all(slots[expected[role]].narrow(0, 0, static_cast<std::int64_t>(new_bytes[role])),
                        std::uint8_t(119 + role * 23)),
                    "role-slot exchange changed the incoming payload or numerical bank base");
    }
    require(backup_calls == 3 - std::size_t(std::popcount(backed)),
            "role-slot exchange duplicated existing RAM backups");
}

void prefill_nonmonotonic_slots(Device device, bool overlap) {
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
        slots[role] =
            backing.narrow(0, static_cast<std::int64_t>(offsets[role]), static_cast<std::int64_t>(capacities[role]));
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
        [&](auto changes) { published.assign(changes.begin(), changes.end()); }, [](const auto&) {});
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
                        all(slots[role].narrow(0, 0, static_cast<std::int64_t>(lengths[role])),
                            std::uint8_t(61 + role * 13)),
                    "nonmonotonic prefill slot changed its address, owner or incoming bytes");
    }
}
} // namespace tyloi::cuda::test::routed_backup_detail
