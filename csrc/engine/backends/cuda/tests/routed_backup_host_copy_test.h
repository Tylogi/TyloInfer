#pragma once

#include "engine/weights/cache/routed_admission.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/cache/routed_images.h"
#include "engine/memory/host.h"
#include "engine/backends/cuda/executor/graph/batch.h"
#include "engine/backends/cuda/executor/graph/registry.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/native/env.h"
#include <array>
#include <atomic>
#include <bit>
#include <string_view>
#include <chrono>
#include <future>
#include <iostream>
#include <thread>

namespace tyloi::cuda::test {
namespace routed_backup_detail {
inline void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
template <class Ready> inline void await(Ready ready, const char* message) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!ready()) {
        require(std::chrono::steady_clock::now() < deadline, message);
        std::this_thread::yield();
    }
}
// Both existing prefetch workers stay occupied. Queued CPU tails must not be
// needed to satisfy a reader already executing on either of these workers.
class WorkerGate {
    struct State {
        std::promise<void> release;
        std::shared_future<void> allowed = release.get_future().share();
        std::array<std::promise<void>, 2> arrived;
    };

  public:
    using Copies = std::array<std::shared_ptr<weights::RoutedBackupHostCopy>, 2>;
    explicit WorkerGate(Copies work = {}) : work_(std::move(work)) {
        try {
            for (std::size_t i = 0; i < finished_.size(); ++i) {
                auto arrived = state_->arrived[i].get_future();
                std::packaged_task<void()> job([state = state_, copy = work_[i], i] {
                    state->arrived[i].set_value();
                    require(state->allowed.wait_for(std::chrono::seconds(30)) == std::future_status::ready,
                            "prefetch gate was not released");
                    if (copy)
                        copy->finish();
                });
                finished_[i] = job.get_future();
                weights::submit_weight_prefetch(std::move(job));
                require(arrived.wait_for(std::chrono::seconds(5)) == std::future_status::ready,
                        "prefetch gate did not acquire its worker");
                arrived.get();
            }
        } catch (...) {
            close();
            throw;
        }
    }
    ~WorkerGate() noexcept { close(); }
    void open() {
        release();
        bool timed_out = false;
        std::exception_ptr error;
        for (auto& result : finished_)
            if (result.valid()) {
                if (result.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
                    timed_out = true;
                    // Rescue unclaimed copies before reporting a worker regression.
                    for (const auto& copy : work_)
                        if (copy)
                            copy->try_run();
                    if (result.wait_for(std::chrono::seconds(5)) != std::future_status::ready) {
                        // A failed rescue must not hang the process-wide pool's teardown.
                        std::fputs("prefetch test worker remained blocked after release and rescue\n", stderr);
                        std::terminate();
                    }
                }
                try {
                    result.get();
                } catch (...) {
                    if (!error)
                        error = std::current_exception();
                }
            }
        require(!timed_out, "prefetch callers did not finish within their bounded wait");
        if (error)
            std::rethrow_exception(error);
    }

  private:
    void release() {
        if (!opened_) {
            opened_ = true;
            state_->release.set_value();
        }
    }
    void close() noexcept {
        try {
            open();
        } catch (...) {
        }
    }
    std::shared_ptr<State> state_ = std::make_shared<State>();
    Copies work_;
    std::array<std::future<void>, 2> finished_;
    bool opened_ = false;
};

inline DenseTensor host(std::size_t bytes, int value, bool pinned = false) {
    return cuda::full({static_cast<std::int64_t>(bytes)}, value,
                      TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(pinned));
}
inline bool all(const DenseTensor& tensor, std::uint8_t value) {
    const auto cpu = tensor.is_cpu() ? tensor : tensor.cpu();
    return std::all_of(cpu.data_ptr<std::uint8_t>(), cpu.data_ptr<std::uint8_t>() + cpu.nbytes(),
                       [&](auto byte) { return byte == value; });
}

inline void readable_before_gpu_retirement(Device device, bool staged) {
    using Admission = weights::RoutedAdmission;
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

inline void cpu_lease_after_backup(Device device) {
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

inline void role_slot_permutation(Device device, unsigned backed, bool identity, bool fail_publish) {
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

inline void prefill_nonmonotonic_slots(Device device, bool overlap) {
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

inline void exchanges(Device device, bool destroy_pending) {
    using Admission = weights::RoutedAdmission;
    auto admission = std::make_unique<Admission>();
    auto large = std::make_shared<DenseTensor>(host(4096, 65));
    auto incoming = std::make_shared<DenseTensor>(host(256, 73));
    auto next = std::make_shared<DenseTensor>(host(256, 91));
    std::shared_ptr<const DenseTensor> recovered;
    std::weak_ptr<DenseTensor> backup_owner;
    DenseTensor slot, backup_target, saved_staging;
    std::vector<Admission::Change> published;
    const auto retain = [&](const Admission::Image& image) {
        const auto source = image.key == 1 ? (recovered ? recovered : large)
                                           : std::shared_ptr<const DenseTensor>(image.key == 2 ? incoming : next);
        return Admission::Source{source->data_ptr<std::byte>(), nullptr, source};
    };
    const auto allocate_backup = [&](const Admission::Image& image) {
        auto value = std::make_shared<DenseTensor>(host(image.bytes, 0xa5));
        backup_owner = value;
        backup_target = *value;
        return Admission::Backup{image.key, *value, value, {}, false};
    };
    const auto publish = [&](std::span<const Admission::Change> changes) {
        published.assign(changes.begin(), changes.end());
        slot = changes.front().target;
    };
    const auto submit = [&](std::uint64_t key, std::uint64_t old, bool backed, bool initial) {
        std::array<Admission::Candidate, 2> candidates;
        candidates[0] = {0, std::size_t(key), 10.f, true, {}};
        candidates[0].images.push_back({key, initial ? 4096u : 256u, 4096, true, false});
        candidates[1] = {0, std::size_t(old), 0.f, false, {}};
        candidates[1].images.push_back({old, 256, 4096, backed, false, true, true});
        const auto count = initial ? 1u : 2u;
        const auto bytes = admission->admit(
            std::span{candidates}.first(count), device, initial ? 4096 : 0, initial ? 4096 : 0, 1u << 20, 1u << 20,
            retain, [&](const auto&) { return slot; }, allocate_backup, publish, [](auto) {}, 1, !initial, 0, 1u << 20,
            [](auto, const auto&) { return std::array<std::size_t, 3>{1u << 20, 1u << 20, 0}; }, [](auto&) {});
        require(bytes == (initial ? 4096 : 256), "shared backup fixture did not submit its expert image");
        published.front().ready->wait();
    };
    submit(1, 0, true, true);
    admission->collect([](const auto&) { return true; });
    WorkerGate gate;
    submit(2, 1, false, false);
    require(admission->backup_images().size() == 1 && admission->backup_images()[0].host_copy &&
                !admission->backup_images()[0].host_copy->ready() && all(backup_target, 0xa5),
            "GPU completion exposed a CPU backup before copying its staged bytes");
    saved_staging = admission->backup_images()[0].staging;
    const auto cpu_tail = admission->backup_images()[0].host_copy;
    int publications = 0;
    admission->collect([&](const auto&) {
        ++publications;
        return true;
    });
    require(!publications, "collect published a queued CPU backup");
    require(admission->reclaim_idle_packets(4096) == 0,
            "pressure reclaimed a packet before its queued CPU copy completed");
    if (destroy_pending) {
        admission.reset();
        require(all(backup_target, 65), "admission teardown did not cooperatively finish its queued backup");
        require(backup_owner.expired(), "a queued completed task still retained its backup payload owner");
        require(cpu_tail->ready() && !cpu_tail->reusable(),
                "cooperative completion released its slot ticket before the queued task retired");
    } else {
        // GPU-ready slot zero still belongs to its pending CPU tail. The next
        // exchange must use another slot without overwriting the old staging.
        submit(3, 2, true, false);
        require(!admission->backup_images()[0].host_copy->ready() && all(backup_target, 0xa5) &&
                    all(slot.narrow(0, 0, 256), 91),
                "slot reuse ran or overwrote an unrelated pending backup");
        std::vector<std::shared_ptr<const weights::RoutedLayerUpload>> dependencies;
        recovered = std::static_pointer_cast<const DenseTensor>(admission->backup_source(1, &dependencies));
        require(recovered && all(*recovered, 65) && dependencies.empty(),
                "immediate backup read returned an incomplete pageable target");
        submit(1, 3, true, false);
        require(all(slot.narrow(0, 0, 256), 65), "a second exchange could not restore its original GPU bytes");
        admission->collect([&](const auto&) {
            ++publications;
            return true;
        });
        require(publications == 1, "completed CPU backup was not published exactly once");
    }
    // A queued task must observe the run-once completion after its reader or
    // destructor claimed the copy. Poisoning staging cannot change the target.
    std::memset(saved_staging.data_ptr(), 0xe7, saved_staging.nbytes());
    gate.open();
    await([&] { return cpu_tail->reusable(); }, "queued backup task did not acknowledge its retirement");
    require(all(backup_target, 65), "queued backup task copied a second time after cooperative completion");
}

inline void retired_slot_tickets(Device device) {
    using Admission = weights::RoutedAdmission;
    Admission admission;
    const auto source = std::make_shared<DenseTensor>(host(4096, 65));
    std::map<std::uint64_t, DenseTensor> resident;
    std::vector<Admission::Change> published;
    std::vector<std::shared_ptr<weights::RoutedBackupHostCopy>> tails;
    std::vector<DenseTensor> targets;
    std::size_t publications = 0, retained = 0;
    const auto submit = [&](std::uint64_t key, std::uint64_t victim, std::size_t bytes, std::size_t groups = 1) {
        std::array<Admission::Candidate, 2> candidates;
        candidates[0] = {0, std::size_t(key), 10.f, true, {}};
        candidates[0].images.push_back({key, bytes, 4096, true, false});
        candidates[1] = {0, std::size_t(victim), 0.f, false, {}};
        candidates[1].images.push_back({victim, 256, 4096, false, false, true, true});
        published.clear();
        return admission.admit(
            std::span{candidates}.first(victim ? 2 : 1), device, victim ? 0 : 4096, victim ? 0 : 4096, 1u << 20,
            1u << 20,
            [&](const auto&) {
                ++retained;
                return Admission::Source{source->data_ptr<std::byte>(), nullptr, source};
            },
            [&](const auto& image) { return resident.at(image.key); },
            [&](const auto& image) {
                auto target = std::make_shared<DenseTensor>(host(image.bytes, 0xa5));
                return Admission::Backup{image.key, *target, target, {}, false};
            },
            [&](std::span<const Admission::Change> changes) {
                published.assign(changes.begin(), changes.end());
                for (const auto& change : changes) {
                    ++publications;
                    if (change.outgoing)
                        resident.erase(change.outgoing);
                    resident[change.incoming] = change.target;
                }
            },
            [](auto) {}, groups, victim != 0, 0, 1u << 20,
            [](auto, const auto&) { return std::array<std::size_t, 3>{1u << 20, 1u << 20, 0}; }, [](auto&) {});
    };
    WorkerGate gate;
    for (std::size_t i = 0; i < weights::routed_upload_slots; ++i) {
        const auto old = std::uint64_t(2 * i + 1), next = old + 1;
        require(submit(old, 0, 4096) == 4096, "ticket fixture could not prime its next upload packet");
        published.front().ready->wait();
        admission.collect([](const auto&) { return true; });
        require(submit(next, old, 256) == 256, "ticket fixture could not stage its next backup");
        published.front().ready->wait();
        require(!admission.backup_images().empty(), "ticket fixture did not retain its outgoing image");
        const auto& backup = admission.backup_images().back();
        require(backup.host_copy && backup.staging.defined(), "ticket fixture did not use a staged CPU backup");
        tails.push_back(backup.host_copy);
        targets.push_back(backup.target);
        tails.back()->finish();
        require(tails.back()->ready() && !tails.back()->reusable() && all(targets.back(), 65),
                "foreground completion retired a still queued backup task");
        admission.retire_upload(published.front().ready);
        admission.collect([](const auto&) { return true; });
        require(admission.backup_images().empty() && !tails.back()->reusable(),
                "retiring an upload or publishing its backup discarded the queued task ticket");
    }
    auto packet = host(4096, 0, true);
    require(!admission.reuse_upload_packet(packet) && admission.reclaim_idle_packets(4096) == 0,
            "pressure reused a slot before its queued task acknowledged retirement");
    const auto old_publications = publications, old_retained = retained;
    // A fresh 768-byte packet rounds to 1024, leaving room for this backup.
    // Reusing an unacknowledged slot here would enqueue a fourth CPU tail.
    require(submit(100, 2 * weights::routed_upload_slots, 768) == 0,
            "three unacknowledged slots admitted a fourth staged backup");
    require(submit(101, 0, 4096, SIZE_MAX) == 0, "forced refill reused a slot with an unacknowledged CPU task");
    require(publications == old_publications && retained == old_retained,
            "blocked slot admission retained sources or published weights");
    gate.open();
    await([&] { return std::ranges::all_of(tails, [](const auto& copy) { return copy->reusable(); }); },
          "retired slot tickets did not receive their worker acknowledgments");
    require(submit(100, 2 * weights::routed_upload_slots, 768) == 768, "acknowledged slots did not become reusable");
    published.front().ready->wait();
    require(!admission.backup_images().empty(), "acknowledged slot did not retain its outgoing image");
    const auto next_tail = admission.backup_images().back().host_copy;
    require(bool(next_tail), "acknowledged slot did not stage its new backup");
    next_tail->finish();
    await([&] { return next_tail->reusable(); }, "replacement backup task did not retire");
    admission.collect([](const auto&) { return true; });
    for (const auto& target : targets)
        require(all(target, 65), "slot retirement changed a completed backup payload");
}

inline void idle_packet_admission(Device device) {
    using Admission = weights::RoutedAdmission;
    Admission admission;
    auto small = host(4096, 0, true);
    auto small_alias = small;
    const std::weak_ptr<TensorStorage> small_owner = small.storage();
    require(admission.reuse_upload_packet(small), "idle fixture could not install its small packet");
    auto large = host(8192, 0, true);
    auto large_alias = large;
    const std::weak_ptr<TensorStorage> large_owner = large.storage();
    // The small alias sends this already paid allocation to another slot.
    require(admission.reuse_upload_packet(large), "idle fixture could not install its larger donor packet");
    require(!large.defined(), "installing an idle donor unexpectedly displaced the small packet");
    small_alias = {};
    const auto source = std::make_shared<DenseTensor>(host(8192, 73));
    std::vector<Admission::Change> published;
    std::size_t retained = 0;
    const auto submit = [&](std::size_t bytes) {
        std::array<Admission::Candidate, 1> candidates;
        candidates[0] = {0, bytes, 10.f, true, {}};
        candidates[0].images.push_back({bytes, bytes, bytes, true, false});
        return admission.admit(
            candidates, device, bytes, bytes, 0, 0,
            [&](const auto&) {
                ++retained;
                return Admission::Source{source->data_ptr<std::byte>(), nullptr, source};
            },
            [](const auto&) { return DenseTensor{}; }, [](const auto&) { return Admission::Backup{}; },
            [&](std::span<const Admission::Change> changes) { published.assign(changes.begin(), changes.end()); },
            [](auto) {}, 1, false, 0, 0, [](auto, const auto&) { return std::array<std::size_t, 3>{0, 0, 0}; },
            [](auto&) {});
    };
    // Initialize the selected slot's landing words independently of packet
    // reuse, so the following accounting check measures packet storage only.
    require(submit(4096) == 4096, "idle fixture could not warm its smaller upload slot");
    published.front().ready->wait();
    admission.collect([](const auto&) { return true; });
    const auto charged = cuda::tensor_host_bytes.load(std::memory_order_relaxed);
    const auto old_retained = retained;
    require(submit(8192) == 0 && retained == old_retained, "an aliased idle donor bypassed zero host headroom");
    require(!large_owner.expired() && !small_owner.expired() &&
                cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged,
            "rejecting an aliased donor changed paid packet storage");
    large_alias = {};
    require(submit(8192) == 8192 && published.size() == 1,
            "planning rejected a larger idle packet despite zero additional host demand");
    published.front().ready->wait();
    require(all(published.front().target, 73) && !large_owner.expired() && !small_owner.expired() &&
                cuda::tensor_host_bytes.load(std::memory_order_relaxed) == charged,
            "idle packet admission allocated, repinned or lost one of its paid packets");
    admission.collect([](const auto&) { return true; });
    require(admission.reclaim_idle_packets(1) == 8192 && large_owner.expired() && !small_owner.expired(),
            "the reused large packet did not occupy the selected slot or its old packet left the donor");
    require(admission.reclaim_idle_packets(1) == 4096 && small_owner.expired(),
            "the donor did not retain the selected slot's old packet");
}

inline void reclaim_completed_upload_source(Device device, bool mapped) {
    using Admission = weights::RoutedAdmission;
    constexpr std::size_t bytes = 4096;
    constexpr std::array<std::uint64_t, 1> source_ids{1};
    Admission admission;
    auto source = std::make_shared<DenseTensor>(host(bytes, 73, mapped));
    const std::weak_ptr source_owner = source;
    void* mapped_source = nullptr;
    if (mapped)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped_source, source->data_ptr(), 0));
    DenseTensor target;
    WorkerGate gate;
    std::array<Admission::Candidate, 1> candidates;
    candidates[0] = {0, 0, 10.f, true, {}};
    candidates[0].images.push_back({source_ids[0] << 32, bytes, bytes, true, mapped});
    const auto uploaded = admission.admit(
        candidates, device, bytes, bytes, 0, mapped ? 0 : bytes,
        [&](const auto&) {
            return Admission::Source{source->data_ptr<std::byte>(), static_cast<const std::byte*>(mapped_source),
                                     source};
        },
        [](const auto&) { return DenseTensor{}; }, [](const auto&) { return Admission::Backup{}; },
        [&](auto changes) { target = changes.front().target; }, [](auto) {}, 1, false, 0, 0,
        [](auto, const auto&) { return std::array<std::size_t, 3>{}; }, [](auto&) {}, nullptr, nullptr, {}, true);
    require(uploaded == bytes, "pressure fixture did not submit its deferred upload");
    const auto graph_dependency = admission.graph_upload(device.index, source_ids);
    require(graph_dependency && !graph_dependency->ready(), "deferred upload was not available to Graph");
    source.reset();
    require(admission.reclaim_idle_packets(bytes) == 0 && !source_owner.expired(),
            "host pressure retired a source used by an in-flight upload");

    gate.open();
    graph_dependency->wait();
    DecodeWindow narrow(false), wide(false);
    auto first = cuda::empty({1, std::int64_t(bytes)}, target.options());
    auto expanded = cuda::empty({4, std::int64_t(bytes)}, target.options());
    const auto capture = [&](DecodeWindow& window, DenseTensor& output, bool pressure) {
        const auto required = std::size_t(output.size(0)) * bytes;
        DenseTensor warm;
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
                require(admission.reclaim_idle_packets(required) == 0 && source_owner.expired(),
                        "graph growth retained a completed mapped source without a packet");
            } else {
                await([&] { return admission.reclaim_idle_packets(required) == bytes; },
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
        require(admission.reclaim_idle_packets(bytes) == 0 && !source_owner.expired() &&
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

inline void idle_packet_completion(Device device) {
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

inline void idle_packet_small_then_large(Device device) {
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

inline void backup_packet_capacity(Device device, bool pinned_backup, bool enough_room) {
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

inline void backup_allocation_padding(Device device, bool enough_room) {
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

inline void fail_copy(const std::vector<HostCopy>&) { throw std::runtime_error("injected backup CPU copy failure"); }

inline void worker_cooperation_and_failure(Device device) {
    const auto make_copy = [&] {
        const auto payload = cuda::full({64}, 37, TensorOptions{}.device(device).dtype(kUInt8));
        auto staged = host(64, 0, true);
        auto target = host(64, 0xa5);
        auto progress = std::make_shared<weights::RoutedResidentUpload>(1);
        const auto stream = current_stream(device.index).stream();
        TYLOINFER_NATIVE_CUDA_CHECK(
            cudaMemcpyAsync(staged.data_ptr(), payload.data_ptr(), 64, cudaMemcpyDeviceToHost, stream));
        progress->record(0, stream);
        progress->wait(0);
        auto ready = std::make_shared<weights::RoutedLayerUpload>(weights::RoutedLayerUpload{progress, 0});
        return std::pair{std::make_shared<weights::RoutedBackupHostCopy>(
                             ready, std::vector<weights::RoutedBackupHostCopy::Copy>{{staged, target, {}}}),
                         target};
    };
    auto first = make_copy(), second = make_copy();
    std::array<std::shared_ptr<weights::RoutedBackupHostCopy>, 2> work{first.first, second.first};
    WorkerGate callers(work);
    for (const auto& copy : work)
        weights::submit_routed_backup_host_copy(copy);
    callers.open();
    await([&] { return std::ranges::all_of(work, [](const auto& copy) { return copy->reusable(); }); },
          "cooperative worker copies did not acknowledge their queued tasks");
    require(all(first.second, 37) && all(second.second, 37), "cooperative prefetch copies changed payload bytes");
    auto failed = make_copy();
    failed.first->try_run(fail_copy);
    bool propagated = false;
    try {
        failed.first->finish();
    } catch (const std::runtime_error& error) {
        propagated = std::string(error.what()) == "injected backup CPU copy failure";
    }
    require(propagated && all(failed.second, 0xa5), "failed CPU backup published or hid its source error");
    weights::RoutedAdmission::Backup backup{7, failed.second, {}, {}, false};
    backup.host_copy = failed.first;
    bool refused = false;
    try {
        backup.publish_staged();
    } catch (const std::runtime_error&) {
        refused = true;
    }
    require(refused, "failed backup became visible to an immediate source reader");
}
} // namespace routed_backup_detail

inline void verify_routed_backup_host_copy(Device device) {
    routed_backup_detail::readable_before_gpu_retirement(device, true);
    routed_backup_detail::readable_before_gpu_retirement(device, false);
    routed_backup_detail::cpu_lease_after_backup(device);
    for (const unsigned backed : {0u, 2u, 7u}) {
        routed_backup_detail::role_slot_permutation(device, backed, false, false);
        routed_backup_detail::role_slot_permutation(device, backed, false, true);
    }
    routed_backup_detail::role_slot_permutation(device, 2u, true, false);
    routed_backup_detail::prefill_nonmonotonic_slots(device, false);
    routed_backup_detail::prefill_nonmonotonic_slots(device, true);
    routed_backup_detail::exchanges(device, false);
    routed_backup_detail::exchanges(device, true);
    routed_backup_detail::retired_slot_tickets(device);
    routed_backup_detail::idle_packet_admission(device);
    routed_backup_detail::reclaim_completed_upload_source(device, false);
    routed_backup_detail::reclaim_completed_upload_source(device, true);
    routed_backup_detail::idle_packet_completion(device);
    routed_backup_detail::idle_packet_small_then_large(device);
    routed_backup_detail::backup_packet_capacity(device, false, true);
    routed_backup_detail::backup_packet_capacity(device, false, false);
    routed_backup_detail::backup_packet_capacity(device, true, false);
    routed_backup_detail::backup_allocation_padding(device, false);
    routed_backup_detail::backup_allocation_padding(device, true);
    routed_backup_detail::worker_cooperation_and_failure(device);
    std::cout << "Shared staged backup CPU completion, slot ownership, cooperative workers and failure PASS\n";
}
} // namespace tyloi::cuda::test
