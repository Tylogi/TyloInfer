#include "routed_backup_fixture.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/weights/cache/routed_admission.h"
#include "engine/memory/host.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/cache/routed_images.h"
#include "engine/backends/cuda/native/env.h"
#include <atomic>
#include <string_view>

namespace tyloi::cuda::test::routed_backup_detail {
void readable_before_gpu_retirement(Device device, bool staged) {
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
} // namespace tyloi::cuda::test::routed_backup_detail
