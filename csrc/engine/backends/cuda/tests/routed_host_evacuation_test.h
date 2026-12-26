#pragma once

#include "engine/weights/cache/routed_admission.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/cache/routed_images.h"
#include "engine/weights/moe/residency/startup_profile.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/tensor/backend.h"

#include <atomic>
#include <chrono>
#include <future>
#include <iostream>
#include <optional>
#include <stdexcept>
#include <thread>

namespace tyloi::cuda::test {
namespace routed_evacuation_detail {
inline void require(bool ok, const char* message) {
    if (!ok)
        throw std::runtime_error(message);
}
inline std::size_t metric(const weights::RoutedExpertCache& cache, const char* name) {
    for (const auto& [key, value] : cache.metrics())
        if (key == name)
            return std::size_t(value);
    throw std::runtime_error("missing routed evacuation metric");
}
struct Setting {
    const char* key;
    std::optional<std::string> previous;
    Setting(const char* name, const char* value) : key(name), previous(env_value(name)) { env_set(key, value); }
    ~Setting() {
        if (previous)
            env_set(key, previous->c_str());
        else
            env_clear(key);
    }
};
struct Fixture {
    Device device;
    std::shared_ptr<weights::RoutedExpertCache> cache;
    std::vector<std::shared_ptr<weights::RoutedExpertBank>> banks;
    std::shared_ptr<std::atomic_size_t> reads = std::make_shared<std::atomic_size_t>();
    std::size_t payload = 0;
    Fixture(Device target, int roles = 3, int experts = 3)
        : device(target), cache(std::make_shared<weights::RoutedExpertCache>(0, 4u << 20, 0)) {
        constexpr std::array names{"gate", "up", "down"};
        for (int role = 0; role < roles; ++role) {
            auto bank = std::make_shared<weights::RoutedExpertBank>();
            bank->cache = cache;
            bank->target = device;
            bank->experts = experts;
            bank->name = "model.block.0.moe." + std::string(names[role]) + ".weight";
            bank->image_offsets.push_back(0);
            for (int expert = 0; expert < experts; ++expert)
                bank->image_offsets.push_back(bank->image_offsets.back() + (role + 2) * (expert + 1) * 4096);
            const auto length = bank->total_bytes();
            bank->source_id = cache->register_source(
                bank,
                [counter = reads, length, role](std::uint64_t offset, std::byte* output, std::size_t count) {
                    if (offset > length || count > length - offset)
                        throw std::out_of_range("evacuation source range");
                    counter->fetch_add(1);
                    for (std::size_t i = 0; i < count; ++i)
                        output[i] = std::byte(((offset + i) * 13 + role * 29) % 251);
                },
                {});
            payload += length;
            banks.push_back(std::move(bank));
        }
        // Read the source once into the ordinary public RAM cache, with no
        // GPU admission or private representation-specific cache involved.
        cache->prime_sources(device, 0, {});
        require(cache->resident_bytes() == 0 && metric(*cache, "ram_expert_payload_bytes") == payload &&
                    cache->uncovered_bytes(device) == 0,
                "evacuation fixture did not start with unique RAM images");
        cache->resize(payload);
    }
    const void* verify_prepared(weights::RoutedImages& result, std::size_t role, std::int64_t expert) {
        result.wait();
        const auto address = result.images.front().data_ptr();
        auto host = result.images.front().to(kCPU);
        const auto offset = banks[role]->offset(expert);
        for (std::size_t i = 0; i < host.nbytes(); ++i)
            require(host.data_ptr<std::byte>()[i] == std::byte(((offset + i) * 13 + role * 29) % 251),
                    "RAM evacuation changed expert image bytes");
        result.wait_for_uploads();
        result.retire();
        return address;
    }
    const void* verify(std::size_t role, std::int64_t expert, bool admit = false) {
        auto result = cache->prepare(*banks.at(role), {&expert, 1}, nullptr, admit);
        return verify_prepared(result, role, expert);
    }
    void verify_all() {
        for (std::size_t role = 0; role < banks.size(); ++role)
            for (std::int64_t expert = 0; expert < banks[role]->experts; ++expert)
                verify(role, expert);
    }
};

// A producer fence makes pending DMA observable without sleeping on the GPU
// or inventing a transfer failure hook. Every timeout opens it before joining.
struct ProducerGate {
    std::atomic<bool> open{false};
    static void CUDART_CB run(void* opaque) {
        auto& gate = *static_cast<ProducerGate*>(opaque);
        gate.open.wait(false, std::memory_order_acquire);
    }
    void release() noexcept {
        open.store(true, std::memory_order_release);
        open.notify_all();
    }
    ~ProducerGate() { release(); }
};
struct OpenBeforeJoin {
    ProducerGate& gate;
    ~OpenBeforeJoin() { gate.release(); }
};

inline void empty_capacity(Device device, bool mapped, int roles) {
    Setting direct("TYLOINFER_MOE_DIRECT_RAM", mapped ? "1" : "0");
    Fixture f(device, roles);
    const auto read_count = f.reads->load();
    const auto physical = metric(*f.cache, "ram_expert_physical_bytes");
    const auto limit = f.cache->budget();
    if (mapped) {
        int supported = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&supported, cudaDevAttrCanMapHostMemory, device.index));
        if (supported)
            require(metric(*f.cache, "ram_expert_pinned_reserved_bytes") != 0,
                    "mapped evacuation fixture did not allocate a pinned arena");
    }
    if (roles == 2) {
        const auto released = f.cache->reclaim(SIZE_MAX);
        require(released == physical, "evacuation reclaim did not report physical backing release");
    } else
        f.cache->share_host(SIZE_MAX);
    require(f.cache->resident_bytes() == f.payload && f.cache->budget() == limit &&
                metric(*f.cache, "routed_host_evacuated_bytes") == f.payload &&
                metric(*f.cache, "routed_host_evacuated_images") == std::size_t(roles * 3),
            "unused GPU capacity did not receive the existing RAM images within its budget");
    require(metric(*f.cache, "ram_expert_payload_bytes") == 0 && metric(*f.cache, "ram_expert_physical_bytes") == 0 &&
                metric(*f.cache, "ram_expert_pinned_reserved_bytes") == 0,
            "completed evacuation retained RAM payload or pinned physical backing");
    f.verify_all();
    require(f.reads->load() == read_count, "RAM evacuation or its consumers reread the source");
}

inline void duplicates_and_no_room(Device device) {
    Setting direct("TYLOINFER_MOE_DIRECT_RAM", "0");
    for (const bool full : {false, true}) {
        Fixture f(device, 1);
        if (full)
            f.cache->resize(f.banks[0]->bytes(0));
        const auto hot = f.verify(0, 0, true);
        const auto reads = f.reads->load(), budget = f.cache->budget();
        f.cache->share_host(SIZE_MAX);
        require(f.cache->budget() == budget && f.verify(0, 0) == hot && f.reads->load() == reads,
                "RAM pressure changed a hot GPU address, read its source or expanded the cache budget");
        const auto moved = full ? 0 : f.payload - f.banks[0]->bytes(0);
        require(metric(*f.cache, "routed_host_evacuated_bytes") == moved &&
                    metric(*f.cache, "routed_unique_d2h_bytes") == 0,
                "RAM duplicate priority or no-exchange evacuation accounting changed");
        require(metric(*f.cache, "ram_expert_physical_bytes") == 0,
                "RAM pressure kept a completed upload's source owner");
    }
    Fixture f(device, 1);
    const auto context = default_context(device.index);
    const auto previous = context->memory_stats().limit;
    const auto anchor = cuda::full({256}, 7, TensorOptions{}.device(device).dtype(kUInt8));
    context->reclaim_idle_memory();
    const auto live = std::max(context->memory_stats().allocated, context->local_memory_usage());
    context->set_memory_limit(live);
    try {
        require(context->available_routed_weight_memory(0) == 0, "physical-cap fixture still has idle routed pages");
        const auto reads = f.reads->load(), budget = f.cache->budget();
        f.cache->share_host(SIZE_MAX);
        require(f.cache->resident_bytes() == 0 && f.cache->budget() == budget &&
                    metric(*f.cache, "routed_host_evacuated_bytes") == 0 && f.reads->load() == reads,
                "logical free slots bypassed physical admission or caused source reads");
    } catch (...) {
        context->set_memory_limit(previous);
        throw;
    }
    context->set_memory_limit(previous);
}

inline void pending_and_replaced(Device device, int mutation) {
    Setting direct("TYLOINFER_MOE_DIRECT_RAM", "0");
    Fixture f(device, 1, 1);
    auto& executor = Executor::current();
    const auto producer = stream_from_pool(false, device.index);
    ProducerGate gate;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaLaunchHostFunc(producer.stream(), &ProducerGate::run, &gate));
    const auto before = metric(*f.cache, "ram_expert_physical_bytes");
    const auto reads = f.reads->load();
    std::atomic<int> pressure_phase{0}, inspect_phase{0};
    std::optional<weights::RoutedImages> concurrent;
    auto pressure = std::async(std::launch::async, [&] {
        pressure_phase = 1;
        const auto execution = executor.enter(device.index);
        const StreamGuard stream(producer);
        pressure_phase = 2;
        f.cache->share_host(SIZE_MAX);
        pressure_phase = 3;
    });
    OpenBeforeJoin release_on_error{gate};
    auto inspect = std::async(std::launch::async, [&] {
        inspect_phase = 1;
        const auto execution = executor.enter(device.index);
        inspect_phase = 2;
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (f.cache->resident_bytes() != f.payload) {
            if (std::chrono::steady_clock::now() >= deadline)
                throw std::runtime_error("evacuation never published its pending upload");
            std::this_thread::yield();
        }
        inspect_phase = 3;
        require(metric(*f.cache, "ram_expert_payload_bytes") == f.payload &&
                    metric(*f.cache, "ram_expert_physical_bytes") == before &&
                    metric(*f.cache, "routed_host_evacuated_bytes") == 0,
                "evacuation dropped unique RAM before its upload completed");
        inspect_phase = 4;
        {
            auto available = f.cache->lock_residency();
        }
        inspect_phase = 5;
        if (mutation) {
            if (mutation == 3)
                f.cache->reclaim_duplicates(SIZE_MAX);
            inspect_phase = 6;
            f.cache->resize(0);
            inspect_phase = 7;
            if (mutation == 2) {
                f.cache->resize(f.payload);
                inspect_phase = 8;
                const std::int64_t expert = 0;
                concurrent.emplace(f.cache->prepare(*f.banks[0], {&expert, 1}, nullptr, true));
            } else if (mutation == 3) {
                const std::int64_t expert = 0;
                concurrent.emplace(f.cache->prepare(*f.banks[0], {&expert, 1}, nullptr, false));
            }
            // Preparation must access the CPU source and publish replacement
            // storage while the original upload is pending. CPU readback of
            // its GPU bytes is checked after opening the producer below.
            require(f.reads->load() == reads, "pending replacement reread its retained RAM source");
        }
        inspect_phase = 9;
    });
    const bool unlocked = inspect.wait_for(std::chrono::seconds(6)) == std::future_status::ready;
    if (!unlocked)
        std::cerr << "evacuation_pending mutation=" << mutation << " pressure_phase=" << pressure_phase.load()
                  << " inspect_phase=" << inspect_phase.load() << '\n';
    gate.release();
    try {
        inspect.get();
        pressure.get();
    } catch (...) {
        pressure.wait();
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(producer.stream()));
        throw;
    }
    require(unlocked, "RAM evacuation waited for DMA while holding cache or residency locks");
    if (concurrent) {
        f.verify_prepared(*concurrent, 0, 0);
        concurrent.reset();
    }
    if (!mutation) {
        require(metric(*f.cache, "ram_expert_physical_bytes") == 0 &&
                    metric(*f.cache, "routed_host_evacuated_bytes") == f.payload,
                "completed pending evacuation did not release its last RAM owner");
    } else {
        require(metric(*f.cache, "ram_expert_payload_bytes") == f.payload &&
                    metric(*f.cache, "routed_host_evacuated_bytes") == 0 &&
                    f.cache->resident_bytes() == (mutation == 2 ? f.payload : 0),
                "concurrent replacement lost RAM, removed another GPU image or reported a false evacuation");
        f.cache->resize(f.payload);
        if (mutation == 3) {
            // Both LRU handles were removed while DMA was pending. The
            // existing admission source lease must still serve this request.
            f.verify(0, 0, true);
            f.cache->restore_decode(device, 0, false);
        }
        f.cache->share_host(SIZE_MAX);
        require(metric(*f.cache, "ram_expert_physical_bytes") == 0,
                "interrupted evacuation could not release RAM on a later retry");
    }
    f.verify_all();
    require(f.reads->load() == reads, "interrupted evacuation or retry reread the source");
}

inline void opportunistic_scope(Device device) {
    require(RoutedWeightAllocationScope::retry_enabled(), "ordinary allocations unexpectedly disabled retries");
    {
        const RoutedWeightAllocationScope outer(true, false);
        require(!RoutedWeightAllocationScope::retry_enabled(), "opportunistic allocation enabled retries");
        {
            const RoutedWeightAllocationScope nested;
            require(!RoutedWeightAllocationScope::retry_enabled(), "nested default scope enabled outer retries");
        }
        {
            const RoutedWeightAllocationScope nested(false, true);
            require(!RoutedWeightAllocationScope::retry_enabled(), "disabled nested scope cancelled retry policy");
        }
    }
    require(RoutedWeightAllocationScope::retry_enabled(), "opportunistic scope did not restore retry policy");
    Setting direct("TYLOINFER_MOE_DIRECT_RAM", "0");
    Fixture f(device, 1, 1);
    const auto address = f.verify(0, 0, true);
    const auto context = default_context(device.index);
    const auto previous = context->memory_stats().limit;
    context->reclaim_idle_memory();
    const auto limit = std::max(context->memory_stats().allocated, context->local_memory_usage()) + (8u << 20);
    context->set_memory_limit(limit);
    const auto producer = stream_from_pool(false, device.index);
    ProducerGate gate;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaLaunchHostFunc(producer.stream(), &ProducerGate::run, &gate));
    auto& executor = Executor::current();
    auto rejected = std::async(std::launch::async, [&] {
        const auto execution = executor.enter(device.index);
        const RoutedWeightAllocationScope outer(true, false), nested;
        try {
            context->check_memory_limit(limit + 1);
        } catch (const ResourceExhausted&) {
            return true;
        }
        return false;
    });
    const bool immediate = rejected.wait_for(std::chrono::seconds(5)) == std::future_status::ready;
    gate.release();
    bool failed = false;
    try {
        failed = rejected.get();
    } catch (...) {
        context->set_memory_limit(previous);
        throw;
    }
    context->set_memory_limit(previous);
    require(immediate && failed && f.verify(0, 0) == address,
            "opportunistic budget rejection synchronized unrelated work or replaced a live GPU image");
}

inline void deferred_publication_retry(Device device) {
    Setting direct("TYLOINFER_MOE_DIRECT_RAM", "0");
    Fixture f(device, 1, 1);
    const std::array<const weights::RoutedExpertBank*, 2> roles{f.banks[0].get(), f.banks[0].get()};
    std::size_t pageable = 0;
    auto source = f.cache->retain_ram_expert(roles, 0, pageable);
    require(source[0] != nullptr, "deferred failure fixture lost its public RAM source");
    using Admission = weights::RoutedAdmission;
    for (const bool fail_publish : {false, true}) {
        Admission admission;
        Admission::Candidate candidate{0, 0, 0.f, true, {}};
        const auto bytes = f.banks[0]->bytes(0);
        candidate.images.push_back(
            {std::uint64_t(f.banks[0]->source_id) << 32, bytes, weights::routed_upload_stride(bytes), true, false});
        std::vector<Admission::Change> published;
        int rollbacks = 0;
        const auto submit = [&](bool fail) {
            return admission.admit(
                std::span{&candidate, 1}, device, bytes, bytes, 0, 4u << 20,
                [&](const auto&) {
                    if (fail && !fail_publish)
                        throw std::runtime_error("evacuation retain failure");
                    return Admission::Source{source[0].get(), nullptr, source[0]};
                },
                [](const auto&) { return DenseTensor{}; }, [](const auto&) { return Admission::Backup{}; },
                [&](std::span<const Admission::Change> changes) {
                    published.assign(changes.begin(), changes.end());
                    if (fail && fail_publish)
                        throw std::runtime_error("evacuation publish failure");
                },
                [&](auto) {
                    ++rollbacks;
                    published.clear();
                },
                1, false, 0, 4u << 20, [](auto, const auto&) { return std::array<std::size_t, 3>{0, 4u << 20, 0}; },
                [](auto&) {}, nullptr, nullptr, {}, true);
        };
        bool rejected = false;
        try {
            submit(true);
        } catch (const std::runtime_error& error) {
            rejected = std::string(error.what()) ==
                       (fail_publish ? "evacuation publish failure" : "evacuation retain failure");
        }
        require(rejected && published.empty() && rollbacks == int(fail_publish) &&
                    metric(*f.cache, "ram_expert_payload_bytes") == f.payload,
                "deferred admission failure lost RAM or left a partial publication");
        const auto reads = f.reads->load();
        f.verify_all();
        require(f.reads->load() == reads && submit(false) == bytes && published.size() == 1,
                "deferred admission could not reuse its original source after failure");
        published[0].ready->wait();
        const auto host = published[0].target.narrow(0, 0, bytes).to(kCPU);
        for (std::size_t i = 0; i < bytes; ++i)
            require(host.data_ptr<std::byte>()[i] == std::byte(i * 13 % 251),
                    "deferred admission retry uploaded incomplete source bytes");
        // Force collect after DMA completion but before the pressure owner
        // decides whether its GPU target survived. This lease must remain
        // addressable even if the host LRU handle disappears in that interval.
        const auto key = published[0].incoming;
        const auto cpu_owner = std::make_shared<DenseTensor>(host);
        admission.retain_host_source({key, host, cpu_owner, published[0].ready});
        int collected = 0;
        admission.collect([&](const auto&) {
            ++collected;
            return true;
        });
        require(collected == 0 && admission.backup_source(key, nullptr).get() == cpu_owner.get(),
                "collect retired a completed evacuation source before its owner validated the target");
        admission.finish_host_source(key, cpu_owner.get(), true);
        admission.collect([&](const auto&) {
            ++collected;
            return false;
        });
        require(collected == 1 && admission.completed_backup(key).get() == cpu_owner.get(),
                "an interrupted evacuation source was not collectable under its existing RAM lease");
        admission.finish_host_source(key, cpu_owner.get(), false);
        require(!admission.has_backup(key) && !admission.completed_backup(key),
                "finished evacuation retained its source lease");
        admission.retire_upload(published[0].ready);
    }
}
} // namespace routed_evacuation_detail

inline void verify_routed_host_evacuation(Device device) {
    using namespace routed_evacuation_detail;
    opportunistic_scope(device);
    // The optional migration requires allocation without a device-wide wait.
    if (!default_context(device.index)->supports_async_allocations())
        return;
    for (const bool mapped : {false, true})
        for (const int roles : {1, 2, 3})
            empty_capacity(device, mapped, roles);
    duplicates_and_no_room(device);
    for (const int mutation : {0, 1, 2, 3})
        pending_and_replaced(device, mutation);
    deferred_publication_retry(device);
    std::cout << "Public RAM-to-free-VRAM evacuation, physical release, no-exchange, pending/replaced failure retry "
                 "and allocation scope PASS\n";
}
} // namespace tyloi::cuda::test
