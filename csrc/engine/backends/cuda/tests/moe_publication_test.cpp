#include "engine/backends/cuda/kernels/moe/routed_snapshot.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/kernels/projection/gguf/input.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/kernels/projection/gguf/routes/expert_copy.h"
#include "engine/weights/cache/routed_upload_slots.h"
#include <cuda_fp16.h>
#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <vector>

namespace {
void run_upload_slot_reuse() {
    using tyloi::weights::RoutedUploadSlots;
    RoutedUploadSlots slots;
    constexpr std::size_t page = 256;
    slots.plan({{3, page}, {1, 2 * page}, {2, page}}, 0, 4 * page, page);
    slots.find(2)->available = true;
    slots.find(3)->available = true;
    slots.plan({{4, page}, {2, page}}, 0, 4 * page, page);
    if (!slots.find(2)->available || slots.find(2)->offset != 2 * page || slots.find(4)->available ||
        slots.find(4)->offset != 0 || slots.find(3))
        throw std::runtime_error("routed upload did not retain only the requested old slot");
    slots.plan({{2, page}, {5, 3 * page}}, 0, 4 * page, page);
    if (slots.find(2)->available || slots.find(2)->offset != 0 || slots.find(5)->offset != page)
        throw std::runtime_error("fragmented routed upload did not replace the entire plan");
    slots.find(2)->available = true;
    slots.plan({{2, page}}, 3 * page, page, page);
    if (slots.find(2)->available || slots.find(2)->offset != 3 * page)
        throw std::runtime_error("short routed upload tail retained a slot from another region");
    slots.advance();
    slots.advance();
    if (slots.find(2))
        throw std::runtime_error("routed upload retained a slot across an untouched tile");
}

void check(cudaError_t status) {
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}
struct Stream {
    cudaStream_t value = nullptr;
    Stream() { check(cudaStreamCreateWithFlags(&value, cudaStreamNonBlocking)); }
    ~Stream() {
        if (value)
            cudaStreamDestroy(value);
    }
};
struct Device {
    void* value = nullptr;
    explicit Device(std::size_t bytes) { check(cudaMalloc(&value, std::max<std::size_t>(bytes, 1))); }
    ~Device() {
        if (value)
            cudaFree(value);
    }
};
struct Mapped {
    unsigned char* host = nullptr;
    unsigned char* device = nullptr;
    explicit Mapped(std::size_t bytes) {
        void* allocation = nullptr;
        check(cudaHostAlloc(&allocation, bytes, cudaHostAllocMapped));
        host = static_cast<unsigned char*>(allocation);
        void* alias = nullptr;
        const auto status = cudaHostGetDevicePointer(&alias, host, 0);
        if (status != cudaSuccess) {
            cudaFreeHost(host);
            host = nullptr;
            check(status);
        }
        device = static_cast<unsigned char*>(alias);
        std::memset(host, 0xa5, bytes);
    }
    ~Mapped() {
        if (host)
            cudaFreeHost(host);
    }
};
struct Graph {
    cudaGraph_t value = nullptr;
    cudaGraphExec_t executable = nullptr;
    ~Graph() {
        if (executable)
            cudaGraphExecDestroy(executable);
        if (value)
            cudaGraphDestroy(value);
    }
};
void await(std::atomic_ref<std::uint32_t> flag, cudaStream_t stream) {
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (!flag.load(std::memory_order_acquire)) {
        // Query submits deferred command batches without joining the stream.
        const auto status = cudaStreamQuery(stream);
        if (status != cudaErrorNotReady)
            check(status);
        if (std::chrono::steady_clock::now() > deadline)
            throw std::runtime_error("Mapped publication timed out");
    }
}
void run(int input_count, int route_count) {
    Stream stream;
    Device input(std::size_t(input_count) * 2), routes(std::size_t(route_count) * 4);
    const auto payload_bytes = std::size_t(input_count + route_count) * 4;
    Mapped mapped(128 + payload_bytes + 32);
    auto ready = std::atomic_ref<std::uint32_t>(*reinterpret_cast<std::uint32_t*>(mapped.host));
    auto notified = std::atomic_ref<std::uint32_t>(*reinterpret_cast<std::uint32_t*>(mapped.host + 64));
    Graph graph;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    tyloi::cuda::moe_publish_routes(
        input.value, static_cast<const std::int32_t*>(routes.value), reinterpret_cast<float*>(mapped.device + 128),
        reinterpret_cast<std::int32_t*>(mapped.device + 128 + std::size_t(input_count) * 4),
        reinterpret_cast<std::uint32_t*>(mapped.device), input_count, route_count, stream.value);
    tyloi::cuda::signal_mapped_flag(reinterpret_cast<std::uint32_t*>(mapped.device + 64), stream.value);
    check(cudaStreamEndCapture(stream.value, &graph.value));
    check(cudaGraphInstantiate(&graph.executable, graph.value, 0));
    std::vector<__half> values(input_count);
    std::vector<std::int32_t> ids(route_count);
    for (int epoch = 1; epoch <= 16; ++epoch) {
        for (int i = 0; i < input_count; ++i)
            values[i] = __float2half_rn(float((i * 17 + epoch * 31) % 1023) / 128.f);
        for (int i = 0; i < route_count; ++i)
            ids[i] = i * 43 + epoch * 19;
        ready.store(0, std::memory_order_release);
        notified.store(0, std::memory_order_release);
        if (input_count)
            check(cudaMemcpyAsync(input.value, values.data(), values.size() * 2, cudaMemcpyHostToDevice, stream.value));
        if (route_count)
            check(cudaMemcpyAsync(routes.value, ids.data(), ids.size() * 4, cudaMemcpyHostToDevice, stream.value));
        check(cudaGraphLaunch(graph.executable, stream.value));
        await(ready, stream.value);
        const auto* actual_input = reinterpret_cast<const float*>(mapped.host + 128);
        const auto* actual_routes =
            reinterpret_cast<const std::int32_t*>(mapped.host + 128 + std::size_t(input_count) * 4);
        for (int i = 0; i < input_count; ++i)
            if (actual_input[i] != __half2float(values[i]))
                throw std::runtime_error("Input was published before its payload became visible");
        for (int i = 0; i < route_count; ++i)
            if (actual_routes[i] != ids[i])
                throw std::runtime_error("Routes were published before their payload became visible");
        await(notified, stream.value);
        check(cudaStreamSynchronize(stream.value));
        for (int i = 0; i < 32; ++i)
            if (mapped.host[128 + payload_bytes + i] != 0xa5)
                throw std::runtime_error("Mapped publication overwrote its destination guard");
    }
}
void run_acquire(int count) {
    Stream stream;
    const auto input_bytes = std::size_t(count) * sizeof(__half);
    const auto output_offset = 256 + ((input_bytes + 15) & ~std::size_t(15));
    Mapped mapped(output_offset + std::size_t(count) * 4 + 32);
    auto ready = std::atomic_ref<std::uint32_t>(*reinterpret_cast<std::uint32_t*>(mapped.host));
    auto started = std::atomic_ref<std::uint32_t>(*reinterpret_cast<std::uint32_t*>(mapped.host + 64));
    auto returned = std::atomic_ref<std::uint32_t>(*reinterpret_cast<std::uint32_t*>(mapped.host + 128));
    auto* input = reinterpret_cast<__half*>(mapped.host + 256);
    const auto* output = reinterpret_cast<const float*>(mapped.host + output_offset);
    Graph graph;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    tyloi::cuda::signal_mapped_flag(reinterpret_cast<std::uint32_t*>(mapped.device + 64), stream.value);
    tyloi::cuda::wait_mapped_flag(reinterpret_cast<std::uint32_t*>(mapped.device), stream.value);
    tyloi::cuda::moe_publish_routes(mapped.device + 256, nullptr,
                                    reinterpret_cast<float*>(mapped.device + output_offset), nullptr,
                                    reinterpret_cast<std::uint32_t*>(mapped.device + 128), count, 0, stream.value);
    check(cudaStreamEndCapture(stream.value, &graph.value));
    check(cudaGraphInstantiate(&graph.executable, graph.value, 0));
    for (int epoch = 1; epoch <= 16; ++epoch) {
        ready.store(0, std::memory_order_release);
        started.store(0, std::memory_order_release);
        returned.store(0, std::memory_order_release);
        try {
            check(cudaGraphLaunch(graph.executable, stream.value));
            await(started, stream.value);
            for (int i = 0; i < count; ++i)
                input[i] = __float2half_rn(float((i * 19 + epoch * 13) % 1023) / 128.f);
            ready.store(1, std::memory_order_release);
            await(returned, stream.value);
            for (int i = 0; i < count; ++i)
                if (output[i] != __half2float(input[i]))
                    throw std::runtime_error("GPU acquired a stale mapped input");
            check(cudaStreamSynchronize(stream.value));
        } catch (...) {
            ready.store(1, std::memory_order_release);
            (void)cudaStreamSynchronize(stream.value);
            throw;
        }
    }
}
template <class Id> void run_address_snapshot(std::uint32_t admission, int banks) {
    Stream stream;
    constexpr std::size_t experts = 4;
    constexpr std::uint64_t guard = 0xa5a5a5a5a5a5a5a5ULL;
    constexpr std::array<Id, 4> selected{3, 1, 3, 0};
    Mapped mapped(128 + 3 * experts * sizeof(std::uint64_t));
    Device ids(sizeof(selected)), table(3 * experts * sizeof(std::uint64_t));
    auto* host = reinterpret_cast<std::uint64_t*>(mapped.host + 128);
    for (std::size_t index = 0; index < 3 * experts; ++index)
        host[index] = 100 + index;
    *reinterpret_cast<std::uint32_t*>(mapped.host) = admission;
    check(cudaMemcpyAsync(ids.value, selected.data(), sizeof(selected), cudaMemcpyHostToDevice, stream.value));
    check(cudaMemsetAsync(table.value, 0xa5, 3 * experts * sizeof(std::uint64_t), stream.value));
    tyloi::cuda::snapshot_routed_addresses(reinterpret_cast<const std::uint64_t*>(mapped.device + 128),
                                           static_cast<std::uint64_t*>(table.value), static_cast<const Id*>(ids.value),
                                           selected.size(), experts, stream.value,
                                           reinterpret_cast<const std::uint32_t*>(mapped.device), banks);
    std::array<std::uint64_t, 3 * experts> output{};
    check(cudaMemcpyAsync(output.data(), table.value, sizeof(output), cudaMemcpyDeviceToHost, stream.value));
    check(cudaStreamSynchronize(stream.value));
    for (std::size_t index = 0; index < output.size(); ++index) {
        const bool requested =
            index < banks * experts &&
            std::find(selected.begin(), selected.end(), static_cast<std::int64_t>(index % experts)) != selected.end();
        const auto expected = requested ? (admission == 1 ? host[index] : 0) : guard;
        if (output[index] != expected)
            throw std::runtime_error("Mapped expert address snapshot used an invalid bank or admission flag");
    }
}

void run_cached_resident_views() {
    using namespace tyloi::cuda::gguf;
    Stream stream;
    constexpr std::int64_t experts = 4;
    constexpr std::int32_t expert = 1;
    constexpr std::size_t table_bytes = 3 * experts * sizeof(std::uint64_t);
    Mapped source(table_bytes + sizeof(std::uint64_t));
    Mapped published(2 * sizeof(std::uint32_t));
    Device table(table_bytes), cached(experts * sizeof(std::uint64_t));
    Device id(sizeof(expert)), wide(sizeof(std::int64_t));
    check(cudaMemsetAsync(cached.value, 0, experts * sizeof(std::uint64_t), stream.value));
    check(cudaMemcpyAsync(id.value, &expert, sizeof(expert), cudaMemcpyHostToDevice, stream.value));
    auto* host = reinterpret_cast<std::uint64_t*>(source.host);
    auto& generation = host[3 * experts];
    for (std::uint64_t pass = 1; pass <= 3; ++pass) {
        std::memset(published.host, 0, 2 * sizeof(std::uint32_t));
        generation = pass == 3 ? 2 : 1;
        for (std::size_t index = 0; index < 3 * experts; ++index)
            host[index] = pass * 100 + index;
        if (!tyloi::cuda::try_prepare_resident_routes(
                reinterpret_cast<const std::uint64_t*>(source.device), static_cast<std::uint64_t*>(table.value),
                static_cast<const std::int32_t*>(id.value), static_cast<std::int64_t*>(wide.value), 1, experts, 1,
                nullptr, stream.value, nullptr, reinterpret_cast<const std::uint64_t*>(source.device + table_bytes),
                static_cast<std::uint64_t*>(cached.value),
                {reinterpret_cast<std::int32_t*>(published.device),
                 reinterpret_cast<std::uint32_t*>(published.device) + 1}))
            throw std::runtime_error("resident view caching rejected one route");
        std::array<std::uint64_t, 3 * experts> actual{};
        check(cudaMemcpyAsync(actual.data(), table.value, sizeof(actual), cudaMemcpyDeviceToHost, stream.value));
        check(cudaStreamSynchronize(stream.value));
        if (*reinterpret_cast<const std::int32_t*>(published.host) != expert ||
            reinterpret_cast<const std::uint32_t*>(published.host)[1] != 1)
            throw std::runtime_error("resident preparation did not publish the original route");
        for (std::size_t role = 0; role < 3; ++role) {
            const auto index = role * experts + expert;
            const auto expected = (pass == 2 ? 1 : pass) * 100 + index;
            if (actual[index] != expected)
                throw std::runtime_error("resident view cache used the wrong generation");
        }
    }
}

void run_wide_resident_publication() {
    using namespace tyloi::cuda;
    constexpr std::int64_t experts = 4;
    constexpr std::array<std::int64_t, 5> initial{1, -1, INT64_C(1) << 35, 1, 3};
    constexpr auto table_bytes = 3 * experts * sizeof(std::uint64_t);
    constexpr auto route_bytes = sizeof(initial);
    Stream stream;
    Mapped source(table_bytes + sizeof(std::uint64_t)), published(route_bytes + 8);
    Device table(table_bytes), cached(experts * sizeof(std::uint64_t)), ids(route_bytes);
    check(cudaMemsetAsync(cached.value, 0, experts * sizeof(std::uint64_t), stream.value));
    auto* host = reinterpret_cast<std::uint64_t*>(source.host);
    auto* ready = reinterpret_cast<std::uint32_t*>(published.host + route_bytes);
    Graph graph;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    if (!try_prepare_resident_routes_cached(
            reinterpret_cast<const std::uint64_t*>(source.device), static_cast<std::uint64_t*>(table.value),
            static_cast<const std::int64_t*>(ids.value), initial.size(), experts, 1, nullptr, stream.value, nullptr,
            reinterpret_cast<const std::uint64_t*>(source.device + table_bytes),
            static_cast<std::uint64_t*>(cached.value),
            {reinterpret_cast<std::int32_t*>(published.device),
             reinterpret_cast<std::uint32_t*>(published.device + route_bytes), nullptr, true}))
        throw std::runtime_error("wide resident publication rejected its bounded route set");
    check(cudaStreamEndCapture(stream.value, &graph.value));
    check(cudaGraphInstantiate(&graph.executable, graph.value, 0));
    for (int pass = 0; pass < 16; ++pass) {
        auto routes = initial;
        routes[0] = pass % experts;
        routes[1] = -1 - pass;
        routes[2] += pass;
        routes[3] = routes[0];
        host[3 * experts] = 1 + pass / 2;
        for (std::size_t i = 0; i < 3 * experts; ++i)
            host[i] = (1 + pass / 2) * 100 + i;
        std::memset(published.host, 0xa5, route_bytes + 8);
        *ready = 0;
        check(cudaMemcpyAsync(ids.value, routes.data(), route_bytes, cudaMemcpyHostToDevice, stream.value));
        check(cudaGraphLaunch(graph.executable, stream.value));
        await(std::atomic_ref<std::uint32_t>(*ready), stream.value);
        if (std::memcmp(published.host, routes.data(), route_bytes) || ready[1] != 0xa5a5a5a5u)
            throw std::runtime_error("wide resident publication truncated routes or overwrote its guard");
        std::array<std::uint64_t, 3 * experts> actual{};
        check(cudaMemcpyAsync(actual.data(), table.value, table_bytes, cudaMemcpyDeviceToHost, stream.value));
        check(cudaStreamSynchronize(stream.value));
        for (const auto expert : routes)
            if (expert >= 0 && expert < experts)
                for (int role = 0; role < 3; ++role)
                    if (actual[role * experts + expert] != host[role * experts + expert])
                        throw std::runtime_error("wide resident publication used a stale address generation");
    }
}

template <class Id>
void run_resident_group_geometry(int slots, int capacity, bool timing = false, bool group_only = false) {
    using namespace tyloi::cuda;
    constexpr int experts = 37;
    constexpr std::size_t table_bytes = 3 * experts * sizeof(std::uint64_t);
    Stream stream;
    Mapped mapped(table_bytes + sizeof(std::uint64_t));
    Device table(table_bytes), cached(experts * sizeof(std::uint64_t));
    Device ids(std::max(1, slots) * sizeof(Id)), wide(std::max(1, slots) * sizeof(std::int64_t));
    Device groups((slots + 2) * sizeof(RouteGroup));
    auto* addresses = reinterpret_cast<std::uint64_t*>(mapped.host);
    const auto prepare = [&] {
        if (group_only) {
            auto* output = static_cast<RouteGroup*>(groups.value);
            if constexpr (sizeof(Id) == 8)
                prepare_route_groups(static_cast<const std::int64_t*>(ids.value), slots, capacity, output,
                                     stream.value);
            else
                prepare_route_groups(static_cast<const std::int32_t*>(ids.value),
                                     static_cast<std::int64_t*>(wide.value), slots, capacity, output, stream.value);
            return true;
        }
        if constexpr (sizeof(Id) == 8)
            return try_prepare_resident_routes_cached(
                reinterpret_cast<const std::uint64_t*>(mapped.device), static_cast<std::uint64_t*>(table.value),
                static_cast<const std::int64_t*>(ids.value), slots, experts, capacity,
                static_cast<RouteGroup*>(groups.value), stream.value, nullptr,
                reinterpret_cast<const std::uint64_t*>(mapped.device + table_bytes),
                static_cast<std::uint64_t*>(cached.value), {});
        else
            return try_prepare_resident_routes(
                reinterpret_cast<const std::uint64_t*>(mapped.device), static_cast<std::uint64_t*>(table.value),
                static_cast<const std::int32_t*>(ids.value), static_cast<std::int64_t*>(wide.value), slots, experts,
                capacity, static_cast<RouteGroup*>(groups.value), stream.value, nullptr,
                reinterpret_cast<const std::uint64_t*>(mapped.device + table_bytes),
                static_cast<std::uint64_t*>(cached.value));
    };
    check(cudaMemsetAsync(cached.value, 0, experts * sizeof(std::uint64_t), stream.value));
    Graph graph;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    const int repetitions = timing ? 128 : 1;
    for (int i = 0; i < repetitions; ++i)
        if (!prepare())
            throw std::runtime_error("resident grouping rejected bounded routes");
    check(cudaStreamEndCapture(stream.value, &graph.value));
    check(cudaGraphInstantiate(&graph.executable, graph.value, 0));
    for (int pass = 0; pass < (timing ? 1 : 6); ++pass) {
        std::vector<Id> selected(slots);
        for (int i = 0; i < slots; ++i) {
            selected[i] = pass == 0 ? Id(i) : pass == 1 ? Id(3) : Id((i * 7 + pass) % 11 - 1);
            if constexpr (sizeof(Id) == 8)
                if (pass == 3 && i % 5 == 0)
                    selected[i] = Id(1) << 36;
            if (pass >= 4) {
                const Id edge = slots <= 128 ? 256 : 512;
                selected[i] = i % 3 == 0 ? edge - 1 : i % 3 == 1 ? 0 : (pass == 4 ? edge - 2 : edge);
            }
        }
        addresses[3 * experts] = pass + 1;
        for (int i = 0; i < 3 * experts; ++i)
            addresses[i] = (pass + 1) * 1000 + i;
        if (slots)
            check(
                cudaMemcpyAsync(ids.value, selected.data(), slots * sizeof(Id), cudaMemcpyHostToDevice, stream.value));
        check(cudaMemsetAsync(groups.value, 0xa5, (slots + 2) * sizeof(RouteGroup), stream.value));
        check(cudaMemsetAsync(wide.value, 0xa5, slots * sizeof(std::int64_t), stream.value));
        check(cudaMemsetAsync(table.value, 0xa5, table_bytes, stream.value));
        check(cudaGraphLaunch(graph.executable, stream.value));
        std::vector<RouteGroup> actual(slots + 2);
        std::vector<std::uint64_t> actual_addresses(3 * experts);
        check(cudaMemcpyAsync(actual.data(), groups.value, actual.size() * sizeof(RouteGroup), cudaMemcpyDeviceToHost,
                              stream.value));
        check(cudaMemcpyAsync(actual_addresses.data(), table.value, table_bytes, cudaMemcpyDeviceToHost, stream.value));
        std::vector<std::int64_t> widened(slots);
        if constexpr (sizeof(Id) == 4)
            if (slots)
                check(cudaMemcpyAsync(widened.data(), wide.value, slots * sizeof(std::int64_t), cudaMemcpyDeviceToHost,
                                      stream.value));
        check(cudaStreamSynchronize(stream.value));
        if constexpr (sizeof(Id) == 4)
            if (!std::equal(selected.begin(), selected.end(), widened.begin()))
                throw std::runtime_error("route grouping changed widened IDs");
        for (std::size_t i = 0; !group_only && i < actual_addresses.size(); ++i) {
            const bool selected_expert = std::find(selected.begin(), selected.end(), Id(i % experts)) != selected.end();
            const auto expected = selected_expert ? addresses[i] : UINT64_C(0xa5a5a5a5a5a5a5a5);
            if (actual_addresses[i] != expected)
                throw std::runtime_error("resident grouping changed an unselected address or omitted a projection");
        }
        if (actual[0].count < 0 || actual[0].count > slots)
            throw std::runtime_error("resident grouping produced an invalid count");
        std::vector<std::vector<int>> expected, observed;
        for (int first = 0; first < slots; ++first) {
            int previous = 0;
            for (int i = 0; i < first; ++i)
                previous += selected[i] == selected[first];
            if (previous % capacity)
                continue;
            auto& row = expected.emplace_back();
            for (int i = first; i < slots && row.size() < std::size_t(capacity); ++i)
                if (selected[i] == selected[first])
                    row.push_back(i);
        }
        for (int i = 1; i <= actual[0].count; ++i) {
            const auto& row = actual[i];
            if (row.count < 1 || row.count > capacity)
                throw std::runtime_error("resident grouping overflowed its register tile");
            auto& result = observed.emplace_back();
            for (int j = 0; j < row.count; ++j) {
                const int slot = row.slots[j];
                if (slot < 0 || slot >= slots || selected[slot] != row.expert)
                    throw std::runtime_error("resident grouping changed an expert or route slot");
                result.push_back(slot);
            }
        }
        std::sort(expected.begin(), expected.end());
        std::sort(observed.begin(), observed.end());
        if (expected != observed)
            throw std::runtime_error("resident grouping lost or duplicated a route");
        const auto* guard = reinterpret_cast<const unsigned char*>(&actual.back());
        for (std::size_t i = 0; i < sizeof(RouteGroup); ++i)
            if (guard[i] != 0xa5)
                throw std::runtime_error("resident grouping overwrote its trailing guard");
    }
    if (timing) {
        cudaEvent_t start, end;
        check(cudaEventCreate(&start));
        check(cudaEventCreate(&end));
        for (int i = 0; i < 5; ++i)
            check(cudaGraphLaunch(graph.executable, stream.value));
        check(cudaEventRecord(start, stream.value));
        for (int i = 0; i < 20; ++i)
            check(cudaGraphLaunch(graph.executable, stream.value));
        check(cudaEventRecord(end, stream.value));
        check(cudaEventSynchronize(end));
        float ms = 0;
        check(cudaEventElapsedTime(&ms, start, end));
        check(cudaEventDestroy(start));
        check(cudaEventDestroy(end));
        std::cout << "resident_groups slots=" << slots << " capacity=" << capacity
                  << " us=" << ms * 1000 / (20 * repetitions) << '\n';
    }
}

void run_resident_split_m1() {
    using namespace tyloi::cuda::gguf;
    Stream stream, upload;
    constexpr std::int64_t experts = 4;
    constexpr std::array<std::int32_t, 6> selected{3, 1, 3, -1, 0, experts};
    constexpr std::size_t group_capacity = selected.size() + 1;
    constexpr std::size_t view_bytes = 3 * experts * sizeof(std::uint64_t);
    constexpr std::size_t admission_offset = (view_bytes + experts + 7) & ~std::size_t{7};
    constexpr std::size_t signal_offset = admission_offset + experts * sizeof(std::uint64_t);
    Mapped mapped(signal_offset + 2 * sizeof(std::uint32_t));
    auto* signals = reinterpret_cast<std::uint64_t*>(mapped.host + admission_offset);
    std::fill_n(signals, experts, 0);
    signals[0] = reinterpret_cast<std::uintptr_t>(mapped.device + signal_offset);
    signals[2] = reinterpret_cast<std::uintptr_t>(mapped.device + signal_offset + sizeof(std::uint32_t));
    *reinterpret_cast<std::uint32_t*>(mapped.host + signal_offset + sizeof(std::uint32_t)) = 0;
    Device completion(sizeof(std::uint32_t));
    Device ids(sizeof(selected)), table(3 * experts * sizeof(std::uint64_t));
    Device wide_ids(selected.size() * sizeof(std::int64_t));
    Device resident(group_capacity * sizeof(RouteGroup)), streamed(group_capacity * sizeof(RouteGroup));
    Device masks(2 * sizeof(std::uint32_t));
    check(cudaMemcpyAsync(ids.value, selected.data(), sizeof(selected), cudaMemcpyHostToDevice, stream.value));
    check(cudaMemsetAsync(completion.value, 1, sizeof(std::uint32_t), upload.value));
    check(cudaStreamSynchronize(upload.value));
    Graph graph;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    tyloi::cuda::split_resident_routes_m1(
        reinterpret_cast<const std::uint64_t*>(mapped.device),
        reinterpret_cast<const std::uint8_t*>(mapped.device + view_bytes), static_cast<std::uint64_t*>(table.value),
        static_cast<const std::int32_t*>(ids.value), static_cast<std::int64_t*>(wide_ids.value), selected.size(),
        experts, static_cast<RouteGroup*>(resident.value), static_cast<RouteGroup*>(streamed.value),
        static_cast<std::uint32_t*>(masks.value), stream.value,
        reinterpret_cast<const std::uint64_t*>(mapped.device + admission_offset));
    check(cudaStreamEndCapture(stream.value, &graph.value));
    check(cudaGraphInstantiate(&graph.executable, graph.value, 0));
    auto* host = reinterpret_cast<std::uint64_t*>(mapped.host);
    auto* ready = reinterpret_cast<std::uint8_t*>(mapped.host + view_bytes);
    for (const bool prefer_resident : {true, false}) {
        for (std::size_t i = 0; i < 3 * experts; ++i)
            host[i] = 100 + i;
        std::fill_n(ready, experts, 1);
        // Populated descriptors alone cannot make a pending image readable.
        ready[prefer_resident ? 1 : 3] = 0;
        auto* admission = reinterpret_cast<std::uint32_t*>(mapped.host + signal_offset);
        *admission = 0;
        check(cudaMemcpyAsync(admission, completion.value, sizeof(*admission), cudaMemcpyDeviceToHost, upload.value));
        const auto submitted = cudaStreamQuery(upload.value);
        if (submitted != cudaErrorNotReady)
            check(submitted);
        check(cudaGraphLaunch(graph.executable, stream.value));
        std::array<RouteGroup, group_capacity> hot{}, cold{};
        std::array<std::uint32_t, 2> flags{};
        std::array<std::uint64_t, 3 * experts> addresses{};
        std::array<std::int64_t, selected.size()> widened{};
        check(cudaMemcpyAsync(hot.data(), resident.value, sizeof(hot), cudaMemcpyDeviceToHost, stream.value));
        check(cudaMemcpyAsync(cold.data(), streamed.value, sizeof(cold), cudaMemcpyDeviceToHost, stream.value));
        check(cudaMemcpyAsync(flags.data(), masks.value, sizeof(flags), cudaMemcpyDeviceToHost, stream.value));
        check(cudaMemcpyAsync(addresses.data(), table.value, sizeof(addresses), cudaMemcpyDeviceToHost, stream.value));
        check(cudaMemcpyAsync(widened.data(), wide_ids.value, sizeof(widened), cudaMemcpyDeviceToHost, stream.value));
        check(cudaStreamSynchronize(stream.value));
        if (!std::equal(widened.begin(), widened.end(), selected.begin()))
            throw std::runtime_error("Single-row expert split changed a route ID during conversion");
        const std::uint32_t expected = prefer_resident ? 0b010101 : 0b010010;
        if (flags[0] != expected || flags[1] != (0b010111 ^ expected))
            throw std::runtime_error("Single-row expert split classified a route incorrectly");
        const auto validate = [&](const auto& groups, std::uint32_t mask) {
            int count = 0;
            for (std::size_t slot = 0; slot < selected.size(); ++slot) {
                if (!(mask & (1u << slot)))
                    continue;
                const auto& group = groups[++count];
                if (group.count != 1 || group.expert != selected[slot] || group.slots[0] != slot)
                    throw std::runtime_error("Single-row expert split lost an original slot");
            }
            if (groups[0].count != count)
                throw std::runtime_error("Single-row expert split count differs");
        };
        validate(hot, flags[0]);
        validate(cold, flags[1]);
        for (int group = 1; group <= hot[0].count; ++group) {
            for (int role = 0; role < 3; ++role) {
                const auto index = role * experts + hot[group].expert;
                if (addresses[index] != host[index])
                    throw std::runtime_error("Single-row expert split lost a resident pointer");
            }
        }
    }
}

void run_resident_group_upload() {
    using namespace tyloi::cuda::gguf;
    constexpr std::int64_t experts = 4;
    constexpr auto view_bytes = 3 * experts * sizeof(std::uint64_t);
    constexpr auto signal_offset = view_bytes + experts * sizeof(std::uint64_t);
    constexpr std::array<std::int64_t, 6> selected{0, 1, 3, 0, -1, 3};
    constexpr auto unset = 0xDDDDDDDDDDDDDDDDull;
    Stream compute, upload;
    Mapped mapped(signal_offset + 2 * sizeof(std::uint32_t));
    auto* host = reinterpret_cast<std::uint64_t*>(mapped.host);
    auto* ready = reinterpret_cast<std::uint32_t*>(mapped.host + signal_offset);
    for (std::size_t i = 0; i < 3 * experts; ++i)
        host[i] = 100 + i;
    host[1] = host[experts + 1] = host[2 * experts + 1] = 0;
    std::fill_n(host + 3 * experts, experts, 0);
    host[3 * experts] = reinterpret_cast<std::uintptr_t>(mapped.device + signal_offset);
    host[3 * experts + 2] = reinterpret_cast<std::uintptr_t>(mapped.device + signal_offset + sizeof(*ready));
    const auto* signals = reinterpret_cast<const std::uint64_t*>(mapped.device + view_bytes);
    Device ids(sizeof(selected)), table(view_bytes), groups((selected.size() + 1) * sizeof(RouteGroup));
    Device completion(sizeof(std::uint32_t));
    check(cudaMemcpyAsync(ids.value, selected.data(), sizeof(selected), cudaMemcpyHostToDevice, compute.value));
    check(cudaMemsetAsync(completion.value, 1, sizeof(std::uint32_t), upload.value));
    for (const bool fused : {true, false}) {
        ready[0] = ready[1] = 0;
        check(cudaMemsetAsync(table.value, 0xDD, view_bytes, compute.value));
        check(cudaMemcpyAsync(ready, completion.value, sizeof(*ready), cudaMemcpyDeviceToHost, upload.value));
        check(cudaStreamSynchronize(upload.value));
        const auto* mapped_views = reinterpret_cast<const std::uint64_t*>(mapped.device);
        auto* addresses = static_cast<std::uint64_t*>(table.value);
        const auto* routes = static_cast<const std::int64_t*>(ids.value);
        if (fused) {
            if (!tyloi::cuda::try_prepare_resident_routes(mapped_views, addresses, routes, selected.size(), experts, 2,
                                                          static_cast<RouteGroup*>(groups.value), nullptr, nullptr,
                                                          compute.value, signals))
                throw std::runtime_error("Resident group did not use the legal fused launch");
        } else {
            snapshot_routed_addresses(mapped_views, addresses, routes, selected.size(), experts, compute.value, nullptr,
                                      3, nullptr, signals);
        }
        std::array<std::uint64_t, 3 * experts> output;
        check(cudaMemcpyAsync(output.data(), table.value, view_bytes, cudaMemcpyDeviceToHost, compute.value));
        check(cudaStreamSynchronize(compute.value));
        for (std::size_t i = 0; i < output.size(); ++i)
            if (output[i] != (i % experts == 2 ? unset : host[i]))
                throw std::runtime_error("Batch resident preparation changed a selected or skipped expert");
    }
}

void run_expert_copy_plan(std::size_t descriptors) {
    using namespace tyloi::cuda;
    using namespace tyloi::cuda::gguf;
    constexpr std::size_t bytes = 37;
    constexpr std::size_t stride = 48;
    const std::size_t operator_offset = descriptors == 1 ? 16 : 3;
    constexpr std::size_t operator_storage = 64;
    constexpr unsigned char untouched = 0xcd;
    const auto capacity = expert_copy_descriptors(descriptors > 1, descriptors, 1);
    Stream stream;
    Mapped ready(128), packet(expert_copy_bytes(capacity)), operator_source(operator_storage);
    std::vector<std::unique_ptr<Mapped>> sources;
    Device plan(expert_copy_bytes(capacity)), destination(descriptors * stride), operator_target(operator_storage);
    auto* cards = reinterpret_cast<std::uint64_t*>(packet.host);
    cards[0] = descriptors;
    cards[1] = descriptors * stride;
    for (std::size_t i = 0; i < descriptors; ++i) {
        auto& source = sources.emplace_back(std::make_unique<Mapped>(bytes));
        auto* descriptor = cards + 4 + 4 * i;
        descriptor[0] = reinterpret_cast<std::uintptr_t>(destination.value) + i * stride;
        descriptor[1] = reinterpret_cast<std::uintptr_t>(source->device);
        descriptor[2] = i * stride;
        descriptor[3] = bytes;
    }
    StreamPlanSnapshot snapshot;
    snapshot.ready = reinterpret_cast<const std::uint32_t*>(ready.device);
    snapshot.mapped = packet.device;
    snapshot.snapshot = plan.value;
    snapshot.cancelled = reinterpret_cast<const std::uint32_t*>(packet.device) + 4;
    snapshot.capacity = capacity;
    snapshot.operator_payload = {static_cast<const unsigned char*>(operator_source.device) + operator_offset,
                                 static_cast<unsigned char*>(operator_target.value) + operator_offset, bytes};
    Graph graph;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    snapshot_stream_plan(snapshot, stream.value);
    moe_copy_mapped(plan.value, static_cast<const std::uint32_t*>(plan.value) + 4, 1, 64, stream.value);
    check(cudaGetLastError());
    check(cudaStreamEndCapture(stream.value, &graph.value));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graph.value, nullptr, &nodes));
    if (nodes != 2)
        throw std::runtime_error("Operator payload added a separate Graph node");
    check(cudaGraphInstantiate(&graph.executable, graph.value, 0));
    std::uint8_t seed = 0xa5;
    for (const auto replay : {0u, 1u, 2u, 3u}) {
        const auto admission = replay == 1 ? 2u : 1u;
        const bool empty = replay == 2;
        cards[0] = empty ? ~std::uint64_t(0) : descriptors;
        cards[2] = admission == 2;
        for (std::size_t i = 0; i < sources.size(); ++i)
            std::memset(sources[i]->host, seed + i, bytes);
        std::array<unsigned char, operator_storage> operator_actual, operator_expected;
        operator_expected.fill(untouched);
        for (std::size_t i = operator_offset; i < operator_offset + bytes; ++i) {
            const auto value = static_cast<unsigned char>(seed + i);
            operator_source.host[i] = value;
            operator_expected[i] = admission == 1 ? value : 0;
        }
        *reinterpret_cast<std::uint32_t*>(ready.host) = admission;
        std::vector<unsigned char> data(descriptors * stride), expected(data.size(), 0);
        if (admission == 1 && !empty) {
            for (std::size_t i = 0; i < descriptors; ++i)
                std::memset(expected.data() + i * stride, seed + i, bytes);
        }
        check(cudaMemsetAsync(destination.value, 0, data.size(), stream.value));
        check(cudaMemsetAsync(operator_target.value, untouched, operator_storage, stream.value));
        check(cudaGraphLaunch(graph.executable, stream.value));
        check(cudaMemcpyAsync(data.data(), destination.value, data.size(), cudaMemcpyDeviceToHost, stream.value));
        check(cudaMemcpyAsync(operator_actual.data(), operator_target.value, operator_storage, cudaMemcpyDeviceToHost,
                              stream.value));
        check(cudaStreamSynchronize(stream.value));
        if (data != expected)
            throw std::runtime_error("GGUF graph copied an incorrect expert packet");
        if (operator_actual != operator_expected)
            throw std::runtime_error("Graph copied an incorrect operator payload");
        ++seed;
    }
}

void run_resident_empty_packet(bool wide_ids, int roles, bool device_views) {
    using namespace tyloi::cuda;
    constexpr int experts = 7, capacity = 4, storage = 512, mask_offset = 256, payload_offset = 320;
    Stream stream;
    Mapped signals(128), packet(moe_copy_packet_bytes(capacity)), metadata(storage), resident(experts);
    Device plan(moe_staged_copy_plan_bytes(capacity)), controls(storage), ids(3 * 8), views(3 * experts * 8);
    std::memset(signals.host, 0, 128);
    std::memset(packet.host, 0, moe_copy_packet_bytes(capacity));
    auto* flags = reinterpret_cast<std::uint32_t*>(signals.host);
    struct Cancel {
        std::uint32_t* flags;
        cudaStream_t stream;
        ~Cancel() {
            for (int i : {10, 16})
                std::atomic_ref<std::uint32_t>(flags[i]).store(2, std::memory_order_seq_cst);
            (void)cudaStreamSynchronize(stream);
        }
    } cancel{flags, stream.value};
    const std::array<std::int32_t, 3> narrow{1, 4, 1};
    const std::array<std::int64_t, 3> wide{1, 4, 1};
    check(cudaMemcpy(ids.value, wide_ids ? static_cast<const void*>(wide.data()) : narrow.data(),
                     wide_ids ? sizeof(wide) : sizeof(narrow), cudaMemcpyHostToDevice));
    StreamPlanSnapshot p;
    p.ready = reinterpret_cast<const std::uint32_t*>(signals.device) + 16;
    p.mapped = packet.device;
    p.cancelled = reinterpret_cast<const std::uint32_t*>(packet.device) + 4;
    p.snapshot = plan.value;
    p.capacity = capacity;
    p.experts = experts;
    p.selected_slots = 3;
    p.address_tables = roles;
    if (wide_ids)
        p.ids = static_cast<const std::int64_t*>(ids.value);
    else
        p.ids32 = static_cast<const std::int32_t*>(ids.value);
    p.mapped_addresses = reinterpret_cast<const std::uint64_t*>(metadata.device);
    p.addresses = static_cast<std::uint64_t*>(controls.value);
    p.cpu_slots = reinterpret_cast<const std::int32_t*>(metadata.device + mask_offset);
    p.device_slots = reinterpret_cast<std::int32_t*>(static_cast<unsigned char*>(controls.value) + mask_offset);
    p.slots = 4;
    p.operator_payload = {metadata.device + payload_offset,
                          static_cast<unsigned char*>(controls.value) + payload_offset, 64};
    if (device_views)
        for (int role = 0; role < roles; ++role)
            p.resident_addresses[role] = static_cast<const std::uint64_t*>(views.value) + role * experts;
    Graph graph;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    snapshot_staged_copy_plan(p, reinterpret_cast<const std::uint32_t*>(signals.device) + 10, resident.device,
                              stream.value);
    moe_copy_mapped_staged(p, 4, 128, stream.value);
    check(cudaStreamEndCapture(stream.value, &graph.value));
    check(cudaGraphInstantiate(&graph.executable, graph.value, 0));
    for (int replay = 0; replay < 8; ++replay) {
        const bool all_resident = (replay % 2) == 0;
        std::memset(signals.host, 0, 128);
        std::memset(resident.host, 0, experts);
        resident.host[1] = 1;
        resident.host[4] = all_resident;
        if (device_views) {
            std::array<std::uint64_t, 3 * experts> addresses{};
            for (int role = 0; role < roles; ++role)
                for (int expert : {1, 4})
                    addresses[role * experts + expert] = 1;
            if (!all_resident)
                addresses[(replay % roles) * experts + 4] = 0;
            check(cudaMemcpy(views.value, addresses.data(), sizeof(addresses), cudaMemcpyHostToDevice));
            // Deliberately disagree: the prepared device views own this replay.
            std::memset(resident.host, all_resident ? 0 : 1, experts);
        }
        std::memset(metadata.host, 0x35 + replay, storage);
        check(cudaMemsetAsync(controls.value, 0xa5, storage, stream.value));
        check(cudaGraphLaunch(graph.executable, stream.value));
        if (!all_resident) {
            if (cudaStreamQuery(stream.value) == cudaSuccess)
                throw std::runtime_error("missing expert bypassed host packet publication");
            std::atomic_ref<std::uint32_t>(flags[16]).store(1, std::memory_order_seq_cst);
            std::atomic_ref<std::uint32_t>(flags[10]).store(1, std::memory_order_seq_cst);
        }
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (true) {
            const auto status = cudaStreamQuery(stream.value);
            if (status == cudaSuccess)
                break;
            if (status != cudaErrorNotReady)
                check(status);
            if (std::chrono::steady_clock::now() > deadline)
                throw std::runtime_error("resident expert selection waited for an unpublished empty packet");
        }
        std::array<unsigned char, storage> actual, expected;
        actual.fill(0);
        expected.fill(0xa5);
        for (int role = 0; role < roles; ++role)
            for (int expert : {1, 4})
                std::memset(expected.data() + 8 * (role * experts + expert), all_resident ? 0 : 0x35 + replay, 8);
        std::memset(expected.data() + mask_offset, all_resident ? 0 : 0x35 + replay, 16);
        std::memset(expected.data() + payload_offset, all_resident ? 0 : 0x35 + replay, 64);
        check(cudaMemcpy(actual.data(), controls.value, storage, cudaMemcpyDeviceToHost));
        if (actual != expected)
            throw std::runtime_error("resident bypass retained stale streamed consumers or CPU masks");
    }
}

void run_packing_overlap(int threads, bool wide_ids) {
    using namespace tyloi::cuda;
    constexpr std::size_t storage = 512, capacity = 4, experts = 7, roles = 3;
    constexpr std::size_t cpu_offset = 192, payload_offset = 259, payload_bytes = 37;
    constexpr unsigned char untouched = 0xcd;
    Stream stream, probe_stream;
    Mapped signals(128), packet(moe_copy_packet_bytes(capacity)), source(storage), metadata(storage);
    Mapped probe(storage), control_probe(storage);
    Device plan(moe_staged_copy_plan_bytes(capacity) + 16), target(storage), controls(storage), ids(3 * 8);
    auto* words = reinterpret_cast<std::uint32_t*>(signals.host);
    auto packet_ready = std::atomic_ref<std::uint32_t>(words[10]);
    auto final_ready = std::atomic_ref<std::uint32_t>(words[16]);
    auto* cards = reinterpret_cast<std::uint64_t*>(packet.host);
    auto* fields = reinterpret_cast<MoeMappedCopyDescriptor*>(cards + 4);
    StreamPlanSnapshot consumers;
    consumers.ready = reinterpret_cast<const std::uint32_t*>(signals.device) + 16;
    consumers.mapped = packet.device;
    consumers.cancelled = reinterpret_cast<const std::uint32_t*>(packet.device) + 4;
    consumers.snapshot = plan.value;
    consumers.capacity = capacity;
    consumers.mapped_addresses = reinterpret_cast<const std::uint64_t*>(metadata.device);
    consumers.addresses = static_cast<std::uint64_t*>(controls.value);
    consumers.experts = experts;
    consumers.selected_slots = 3;
    consumers.address_tables = roles;
    if (wide_ids)
        consumers.ids = static_cast<const std::int64_t*>(ids.value);
    else
        consumers.ids32 = static_cast<const std::int32_t*>(ids.value);
    consumers.cpu_slots = reinterpret_cast<const std::int32_t*>(metadata.device + cpu_offset);
    consumers.device_slots = reinterpret_cast<std::int32_t*>(static_cast<unsigned char*>(controls.value) + cpu_offset);
    consumers.slots = 5;
    consumers.operator_payload = {metadata.device + payload_offset,
                                  static_cast<unsigned char*>(controls.value) + payload_offset, payload_bytes};
    const auto* packet_flag = reinterpret_cast<const std::uint32_t*>(signals.device) + 10;
    Graph graph;
    check(cudaStreamBeginCapture(stream.value, cudaStreamCaptureModeGlobal));
    snapshot_staged_copy_plan(consumers, packet_flag, stream.value);
    moe_copy_mapped_staged(consumers, 4, threads, stream.value);
    check(cudaGetLastError());
    check(cudaStreamEndCapture(stream.value, &graph.value));
    std::size_t nodes = 0;
    check(cudaGraphGetNodes(graph.value, nullptr, &nodes));
    if (nodes != 2)
        throw std::runtime_error("Packing overlap did not record the public two-node staged protocol");
    check(cudaGraphInstantiate(&graph.executable, graph.value, 0));
    struct Event {
        cudaEvent_t value = nullptr;
        Event() { check(cudaEventCreateWithFlags(&value, cudaEventDisableTiming)); }
        ~Event() {
            if (value)
                cudaEventDestroy(value);
        }
    } copied;
    struct Release {
        std::uint32_t* words;
        cudaStream_t compute, probe;
        ~Release() {
            for (const int index : {10, 16}) {
                std::uint32_t pending = 0;
                std::atomic_ref<std::uint32_t>(words[index]).compare_exchange_strong(pending, 2);
            }
            (void)cudaStreamSynchronize(compute);
            (void)cudaStreamSynchronize(probe);
        }
    } release{words, stream.value, probe_stream.value};
    const auto sample = [&] {
        // The probe owns independent pinned destinations. Repeated observations
        // may see an incomplete direct copy; only the final joined read is an
        // oracle. No consumer is allowed to change while final ready is zero.
        check(cudaMemcpyAsync(probe.host, target.value, storage, cudaMemcpyDeviceToHost, probe_stream.value));
        check(cudaMemcpyAsync(control_probe.host, controls.value, storage, cudaMemcpyDeviceToHost, probe_stream.value));
        check(cudaEventRecord(copied.value, probe_stream.value));
        const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
        while (true) {
            const auto status = cudaEventQuery(copied.value);
            if (status == cudaSuccess)
                break;
            if (status != cudaErrorNotReady)
                check(status);
            const auto submitted = cudaStreamQuery(stream.value);
            if (submitted != cudaErrorNotReady)
                check(submitted);
            if (std::chrono::steady_clock::now() > deadline)
                throw std::runtime_error("Packing overlap probe timed out");
        }
    };
    const auto equal = [](const unsigned char* data, const auto& expected) {
        return std::equal(expected.begin(), expected.end(), data);
    };
    // Three successful mixed replays change routes and source bytes. Remaining
    // cases retain the same graph through late/early cancellation and retries.
    enum Mode { mixed, late_failure, before_publish, direct_only, staged_only, empty, bad_count };
    const std::array modes{mixed,       mixed,       mixed, late_failure, mixed, before_publish,
                           direct_only, staged_only, empty, bad_count,    mixed};
    int replay = 0;
    for (const auto mode : modes) {
        std::memset(signals.host, 0, 128);
        std::memset(packet.host, 0, moe_copy_packet_bytes(capacity));
        for (std::size_t i = 0; i < storage; ++i) {
            source.host[i] = static_cast<unsigned char>(17 + 23 * replay + i * 7);
            metadata.host[i] = static_cast<unsigned char>(29 + 13 * replay + i * 3);
        }
        const std::array<std::int64_t, 3> selected{static_cast<std::int64_t>(replay % experts),
                                                   static_cast<std::int64_t>((replay + 2) % experts),
                                                   static_cast<std::int64_t>(replay % experts)};
        const std::array<std::int32_t, 3> selected32{int(selected[0]), int(selected[1]), int(selected[2])};
        check(cudaMemcpyAsync(ids.value, wide_ids ? static_cast<const void*>(selected.data()) : selected32.data(),
                              wide_ids ? sizeof(selected) : sizeof(selected32), cudaMemcpyHostToDevice, stream.value));
        check(cudaMemsetAsync(target.value, untouched, storage, stream.value));
        check(cudaMemsetAsync(controls.value, untouched, storage, stream.value));
        check(cudaMemsetAsync(plan.value, untouched, moe_staged_copy_plan_bytes(capacity) + 16, stream.value));
        check(cudaStreamSynchronize(stream.value));
        std::array<unsigned char, storage> direct_expected, complete_expected, control_expected;
        direct_expected.fill(untouched);
        control_expected.fill(untouched);
        std::uint64_t total = 0;
        std::size_t count = 0;
        const auto field = [&](std::size_t src, std::size_t dst, std::size_t bytes) {
            fields[count++] = {reinterpret_cast<std::uintptr_t>(target.value) + dst,
                               reinterpret_cast<std::uintptr_t>(source.device) + src, total, bytes};
            total += (bytes + 15) & ~std::uint64_t(15);
        };
        const bool direct = mode != staged_only && mode != empty;
        const bool staged = mode != direct_only && mode != empty;
        if (direct) {
            field(0, 16, 79);
            field(96, 112, 13);
            std::memcpy(direct_expected.data() + 16, source.host, 79);
            std::memcpy(direct_expected.data() + 112, source.host + 96, 13);
        }
        const auto direct_bytes = total;
        if (staged) {
            field(161, 180, 47);
            field(240, 275, 29);
        }
        cards[0] = mode == bad_count ? capacity + 1 : count;
        cards[1] = total;
        cards[3] = direct_bytes;
        complete_expected = direct_expected;
        if (staged) {
            std::memcpy(complete_expected.data() + 180, source.host + 161, 47);
            std::memcpy(complete_expected.data() + 275, source.host + 240, 29);
            // Packing is deliberately paused until direct H2D is observed.
            std::memset(source.host + 161, 0xa5, 47);
            std::memset(source.host + 240, 0xa5, 29);
        }
        const bool success = mode != late_failure && mode != before_publish && mode != bad_count;
        for (const auto expert : selected)
            for (std::size_t role = 0; role < roles; ++role) {
                const auto offset = (role * experts + expert) * 8;
                if (success)
                    std::memcpy(control_expected.data() + offset, metadata.host + offset, 8);
                else
                    std::memset(control_expected.data() + offset, 0, 8);
            }
        if (success) {
            std::memcpy(control_expected.data() + cpu_offset, metadata.host + cpu_offset, 5 * 4);
            std::memcpy(control_expected.data() + payload_offset, metadata.host + payload_offset, payload_bytes);
        } else {
            std::memset(control_expected.data() + cpu_offset, 0, 5 * 4);
            std::memset(control_expected.data() + payload_offset, 0, payload_bytes);
        }
        check(cudaGraphLaunch(graph.executable, stream.value));
        if (mode == before_publish) {
            packet_ready.store(2, std::memory_order_seq_cst);
            final_ready.store(2, std::memory_order_seq_cst);
            complete_expected.fill(untouched);
        } else {
            const bool early = mode == mixed || mode == late_failure;
            if (early) {
                packet_ready.store(1, std::memory_order_seq_cst);
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                do {
                    sample();
                    for (std::size_t i = 0; i < storage; ++i)
                        if (control_probe.host[i] != untouched)
                            throw std::runtime_error("Consumer published before packing completed");
                    if (equal(probe.host, direct_expected))
                        break;
                    if (std::chrono::steady_clock::now() > deadline)
                        throw std::runtime_error("Direct H2D did not overlap blocked pageable packing");
                } while (true);
            }
            if (mode == late_failure) {
                final_ready.store(2, std::memory_order_seq_cst);
                complete_expected = direct_expected;
            } else {
                if (staged) {
                    std::memcpy(source.host + 161, complete_expected.data() + 180, 47);
                    std::memcpy(source.host + 240, complete_expected.data() + 275, 29);
                }
                final_ready.store(1, std::memory_order_seq_cst);
                if (!early)
                    packet_ready.store(1, std::memory_order_seq_cst);
                if (mode == bad_count)
                    complete_expected.fill(untouched);
            }
        }
        check(cudaStreamSynchronize(stream.value));
        sample();
        if (!equal(probe.host, complete_expected))
            throw std::runtime_error("Packing overlap changed copy bytes, gaps or tail guards");
        if (!equal(control_probe.host, control_expected))
            throw std::runtime_error("Packing overlap published stale addresses, CPU words or operator payload");
        std::array<std::uint64_t, 4> header{};
        check(cudaMemcpy(header.data(), plan.value, sizeof(header), cudaMemcpyDeviceToHost));
        const bool packet_aborted = mode == before_publish || mode == bad_count;
        if (header != std::array<std::uint64_t, 4>{packet_aborted ? 0 : count, total, packet_aborted ? 1ull : 0ull,
                                                   packet_aborted ? 0 : direct_bytes})
            throw std::runtime_error("Staged copy rewrote its immutable descriptor header");
        MoeStagedCopyState state{};
        check(cudaMemcpy(&state, static_cast<unsigned char*>(plan.value) + moe_copy_packet_bytes(capacity),
                         sizeof(state), cudaMemcpyDeviceToHost));
        const bool pending = mode == mixed || mode == late_failure;
        if (state.status != (success ? 1u : 2u) || state.claim != (pending ? 1u : 0u) ||
            (pending ? (state.leader < 1 || state.leader > 4 || state.mode != 0)
                     : (state.leader != 0 || state.mode != (success ? 1u : 2u))))
            throw std::runtime_error("Staged copy lost its completed fast path, unique leader or final cancel state");
        std::array<std::uint64_t, 2> guard{};
        check(cudaMemcpy(guard.data(), static_cast<unsigned char*>(plan.value) + moe_staged_copy_plan_bytes(capacity),
                         sizeof(guard), cudaMemcpyDeviceToHost));
        if (guard != std::array<std::uint64_t, 2>{0xcdcdcdcdcdcdcdcdull, 0xcdcdcdcdcdcdcdcdull})
            throw std::runtime_error("Packing overlap wrote outside the public packet/state capacity");
        ++replay;
    }
}

} // namespace
int main() try {
    run_upload_slot_reuse();
    int devices = 0;
    const auto status = cudaGetDeviceCount(&devices);
    if (status == cudaErrorNoDevice || status == cudaErrorInsufficientDriver || (status == cudaSuccess && !devices)) {
        std::cout << "SKIP: CUDA device unavailable\n";
        return 77;
    }
    check(status);
    int device = 0, mapped = 0;
    check(cudaGetDevice(&device));
    check(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device));
    if (!mapped) {
        std::cout << "SKIP: mapped host memory unavailable\n";
        return 77;
    }
    if (std::getenv("TYLOINFER_TEST_RESIDENT_GROUP_TIMING")) {
        for (int slots : {8, 16, 32, 64})
            run_resident_group_geometry<std::int64_t>(slots, std::min(4, slots / 8), true);
        return 0;
    }
    int cases = 0;
    for (int input : {0, 31, 4096, 32771})
        for (int routes : {0, 1, 10, 32, 33, 80, 257}) {
            run(input, routes);
            ++cases;
        }
    for (int count : {0, 1, 31, 4096, 32771})
        run_acquire(count);
    for (int banks : {1, 2, 3}) {
        run_address_snapshot<std::int32_t>(1, banks);
        run_address_snapshot<std::int32_t>(2, banks);
        run_address_snapshot<std::int64_t>(1, banks);
        run_address_snapshot<std::int64_t>(2, banks);
    }
    run_expert_copy_plan(1);
    run_expert_copy_plan(5);
    for (const int threads : {32, 128})
        for (const bool wide_ids : {false, true})
            run_packing_overlap(threads, wide_ids);
    for (const bool wide_ids : {false, true})
        for (const int roles : {1, 2, 3})
            for (bool device_views : {false, true})
                run_resident_empty_packet(wide_ids, roles, device_views);
    run_resident_split_m1();
    run_cached_resident_views();
    run_wide_resident_publication();
    for (int slots : {0, 1, 8, 10, 11, 31, 32, 33, 64, 127, 128, 129, 256, 257})
        for (int capacity : {1, 2, 3, 4, 8}) {
            run_resident_group_geometry<std::int32_t>(slots, capacity);
            run_resident_group_geometry<std::int64_t>(slots, capacity);
        }
    for (int slots : {1, 13, 31, 32, 33, 64, 128, 129, 257})
        for (int capacity : {2, 3, 4}) {
            run_resident_group_geometry<std::int32_t>(slots, capacity, false, true);
            run_resident_group_geometry<std::int64_t>(slots, capacity, false, true);
        }
    run_resident_group_upload();
    std::cout << "Mapped route/input publication and notification: " << cases
              << " geometries, 16 retained Graph replays each PASS\n";
    std::cout
        << "Delayed CPU-to-GPU acquire and payload visibility: 5 geometries, 16 retained Graph replays each PASS\n";
    std::cout
        << "Packing overlap: 44 two-node retained Graph cases, early direct H2D and final consumer publication PASS\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
