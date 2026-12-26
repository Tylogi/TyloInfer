#include "engine/weights/moe/ggml_bank.h"
#include "components/ggml/src/ggml-quants.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/route_plan_staging.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/moe/prepare/projection.h"
#include <chrono>
#include <cmath>
#include <cstring>
#include <fstream>
#include <iostream>
#include <vector>
#include <thread>
#ifdef __linux__
#include <sched.h>
int current_cpu() { return sched_getcpu(); }
#else
int current_cpu() { return -1; }
#endif
using namespace tyloi;
namespace gguf = tyloi::cuda::gguf;
void upload_contract() {
    const auto before = cuda::pinned_memory_budget_stats().live_bytes;
    for (const auto bytes : {std::size_t{113}, (std::size_t{24} << 20) + 17}) {
        {
            auto buffer = cuda::allocate_pinned_upload(bytes);
            if (!buffer.is_pinned() || buffer.nbytes() != bytes ||
                cuda::pinned_memory_budget_stats().live_bytes != before + bytes)
                throw std::runtime_error("pinned upload was not charged exactly once");
            auto tail = buffer.narrow(0, bytes - 1, 1);
            auto* base = buffer.data_ptr<std::uint8_t>();
            void* mapped = nullptr;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, base, 0));
            buffer = {};
            *tail.data_ptr<std::uint8_t>() = 177;
            std::uint8_t value = 0;
            TYLOINFER_NATIVE_CUDA_CHECK(
                cudaMemcpy(&value, static_cast<std::uint8_t*>(mapped) + bytes - 1, sizeof(value), cudaMemcpyDefault));
            if (value != 177 || cuda::pinned_memory_budget_stats().live_bytes != before + bytes)
                throw std::runtime_error("pinned upload lost its mapped tail");
        }
        if (cuda::pinned_memory_budget_stats().live_bytes != before)
            throw std::runtime_error("pinned upload survived its final view");
    }
}

void staging_contract() {
    const auto require = [](bool ok) {
        if (!ok)
            throw std::runtime_error("route staging contract failed");
    };
    const auto before = cuda::pinned_memory_budget_stats().live_bytes;
    {
        auto pool = std::make_shared<cuda::RoutePlanStaging>(0);
        auto first = pool->acquire(127);
        first.fill_(17);
        auto reader = first.narrow(0, 0, 127);
        first = {};
        require(pool->reclaim(SIZE_MAX) == 0);
        std::exception_ptr failure;
        std::thread other([&] {
            try {
                auto second = pool->acquire(127);
                second.fill_(29);
                require(second.data_ptr() != reader.data_ptr());
            } catch (...) {
                failure = std::current_exception();
            }
        });
        other.join();
        if (failure)
            std::rethrow_exception(failure);
        for (int i = 0; i < 127; ++i)
            require(reader.data_ptr<int32_t>()[i] == 17);
        const bool pinned = reader.is_pinned();
        const auto address = reader.data_ptr();
        reader = {};
        auto reused = pool->acquire(127);
        if (pinned)
            require(reused.data_ptr() == address);
        reused = {};
        const auto released = pool->reclaim(SIZE_MAX);
        if (pinned)
            require(released == 4096);
        auto large = pool->acquire(cuda::RoutePlanStaging::byte_limit / 4 + 1);
        require(!large.is_pinned());
        large = {};
        auto bounded = pool->acquire(cuda::RoutePlanStaging::byte_limit / 4);
        if (bounded.is_pinned())
            require(cuda::pinned_memory_budget_stats().live_bytes - before == cuda::RoutePlanStaging::byte_limit);
        auto survivor = bounded;
        bounded = {};
        pool.reset();
        survivor.fill_(31);
        require(survivor.data_ptr<int32_t>()[0] == 31);
        survivor = {};
    }
    {
        auto stream = cuda::stream_from_pool(false, 0);
        cuda::StreamGuard guard(stream);
        cuda::RoutePlanStaging pool(0);
        auto lease = pool.acquire(127);
        lease.fill_(43);
        auto source = pool.upload(lease);
        auto target = cuda::empty_like(source);
        lease = {};
        pool.reclaim(SIZE_MAX);
        auto writer = pool.acquire(127);
        writer.fill_(77);
        writer = {};
        cudaGraph_t graph = nullptr;
        cudaGraphExec_t replay = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamBeginCapture(stream.stream(), cudaStreamCaptureModeThreadLocal));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(target.data_ptr(), source.data_ptr(), source.nbytes(),
                                                    cudaMemcpyDeviceToDevice, stream.stream()));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamEndCapture(stream.stream(), &graph));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphInstantiate(&replay, graph, 0));
        pool.reclaim(SIZE_MAX);
        for (int i = 0; i < 5; ++i) {
            auto changed = pool.acquire(127);
            changed.fill_(100 + i);
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphLaunch(replay, stream.stream()));
            auto read = target.cpu();
            for (int j = 0; j < 127; ++j)
                require(read.data_ptr<int32_t>()[j] == 43);
        }
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphExecDestroy(replay));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphDestroy(graph));
    }
    require(cuda::pinned_memory_budget_stats().live_bytes == before);
    std::cout << "staging_budget_pressure_cross_thread_reader_teardown PASS\n";
}
int main(int argc, char** argv) try {
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    cuda::Executor executor({}, mfq_current_cuda_device());
    auto scope = executor.enter();
    const Device device(kCUDA, 0);
    const auto host = TensorOptions{}.device(kCPU);
    constexpr int tokens = 4096, routes = 8, experts = 17, width = 256;
    auto cache = std::make_shared<weights::RoutedExpertCache>(32 << 20, 32 << 20, 0);
    const auto bank = [&](double phase) {
        auto b = std::make_shared<GgmlExpertBank>();
        b->cache = cache;
        b->target = device;
        b->experts = experts;
        auto& w = b->image;
        w.type = GGML_TYPE_Q4_K;
        w.out = w.neuron_len = width;
        w.row_bytes = ggml_row_size(w.type, width);
        b->expert_bytes = width * w.row_bytes;
        auto p = cuda::empty({experts * b->expert_bytes}, host.dtype(kUInt8));
        float row[width];
        for (int i = 0; i < experts * width; ++i) {
            for (int j = 0; j < width; ++j)
                row[j] = .04f * std::sin(i * .07 + j * .11 + phase);
            quantize_row_q4_K_ref(row, reinterpret_cast<block_q4_K*>(p.data_ptr<uint8_t>() + i * w.row_bytes), width);
        }
        b->resident = p.to(device);
        w.packed = b->resident;
        b->source_id = cache->register_source(b, {}, {});
        return b;
    };
    auto g = bank(.1), u = bank(.3), d = bank(.7);
    auto x = cuda::empty({tokens, width}, host.dtype(kFloat32));
    for (int i = 0; i < x.numel(); ++i)
        x.data_ptr<float>()[i] = .2f * std::sin(i * .17);
    x = x.to(kFloat16).to(device);
    std::vector<std::byte> expected;
    std::ofstream output;
    if (argc > 1)
        output.open(argv[1], std::ios::binary);
    for (auto type : {kInt64, kInt32}) {
        auto ids = cuda::empty({tokens, routes}, host.dtype(type));
        for (int i = 0; i < tokens * routes; ++i) {
            int v = (i * 7 + i / 11) % experts;
            if (type == kInt64)
                ids.data_ptr<int64_t>()[i] = v;
            else
                ids.data_ptr<int32_t>()[i] = v;
        }
        ids = ids.to(device);
        for (int iteration = 0; iteration < 5; ++iteration) {
            std::cerr << "LOCAL_BEGIN dtype=" << int(type) << " iteration=" << iteration << " cpu=" << current_cpu()
                      << "\n";
            auto start = std::chrono::steady_clock::now();
            auto rows = weights::group_expert_rows(ids, experts);
            auto grouped = std::chrono::steady_clock::now();
            auto y = gguf::project_prefill_moe(*g, *u, *d, rows, x, {});
            if (!y.defined())
                throw std::runtime_error("MMQ local path declined");
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
            auto end = std::chrono::steady_clock::now();
            std::cout << "LOCAL dtype=" << int(type) << " iteration=" << iteration
                      << " group_us=" << std::chrono::duration<double, std::micro>(grouped - start).count()
                      << " chain_us=" << std::chrono::duration<double, std::micro>(end - start).count()
                      << " cpu=" << current_cpu() << "\n";
            auto result = y.cpu();
            if (expected.empty())
                expected.assign(result.data_ptr<std::byte>(), result.data_ptr<std::byte>() + result.nbytes());
            else if (result.nbytes() != expected.size() ||
                     std::memcmp(expected.data(), result.data_ptr(), expected.size()))
                throw std::runtime_error("I32/I64 or repeated route output changed");
            if (output)
                output.write(static_cast<char*>(result.data_ptr()), result.nbytes());
            std::cerr << "LOCAL_END\n";
        }
    }
    // A packed consumer needs counts only. Subsequent gather consumers
    // must see the original slot order even after a staging lease ends.
    for (auto type : {kInt32, kInt64}) {
        const std::vector<int32_t> selection{4, 1, 3, 3, 2, 4, 3, 4, 1};
        auto cpu = cuda::tensor(selection, host.dtype(kInt32)).to(type).reshape({3, 3});
        auto ids = cpu.to(device);
        weights::ExpertRouteStage stage{cpu, cuda::empty({2, 16}, host.dtype(kInt64).pinned_memory(true))};
        for (bool staged : {false, true}) {
            auto rows = weights::group_expert_rows(ids, 5, false, staged ? &stage : nullptr);
            if (rows.grouped.slots.defined() || rows.groups.size() != 4 || rows.groups[0].expert != 4 ||
                rows.groups[2].expert != 3 || rows.groups[2].begin != 5 || rows.groups[2].count != 3)
                throw std::runtime_error("packed route plan changed first-use order or built unused indices");
            stage.host_indices.fill_(-1);
            auto slots = rows.indices().slots.cpu();
            auto inputs = rows.indices().inputs.cpu();
            const int order[] = {0, 5, 7, 1, 8, 2, 3, 6, 4};
            for (int i = 0; i < 9; ++i)
                if (slots.data_ptr<int64_t>()[i] != order[i] || inputs.data_ptr<int64_t>()[i] != order[i] / 3)
                    throw std::runtime_error("routed gather and scatter indices disagree");
        }
    }
    // A surviving CPU reader must keep its readback immutable while another
    // route is submitted. Cancellation must not retain a partial route plan.
    for (auto type : {kInt32, kInt64}) {
        auto ids = cuda::ones({33, 2}, host.dtype(type)).to(device);
        auto saved = weights::group_expert_rows(ids, experts);
        auto reference = saved.host_ids.clone();
        ids.fill_(2);
        auto next = weights::group_expert_rows(ids, experts);
        if (std::memcmp(reference.data_ptr(), saved.host_ids.data_ptr(), reference.nbytes()))
            throw std::runtime_error("route reader overwritten");
        ids.fill_(-1);
        bool rejected = false;
        try {
            (void)weights::group_expert_rows(ids, experts);
        } catch (const std::out_of_range&) {
            rejected = true;
        }
        if (!rejected)
            throw std::runtime_error("invalid route accepted");
        ids.fill_(3);
        auto recovered = weights::group_expert_rows(ids, experts);
        if (recovered.groups.size() != 1 || recovered.groups[0].expert != 3)
            throw std::runtime_error("route failed after cancellation");
    }
    upload_contract();
    staging_contract();
    executor.drain();
    std::cout << "reader_lifetime_invalid_route_recovery PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << "\n";
    return 1;
}
