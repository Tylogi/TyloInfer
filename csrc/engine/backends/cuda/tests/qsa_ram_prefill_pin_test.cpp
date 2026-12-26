#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/memory/operation_timing.h"
#include <chrono>
#include <iostream>
#include <vector>
#include <cstring>
#include <cstdlib>

int main(int argc, char** argv) try {
    using namespace tyloi;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    constexpr int layers = 10, blocks = 1024, rows = 16;
    cuda::Executor executor({}, 0);
    auto scope = executor.enter();
    const auto options = TensorOptions{}.device(kCUDA).dtype(kFloat32);
    std::vector<std::unique_ptr<cuda::QsaRamCache>> caches;
    for (int layer = 0; layer < layers; ++layer) {
        auto live = cuda::qsa_descriptor_table(2048, sizeof(tyloinfer::qsa::TqBlockView), options, false);
        caches.push_back(std::make_unique<cuda::QsaRamCache>(
            2048, rows, 513, 16, options, live, false, "",
            [](const auto&, const auto&) -> std::vector<tyloinfer::qsa::MicroblockImage> {
                throw std::runtime_error("unexpected codec");
            },
            false));
    }
    std::vector<tyloinfer::qsa::MicroblockImage> images(blocks);
    for (int i = 0; i < blocks; ++i) {
        auto& x = images[i];
        x.key_bits = x.value_bits = 0;
        x.key.resize(rows * 512);
        x.value.resize(rows * 512);
        for (std::size_t j = 0; j < x.key.size(); ++j) {
            x.key[j] = (i + j) % 251;
            x.value[j] = (i * 7 + j) % 241;
        }
    }
    auto archive =
        cuda::empty({2LL * blocks * rows * 512}, TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(true));
    auto* source = archive.data_ptr<std::uint8_t>();
    for (int i = 0; i < blocks; ++i) {
        std::memcpy(source + i * rows * 512, images[i].key.data(), rows * 512);
        std::memcpy(source + (blocks + i) * rows * 512, images[i].value.data(), rows * 512);
    }
    for (int iteration = 0; iteration < 5; ++iteration) {
        for (auto& cache : caches)
            cache->truncate(0);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
        std::cerr << "PIN_PHASE iteration=" << iteration << " begin\n";
        auto& allocation =
            engine::memory_timing::counters[std::size_t(engine::memory_timing::Operation::host_allocate)];
        const auto alloc_calls = allocation.calls.load(), alloc_ns = allocation.nanoseconds.load();
        const auto start = std::chrono::steady_clock::now();
        for (auto& cache : caches) {
#ifdef PP_DIRECT_ARCHIVE
            std::vector<tyloinfer::qsa::RamKvImage> views;
            views.reserve(images.size());
            for (int i = 0; i < blocks; ++i) {
                tyloinfer::qsa::RamKvImage view;
                view.key = source + i * rows * 512;
                view.value = source + (blocks + i) * rows * 512;
                view.key_bytes = view.value_bytes = rows * 512;
                views.push_back(std::move(view));
            }
            cache->append_canonical_views(views, 0);
#else
            std::vector<tyloinfer::qsa::MicroblockImage> copied(blocks);
            for (int i = 0; i < blocks; ++i) {
                auto& image = copied[i];
                image.key_bits = image.value_bits = 0;
                image.key.assign(source + i * rows * 512, source + (i + 1) * rows * 512);
                image.value.assign(source + (blocks + i) * rows * 512, source + (blocks + i + 1) * rows * 512);
            }
            cache->append(std::move(copied), 0, false);
#endif
            cache->wait();
        }
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
        const auto us = std::chrono::duration<double, std::micro>(std::chrono::steady_clock::now() - start).count();
        std::cerr << "PIN_PHASE iteration=" << iteration << " end\n";
        std::size_t payload = 0;
        for (auto& cache : caches)
            payload += cache->memory().payload;
        std::cout << "sample iteration=" << iteration << " warmup=" << (iteration < 2) << " us=" << us
                  << " payload=" << payload << " pinned=" << cuda::pinned_memory_budget_stats().live_bytes
                  << " pin_calls=" << allocation.calls.load() - alloc_calls
                  << " pin_us=" << (allocation.nanoseconds.load() - alloc_ns) / 1000.0 << '\n';
    }
    archive.fill_(0); // The cache must own a copy, never a dangling borrowed view.
    for (auto& cache : caches)
        for (int i = 0; i < blocks; ++i) {
            auto actual = cache->reconstruction_image(i);
            if (actual.key != images[i].key || actual.value != images[i].value)
                throw std::runtime_error("canonical bytes changed");
        }
    for (auto& cache : caches)
        cache->truncate(0);
    std::cout << "reset_append_canonical_bytes PASS\n";
    return 0;
} catch (const std::exception& e) {
    std::cerr << e.what() << '\n';
    return 1;
}
