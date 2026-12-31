#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/kernels/attention/qsa/tq.h"
#include "engine/backends/cuda/native/memory.h"
#include <iostream>
#include <vector>
#include <cstring>

int main() try {
    using namespace tyloi;
    int devices = 0;
    if (cudaGetDeviceCount(&devices) != cudaSuccess || !devices)
        return 77;
    constexpr int layers = 10, blocks = 1024, rows = 16;
    cuda::Executor executor({}, 0);
    auto scope = executor.enter();
    const auto options = tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCUDA).dtype(tyloi::tensor::kFloat32);
    std::vector<std::unique_ptr<cuda::QsaRamCache>> caches;
    for (int layer = 0; layer < layers; ++layer) {
        auto live = cuda::qsa_descriptor_table(2048, sizeof(tyloinfer::qsa::TqBlockView), options, false);
        caches.push_back(std::make_unique<cuda::QsaRamCache>(
            2048, rows, 513, 16, options, live, false, "",
            [](const auto&, const auto&) -> std::vector<tyloi::encoding::qsa::MicroblockImage> {
                throw std::runtime_error("unexpected codec");
            },
            false));
    }
    std::vector<tyloi::encoding::qsa::MicroblockImage> images(blocks);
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
    auto archive = cuda::empty(
        {2LL * blocks * rows * 512},
        tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kUInt8).pinned_memory(true));
    auto* source = archive.data_ptr<std::uint8_t>();
    for (int i = 0; i < blocks; ++i) {
        std::memcpy(source + i * rows * 512, images[i].key.data(), rows * 512);
        std::memcpy(source + (blocks + i) * rows * 512, images[i].value.data(), rows * 512);
    }
    for (int iteration = 0; iteration < 5; ++iteration) {
        for (auto& cache : caches)
            cache->truncate(0);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
        for (auto& cache : caches) {
            std::vector<tyloi::encoding::qsa::RamKvImage> views;
            views.reserve(images.size());
            for (int i = 0; i < blocks; ++i) {
                tyloi::encoding::qsa::RamKvImage view;
                view.key = source + i * rows * 512;
                view.value = source + (blocks + i) * rows * 512;
                view.key_bytes = view.value_bytes = rows * 512;
                views.push_back(std::move(view));
            }
            cache->append_canonical_views(views, 0);
            cache->wait();
        }
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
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
