#include "qsa_ram_runtime_cases.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/kernels/attention/qsa/ram.h"
#include "engine/backends/cuda/native/env.h"
#include <cuda_runtime_api.h>
#include <algorithm>
#include <cstdint>
#include <memory>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

void qsa_ram_runtime::check_qsa_publication_batch() {
    namespace qsa = tyloinfer::qsa;
    using Cache = tyloi::cuda::QsaRamCache;
    constexpr int count = qsa::ram_inline_publication_capacity + 5, capacity = 16, rows = 2;
    const auto prior = tyloi::cuda::env_value("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES");
    struct Restore {
        std::optional<std::string> value;
        ~Restore() {
            if (value)
                tyloi::cuda::env_set("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", value->c_str());
            else
                tyloi::cuda::env_clear("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES");
        }
    } restore{prior};
    tyloi::cuda::env_set("TYLOINFER_QSA_RAM_VRAM_CACHE_BYTES", "0");
    const auto options = tyloi::TensorOptions().device(tyloi::kCUDA).dtype(tyloi::kUInt8);
    std::vector<tyloi::DenseTensor> tables;
    std::vector<std::unique_ptr<Cache>> owners;
    std::vector<Cache*> caches;
    for (int i = 0; i < count; ++i) {
        tables.push_back(tyloi::cuda::zeros({capacity * int(sizeof(qsa::TqBlockView))}, options));
        owners.push_back(
            std::make_unique<Cache>(capacity, rows, 1, 16, options, tables.back(), false, "", Cache::Encode{}, false));
        caches.push_back(owners.back().get());
    }
    std::vector<std::uint8_t> key(rows * 512), value(rows * 512);
    const auto append = [&](int layer, int step) {
        std::fill(key.begin(), key.end(), layer + step);
        std::fill(value.begin(), value.end(), layer + step + 1);
        qsa::RamKvImage image;
        image.key = key.data();
        image.value = value.data();
        image.key_bytes = key.size();
        image.value_bytes = value.size();
        image.key_bits = image.value_bits = 0;
        caches[layer]->append_canonical_views(std::span(&image, 1), step * 4);
    };
    for (int step = 0; step < 3; ++step) {
        bool interrupted = false;
        try {
            Cache::publish_together(caches, [&] {
                for (int layer = 0; layer < count; ++layer)
                    Cache::publish_together(std::span(&caches[layer], 1), [&] { append(layer, step); });
                if (step == 1)
                    throw std::runtime_error("expected publication interruption");
            });
        } catch (const std::runtime_error& error) {
            if (step != 1 || std::string(error.what()) != "expected publication interruption")
                throw;
            interrupted = true;
        }
        if (interrupted != (step == 1))
            throw std::runtime_error("Publication swallowed the callback error");
        std::fill(key.begin(), key.end(), 255);
        std::fill(value.begin(), value.end(), 255);
        for (int layer = 0; layer < count; ++layer) {
            const auto host = tables[layer].to(tyloi::kCPU);
            const auto* records = reinterpret_cast<const qsa::TqBlockView*>(host.data_ptr());
            for (int old = 0; old <= step; ++old) {
                if (!records[old].key || !records[old].value || records[old].key_bits || records[old].value_bits)
                    throw std::runtime_error("Batched publication lost a descriptor");
                for (int operand = 0; operand < 2; ++operand) {
                    std::vector<std::uint8_t> bytes(key.size());
                    const auto* source = operand ? records[old].value : records[old].key;
                    if (cudaMemcpy(bytes.data(), source, bytes.size(), cudaMemcpyDeviceToHost) != cudaSuccess)
                        throw std::runtime_error("Batched publication payload read failed");
                    if (!std::all_of(bytes.begin(), bytes.end(),
                                     [&](auto byte) { return byte == layer + old + operand; }))
                        throw std::runtime_error("Batched publication lost a retained image");
                }
            }
        }
    }
}
