#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

namespace tyloi::cuda::test {
namespace routed_evacuation_detail {

void require(bool ok, const char* message);
std::size_t metric(const weights::RoutedExpertCache& cache, const char* name);

struct Fixture {
    tensor::Device device;
    std::shared_ptr<weights::RoutedExpertCache> cache;
    std::vector<std::shared_ptr<weights::RoutedExpertBank>> banks;
    std::shared_ptr<std::atomic_size_t> reads = std::make_shared<std::atomic_size_t>();
    std::size_t payload = 0;

    Fixture(tensor::Device target, int roles = 3, int experts = 3, bool mapped = false);
    const void* verify_prepared(weights::RoutedImages& result, std::size_t role, std::int64_t expert);
    const void* verify(std::size_t role, std::int64_t expert, bool admit = false);
    void verify_all();
};

struct ProducerGate {
    std::atomic<bool> open{false};

    static void CUDART_CB run(void* opaque);
    void release() noexcept;
    ~ProducerGate();
};

struct OpenBeforeJoin {
    ProducerGate& gate;
    ~OpenBeforeJoin();
};

} // namespace routed_evacuation_detail

void verify_routed_host_evacuation(tensor::Device device);
} // namespace tyloi::cuda::test
