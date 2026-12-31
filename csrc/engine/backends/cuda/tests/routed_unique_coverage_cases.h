#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/executor/residency/cache.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <source_location>
#include <vector>

namespace tyloi::cuda::test {
namespace routed_coverage_fixture {

void check(bool ok, const char* message);
double metric(const weights::RoutedExpertCache& cache, const char* name);

struct Fixture {
    static constexpr std::size_t bytes = 256;
    tensor::Device device;
    std::shared_ptr<weights::RoutedExpertCache> cache;
    std::vector<std::shared_ptr<weights::RoutedExpertBank>> banks;
    std::vector<const weights::RoutedExpertBank*> roles;

    Fixture(tensor::Device target, int projections, std::size_t device_images, std::size_t host_images,
            std::int64_t experts = 2);
    void verify(std::int64_t expert, bool admit = false);
    void observe(int expert);
    void covered(std::source_location location = std::source_location::current());
};

} // namespace routed_coverage_fixture

void verify_routed_unique_coverage(tensor::Device device);
} // namespace tyloi::cuda::test
