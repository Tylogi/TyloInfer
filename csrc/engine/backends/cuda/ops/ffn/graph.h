#pragma once

#include "engine/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <span>
#include <utility>
#include <vector>

namespace tyloi::cuda {

struct RoutedGraphRequirements {
    std::vector<std::pair<Device, std::size_t>> tables;
    std::size_t peak_images = 0;

    void add(Device device, std::size_t bytes, std::size_t count = 1);
};

// A null result checks capture support without reading image metadata.
bool routed_graph_requirements(std::span<const Tensor> gate_up, const Tensor& down,
    Device device, std::int64_t rows, std::int64_t routes, std::size_t tiles,
    RoutedGraphRequirements* result = nullptr);

} // namespace tyloi::cuda
