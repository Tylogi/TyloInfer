#pragma once

#include "engine/tensor/tensor.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <span>
#include <utility>
#include <vector>

namespace tyloi::weights { struct ExpertRows; }

namespace tyloi::cuda {

struct RoutedGraphRequirements {
    std::vector<std::pair<Device, std::size_t>> tables;
    std::size_t peak_images = 0;

    void add(Device device, std::size_t bytes, std::size_t count = 1);
};

std::int64_t routed_graph_tile_rows(const Tensor& down);

// A null result checks capture support without reading image metadata.
bool routed_graph_requirements(std::span<const Tensor> gate_up, const Tensor& down,
    Device device, std::int64_t rows, std::int64_t routes, std::size_t tiles,
    RoutedGraphRequirements* result = nullptr);

} // namespace tyloi::cuda

namespace tyloi::ops {
struct SiTUGating {
    float beta = 0;
    float linear_beta = 0;
};

DenseTensor routed_graph_pairs(std::span<const Tensor> gate_up, const Tensor& down,
    const DenseTensor& ids, const DenseTensor& input,
    const std::function<DenseTensor(const DenseTensor&, const DenseTensor&)>& activate,
    int row_offset, int row_total, std::int64_t visit = 0, std::int64_t visits = 1, SiTUGating situ = {});

DenseTensor routed_prefill_pairs(const Tensor& gate_up, const Tensor& down,
    const weights::ExpertRows& rows, const DenseTensor& input,
    const std::function<DenseTensor(const DenseTensor&)>& activate);

} // namespace tyloi::ops
