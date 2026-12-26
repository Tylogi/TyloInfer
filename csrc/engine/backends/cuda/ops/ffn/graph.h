#pragma once

#include "engine/tensor/tensor.h"
#include "engine/backends/cuda/executor/graph/routed_requirements.h"
#include "engine/backends/cuda/ops/ffn/experts/host.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <span>
#include <utility>
#include <vector>

namespace tyloi::weights {
struct ExpertRows;
}
namespace tyloi::ops {
enum class MlpActivation;
}

namespace tyloi::cuda {

std::int64_t routed_graph_tile_rows(const Tensor& down);

// A null result checks capture support without reading image metadata.
// Activation is explicit: nullopt selects generic indexed projections for a
// caller-provided activation callback. A value permits matching fused math.
bool routed_graph_requirements(std::span<const Tensor> gate_up, const Tensor& down,
                               std::optional<::tyloi::ops::MlpActivation> activation, Device device, std::int64_t rows,
                               std::int64_t routes, std::size_t tiles, RoutedGraphRequirements* result = nullptr,
                               std::optional<HostExpertActivation> host_activation = std::nullopt);

} // namespace tyloi::cuda

namespace tyloi::ops {
struct SiTUGating {
    float beta = 0;
    float linear_beta = 0;
};

// Return router-ordered projection pairs without reducing route weights.
// Ordinary callbacks are row-local and map absent/zero projections to zero.
// A callback observing full intermediates runs once over every router slot.
// An undefined result leaves non-image representations to their existing math.
DenseTensor routed_activated_pairs(std::span<const Tensor> gate_up, const Tensor& down, const DenseTensor& ids,
                                   const DenseTensor& input,
                                   const std::function<DenseTensor(const DenseTensor&, const DenseTensor&)>& activate,
                                   int row_offset, int row_total, std::int64_t visit = 0, std::int64_t visits = 1,
                                   bool complete_intermediates = false);

DenseTensor routed_graph_pairs(std::span<const Tensor> gate_up, const Tensor& down, const DenseTensor& ids,
                               const DenseTensor& input,
                               const std::function<DenseTensor(const DenseTensor&, const DenseTensor&)>& activate,
                               int row_offset, int row_total, std::int64_t visit = 0, std::int64_t visits = 1,
                               SiTUGating situ = {}, bool split_activation = true,
                               std::optional<cuda::HostExpertActivation> host_activation = std::nullopt);

DenseTensor routed_prefill_pairs(const Tensor& gate_up, const Tensor& down, const weights::ExpertRows& rows,
                                 const DenseTensor& input,
                                 const std::function<DenseTensor(const DenseTensor&)>& activate);

} // namespace tyloi::ops
