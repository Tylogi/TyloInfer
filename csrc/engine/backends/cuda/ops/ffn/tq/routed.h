#pragma once
#include "engine/tensor/encoding/tq/tensor.h"
#include "engine/ops/ops.h"

#include "engine/backends/cuda/ops/projection/tq/tensor.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <span>
#include <vector>

namespace tyloi::cuda {
class BlasResources;
}
namespace tyloi {
class TqBank;
}
namespace tyloi::weights {
struct ExpertRows;
}

class TqGemmResources;

namespace tq_ops {

using IndexedTiles = std::array<std::vector<TrellisIndexedProjectionJob>, 4>;
using WideTiles = std::array<std::vector<TrellisIndexedWideProjectionJob>, 4>;

struct IndexedJobs {
    IndexedTiles gate_up, down;
    WideTiles wide;
    std::vector<TrellisIndexedWidePairJob> wide_gate_up;
};

IndexedJobs make_indexed_jobs(std::span<const ::tyloi::encoding::TqTensor> gate,
                              std::span<const ::tyloi::encoding::TqTensor> up,
                              std::span<const ::tyloi::encoding::TqTensor> down,
                              const std::vector<std::vector<std::int64_t>>& slots, std::size_t begin,
                              std::int64_t routes, std::int64_t input, std::int64_t hidden, std::int64_t output,
                              bool wide = false, std::size_t max_rows = 8,
                              std::span<const std::int64_t> hidden_offsets = {});

struct IndexedJobBuffer {
    std::span<std::byte> bytes;
    unsigned count = 0;
};

struct IndexedJobBuffers {
    std::array<IndexedJobBuffer, 4> gate_up, down, wide;
    IndexedJobBuffer wide_gate_up;
};

void write_indexed_jobs(IndexedJobBuffers& buffers, std::span<const TrellisProjectionView> gate,
                        std::span<const TrellisProjectionView> up, std::span<const TrellisProjectionView> down,
                        const std::vector<std::vector<std::int64_t>>& slots, std::size_t begin, std::int64_t routes,
                        std::int64_t input, std::int64_t hidden, std::int64_t output, bool wide, std::size_t max_rows,
                        std::span<const std::int64_t> hidden_offsets = {});

void routed_projection(const std::vector<::tyloi::encoding::TqTensor>& weights, tyloi::tensor::DenseTensor source,
                       tyloi::tensor::DenseTensor output);

// Prepared-image batch math for the common single-projection pipeline.
// Returns false when the per-expert GEMM callback should handle long input.
std::optional<std::size_t> routed_projection_scratch(std::int64_t request_rows, std::size_t expert_rows);
bool routed_projection(const ::tyloi::TqBank& bank, std::span<const tyloi::tensor::DenseTensor> images,
                       std::span<const std::int64_t> experts, const ::tyloi::weights::ExpertRows& rows,
                       std::size_t first, const tyloi::tensor::DenseTensor& input, tyloi::tensor::DenseTensor output);

tyloi::tensor::DenseTensor project_indexed_images(const ::tyloi::TqBank& bank,
                                                  const tyloi::tensor::DenseTensor& addresses,
                                                  const ::tyloi::weights::ExpertRows& rows,
                                                  const tyloi::tensor::DenseTensor& input);

void run_long_expert(const ::tyloi::encoding::TqTensor& gate, const ::tyloi::encoding::TqTensor& up,
                     const ::tyloi::encoding::TqTensor& down, const std::vector<std::int64_t>& slots,
                     std::int64_t routes, const tyloi::tensor::DenseTensor& source, tyloi::tensor::DenseTensor output,
                     tyloi::cuda::BlasResources* blas, float limit);

struct LongExpertActivation {
    tyloi::tensor::DenseTensor hidden, slots;
};
LongExpertActivation long_gate_up(const ::tyloi::encoding::TqTensor& gate, const ::tyloi::encoding::TqTensor& up,
                                  const std::vector<std::int64_t>& slots, std::int64_t routes,
                                  const tyloi::tensor::DenseTensor& source, tyloi::cuda::BlasResources* blas,
                                  float limit);
void long_down(const ::tyloi::encoding::TqTensor& down, const LongExpertActivation& activation,
               tyloi::tensor::DenseTensor output, tyloi::cuda::BlasResources* blas);

void run_indexed(std::span<const ::tyloi::encoding::TqTensor> gate, std::span<const ::tyloi::encoding::TqTensor> up,
                 std::span<const ::tyloi::encoding::TqTensor> down, const std::vector<std::vector<std::int64_t>>& slots,
                 std::size_t begin, std::int64_t routes, const tyloi::tensor::DenseTensor& source,
                 tyloi::tensor::DenseTensor activated, tyloi::tensor::DenseTensor pairs, float limit, bool wide,
                 std::span<const std::int64_t> hidden_offsets = {},
                 ::tyloi::ops::ExpertIndexedDown indexed_down = nullptr,
                 ::tyloi::ops::ExpertIndexedShort indexed_short = nullptr, TqGemmResources* staging = nullptr);

} // namespace tq_ops
