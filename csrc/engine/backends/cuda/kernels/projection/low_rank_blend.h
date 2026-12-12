#pragma once

#include "engine/tensor/tensor.h"

#include <span>

namespace tyloi::cuda::projection {

struct LowRankBlend {
    const DenseTensor& current;
    const DenseTensor& message;
    const Tensor& down;
    const Tensor& gain;
    const Tensor& forget;
};

// Returns [branches, batch, tokens, width] when the grouped dense kernels
// support the inputs. Encoded or larger projections use the general path.
DenseTensor grouped_low_rank_blend(std::span<const LowRankBlend> branches, float epsilon);

} // namespace tyloi::cuda::projection
