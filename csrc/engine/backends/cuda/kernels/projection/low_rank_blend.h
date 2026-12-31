#pragma once

#include "engine/tensor/tensor.h"

#include <span>

namespace tyloi::cuda::projection {

struct LowRankBlend {
    const tensor::DenseTensor& current;
    const tensor::DenseTensor& message;
    const tensor::Tensor& down;
    const tensor::Tensor& gain;
    const tensor::Tensor& forget;
};

// Returns [branches, batch, tokens, width] when the grouped dense kernels
// support the inputs. Encoded or larger projections use the general path.
tensor::DenseTensor grouped_low_rank_blend(std::span<const LowRankBlend> branches, float epsilon);

} // namespace tyloi::cuda::projection
