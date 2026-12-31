#pragma once

#include "engine/ops/ops.h"

namespace tyloi::cuda::ops {

tyloi::ops::SelectedExperts topk(tensor::DenseTensor logits, std::int64_t count, const tyloi::ops::MoeRouting& routing,
                                 const tensor::DenseTensor* bias);
tensor::DenseTensor expert_scale(tensor::DenseTensor weights, tensor::DenseTensor ids,
                                 const tensor::DenseTensor& scales);
tensor::DenseTensor weighted_reduce(tensor::DenseTensor pairs, tensor::DenseTensor weights);
tyloi::ops::RoutedGeglu routed_geglu(tensor::DenseTensor input, tensor::DenseTensor ids, const tensor::Tensor& gate_up,
                                     const tensor::Tensor& down, bool trace);

} // namespace tyloi::cuda::ops
