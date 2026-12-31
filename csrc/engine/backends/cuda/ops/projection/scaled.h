#pragma once

#include "engine/ops/projection_override.h"

namespace tyloi::ops {

// Keep the scaled product until its consumer restores each element. An empty
// packet leaves the original projection available under workspace pressure.
std::vector<tensor::Tensor> project_scaled_prefix(const tensor::DenseTensor& input,
                                                  std::span<const tensor::Tensor> weights,
                                                  const ProjectionOverride& projection, ScaledProjection& scaled);

} // namespace tyloi::ops
