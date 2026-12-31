#pragma once

#include "engine/models/input.h"
#include "engine/models/glm5_next/model.h"

namespace tyloi::cuda::glm5_next {
tensor::DenseTensor feed_forward(const tyloi::models::Ffn&, const tensor::DenseTensor&);
bool supports_speculation(const Model&) noexcept;
} // namespace tyloi::cuda::glm5_next
