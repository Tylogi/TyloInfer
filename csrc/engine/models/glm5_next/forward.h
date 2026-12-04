#pragma once

#include "engine/models/input.h"
#include "engine/models/glm5_next/model.h"

namespace tyloi::cuda::glm5_next {
DenseTensor feed_forward(const tyloi::models::Ffn&, const DenseTensor&);
bool supports_speculation(const Model&) noexcept;
} // namespace tyloi::cuda::glm5_next
