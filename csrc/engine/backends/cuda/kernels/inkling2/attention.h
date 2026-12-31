#pragma once

#include "engine/tensor/tensor.h"

namespace tyloi::cuda::inkling2 {

tensor::DenseTensor situ_gate_up(const tensor::DenseTensor& gate_up, float beta, float linear_beta);

} // namespace tyloi::cuda::inkling2
