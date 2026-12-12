#pragma once

#include "engine/tensor/tensor.h"

namespace tyloi::cuda::inkling2 {

DenseTensor situ_gate_up(const DenseTensor& gate_up, float beta, float linear_beta);

} // namespace tyloi::cuda::inkling2
