#pragma once

#include "engine/tensor/tensor.h"

#include <vector>

namespace tyloi::weights {

std::vector<::tyloi::Tensor> pack_projections(
    std::vector<::tyloi::Tensor> weights,
    bool group_nint,
    bool cpu_layer);


} // namespace tyloi::weights
