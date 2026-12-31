#pragma once

#include "engine/tensor/tensor.h"

namespace tyloi::state {

// Relocate the last committed rows by absolute position across ring sizes.
tensor::Tensor copy_ring_rows(tensor::Tensor destination, const tensor::Tensor& source, std::int64_t axis,
                              std::int64_t end, std::int64_t keep);

} // namespace tyloi::state
