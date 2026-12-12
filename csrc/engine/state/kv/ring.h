#pragma once

#include "engine/tensor/tensor.h"

namespace tyloi::state {

// Relocate the last committed rows by absolute position across ring sizes.
Tensor copy_ring_rows(Tensor destination, const Tensor& source, std::int64_t axis,
    std::int64_t end, std::int64_t keep);

} // namespace tyloi::state
