#pragma once

#include "engine/tensor/tensor.h"
#include <span>

namespace tyloi::cuda {

// Copy contiguous pinned tensors with a single device kernel.
void copy_pinned_batch(std::span<DenseTensor> destinations, std::span<const DenseTensor> sources);

} // namespace tyloi::cuda
