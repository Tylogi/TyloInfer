#pragma once

#include "engine/tensor/tensor.h"
#include <cstddef>
#include <span>

namespace tyloi::cuda {

// Small constants fit in the launch packet without retaining host storage.
inline constexpr std::size_t inline_tensor_bytes = 256;
void copy_inline_values(tensor::DenseTensor& destination, std::span<const std::byte> values);

} // namespace tyloi::cuda
