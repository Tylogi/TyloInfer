#pragma once

#include "engine/tensor/encoding/ggml/tensor.h"

namespace tyloi::cuda::gguf {

tensor::DenseTensor apply_rotation(const encoding::GgmlInputRotation&, tensor::DenseTensor, bool adjoint = false);
void apply_rotation_inplace(const encoding::GgmlInputRotation&, tensor::DenseTensor, bool adjoint = false);

} // namespace tyloi::cuda::gguf
