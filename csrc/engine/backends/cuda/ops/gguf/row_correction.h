#pragma once

#include "engine/tensor/encoding/ggml/tensor.h"

namespace tyloi::cuda::gguf {

tensor::DenseTensor add_correction(const encoding::GgmlRowCorrection&, tensor::DenseTensor input,
                                   tensor::DenseTensor output, tensor::DenseTensor ids = {}, std::int64_t experts = 1,
                                   bool routed_input = false);
tensor::DenseTensor add_correction_embedding(const encoding::GgmlRowCorrection&, tensor::DenseTensor ids,
                                             tensor::DenseTensor output);
tensor::DenseTensor dequantize_correction(const encoding::GgmlRowCorrection&, int device);

} // namespace tyloi::cuda::gguf
