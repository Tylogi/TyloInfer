#pragma once

#include "engine/tensor/encoding/sq/tensor.h"
#include "engine/backends/cuda/kernels/projection/sq/fp8.h"

tyloi::tensor::DenseTensor sq_matmul_cpu(const tyloi::encoding::Fp8SqTensor& weight, tyloi::tensor::DenseTensor input);

namespace tyloi::cuda {
tensor::DenseTensor sq_matmul(const encoding::Fp8SqTensor& weight, tensor::DenseTensor x);
}

tyloi::tensor::DenseTensor dequant_fp8_sq(const tyloi::encoding::Fp8SqTensor& weight, bool fp32);
