#pragma once

#include "backend.h"

#include <cstdint>
#include <vector>

tyloi::tensor::DenseTensor silu_mul_cuda(tyloi::tensor::DenseTensor gate, tyloi::tensor::DenseTensor up);
tyloi::tensor::DenseTensor rounded_gate_mul_cuda(const tyloi::tensor::DenseTensor& input,
                                                 const tyloi::tensor::DenseTensor& gate, bool silu);
tyloi::tensor::DenseTensor staged_swiglu_cuda(const tyloi::tensor::DenseTensor& gate,
                                              const tyloi::tensor::DenseTensor& up, double limit = 0);
tyloi::tensor::DenseTensor gelu_mul_cuda(tyloi::tensor::DenseTensor gate, tyloi::tensor::DenseTensor up);
tyloi::tensor::DenseTensor clipped_silu_mul_cuda(tyloi::tensor::DenseTensor gate, tyloi::tensor::DenseTensor up,
                                                 double limit);
// relu(x)^2 for f32/f16/bf16 input; the output keeps the input dtype.
tyloi::tensor::DenseTensor relu_squared_cuda(tyloi::tensor::DenseTensor input);
