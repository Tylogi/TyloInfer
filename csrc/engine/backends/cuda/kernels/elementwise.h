#pragma once

#include "engine/tensor/tensor.h"

#include <cuda_runtime_api.h>

namespace tyloi::cuda {
using tyloi::Device;
using tyloi::DeviceType;
using tyloi::make_contiguous_view;
using tyloi::ScalarType;
using tyloi::TensorView;
} // namespace tyloi::cuda

namespace tyloi::cuda::kernels {

void silu_mul(const TensorView& gate, const TensorView& up, const TensorView& output, cudaStream_t stream);

void gelu_mul(const TensorView& gate, const TensorView& up, const TensorView& output, cudaStream_t stream);

void linear_gate_beta(const TensorView& alpha, const TensorView& beta, const TensorView& dt_bias,
                      const TensorView& a_log, const TensorView& gate_t, const TensorView& beta_t, cudaStream_t stream,
                      bool stable_softplus = false);

} // namespace tyloi::cuda::kernels
