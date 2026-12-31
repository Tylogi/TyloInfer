#pragma once

#include "engine/tensor/types.h"

#include <cuda_runtime_api.h>

namespace tyloi::cuda {
using tensor::Device;
using tensor::DeviceType;
using tensor::make_contiguous_view;
using tensor::ScalarType;
using tensor::TensorView;
} // namespace tyloi::cuda

namespace tyloi::cuda::kernels {

void silu_mul(const tensor::TensorView& gate, const tensor::TensorView& up, const tensor::TensorView& output,
              cudaStream_t stream);

void gelu_mul(const tensor::TensorView& gate, const tensor::TensorView& up, const tensor::TensorView& output,
              cudaStream_t stream);

void linear_gate_beta(const tensor::TensorView& alpha, const tensor::TensorView& beta,
                      const tensor::TensorView& dt_bias, const tensor::TensorView& a_log,
                      const tensor::TensorView& gate_t, const tensor::TensorView& beta_t, cudaStream_t stream,
                      bool stable_softplus = false);

} // namespace tyloi::cuda::kernels
