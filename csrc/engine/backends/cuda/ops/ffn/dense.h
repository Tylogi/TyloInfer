#pragma once

#include "mlp.h"

#include <optional>

namespace tyloi::cuda {

struct DenseOptions {
    Mlp::Options mlp;
    bool important_parallel = true;
    bool important_fp32 = false;
    bool fp32_residual = false;
    bool bf16_norm = true;
    bool bf16_swiglu = true;
    bool bf16_residual = true;
};

} // namespace tyloi::cuda

namespace tyloi::cuda::ops {

tensor::DenseTensor mlp(tensor::DenseTensor input, std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
                        tyloi::ops::MlpActivation activation, double swiglu_limit);

tensor::DenseTensor bf16_mlp(tensor::DenseTensor input, std::span<const tensor::Tensor> gate_up,
                             const tensor::Tensor& down, tyloi::ops::MlpActivation activation, double swiglu_limit);

tensor::DenseTensor additive_mlp(tensor::DenseTensor input, std::span<const tensor::Tensor> gate_up,
                                 const tensor::Tensor& down, tyloi::ops::MlpActivation activation, double swiglu_limit,
                                 std::span<const tensor::Tensor> extra_gate_up, const tensor::Tensor& extra_down,
                                 tyloi::ops::MlpActivation extra_activation, double extra_limit);

std::optional<tensor::DenseTensor> mlp_residual(tensor::DenseTensor input, tensor::DenseTensor residual,
                                                std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down,
                                                tyloi::ops::MlpActivation activation, double swiglu_limit,
                                                bool recurrent);

std::optional<tensor::DenseTensor> mlp_residual_rms(const tensor::DenseTensor& residual,
                                                    const tensor::DenseTensor& value, const tensor::DenseTensor& norm,
                                                    double eps, double offset, std::span<const tensor::Tensor> gate_up,
                                                    const tensor::Tensor& down, tyloi::ops::MlpActivation activation,
                                                    double limit);

} // namespace tyloi::cuda::ops
