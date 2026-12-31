#pragma once
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/tensor/encoding/ggml/tensor.h"

#include <cstdint>
#include <vector>

namespace tyloi::cuda::gguf {
// Replace only the bottleneck activation and up-mix numerical kernels.
using ResidualActivationMix = bool (*)(const encoding::GgmlQuantizedTensor& up, const tensor::DenseTensor& down,
                                       const tensor::DenseTensor& injection, const tensor::DenseTensor& normalized,
                                       std::int64_t streams, tensor::DenseTensor& mixed, tensor::DenseTensor& gate);
using ResidualInputPreparation = bool (*)(const float* residual, const void* branch, bool half_branch,
                                          const void* injection, bool half_injection, const float* norm,
                                          std::int64_t tokens, std::int64_t hidden, std::int64_t streams, float eps,
                                          float* updated, float* normalized, void* native_q8, cudaStream_t stream);

tensor::DenseTensor residual_mix(const encoding::GgmlQuantizedTensor&, const tensor::DenseTensor& input,
                                 const tensor::DenseTensor& normalized, std::int64_t streams);

std::vector<tensor::DenseTensor>
gated_residual_pre(const tensor::DenseTensor& input, const tensor::DenseTensor& norm,
                   const encoding::GgmlQuantizedTensor& down, const encoding::GgmlQuantizedTensor& up,
                   const encoding::GgmlQuantizedTensor& injection, std::int64_t streams, double eps,
                   const tensor::DenseTensor& branch = {}, const tensor::DenseTensor& prior_injection = {},
                   ResidualActivationMix activation_mix = nullptr, std::int64_t maximum_tokens = 4,
                   ResidualInputPreparation input_preparation = nullptr);

} // namespace tyloi::cuda::gguf
