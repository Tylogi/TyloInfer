#pragma once
#include "engine/backends/cuda/native/tensor/backend.h"
#include <optional>

// One BF16 scalar weight row and Half inputs. The dot follows the dense
// adapter's BF16 rounding, with FP16 activation/output boundaries. Unsupported
// views return nullopt so the caller keeps its ordinary dense projection.
std::optional<tyloi::tensor::DenseTensor> try_shared_gate_sigmoid_cuda(const tyloi::tensor::DenseTensor& input,
                                                                       const tyloi::tensor::DenseTensor& weight);

// FP32 scalar weights: native FP32 dot/sigmoid and expert-output scaling in
// one launch. Keep the ordinary FP32 result; no weight/input requantization.
std::optional<tyloi::tensor::DenseTensor>
try_shared_gate_multiply_cuda(const tyloi::tensor::DenseTensor& input, const tyloi::tensor::DenseTensor& weight,
                              const tyloi::tensor::DenseTensor& expert_output);

// The shared branch has not yet applied its scalar sigmoid. The routed
// branch uses FP32 pairs with FP16 expert and sum rounding.
void reduce_gated_experts_cuda(const tyloi::tensor::DenseTensor& input, const tyloi::tensor::DenseTensor& weight,
                               const tyloi::tensor::DenseTensor& expert, const tyloi::tensor::DenseTensor& pairs,
                               const tyloi::tensor::DenseTensor& coefficients, tyloi::tensor::DenseTensor& output,
                               const float* host_values, const std::uint32_t* host_masks);

namespace tyloi::encoding {
class NintTensor;
}
std::optional<tyloi::tensor::DenseTensor>
try_nint_shared_gate_sigmoid_cuda(const tyloi::tensor::DenseTensor& input, const tyloi::encoding::NintTensor& weight,
                                  const tyloi::tensor::DenseTensor& quantized = {},
                                  const tyloi::tensor::DenseTensor& scales = {});
