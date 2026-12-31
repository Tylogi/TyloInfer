#pragma once
#include "backend.h"
#include <optional>
#include <vector>

namespace mfq_qwen4_exp {
using tyloi::tensor::DenseTensor;
std::vector<tyloi::tensor::DenseTensor> ple_gate_norm_cuda(const tyloi::tensor::DenseTensor& key,
                                                           const tyloi::tensor::DenseTensor& query,
                                                           const tyloi::tensor::DenseTensor& value,
                                                           const tyloi::tensor::DenseTensor& norm, int64_t hidden,
                                                           int64_t streams, double eps);
std::vector<tyloi::tensor::DenseTensor>
ple_prepare_cuda(const tyloi::tensor::DenseTensor& key, const tyloi::tensor::DenseTensor& query,
                 const tyloi::tensor::DenseTensor& value, const tyloi::tensor::DenseTensor& key_norm,
                 const tyloi::tensor::DenseTensor& query_norm, const tyloi::tensor::DenseTensor& norm, int64_t hidden,
                 int64_t streams, double eps);
std::vector<tyloi::tensor::DenseTensor> ple_conv_add_cuda(const tyloi::tensor::DenseTensor& normalized,
                                                          const tyloi::tensor::DenseTensor& weight,
                                                          const std::optional<tyloi::tensor::DenseTensor>& previous,
                                                          int64_t dilation, const tyloi::tensor::DenseTensor& gated,
                                                          bool half_output);
} // namespace mfq_qwen4_exp
