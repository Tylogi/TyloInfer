#pragma once

#include "backend.h"

#include <cstdint>
#include <vector>

std::vector<tyloi::tensor::DenseTensor> dsv4_hc_pre_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor mixes,
                                                         tyloi::tensor::DenseTensor scale,
                                                         tyloi::tensor::DenseTensor base, std::int64_t iterations,
                                                         double eps);

std::vector<tyloi::tensor::DenseTensor> dsv4_hc_coefficients_cuda(tyloi::tensor::DenseTensor mixes,
                                                                  tyloi::tensor::DenseTensor scale,
                                                                  tyloi::tensor::DenseTensor base,
                                                                  std::int64_t iterations, double eps);

tyloi::tensor::DenseTensor dsv4_hc_post_cuda(tyloi::tensor::DenseTensor x, tyloi::tensor::DenseTensor residual,
                                             tyloi::tensor::DenseTensor post, tyloi::tensor::DenseTensor combination);

// CPU sinkhorn reference used to validate the fused CUDA hc kernels.
std::vector<tyloi::tensor::DenseTensor> dsv4_hc_split_sinkhorn(tyloi::tensor::DenseTensor mixes,
                                                               tyloi::tensor::DenseTensor scale,
                                                               tyloi::tensor::DenseTensor base, std::int64_t hc_mult,
                                                               std::int64_t iterations, double eps);
