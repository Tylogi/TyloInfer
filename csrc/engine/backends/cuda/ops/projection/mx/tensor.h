#pragma once

#include "engine/backends/cuda/native/profile.h"
#include "backend.h"
#include "engine/tensor/encoding/mx/tensor.h"

#include <cstdint>
#include <vector>

tyloi::tensor::DenseTensor mxfp8_groupwise_matmul(CudaProfiler& profiler, const tyloi::encoding::Mxfp8Tensor& weight,
                                                  tyloi::tensor::DenseTensor input, std::int64_t groups);
tyloi::tensor::DenseTensor mxfp8_groupwise_matmul_f32(CudaProfiler& profiler,
                                                      const tyloi::encoding::Mxfp8Tensor& weight,
                                                      tyloi::tensor::DenseTensor input, std::int64_t groups);
tyloi::tensor::DenseTensor mxfp8_matmul(CudaProfiler& profiler, const tyloi::encoding::Mxfp8Tensor& weight,
                                        tyloi::tensor::DenseTensor input);
tyloi::tensor::DenseTensor mxfp8_matmul_f32(CudaProfiler& profiler, const tyloi::encoding::Mxfp8Tensor& weight,
                                            tyloi::tensor::DenseTensor input);
tyloi::tensor::DenseTensor mxfp4_matmul(const tyloi::encoding::Mxfp4Tensor& weight, tyloi::tensor::DenseTensor input);
tyloi::tensor::DenseTensor mxfp8_groupwise_gemm_f16_cuda(tyloi::tensor::DenseTensor values,
                                                         tyloi::tensor::DenseTensor scales,
                                                         tyloi::tensor::DenseTensor input, std::int64_t groups);
tyloi::tensor::DenseTensor mxfp8_groupwise_gemm_f32_cuda(tyloi::tensor::DenseTensor values,
                                                         tyloi::tensor::DenseTensor scales,
                                                         tyloi::tensor::DenseTensor input, std::int64_t groups);

tyloi::tensor::DenseTensor mxfp8_cpu_reference(const tyloi::encoding::Mxfp8Tensor& weight);
