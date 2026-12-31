#pragma once

#include "backend.h"
#include <vector>

tyloi::tensor::DenseTensor deepseek_v41_engram_rows_cuda(tyloi::tensor::DenseTensor packed,
                                                         tyloi::tensor::DenseTensor inverse, int64_t width);

tyloi::tensor::DenseTensor deepseek_v41_engram_gate_add_cuda(tyloi::tensor::DenseTensor hidden,
                                                             tyloi::tensor::DenseTensor projected,
                                                             tyloi::tensor::DenseTensor query_key_weight,
                                                             double epsilon);

std::vector<tyloi::tensor::DenseTensor> deepseek_v41_hc_prepare_cuda(tyloi::tensor::DenseTensor residual,
                                                                     tyloi::tensor::DenseTensor previous_pre,
                                                                     tyloi::tensor::DenseTensor norm, double epsilon);

tyloi::tensor::DenseTensor deepseek_v41_hc_input_cuda(tyloi::tensor::DenseTensor residual,
                                                      tyloi::tensor::DenseTensor previous_pre,
                                                      tyloi::tensor::DenseTensor norm, double epsilon);

tyloi::tensor::DenseTensor deepseek_v41_mxfp8_e4m3_sim_cuda(tyloi::tensor::DenseTensor input);

tyloi::tensor::DenseTensor deepseek_v41_mxfp4_e4m3_scale_sim_cuda(tyloi::tensor::DenseTensor input);

tyloi::tensor::DenseTensor deepseek_v41_hc_project_cuda(tyloi::tensor::DenseTensor residual,
                                                        tyloi::tensor::DenseTensor previous,
                                                        tyloi::tensor::DenseTensor function);

std::vector<tyloi::tensor::DenseTensor>
deepseek_v41_hc_finalize_cuda(tyloi::tensor::DenseTensor residual, tyloi::tensor::DenseTensor previous,
                              tyloi::tensor::DenseTensor norm, tyloi::tensor::DenseTensor partials,
                              tyloi::tensor::DenseTensor scale, tyloi::tensor::DenseTensor base, int64_t iterations,
                              double rms_epsilon, double hc_epsilon);
