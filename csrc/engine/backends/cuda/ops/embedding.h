#pragma once

#include "backend.h"

#include <cstdint>

tyloi::tensor::DenseTensor embedding_lookup_cuda(tyloi::tensor::DenseTensor weight,
                                                 tyloi::tensor::DenseTensor token_ids);
tyloi::tensor::DenseTensor nint_embedding_cuda(tyloi::tensor::DenseTensor q_packed,
                                               tyloi::tensor::DenseTensor row_q_bits,
                                               tyloi::tensor::DenseTensor row_q_bit_offsets,
                                               tyloi::tensor::DenseTensor sub_scale, tyloi::tensor::DenseTensor sub_min,
                                               tyloi::tensor::DenseTensor neuron_scale,
                                               tyloi::tensor::DenseTensor neuron_min,
                                               tyloi::tensor::DenseTensor token_ids, int64_t neuron_len, int64_t gs);
tyloi::tensor::DenseTensor nint8_zero_embedding_lookup_cuda(tyloi::tensor::DenseTensor q,
                                                            tyloi::tensor::DenseTensor scale,
                                                            tyloi::tensor::DenseTensor token_ids, int64_t neuron_len);
tyloi::tensor::DenseTensor mxfp8_embedding_lookup_cuda(tyloi::tensor::DenseTensor values,
                                                       tyloi::tensor::DenseTensor scales,
                                                       tyloi::tensor::DenseTensor token_ids);
tyloi::tensor::DenseTensor mxfp4_embedding_lookup_cuda(tyloi::tensor::DenseTensor values,
                                                       tyloi::tensor::DenseTensor scales,
                                                       tyloi::tensor::DenseTensor token_ids);
tyloi::tensor::DenseTensor nvq_embedding_lookup_cuda(tyloi::tensor::DenseTensor indices, tyloi::tensor::DenseTensor aux,
                                                     tyloi::tensor::DenseTensor sub_scale,
                                                     tyloi::tensor::DenseTensor neuron_scale,
                                                     tyloi::tensor::DenseTensor codebook,
                                                     tyloi::tensor::DenseTensor token_ids, int64_t neuron_len,
                                                     int64_t gs, int64_t sub_bits, int64_t format, int64_t sign_mode);
