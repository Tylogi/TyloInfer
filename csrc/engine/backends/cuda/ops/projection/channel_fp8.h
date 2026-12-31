#pragma once

#include "engine/tensor/encoding/fp8/tensor.h"

struct CudaProfiler;

namespace tyloi::cuda {

// The prepared activation owns the source handle as well as its FP8 codes and
// per-token scales.  It is an execution input, not part of the weight record.
struct ChannelFp8Input {
    tensor::DenseTensor source;
    tensor::DenseTensor values;
    tensor::DenseTensor scales;
};

ChannelFp8Input prepare_channel_fp8_input(const tensor::DenseTensor& input, CudaProfiler* profiler = nullptr);

tensor::DenseTensor channel_fp8_projection(const encoding::ChannelFp8Tensor& weight, tensor::DenseTensor input,
                                           CudaProfiler* profiler = nullptr, const ChannelFp8Input* prepared = nullptr,
                                           const tensor::DenseTensor& residual = {});

tensor::DenseTensor channel_fp8_rows(const encoding::ChannelFp8Tensor& weight, tensor::DenseTensor ids);

tensor::DenseTensor dequant_channel_fp8(const encoding::ChannelFp8Tensor& weight);

} // namespace tyloi::cuda
