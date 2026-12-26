#pragma once

#include "engine/tensor/tensor.h"
#include "engine/weights/encoding/sq/tensor.h"
#include "engine/weights/encoding/mx/blob.h"
#include "engine/weights/prepare/mx.h"
#include "engine/weights/tensor_parallel.h"
#include "engine/weights/source/read.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::cuda {
class Collectives;
}

tyloi::mxfp4::Data select_mxfp4_cpu_rows(const tyloi::mxfp4::Data& source, const std::vector<int64_t>& rows);
tyloi::mxfp4::Data slice_mxfp4_cpu(const tyloi::mxfp4::Data& source, TensorParallelAxis axis, int64_t begin,
                                   int64_t end);
tyloi::mxfp8::Data slice_mxfp8_cpu(const tyloi::mxfp8::Data& source, TensorParallelAxis axis, int64_t begin,
                                   int64_t end);
tyloi::Mxfp8Tensor to_device_mxfp8(const tyloi::mxfp8::Data& source, bool cuda, int device = -1);
tyloi::Mxfp4Tensor to_device_mxfp4(const tyloi::mxfp4::Data& source, bool cuda, int device = -1);
::tyloi::DenseTensor dequant_mxfp4_cpu(const tyloi::mxfp4::Data& source);

tyloi::Fp8SqTensor to_device_block_fp8(std::string_view dtype, const std::vector<uint8_t>& payload, bool cuda,
                                       int device = -1);

namespace tyloi::weights {

::tyloi::Tensor fp32_group(::tyloi::cuda::Collectives& collectives, int primary,
                           std::span<const ::tyloi::Tensor> weights);

} // namespace tyloi::weights
