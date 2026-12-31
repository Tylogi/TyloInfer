#pragma once

#include "engine/tensor/tensor.h"
#include "engine/tensor/encoding/sq/tensor.h"
#include "engine/tensor/encoding/quant/mx_blob.h"
#include "engine/tensor/encoding/mx/tensor.h"
#include "engine/weights/layout/placement.h"
#include "engine/weights/source/source.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>
#include <vector>

namespace tyloi::cuda {
class Collectives;
}

tyloi::encoding::mxfp4::Data select_mxfp4_cpu_rows(const tyloi::encoding::mxfp4::Data& source,
                                                   const std::vector<int64_t>& rows);
tyloi::encoding::mxfp4::Data slice_mxfp4_cpu(const tyloi::encoding::mxfp4::Data& source,
                                             tyloi::weights::TensorParallelAxis axis, int64_t begin, int64_t end);
tyloi::encoding::mxfp8::Data slice_mxfp8_cpu(const tyloi::encoding::mxfp8::Data& source,
                                             tyloi::weights::TensorParallelAxis axis, int64_t begin, int64_t end);
tyloi::encoding::Mxfp8Tensor to_device_mxfp8(const tyloi::encoding::mxfp8::Data& source, bool cuda, int device = -1);
tyloi::encoding::Mxfp4Tensor to_device_mxfp4(const tyloi::encoding::mxfp4::Data& source, bool cuda, int device = -1);
tyloi::tensor::DenseTensor dequant_mxfp4_cpu(const tyloi::encoding::mxfp4::Data& source);

tyloi::encoding::Fp8SqTensor to_device_block_fp8(std::string_view dtype, const std::vector<uint8_t>& payload, bool cuda,
                                                 int device = -1);
