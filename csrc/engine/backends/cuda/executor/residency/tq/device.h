#pragma once
#include "engine/weights/tables/tq.h"
::tyloi::encoding::TqTensor tq_view(::tyloi::DenseTensor image, const tyloi::TqLayout& layout, std::int64_t columns);
::tyloi::encoding::TqTensor promote_tq(const ::tyloi::encoding::TqTensor& weight, const ::tyloi::Device& device);
::tyloi::encoding::TqTensor to_device_tq(const std::vector<std::uint8_t>&, std::int64_t input_columns, int device,
                                         bool cuda = true);
