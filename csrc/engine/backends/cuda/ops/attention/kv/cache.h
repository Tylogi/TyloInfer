#pragma once

#include "../attention.h"

#include <cstdint>
#include <utility>

namespace tyloi::cuda {

namespace ops {

std::pair<tensor::DenseTensor, tensor::DenseTensor> append_kv(tyloi::state::KvView, tensor::DenseTensor,
                                                              tensor::DenseTensor, tensor::DenseTensor, int64_t, bool);
}

} // namespace tyloi::cuda
