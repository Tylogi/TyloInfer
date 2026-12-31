#pragma once

#include "engine/tensor/encoding/ggml/include/ggml.h"

#include <cstdint>

namespace tyloi::encoding::ggml {

void decode_row(ggml_type type, const void* packed, float* output, std::int64_t columns);

} // namespace tyloi::encoding::ggml
