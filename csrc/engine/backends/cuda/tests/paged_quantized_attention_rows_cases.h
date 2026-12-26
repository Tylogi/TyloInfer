#pragma once

#include "engine/models/common/attention.h"

#include <cstdint>
#include <initializer_list>

namespace paged_quantized_attention_rows_test {
tyloi::Tensor data(std::initializer_list<std::int64_t> shape, int seed, tyloi::Device device,
                   tyloi::ScalarType type = tyloi::kFloat32);
void exact(const tyloi::Tensor& actual, const tyloi::Tensor& expected, const char* message);
tyloi::models::FullAttention attention(tyloi::Device device);
void verify();
} // namespace paged_quantized_attention_rows_test
