#pragma once

#include "engine/models/common/attention.h"

#include <cstdint>
#include <initializer_list>

namespace paged_quantized_attention_rows_test {
tyloi::tensor::Tensor data(std::initializer_list<std::int64_t> shape, int seed, tyloi::tensor::Device device,
                           tyloi::tensor::ScalarType type = tyloi::tensor::kFloat32);
void exact(const tyloi::tensor::Tensor& actual, const tyloi::tensor::Tensor& expected, const char* message);
tyloi::models::FullAttention attention(tyloi::tensor::Device device);
void verify();
} // namespace paged_quantized_attention_rows_test
