#pragma once
#include "engine/ops/host_projection.h"
namespace tyloi::cpu {
namespace detail {
void packed_nint_scalar_rows(const PackedNintView&, const float*, std::int64_t batch, std::int64_t input_stride, float*,
                             std::int64_t output_stride, std::int64_t begin, std::int64_t end);
void packed_nint_avx2_rows(const PackedNintView&, const float*, std::int64_t batch, std::int64_t input_stride, float*,
                           std::int64_t output_stride, std::int64_t begin, std::int64_t end);
} // namespace detail
namespace detail {
const float* tq_gaussian_sums();
void packed_tq_avx2_rows(const PackedTqView&, const float*, std::int64_t, std::int64_t, float*, std::int64_t,
                         std::int64_t, std::int64_t);
void packed_tq_factored_avx2_rows(const PackedTqView&, const float*, std::int64_t, std::int64_t, float*, std::int64_t,
                                  std::int64_t, std::int64_t);
} // namespace detail
} // namespace tyloi::cpu
