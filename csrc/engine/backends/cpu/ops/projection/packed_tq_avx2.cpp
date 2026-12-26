#include "packed_tq_avx2_internal.h"

namespace tyloi::cpu::detail {
namespace {
struct DecodedF16 {
    static constexpr bool factored = false;
    static __m256 accumulate(__m256 weights, __m256 input, __m256 sum) {
        return _mm256_add_ps(sum, _mm256_mul_ps(weights, input));
    }
};
} // namespace

void packed_tq_avx2_rows(const PackedTqView& w, const float* input, std::int64_t batch, std::int64_t input_stride,
                         float* output, std::int64_t output_stride, std::int64_t begin, std::int64_t end) {
    tq_simd::rows<DecodedF16>(w, input, batch, input_stride, output, output_stride, begin, end);
}
} // namespace tyloi::cpu::detail
