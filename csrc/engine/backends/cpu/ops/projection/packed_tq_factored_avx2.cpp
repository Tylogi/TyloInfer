#include "packed_tq_avx2_internal.h"

namespace tyloi::cpu::detail {
namespace {
// Explicit FMA instructions are isolated from the decoded-F16 translation unit.
struct FactoredF16 {
    static constexpr bool factored = true;
    static __m256 accumulate(__m256 weights, __m256 input, __m256 sum) { return _mm256_fmadd_ps(weights, input, sum); }
    static float finish(float scale, float partial, float sum) {
        return _mm_cvtss_f32(_mm_fmadd_ss(_mm_set_ss(scale), _mm_set_ss(partial), _mm_set_ss(sum)));
    }
};
} // namespace

void packed_tq_factored_avx2_rows(const PackedTqView& w, const float* input, std::int64_t batch,
                                  std::int64_t input_stride, float* output, std::int64_t output_stride,
                                  std::int64_t begin, std::int64_t end) {
    tq_simd::rows<FactoredF16>(w, input, batch, input_stride, output, output_stride, begin, end);
}
} // namespace tyloi::cpu::detail
