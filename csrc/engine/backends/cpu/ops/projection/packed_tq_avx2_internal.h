#pragma once

#include "packed_rows.h"

#include <algorithm>
#include <cstring>
#include <immintrin.h>

namespace tyloi::cpu::detail::tq_simd {
inline float half_scalar(std::uint16_t value) {
    // The vector F16C intrinsic is available in both MSVC and GCC/Clang.
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(int(value))));
}

inline float sum_lanes(__m256 value) {
    auto halves = _mm_add_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
    halves = _mm_add_ps(halves, _mm_movehl_ps(halves, halves));
    return _mm_cvtss_f32(_mm_add_ss(halves, _mm_shuffle_ps(halves, halves, 1)));
}

template <class Math>
void rows(const PackedTqView& w, const float* input, std::int64_t batch, std::int64_t input_stride, float* output,
          std::int64_t output_stride, std::int64_t begin, std::int64_t end) {
    constexpr bool Factored = Math::factored;
    const float* book = tq_gaussian_sums();
    const bool compact = w.stored_columns % 256 != 0;
    const auto groups = w.column_scales ? 0 : (w.stored_columns + (1 << w.gslog) - 1) >> w.gslog;
    const auto lane = _mm256_setr_epi32(0, 1, 2, 3, 4, 5, 6, 7);
    const auto byte_mask = _mm256_set1_epi32(255);
    for (auto row = begin; row < end; ++row) {
        const auto d = w.descriptors[row];
        const int bits = int((d >> 32) & 7) + 1, ring_words = 8 * bits;
        const auto* row_words = w.words + (std::uint32_t(d) & (compact ? 0x7ffffffeU : 0xffffffffU));
        const float anchor = half_scalar(std::uint16_t(d >> 40));
        const auto offsets = _mm256_mullo_epi32(lane, _mm256_set1_epi32(bits));
        // A compact tail has at most 64 encoded words. The missing prefix is
        // synthesized once per row, with no dense decoded weight allocation.
        alignas(32) std::uint32_t tail[64]{};
        if (compact) {
            tail[0] =
                std::uint32_t(((d >> 35) & 31) | (((d >> 56) & 255) << 5) | ((d & 1) << 13) | (((d >> 31) & 1) << 14));
            const auto kept = int(w.stored_columns % 256) * bits / 32;
            std::memcpy(tail + ring_words - kept, row_words + (w.stored_columns / 256) * ring_words,
                        std::size_t(kept) * sizeof(std::uint32_t));
        }
        // Four activation rows share extraction and the chosen weight math.
        // Larger batches repeat this bounded arithmetic tile, not scheduling.
        for (std::int64_t first = 0; first < batch; first += 4) {
            const int count = int(std::min<std::int64_t>(4, batch - first));
            auto sum0 = _mm256_setzero_ps(), sum1 = _mm256_setzero_ps();
            auto sum2 = _mm256_setzero_ps(), sum3 = _mm256_setzero_ps();
            float totals[4]{};
            for (std::int64_t column = 0; column < w.columns; column += 8) {
                const auto ring = column / 256;
                const auto* words = compact && ring == w.stored_columns / 256 ? tail : row_words + ring * ring_words;
                const auto position = _mm256_sub_epi32(_mm256_set1_epi32(int(255 - column % 256) * bits), offsets);
                const auto at = _mm256_srli_epi32(position, 5);
                const auto next = _mm256_add_epi32(at, _mm256_set1_epi32(1));
                const auto wrapped = _mm256_andnot_si256(_mm256_cmpeq_epi32(next, _mm256_set1_epi32(ring_words)), next);
                const auto shift = _mm256_and_si256(position, _mm256_set1_epi32(31));
                __m256i lo, hi;
                const int window_base = int((248 - column % 256) * bits) >> 5;
                const int last_word = (int((255 - column % 256) * bits) >> 5) + 1;
                if (!(compact && ring == w.stored_columns / 256) && last_word < ring_words &&
                    window_base + 4 <= ring_words) {
                    // Stay entirely inside this stored ring. Relative indices
                    // are 0..3 for every supported 1..8-bit eight-value window.
                    const auto window = _mm256_broadcastsi128_si256(
                        _mm_loadu_si128(reinterpret_cast<const __m128i*>(words + window_base)));
                    const auto base = _mm256_set1_epi32(window_base);
                    lo = _mm256_permutevar8x32_epi32(window, _mm256_sub_epi32(at, base));
                    hi = _mm256_permutevar8x32_epi32(window, _mm256_sub_epi32(next, base));
                } else {
                    lo = _mm256_i32gather_epi32(reinterpret_cast<const int*>(words), at, 4);
                    hi = _mm256_i32gather_epi32(reinterpret_cast<const int*>(words), wrapped, 4);
                }
                const auto state = _mm256_and_si256(
                    _mm256_or_si256(_mm256_srlv_epi32(lo, shift),
                                    _mm256_sllv_epi32(hi, _mm256_sub_epi32(_mm256_set1_epi32(32), shift))),
                    _mm256_set1_epi32(65535));
                const auto hash = _mm256_mullo_epi32(state, _mm256_set1_epi32(int(0x83dcd12du)));
                const auto sums =
                    _mm256_add_epi32(_mm256_add_epi32(_mm256_and_si256(hash, byte_mask),
                                                      _mm256_and_si256(_mm256_srli_epi32(hash, 8), byte_mask)),
                                     _mm256_add_epi32(_mm256_and_si256(_mm256_srli_epi32(hash, 16), byte_mask),
                                                      _mm256_srli_epi32(hash, 24)));
                auto weights = _mm256_i32gather_ps(book, sums, 4);
                if constexpr (Factored) {
                    if (w.column_scales) {
                        const auto halves = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.scales + column * 2));
                        weights = _mm256_mul_ps(weights, _mm256_cvtph_ps(halves));
                    }
                } else {
                    auto scale = _mm256_set1_ps(anchor);
                    if (w.column_scales) {
                        const auto halves = _mm_loadu_si128(reinterpret_cast<const __m128i*>(w.scales + column * 2));
                        scale = _mm256_mul_ps(scale, _mm256_cvtph_ps(halves));
                    } else {
                        const auto group = row * groups + (column >> w.gslog);
                        const auto selector = (w.scales[group / 2] >> ((group & 1) * 4)) & 15;
                        scale = _mm256_set1_ps(anchor * half_scalar(w.relative[selector]));
                    }
                    weights =
                        _mm256_cvtph_ps(_mm256_cvtps_ph(_mm256_mul_ps(weights, scale), _MM_FROUND_TO_NEAREST_INT));
                }
                const int left = int(std::min<std::int64_t>(8, w.columns - column));
                const auto mask = _mm256_cmpgt_epi32(_mm256_set1_epi32(left), lane);
                const auto accumulate = [&](int sample, __m256 sum) {
                    const auto* values = input + (first + sample) * input_stride + column;
                    const auto x = left == 8 ? _mm256_loadu_ps(values) : _mm256_maskload_ps(values, mask);
                    return Math::accumulate(weights, x, sum);
                };
                sum0 = accumulate(0, sum0);
                if (count > 1)
                    sum1 = accumulate(1, sum1);
                if (count > 2)
                    sum2 = accumulate(2, sum2);
                if (count > 3)
                    sum3 = accumulate(3, sum3);
                if constexpr (Factored) {
                    if ((column + 8) % 16 == 0 || column + 8 >= w.columns) {
                        float scale = 1.f;
                        if (!w.column_scales) {
                            const auto group = row * groups + (column >> w.gslog);
                            const auto selector = (w.scales[group / 2] >> ((group & 1) * 4)) & 15;
                            scale = half_scalar(w.relative[selector]);
                        }
                        const auto finish = [&](int sample, __m256 sum) {
                            totals[sample] = Math::finish(scale, sum_lanes(sum), totals[sample]);
                        };
                        finish(0, sum0);
                        if (count > 1)
                            finish(1, sum1);
                        if (count > 2)
                            finish(2, sum2);
                        if (count > 3)
                            finish(3, sum3);
                        sum0 = sum1 = sum2 = sum3 = _mm256_setzero_ps();
                    }
                }
            }
            if constexpr (Factored) {
                for (int sample = 0; sample < count; ++sample)
                    output[(first + sample) * output_stride + row] = anchor * totals[sample];
            } else {
                output[first * output_stride + row] = sum_lanes(sum0);
                if (count > 1)
                    output[(first + 1) * output_stride + row] = sum_lanes(sum1);
                if (count > 2)
                    output[(first + 2) * output_stride + row] = sum_lanes(sum2);
                if (count > 3)
                    output[(first + 3) * output_stride + row] = sum_lanes(sum3);
            }
        }
    }
}
} // namespace tyloi::cpu::detail::tq_simd
