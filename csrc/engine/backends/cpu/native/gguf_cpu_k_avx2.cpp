// Q4_K and Q6_K dots adapted from Strata's kq_dots_avx2.cpp and dot_avx2.cpp.
// Copyright (c) 2026 Niko1221 and the Strata contributors.
// MIT license: LICENSES/Strata-MIT.txt.
#include "gguf_cpu_simd.h"

#define GGML_COMMON_DECL_CPP
#include "engine/tensor/encoding/ggml/src/ggml-common.h"
#include <immintrin.h>
#include <array>
#include <cstring>
#include <stdexcept>
#include <type_traits>

namespace tyloi::cpu::gguf::simd {
namespace {

#if defined(_MSC_VER)
inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }
#else
inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
#endif

inline uint32_t ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}

// Strata's Q6_K integer-lane decomposition, sharing decoded weights across
// the token group. The bias uses Q8_K's stored 16-element sums.
void q6_dot(const block_q6_K* x, int nb, const void* const* input, int nt, float* out) {
    __m256 accum[4];
    for (int t = 0; t < nt; ++t)
        accum[t] = _mm256_setzero_ps();
    const auto low = _mm256_set1_epi8(15), high = _mm256_set1_epi8(48);
    const auto pick = _mm256_setr_epi8(0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 0, 1, 2, 3, 2, 3, 2, 3, 2, 3, 2, 3, 2,
                                       3, 2, 3, 2, 3);
    for (int b = 0; b < nb; ++b) {
        alignas(32) int16_t sc[16];
        const auto scales = _mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x[b].scales)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(sc), scales);
        __m256i sums[4];
        for (int t = 0; t < nt; ++t)
            sums[t] = _mm256_setzero_si256();
        for (int half = 0; half < 2; ++half) {
            const auto a = ld256(x[b].ql + half * 64), c = ld256(x[b].ql + half * 64 + 32),
                       h = ld256(x[b].qh + half * 32);
            const __m256i q[4] = {
                _mm256_or_si256(_mm256_and_si256(a, low), _mm256_and_si256(_mm256_slli_epi16(h, 4), high)),
                _mm256_or_si256(_mm256_and_si256(c, low), _mm256_and_si256(_mm256_slli_epi16(h, 2), high)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a, 4), low), _mm256_and_si256(h, high)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(c, 4), low),
                                _mm256_and_si256(_mm256_srli_epi16(h, 2), high))};
            for (int g = 0; g < 4; ++g) {
                int32_t pair;
                std::memcpy(&pair, sc + half * 8 + g * 2, 4);
                const auto scale = _mm256_shuffle_epi8(_mm256_set1_epi32(pair), pick);
                for (int t = 0; t < nt; ++t) {
                    const auto& y = static_cast<const block_q8_K*>(input[t])[b];
                    const auto dot = _mm256_madd_epi16(
                        _mm256_maddubs_epi16(q[g], ld256(reinterpret_cast<const uint8_t*>(y.qs) + half * 128 + g * 32)),
                        scale);
                    sums[t] = _mm256_add_epi32(sums[t], dot);
                }
            }
        }
        const float d = h2f(x[b].d);
        for (int t = 0; t < nt; ++t) {
            const auto& y = static_cast<const block_q8_K*>(input[t])[b];
            const auto bias = _mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.bsums)), scales);
            const auto value = _mm256_sub_epi32(sums[t], _mm256_slli_epi32(bias, 5));
            accum[t] = _mm256_fmadd_ps(_mm256_set1_ps(d * y.d), _mm256_cvtepi32_ps(value), accum[t]);
        }
    }
    for (int t = 0; t < nt; ++t)
        out[t] = tree8(accum[t]);
}
// Sum eight independent 32-byte products without scalar lane extractions.
inline __m256i group_sums(const __m256i (&dots)[8]) {
    // Eight products fit in a signed word even for Q5_K (8 * 31 * 127).
    const auto half = [&](int i) {
        const auto products =
            _mm256_hadd_epi16(_mm256_hadd_epi16(dots[i], dots[i + 1]), _mm256_hadd_epi16(dots[i + 2], dots[i + 3]));
        return _mm256_madd_epi16(products, _mm256_set1_epi16(1));
    };
    const auto low = half(0), high = half(4);
    return _mm256_add_epi32(_mm256_permute2x128_si256(low, high, 0x20), _mm256_permute2x128_si256(low, high, 0x31));
}

template <class Block, int Tokens>
void grouped_affine_rows(const std::uint8_t* data, std::size_t row_bytes, int columns, const void* const* inputs,
                         float* const* output, int begin, int end) {
    const auto mask = _mm256_set1_epi8(15);
    for (int row = begin; row < end; ++row) {
        const auto* weights = reinterpret_cast<const Block*>(data + row * row_bytes);
        __m128 sums[Tokens][8]{};
        for (int b = 0; b < columns / 256; ++b) {
            const auto& block = weights[b];
            const auto unpack = [](uint32_t low, uint32_t high) {
                const auto hi = (high & 0x0f0f0f0fu) | (((low >> 6) & 0x03030303u) << 4);
                const auto bytes = (uint64_t(hi) << 32) | (low & 0x3f3f3f3fu);
                return _mm256_cvtepu8_epi32(_mm_cvtsi64_si128(static_cast<long long>(bytes)));
            };
            const auto upper = ld32(block.scales + 8);
            const auto scales = unpack(ld32(block.scales), upper);
            const auto minimum = unpack(ld32(block.scales + 4), upper >> 4);
            const auto d = _mm_set1_ps(h2f(block.data.data.d));
            const auto m = _mm_set1_ps(h2f(block.data.data.dmin));
            __m256i codes[8];
            for (int p = 0; p < 4; ++p) {
                const auto q = ld256(block.qs + 32 * p);
                codes[2 * p] = _mm256_and_si256(q, mask);
                codes[2 * p + 1] = _mm256_and_si256(_mm256_srli_epi16(q, 4), mask);
                if constexpr (std::is_same_v<Block, block_q5_K>) {
                    const auto h = ld256(block.qh);
                    const auto bit = [&](int index) {
                        const auto test = _mm256_set1_epi8(static_cast<char>(1u << index));
                        return _mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(h, test), test),
                                                _mm256_set1_epi8(16));
                    };
                    const auto a = bit(2 * p), c = bit(2 * p + 1);
                    codes[2 * p] = _mm256_or_si256(codes[2 * p], a);
                    codes[2 * p + 1] = _mm256_or_si256(codes[2 * p + 1], c);
                }
            }
            for (int t = 0; t < Tokens; ++t) {
                const auto* x = static_cast<const block_q8_0*>(inputs[t]) + 8 * b;
                const auto* meta =
                    reinterpret_cast<const uint8_t*>(inputs[t]) + sizeof(block_q8_0) * (columns / 32) + b * 32;
                __m256i dots[8];
                for (int g = 0; g < 8; ++g) {
                    const auto q = _mm256_loadu_si256(reinterpret_cast<const __m256i*>(x[g].qs));
                    dots[g] = _mm256_maddubs_epi16(codes[g], q);
                }
                const auto dx = _mm256_cvtph_ps(_mm_loadu_si128(reinterpret_cast<const __m128i*>(meta)));
                const auto offsets =
                    _mm256_cvtepi16_epi32(_mm_loadu_si128(reinterpret_cast<const __m128i*>(meta + 16)));
                const auto scale_pairs = [&](__m256i terms, __m256i factors) {
                    const auto v = _mm256_cvtepi32_ps(_mm256_mullo_epi32(terms, factors));
                    const auto value = _mm256_mul_ps(v, dx);
                    return _mm_hadd_ps(_mm256_castps256_ps128(value), _mm256_extractf128_ps(value, 1));
                };
                const auto raw = scale_pairs(group_sums(dots), scales);
                const auto bias = _mm_mul_ps(m, scale_pairs(offsets, minimum));
                sums[t][b % 8] = _mm_add_ps(sums[t][b % 8], _mm_fmsub_ps(d, raw, bias));
            }
        }
        // Match the device's reduction tree over 32 pairs of Q8 blocks.
        for (int t = 0; t < Tokens; ++t) {
            auto* x = sums[t];
            for (int step = 4; step; step /= 2)
                for (int i = 0; i < step; ++i)
                    x[i] = _mm_add_ps(x[i], x[i + step]);
            const auto v = _mm_add_ps(x[0], _mm_movehl_ps(x[0], x[0]));
            output[t][row] = _mm_cvtss_f32(_mm_add_ss(v, _mm_shuffle_ps(v, v, 1)));
        }
    }
}

template <class Block>
void grouped_affine_batch(const std::uint8_t* data, std::size_t stride, int columns, const void* const* inputs,
                          int tokens, float* const* output, int begin, int end) {
    switch (tokens) {
    case 1:
        return grouped_affine_rows<Block, 1>(data, stride, columns, inputs, output, begin, end);
    case 2:
        return grouped_affine_rows<Block, 2>(data, stride, columns, inputs, output, begin, end);
    case 3:
        return grouped_affine_rows<Block, 3>(data, stride, columns, inputs, output, begin, end);
    case 4:
        return grouped_affine_rows<Block, 4>(data, stride, columns, inputs, output, begin, end);
    default:
        throw std::invalid_argument("affine K projection requires one to four rows");
    }
}

} // namespace

void k256_rows(int type, const std::uint8_t* data, std::size_t row_bytes, int columns, const void* const* input,
               int tokens, float* const* output, int begin, int end) {
    if (type == 12)
        grouped_affine_batch<block_q4_K>(data, row_bytes, columns, input, tokens, output, begin, end);
    else if (type == 13)
        grouped_affine_batch<block_q5_K>(data, row_bytes, columns, input, tokens, output, begin, end);
    else if (type == 14) {
        float values[4];
        for (int row = begin; row < end; ++row) {
            q6_dot(reinterpret_cast<const block_q6_K*>(data + row * row_bytes), columns / 256, input, tokens, values);
            for (int token = 0; token < tokens; ++token)
                output[token][row] = values[token];
        }
    } else
        throw std::invalid_argument("unsupported K-quant CPU projection");
}

} // namespace tyloi::cpu::gguf::simd
