// IQ3 register codebook algorithm adapted from Xolotl and Project Maya.
// MIT License
//
// Copyright (c) 2026 Peasant Smith and the Project Maya contributors
// Copyright (c) 2026 Niko1221 and the Strata contributors
// Copyright (c) 2026 Indras Mirror (Malich Coory) and the Xolotl contributors
//
// Permission is hereby granted, free of charge, to any person obtaining a copy
// of this software and associated documentation files (the "Software"), to deal
// in the Software without restriction, including without limitation the rights
// to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
// copies of the Software, and to permit persons to whom the Software is
// furnished to do so, subject to the following conditions:
//
// The above copyright notice and this permission notice shall be included in all
// copies or substantial portions of the Software.
//
// THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
// IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
// FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
// AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
// LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
// OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
// SOFTWARE.

#include "gguf_cpu_simd.h"

#define GGML_COMMON_DECL_CPP
#define GGML_COMMON_IMPL_CPP
#include "engine/tensor/encoding/ggml/src/ggml-common.h"
#include "engine/tensor/encoding/ggml/include/ggml.h"

#include <immintrin.h>

#include <cstring>

namespace tyloi::cpu::gguf::simd {
namespace {

inline uint32_t u32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v;
}

inline float hsum(__m256 values) {
    __m128 sum = _mm_add_ps(_mm256_castps256_ps128(values), _mm256_extractf128_ps(values, 1));
    sum = _mm_hadd_ps(sum, sum);
    sum = _mm_hadd_ps(sum, sum);
    return _mm_cvtss_f32(sum);
}

inline uint32_t signs4(uint32_t w) { // ksigns_iq2xs for the four 7-bit fields of w: i | parity(i) << 7
    const uint64_t s = _pdep_u64(w & 0x0FFFFFFFu, 0x7F7F7F7Full);
    uint64_t p = s ^ ((s >> 4) & 0x0F0F0F0Full);
    p ^= (p >> 2) & 0x03030303ull;
    p ^= (p >> 1) & 0x01010101ull;
    return (uint32_t)(s | ((p & 0x01010101ull) << 7));
}

alignas(64) uint16_t g_code3x[256], g_code3s[512];
alignas(64) uint16_t g_scale_idx[32]; // int16 lane j <- word j / 8 of a broadcast qword (scales4)
alignas(64) uint16_t g_pidx[2][32];   // a 64-value group h's 32 codes: output qword m <- entries 16 h + 2 m, + 1

// each grid entry as four 3-bit level codes; false if a byte is not one of the 8 levels (a grid this file does not
// know)
bool build_codes3() {
    static const int lx[8] = {4, 12, 20, 28, 36, 44, 52, 62}, ls[8] = {1, 3, 5, 7, 9, 11, 13, 15};
    auto code = [](uint32_t e, const int* lv) -> int {
        int c = 0;
        for (int k = 0; k < 4; ++k) {
            const int b = (int)((e >> (8 * k)) & 255u);
            int l = -1;
            for (int j = 0; j < 8; ++j)
                if (lv[j] == b)
                    l = j;
            if (l < 0)
                return -1;
            c |= l << (3 * k);
        }
        return c;
    };
    for (int i = 0; i < 256; ++i) {
        const int c = code(iq3xxs_grid[i], lx);
        if (c < 0)
            return false;
        g_code3x[i] = (uint16_t)c;
    }
    for (int i = 0; i < 512; ++i) {
        const int c = code(iq3s_grid[i], ls);
        if (c < 0)
            return false;
        g_code3s[i] = (uint16_t)c;
    }
    for (int j = 0; j < 32; ++j)
        g_scale_idx[j] = (uint16_t)(j / 8);
    for (int h = 0; h < 2; ++h)
        for (int m = 0; m < 8; ++m) {
            g_pidx[h][4 * m] = g_pidx[h][4 * m + 1] = (uint16_t)(16 * h + 2 * m);
            g_pidx[h][4 * m + 2] = g_pidx[h][4 * m + 3] = (uint16_t)(16 * h + 2 * m + 1);
        }
    return true;
}

inline __m256i fold(__m512i a) { // a block's 16 int32 lanes -> ggml's 8 (lane k + lane k + 8), exact
    return _mm256_add_epi32(_mm512_castsi512_si256(a), _mm512_extracti64x4_epi64(a, 1));
}

inline __m512i scales4(int s0, int s1, int s2, int s3) { // int16 lanes 0-7 s0, 8-15 s1, 16-23 s2, 24-31 s3
    const uint64_t packed = (uint64_t)(uint16_t)s0 | ((uint64_t)(uint16_t)s1 << 16) | ((uint64_t)(uint16_t)s2 << 32) |
                            ((uint64_t)(uint16_t)s3 << 48);
    return _mm512_permutexvar_epi16(_mm512_load_si512((const void*)g_scale_idx), _mm512_set1_epi64((long long)packed));
}

// the codes of 32 word indices: 64 entries a register pair, NP pairs, blended by the index's bits 6, 7 (and 8)
template <int NP> inline __m512i lookup(const __m512i* T, __m512i idx) {
    __m512i r[NP];
    for (int j = 0; j < NP; ++j)
        r[j] = _mm512_permutex2var_epi16(T[2 * j], idx, T[2 * j + 1]);
    const __mmask32 m6 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(64));
    const __mmask32 m7 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(128));
    __m512i a =
        _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, r[0], r[1]), _mm512_mask_blend_epi16(m6, r[2], r[3]));
    if constexpr (NP == 8) {
        const __mmask32 m8 = _mm512_test_epi16_mask(idx, _mm512_set1_epi16(256));
        const __m512i b = _mm512_mask_blend_epi16(m7, _mm512_mask_blend_epi16(m6, r[4], r[5]),
                                                  _mm512_mask_blend_epi16(m6, r[6], r[7]));
        a = _mm512_mask_blend_epi16(m8, a, b);
    }
    return a;
}

template <int TY, int NT>
void iq3_rows_512(const uint8_t* w, size_t rb, int nb, const block_q8_K* const* y, float* const* out, int r0, int r1) {
    constexpr int NTAB = TY == GGML_TYPE_IQ3_XXS ? 8 : 16;
    constexpr size_t BB = TY == GGML_TYPE_IQ3_XXS ? sizeof(block_iq3_xxs) : sizeof(block_iq3_s);
    __m512i T[NTAB];
    for (int k = 0; k < NTAB; ++k)
        T[k] = _mm512_load_si512((const void*)((TY == GGML_TYPE_IQ3_XXS ? g_code3x : g_code3s) + 32 * k));
    // code -> grid byte (IQ3_XXS 4 .. 62, IQ3_S 1 .. 15) in every 128-bit lane; byte b of an output qword <- 3 bits at
    // [0, 3, 6, 9] (its first entry's code, word 0) or [32, 35, 38, 41] (the second's, word 2)
    const __m512i lut = TY == GGML_TYPE_IQ3_XXS ? _mm512_set4_epi32(0, 0, 0x3E342C24, 0x1C140C04)
                                                : _mm512_set4_epi32(0, 0, 0x0F0D0B09, 0x07050301);
    const __m512i ctl = _mm512_set1_epi64(0x2926232009060300LL);
    const __m512i seven = _mm512_set1_epi8(7), zero = _mm512_setzero_si512();
    const __m512i pidx[2] = {_mm512_load_si512((const void*)g_pidx[0]), _mm512_load_si512((const void*)g_pidx[1])};
    for (int r = r0; r < r1; ++r) {
        const uint8_t* row = w + (size_t)r * rb;
        __m256 accf[NT];
        for (int t = 0; t < NT; ++t)
            accf[t] = _mm256_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = row + (size_t)i * BB;
            __m512i codes[2];
            if constexpr (TY == GGML_TYPE_IQ3_XXS) {
                const __m512i q = _mm512_loadu_si512((const void*)(blk + 2));
                codes[0] = lookup<4>(T, _mm512_cvtepu8_epi16(_mm512_castsi512_si256(q)));
                codes[1] = lookup<4>(T, _mm512_cvtepu8_epi16(_mm512_extracti64x4_epi64(q, 1)));
            } else {
                const uint8_t* qh = blk + 2 + QK_K / 4;
                const __m512i hi = _mm512_set1_epi16(256);
                const __m512i ia = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(blk + 2)));
                const __m512i ib = _mm512_cvtepu8_epi16(_mm256_loadu_si256((const __m256i*)(blk + 34)));
                // (index k of chunk c: qs[8 c + k] | bit k of qh[c] << 8 - the 32 bits of qh[0..3] are chunks 0..3's)
                codes[0] = lookup<8>(T, _mm512_or_si512(ia, _mm512_maskz_mov_epi16((__mmask32)u32(qh), hi)));
                codes[1] = lookup<8>(T, _mm512_or_si512(ib, _mm512_maskz_mov_epi16((__mmask32)u32(qh + 4), hi)));
            }
            __m512i acc[NT];
            for (int t = 0; t < NT; ++t)
                acc[t] = _mm512_setzero_si512();
            for (int p = 0; p < 4; ++p) {
                const __m512i rep = _mm512_permutexvar_epi16(pidx[p & 1], codes[p >> 1]);
                const __m512i g =
                    _mm512_shuffle_epi8(lut, _mm512_and_si512(_mm512_multishift_epi64_epi8(ctl, rep), seven));
                uint64_t sm;
                int sa, sb;
                if constexpr (TY == GGML_TYPE_IQ3_XXS) {
                    const uint8_t* sw = blk + 2 + QK_K / 4 + 8 * p;
                    const uint32_t wa = u32(sw), wb = u32(sw + 4);
                    sm = (uint64_t)signs4(wa) | ((uint64_t)signs4(wb) << 32);
                    sa = 2 * (int)(wa >> 28) + 1;
                    sb = 2 * (int)(wb >> 28) + 1;
                } else {
                    std::memcpy(&sm, blk + 2 + QK_K / 4 + QK_K / 32 + 8 * p, 8);
                    const int sc = blk[2 + QK_K / 4 + QK_K / 32 + QK_K / 8 + p];
                    sa = 2 * (sc & 0xf) + 1;
                    sb = 2 * (sc >> 4) + 1;
                }
                const __mmask64 m = _cvtu64_mask64(sm);
                const __m512i S = scales4(sa, sa, sb, sb);
                for (int t = 0; t < NT; ++t) {
                    const __m512i yv = _mm512_loadu_si512((const void*)(y[t][i].qs + 64 * p));
                    const __m512i ys = _mm512_mask_sub_epi8(yv, m, zero, yv);
                    acc[t] = _mm512_add_epi32(acc[t], _mm512_madd_epi16(_mm512_maddubs_epi16(g, ys), S));
                }
            }
            uint16_t dh;
            std::memcpy(&dh, blk, 2);
            const float block_scale = TY == GGML_TYPE_IQ3_XXS ? 0.25f : 1.0f;
            const float dx = block_scale * _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(dh)));
            for (int t = 0; t < NT; ++t)
                accf[t] = _mm256_fmadd_ps(_mm256_set1_ps(dx * y[t][i].d), _mm256_cvtepi32_ps(fold(acc[t])), accf[t]);
        }
        for (int t = 0; t < NT; ++t)
            out[t][r] = hsum(accf[t]);
    }
}

template <int Type>
void run_iq3_register(const uint8_t* weights, size_t row_bytes, int columns, const void* const* input, int tokens,
                      float* const* output, int begin, int end) {
    const int blocks = columns / QK_K;
    const block_q8_K* activation[4];
    for (int token = 0; token < tokens; ++token)
        activation[token] = static_cast<const block_q8_K*>(input[token]);
    switch (tokens) {
    case 1:
        iq3_rows_512<Type, 1>(weights, row_bytes, blocks, activation, output, begin, end);
        break;
    case 2:
        iq3_rows_512<Type, 2>(weights, row_bytes, blocks, activation, output, begin, end);
        break;
    case 3:
        iq3_rows_512<Type, 3>(weights, row_bytes, blocks, activation, output, begin, end);
        break;
    case 4:
        iq3_rows_512<Type, 4>(weights, row_bytes, blocks, activation, output, begin, end);
        break;
    }
}

} // namespace

bool iq3_register_rows(int type, const uint8_t* weights, size_t row_bytes, int columns, const void* const* input,
                       int tokens, float* const* output, int begin, int end) {
    static const bool tables_ready = build_codes3();
    if (!tables_ready)
        return false;
    if (type == GGML_TYPE_IQ3_XXS)
        run_iq3_register<GGML_TYPE_IQ3_XXS>(weights, row_bytes, columns, input, tokens, output, begin, end);
    else
        run_iq3_register<GGML_TYPE_IQ3_S>(weights, row_bytes, columns, input, tokens, output, begin, end);
    return true;
}

} // namespace tyloi::cpu::gguf::simd
