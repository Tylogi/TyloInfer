// Adapted from Strata src/kernels/cpu/tq_states.hpp and tq_avx2.cpp.
// Copyright (c) 2026 Niko1221 and the Strata contributors.
// Incorporated ggml code: Copyright (c) 2023-2026 The ggml authors.
// MIT: LICENSES/Strata-MIT.txt and LICENSES/llama.cpp-MIT.txt.
#include "gguf_cpu_simd.h"
#include "engine/tensor/encoding/ggml/src/ggml-quants.h"
#include "engine/tensor/encoding/gyro/format.h"
#include <immintrin.h>
#include <array>
#include <cstring>
#include <stdexcept>
namespace tyloi::cpu::gguf::simd {
namespace {
constexpr int kTqMaxTokens = 4;
struct TqAct {
    const int16_t* q;
    const float* d;
};
const int16_t* tq_state_table() {
    static const auto table = [] {
        static const uint16_t codebook[] = {
#include "engine/tensor/encoding/gyro/codebook_f16.inc"
        };
        std::array<int16_t, 32768 * 4> result{};
        for (uint32_t s = 0; s < 32768; ++s)
            for (uint32_t p = 0; p < 2; ++p)
                for (int j = 0; j < 2; ++j) {
                    const float v = ggml_fp16_to_fp32(codebook[2 * tq_codebook_index(s, p) + j]) * 8192.f;
                    result[4 * s + 2 * p + j] = int16_t(v < 0 ? v - .5f : v + .5f);
                }
        return result;
    }();
    return table.data();
}
inline constexpr uint32_t kTqStateMask = 0x7fffu;

inline uint32_t tq_ld32(const uint8_t* p) {
    uint32_t v;
    std::memcpy(&v, p, 4);
    return v; // x86 (and every target Strata builds for) is little-endian
}

/// State t alone (t a constant after unrolling); `wrap` = tq_wrap<KB>(qs) for the TQK windows past the end.
template <int KB> inline uint64_t tq_wrap(const uint8_t* qs) {
    if constexpr (KB == 8)
        return 0;
    else
        return (uint64_t)tq_ld32(qs + 4 * KB - 4) | ((uint64_t)tq_ld32(qs) << 32);
}
template <int KB> inline uint32_t tq_state(const uint8_t* qs, uint64_t wrap, int t) {
    if constexpr (KB == 8) {
        return (((uint32_t)qs[(t + 31) & 31] << 8) | qs[t]) & kTqStateMask;
    } else {
        constexpr int NB = 4 * KB;
        const int off = (31 - t) * KB, b = off >> 3;
        const uint32_t v = b + 4 <= NB ? tq_ld32(qs + b) >> (off & 7) : (uint32_t)(wrap >> (off - 8 * (NB - 4)));
        return v & kTqStateMask;
    }
}

template <int KB> inline void tq_states(const uint8_t* qs, uint32_t* st) {
    if constexpr (KB == 8) {
        st[0] = (((uint32_t)qs[31] << 8) | qs[0]) & kTqStateMask;
#if defined(__GNUC__)
#pragma GCC unroll 31
#endif
        for (int t = 1; t < 32; ++t)
            st[t] = (((uint32_t)qs[t - 1] << 8) | qs[t]) & kTqStateMask;
    } else {
        constexpr int NB = 4 * KB;
        const uint64_t wrap = (uint64_t)tq_ld32(qs + NB - 4) | ((uint64_t)tq_ld32(qs) << 32);
#if defined(__GNUC__)
#pragma GCC unroll 32
#endif
        for (int t = 0; t < 32; ++t) {
            const int off = (31 - t) * KB, b = off >> 3;
            const uint32_t v = b + 4 <= NB ? tq_ld32(qs + b) >> (off & 7) : (uint32_t)(wrap >> (off - 8 * (NB - 4)));
            st[t] = v & kTqStateMask;
        }
    }
}

/// TQP (Gyro-L): 64 pair-trellis steps; state t = the 16 stream bits from bit (63 - t)*KB, LSB first,
/// circular over 8*KB bytes (tqp_state in the fork's ggml-common.h).
template <int KB> inline uint32_t tq_state_tqp(const uint8_t* qs, int t) {
    constexpr int NB = 8 * KB;
    const uint32_t off = (uint32_t)(63 - t) * (uint32_t)KB;
    const uint32_t i0 = off >> 3;
    const uint32_t i1 = (i0 + 1) % (uint32_t)NB;
    const uint32_t i2 = (i0 + 2) % (uint32_t)NB;
    const uint32_t w = (uint32_t)qs[i0] | ((uint32_t)qs[i1] << 8) | ((uint32_t)qs[i2] << 16);
    return (w >> (off & 7)) & kTqStateMask;
}
template <int KB> inline void tq_states_tqp(const uint8_t* qs, uint32_t* st) {
#if defined(__GNUC__)
#pragma GCC unroll 64
#endif
    for (int t = 0; t < 64; ++t)
        st[t] = tq_state_tqp<KB>(qs, t);
}
// All 64 states, the form of PR #5873 (STRATA_TQP_AVX2_FAST=1, AVX2 rows only): the stream copied once with its first 4
// bytes appended, so every state is one 32-bit read, a shift and a mask.  The same bits as tq_state_tqp.
template <int KB> inline void tq_states_tqp_fast(const uint8_t* qs, uint32_t* st) {
    constexpr int NB = 8 * KB;
    uint8_t buf[NB + 4];
    std::memcpy(buf, qs, NB);
    std::memcpy(buf + NB, qs, 4);
#if defined(__GNUC__)
#pragma GCC unroll 64
#endif
    for (int t = 0; t < 64; ++t) {
        const uint32_t off = (uint32_t)(63 - t) * (uint32_t)KB;
        st[t] = (tq_ld32(buf + (off >> 3)) >> (off & 7)) & kTqStateMask;
    }
}

/// fp16 bits -> float, exact (the block scales and the Q8_0 activation scales).
inline float tq_half_to_float(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    uint32_t exp = (h >> 10) & 0x1fu, man = h & 0x3ffu, bits;
    if (exp == 0x1fu) {
        bits = sign | 0x7f800000u | (man << 13);
    } else if (exp != 0) {
        bits = sign | ((exp + 112u) << 23) | (man << 13);
    } else if (man == 0) {
        bits = sign;
    } else { // subnormal: man * 2^-24, exact in float
        const float m = (float)man * (1.0f / 16777216.0f);
        return sign ? -m : m;
    }
    float f;
    std::memcpy(&f, &bits, 4);
    return f;
}

inline uint16_t tq_ld16(const uint8_t* p) {
    uint16_t v;
    std::memcpy(&v, p, 2);
    return v;
}

inline __m256i rows4(const long long* tab, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3) {
    __m256i v = _mm256_castsi128_si256(_mm_loadl_epi64((const __m128i*)(tab + s0)));
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s1]), 0x0C);
    v = _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s2]), 0x30);
    return _mm256_blend_epi32(v, _mm256_set1_epi64x(tab[s3]), 0xC0);
}

template <int KB>
void rows_t(const int16_t* table, const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt,
            float* const* out, int r0, int r1) {
    const int nb = n / 128;
    constexpr size_t bsz = 2 + 4 * KB;
    const long long* tab = (const long long*)table;
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t)r * row_bytes;
        __m128 acc[kTqMaxTokens];
        for (int t = 0; t < nt; ++t)
            acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t)i * bsz;
            const uint8_t* qs = blk + 2;
            const uint64_t wr = tq_wrap<KB>(qs);
            __m256i wv[8]; // wv[m] = weights 16m .. 16m+15 (states 4m .. 4m+3)
#if defined(__GNUC__)
#pragma GCC unroll 8
#endif
            for (int m = 0; m < 8; ++m)
                wv[m] = rows4(tab, tq_state<KB>(qs, wr, 4 * m), tq_state<KB>(qs, wr, 4 * m + 1),
                              tq_state<KB>(qs, wr, 4 * m + 2), tq_state<KB>(qs, wr, 4 * m + 3));
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < nt; ++t) {
                const __m256i* q = (const __m256i*)(a[t]->q + 128 * i);
                const __m256i p0 = _mm256_add_epi32(_mm256_madd_epi16(wv[0], _mm256_loadu_si256(q + 0)),
                                                    _mm256_madd_epi16(wv[1], _mm256_loadu_si256(q + 1)));
                const __m256i p1 = _mm256_add_epi32(_mm256_madd_epi16(wv[2], _mm256_loadu_si256(q + 2)),
                                                    _mm256_madd_epi16(wv[3], _mm256_loadu_si256(q + 3)));
                const __m256i p2 = _mm256_add_epi32(_mm256_madd_epi16(wv[4], _mm256_loadu_si256(q + 4)),
                                                    _mm256_madd_epi16(wv[5], _mm256_loadu_si256(q + 5)));
                const __m256i p3 = _mm256_add_epi32(_mm256_madd_epi16(wv[6], _mm256_loadu_si256(q + 6)),
                                                    _mm256_madd_epi16(wv[7], _mm256_loadu_si256(q + 7)));
                // per 128-bit lane [p0, p1, p2, p3] partial sums, then the two lanes added: S[0..3], exact
                const __m256i h = _mm256_hadd_epi32(_mm256_hadd_epi32(p0, p1), _mm256_hadd_epi32(p2, p3));
                const __m128i s = _mm_add_epi32(_mm256_castsi256_si128(h), _mm256_extracti128_si256(h, 1));
                const __m128 sc = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i));
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s), sc, acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

// TQP (147-149): 64 pair-steps per 128-value block.  A step's two weights are the FIRST pair of its state
// table row, so 8 states make one YMM of 16 int16 weights, and a 32-value group (16 steps) is two YMM of
// weights against two YMM of activations: VPMADDWD, one exact int32 sum per group, then the four group sums
// go into the same per-token __m128 the other kernels use, so the float part is the scalar kernel's.
inline __m256i pairs8(const int16_t* tab, uint32_t s0, uint32_t s1, uint32_t s2, uint32_t s3, uint32_t s4, uint32_t s5,
                      uint32_t s6, uint32_t s7) {
    const __m128i a0 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*)(tab + 4 * s0)),
                                          _mm_loadl_epi64((const __m128i*)(tab + 4 * s1)));
    const __m128i a1 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*)(tab + 4 * s2)),
                                          _mm_loadl_epi64((const __m128i*)(tab + 4 * s3)));
    const __m128i a2 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*)(tab + 4 * s4)),
                                          _mm_loadl_epi64((const __m128i*)(tab + 4 * s5)));
    const __m128i a3 = _mm_unpacklo_epi32(_mm_loadl_epi64((const __m128i*)(tab + 4 * s6)),
                                          _mm_loadl_epi64((const __m128i*)(tab + 4 * s7)));
    return _mm256_set_m128i(_mm_unpacklo_epi64(a2, a3), _mm_unpacklo_epi64(a0, a1));
}

template <int KB>
void rows_tqp_t(const uint8_t* w, size_t row_bytes, int n, const TqAct* const* a, int nt, float* const* out, int r0,
                int r1) {
    const int nb = n / 128;
    constexpr size_t bsz = 2 + 8 * KB;
    const int16_t* tab = tq_state_table();
    for (int r = r0; r < r1; ++r) {
        const uint8_t* x = w + (size_t)r * row_bytes;
        __m128 acc[kTqMaxTokens];
        for (int t = 0; t < nt; ++t)
            acc[t] = _mm_setzero_ps();
        for (int i = 0; i < nb; ++i) {
            const uint8_t* blk = x + (size_t)i * bsz;
            uint32_t st[64];
            tq_states_tqp<KB>(blk + 2, st);
            __m256i wv[8]; // wv[2g], wv[2g+1]: the weights of the 32-value group g
#if defined(__GNUC__)
#pragma GCC unroll 4
#endif
            for (int g = 0; g < 4; ++g) {
                const uint32_t* s = st + 16 * g;
                wv[2 * g] = pairs8(tab, s[0], s[1], s[2], s[3], s[4], s[5], s[6], s[7]);
                wv[2 * g + 1] = pairs8(tab, s[8], s[9], s[10], s[11], s[12], s[13], s[14], s[15]);
            }
            const __m128 dx = _mm_set1_ps(tq_half_to_float(tq_ld16(blk)));
            for (int t = 0; t < nt; ++t) {
                const __m256i* q = (const __m256i*)(a[t]->q + 128 * i);
                int32_t sum[4];
#if defined(__GNUC__)
#pragma GCC unroll 4
#endif
                for (int g = 0; g < 4; ++g) {
                    const __m256i p =
                        _mm256_add_epi32(_mm256_madd_epi16(wv[2 * g], _mm256_loadu_si256(q + 2 * g)),
                                         _mm256_madd_epi16(wv[2 * g + 1], _mm256_loadu_si256(q + 2 * g + 1)));
                    __m128i s = _mm_add_epi32(_mm256_castsi256_si128(p), _mm256_extracti128_si256(p, 1));
                    s = _mm_hadd_epi32(s, s);
                    s = _mm_hadd_epi32(s, s);
                    sum[g] = _mm_cvtsi128_si32(s);
                }
                const __m128 sc = _mm_mul_ps(dx, _mm_loadu_ps(a[t]->d + 4 * i));
                const __m128i s4 = _mm_set_epi32(sum[3], sum[2], sum[1], sum[0]);
                acc[t] = _mm_fmadd_ps(_mm_cvtepi32_ps(s4), sc, acc[t]);
            }
        }
        for (int t = 0; t < nt; ++t) {
            alignas(16) float v[4];
            _mm_store_ps(v, acc[t]);
            out[t][r] = ((v[0] + v[1]) + (v[2] + v[3])) * (1.0f / 8192.0f);
        }
    }
}

} // namespace
void trellis_rows(int type, const uint8_t* w, size_t stride, int n, const void* const* a, int nt, float* const* out,
                  int r0, int r1) {
    // The host projection prepares these once, accounting for their workspace.
    TqAct acts[4];
    const TqAct* ptr[4];
    for (int t = 0; t < nt; ++t) {
        const auto* qi =
            reinterpret_cast<const int16_t*>(static_cast<const uint8_t*>(a[t]) + trellis_activation_offset(n));
        const auto* d = reinterpret_cast<const float*>(qi + n);
        acts[t] = {qi, d};
        ptr[t] = &acts[t];
    }
    const auto* table = tq_state_table();
    switch (type) {
    case 144:
        rows_t<8>(table, w, stride, n, ptr, nt, out, r0, r1);
        break;
    case 145:
        rows_t<6>(table, w, stride, n, ptr, nt, out, r0, r1);
        break;
    case 146:
        rows_t<7>(table, w, stride, n, ptr, nt, out, r0, r1);
        break;
    case 147:
        rows_tqp_t<5>(w, stride, n, ptr, nt, out, r0, r1);
        break;
    case 148:
        rows_tqp_t<6>(w, stride, n, ptr, nt, out, r0, r1);
        break;
    case 149:
        rows_tqp_t<7>(w, stride, n, ptr, nt, out, r0, r1);
        break;
    case 150:
        rows_t<5>(table, w, stride, n, ptr, nt, out, r0, r1);
        break;
    case 151:
        rows_t<4>(table, w, stride, n, ptr, nt, out, r0, r1);
        break;
    default:
        throw std::invalid_argument("unsupported CPU trellis projection");
    }
}
} // namespace tyloi::cpu::gguf::simd
