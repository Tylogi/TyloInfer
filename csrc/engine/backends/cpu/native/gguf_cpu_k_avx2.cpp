// Q4_K and Q6_K dots adapted from Strata's kq_dots_avx2.cpp and dot_avx2.cpp.
// Copyright (c) 2026 Niko1221 and the Strata contributors.
// MIT license: LICENSES/Strata-MIT.txt.
#include "gguf_cpu_simd.h"

#define GGML_COMMON_DECL_CPP
#include "components/ggml/src/ggml-common.h"
#include <immintrin.h>
#include <array>
#include <cstring>
#include <stdexcept>

namespace tyloi::cpu::gguf::simd {
namespace {

#if defined(_MSC_VER)
inline float h2f(uint16_t h) { return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128((int)h))); }
#else
inline float h2f(uint16_t h) { return _cvtsh_ss(h); }
#endif

inline uint32_t ld32(const uint8_t* p) { uint32_t v; std::memcpy(&v, p, 4); return v; }
inline uint16_t ld16(const uint8_t* p) { return (uint16_t)(p[0] | (p[1] << 8)); }
inline float ldf(const uint8_t* p) { float v; std::memcpy(&v, p, 4); return v; }
inline __m256i ld256(const uint8_t* p) { return _mm256_loadu_si256((const __m256i*)p); }

inline float tree8(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    const __m128 b = _mm_add_ps(a, _mm_movehl_ps(a, a));
    return _mm_cvtss_f32(_mm_add_ss(b, _mm_shuffle_ps(b, b, 1)));
}

// Strata's Q6_K integer-lane decomposition, sharing decoded weights across
// the token group. The bias uses Q8_K's stored 16-element sums.
void q6_dot(const block_q6_K* x,int nb,const void* const* input,int nt,float* out) {
    __m256 accum[4];
    for(int t=0;t<nt;++t)accum[t]=_mm256_setzero_ps();
    const auto low=_mm256_set1_epi8(15),high=_mm256_set1_epi8(48);
    const auto pick=_mm256_setr_epi8(0,1,0,1,0,1,0,1,0,1,0,1,0,1,0,1,
                                   2,3,2,3,2,3,2,3,2,3,2,3,2,3,2,3);
    for(int b=0;b<nb;++b) {
        alignas(32) int16_t sc[16];
        const auto scales=_mm256_cvtepi8_epi16(_mm_loadu_si128(reinterpret_cast<const __m128i*>(x[b].scales)));
        _mm256_store_si256(reinterpret_cast<__m256i*>(sc),scales);
        __m256i sums[4];for(int t=0;t<nt;++t)sums[t]=_mm256_setzero_si256();
        for(int half=0;half<2;++half) {
            const auto a=ld256(x[b].ql+half*64),c=ld256(x[b].ql+half*64+32),h=ld256(x[b].qh+half*32);
            const __m256i q[4]={
                _mm256_or_si256(_mm256_and_si256(a,low),_mm256_and_si256(_mm256_slli_epi16(h,4),high)),
                _mm256_or_si256(_mm256_and_si256(c,low),_mm256_and_si256(_mm256_slli_epi16(h,2),high)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(a,4),low),_mm256_and_si256(h,high)),
                _mm256_or_si256(_mm256_and_si256(_mm256_srli_epi16(c,4),low),_mm256_and_si256(_mm256_srli_epi16(h,2),high))};
            for(int g=0;g<4;++g) {
                int32_t pair;std::memcpy(&pair,sc+half*8+g*2,4);
                const auto scale=_mm256_shuffle_epi8(_mm256_set1_epi32(pair),pick);
                for(int t=0;t<nt;++t) {
                    const auto& y=static_cast<const block_q8_K*>(input[t])[b];
                    const auto dot=_mm256_madd_epi16(_mm256_maddubs_epi16(q[g],
                        ld256(reinterpret_cast<const uint8_t*>(y.qs)+half*128+g*32)),scale);
                    sums[t]=_mm256_add_epi32(sums[t],dot);
                }
            }
        }
        const float d=h2f(x[b].d);
        for(int t=0;t<nt;++t) {
            const auto& y=static_cast<const block_q8_K*>(input[t])[b];
            const auto bias=_mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(y.bsums)),scales);
            const auto value=_mm256_sub_epi32(sums[t],_mm256_slli_epi32(bias,5));
            accum[t]=_mm256_fmadd_ps(_mm256_set1_ps(d*y.d),_mm256_cvtepi32_ps(value),accum[t]);
        }
    }
    for(int t=0;t<nt;++t)out[t]=tree8(accum[t]);
}
// the four min lanes sit in the even lanes: (k0 + k2) + (k1 + k3)
inline float tree4_even(__m256 v) {
    const __m128 a = _mm_add_ps(_mm256_castps256_ps128(v), _mm256_extractf128_ps(v, 1));
    return _mm_cvtss_f32(_mm_add_ss(a, _mm_movehl_ps(a, a)));
}
inline __m256i madd_group(__m256i u8, __m256i s8, __m256i scale16) { return _mm256_madd_epi16(_mm256_maddubs_epi16(u8, s8), scale16); }
inline __m256 acc_step(__m256 acc, float D, __m256i lanes) { return _mm256_fmadd_ps(_mm256_set1_ps(D), _mm256_cvtepi32_ps(lanes), acc); }


void q4k_dot(const block_q4_K* x, int nb, const void* const* act, int nt, float* res) {
    const uint8_t* xr = (const uint8_t*)x;
    const __m256i lowmask = _mm256_set1_epi8(0x0f);
    __m256 acc[8], accm[8];
    for (int t = 0; t < nt; ++t) acc[t] = accm[t] = _mm256_setzero_ps();
    for (int i = 0; i < nb; ++i) {
        const uint8_t* xb = xr + (size_t)i * 144;
        // 6-bit scales and mins (12 bytes): sc32[j] = scale j in both halves of a 32-bit word, mm = the mins as 32-bit words
        const uint32_t u0 = ld32(xb + 4), u1 = ld32(xb + 8), u2 = ld32(xb + 12);
        const uint32_t sc_lo = u0 & 0x3f3f3f3fu, m_lo = u1 & 0x3f3f3f3fu;
        const uint32_t sc_hi = (u2 & 0x0f0f0f0fu) | (((u0 >> 6) & 0x03030303u) << 4);
        const uint32_t m_hi = ((u2 >> 4) & 0x0f0f0f0fu) | (((u1 >> 6) & 0x03030303u) << 4);
        const __m256i scd = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)sc_lo | ((uint64_t)sc_hi << 32))));
        alignas(32) uint32_t sc32[8];
        _mm256_store_si256((__m256i*)sc32, _mm256_or_si256(scd, _mm256_slli_epi32(scd, 16)));
        const __m256i mm = _mm256_cvtepu8_epi32(_mm_cvtsi64_si128((long long)((uint64_t)m_lo | ((uint64_t)m_hi << 32))));
        // the weights' nibbles, unpacked once for all tokens: sub-block 2g from the low and 2g + 1 from the high nibbles of qs[32g .. 32g+31]
        __m256i w[8];
        for (int g = 0; g < 4; ++g) {
            const __m256i q = ld256(xb + 16 + 32 * g);
            w[2 * g] = _mm256_and_si256(q, lowmask);
            w[2 * g + 1] = _mm256_and_si256(_mm256_srli_epi16(q, 4), lowmask);
        }
        const float dw = h2f(ld16(xb)), dmin = h2f(ld16(xb + 2));
        for (int t = 0; t < nt; ++t) {
            const uint8_t* yb = (const uint8_t*)act[t] + (size_t)i * 292;
            const float da = ldf(yb);
            __m256i s0 = _mm256_setzero_si256(), s1 = _mm256_setzero_si256();
            for (int g = 0; g < 4; ++g) {
                s0 = _mm256_add_epi32(s0, madd_group(w[2 * g], ld256(yb + 4 + 64 * g), _mm256_set1_epi32((int)sc32[2 * g])));
                s1 = _mm256_add_epi32(s1, madd_group(w[2 * g + 1], ld256(yb + 4 + 64 * g + 32), _mm256_set1_epi32((int)sc32[2 * g + 1])));
            }
            acc[t] = acc_step(acc[t], dw * da, _mm256_add_epi32(s0, s1));
            // min lanes: m_j * (bsums[2j] + bsums[2j+1]) with the pair added as 16-bit integers; lane k = j = 2k and 2k + 1 added
            const __m256i bs = ld256(yb + 260);
            const __m256i p = _mm256_madd_epi16(_mm256_add_epi16(bs, _mm256_srli_epi32(bs, 16)), mm);
            const __m256i v = _mm256_add_epi32(p, _mm256_srli_epi64(p, 32));
            accm[t] = _mm256_fmadd_ps(_mm256_set1_ps(dmin * da), _mm256_cvtepi32_ps(v), accm[t]);
        }
    }
    for (int t = 0; t < nt; ++t) res[t] = tree8(acc[t]) - tree4_even(accm[t]);
}


float half_value(ggml_half value) {
    return _mm_cvtss_f32(_mm_cvtph_ps(_mm_cvtsi32_si128(value)));
}

int sum_i32(__m256i value) {
    auto sum = _mm_add_epi32(_mm256_castsi256_si128(value), _mm256_extracti128_si256(value, 1));
    sum = _mm_hadd_epi32(sum, sum);
    return _mm_cvtsi128_si32(_mm_hadd_epi32(sum, sum));
}

template<int Tokens>void project_q5_fast(const std::uint8_t* data,std::size_t row_bytes,int columns,
        const void* const* inputs,float* const* output,int begin,int end) {
    const auto low_mask=_mm256_set1_epi8(15), high_bit=_mm256_set1_epi8(16);
    for(int row=begin;row<end;++row) {
        const auto* weights=reinterpret_cast<const block_q5_K*>(data+row*row_bytes);
        float result[Tokens]{};
        for(int block=0;block<columns/256;++block) {
            const auto& w=weights[block];
            const auto high=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qh));
            __m256i dots[Tokens];
            for(int t=0;t<Tokens;++t)dots[t]=_mm256_setzero_si256();
            const auto u1=ld32(w.scales+4),u2=ld32(w.scales+8);
            const auto mins_lo=u1&0x3f3f3f3fu;
            const auto mins_hi=((u2>>4)&0x0f0f0f0fu)|(((u1>>6)&0x03030303u)<<4);
            const auto mins8=_mm_cvtepu8_epi16(_mm_cvtsi64_si128((uint64_t(mins_hi)<<32)|mins_lo));
            const auto mins16=_mm256_inserti128_si256(_mm256_castsi128_si256(_mm_unpacklo_epi16(mins8,mins8)),_mm_unpackhi_epi16(mins8,mins8),1);
            const auto group=[&](int G) {
                const int part=G/2;
                const int scale=G<4 ? w.scales[G]&63 : (w.scales[G+4]&15)|((w.scales[G-4]>>6)<<4);
                auto codes=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(w.qs+part*32));
                if(G&1)codes=_mm256_srli_epi16(codes,4);
                codes=_mm256_and_si256(codes,low_mask);
                const auto mask=_mm256_set1_epi8(static_cast<char>(1u<<G));
                codes=_mm256_or_si256(codes,_mm256_and_si256(_mm256_cmpeq_epi8(_mm256_and_si256(high,mask),mask),high_bit));
                const auto scales=_mm256_set1_epi16(static_cast<short>(scale));
                for(int t=0;t<Tokens;++t) {
                    const auto& a=static_cast<const block_q8_K*>(inputs[t])[block];
                    const auto values=_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.qs+G*32));
                    dots[t]=_mm256_add_epi32(dots[t],_mm256_madd_epi16(_mm256_maddubs_epi16(codes,values),scales));
                }
            };
            // One activation permits full unrolling. Multiple activations keep
            // only the current decoded group live to avoid vector spills.
            if constexpr(Tokens==1) {group(0);group(1);group(2);group(3);group(4);group(5);group(6);group(7);}
            else for(int g=0;g<8;++g)group(g);
            const float scale=half_value(w.data.data.d),minimum=half_value(w.data.data.dmin);
            for(int t=0;t<Tokens;++t) {
                const auto& a=static_cast<const block_q8_K*>(inputs[t])[block];
                const int bias=sum_i32(_mm256_madd_epi16(_mm256_loadu_si256(reinterpret_cast<const __m256i*>(a.bsums)),mins16));
                result[t]+=scale*a.d*sum_i32(dots[t])-minimum*a.d*bias;
            }
        }
        for(int t=0;t<Tokens;++t)output[t][row]=result[t];
    }
}

} // namespace

void k256_rows(int type, const std::uint8_t* data, std::size_t row_bytes, int columns,
        const void* const* input, int tokens, float* const* output, int begin, int end) {
    if (type == 12) {
        float values[4];
        for (int row = begin; row < end; ++row) {
            q4k_dot(reinterpret_cast<const block_q4_K*>(data + row * row_bytes), columns / 256,
                input, tokens, values);
            for (int token = 0; token < tokens; ++token) output[token][row] = values[token];
        }
    }
    else if (type == 13) {
        switch (tokens) {
        case 1: project_q5_fast<1>(data, row_bytes, columns, input, output, begin, end); break;
        case 2: project_q5_fast<2>(data, row_bytes, columns, input, output, begin, end); break;
        case 3: project_q5_fast<3>(data, row_bytes, columns, input, output, begin, end); break;
        case 4: project_q5_fast<4>(data, row_bytes, columns, input, output, begin, end); break;
        default: throw std::invalid_argument("Q5_K CPU projection requires one to four rows");
        }
    }
    else if (type == 14) {
        float values[4];
        for (int row = begin; row < end; ++row) {
            q6_dot(reinterpret_cast<const block_q6_K*>(data + row * row_bytes), columns / 256,
                input, tokens, values);
            for (int token = 0; token < tokens; ++token) output[token][row] = values[token];
        }
    }
    else throw std::invalid_argument("unsupported K-quant CPU projection");
}

} // namespace tyloi::cpu::gguf::simd
