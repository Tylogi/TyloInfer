#pragma once
// Cover each whole Q8 block before scaling; original GGUF bytes are unchanged.
// M=1 and high-M Q6 windows share this decoder. These loads read global weights.
template <int Format> struct M1PreparedAffineK {
    static constexpr int qk = 256, parts = 8, step = 1;
    struct Weight {
        int codes[8];
        int scale0, scale1;
        float2 dm;
    };
    struct Activation {
        int codes[8];
        int lo_sum, hi_sum;
        float scale;
    };
    template <bool Streaming> __device__ static Weight load_impl(const void* data, int block, int part) {
        Weight w;
        if constexpr (Format == GGML_TYPE_Q6_K) {
            // Neighboring Q6 fragments share low and high words. Keep these
            // lines cacheable in a window and stream them for single-row reuse.
            const auto read = [](const auto* p) {
                if constexpr (Streaming)
                    return __ldcs(p);
                else
                    return *p;
            };
            const auto* b = static_cast<const block_q6_K*>(data) + block;
            // Q6_K blocks are 210 bytes and preserve only halfword alignment.
            // Read aligned words and reconstruct the two-byte-shifted words.
            // The final shifted low/high read extends into qh/scales in this
            // same block, so it needs neither padding nor a preceding block.
            const auto* low = b->ql + 64 * (part / 4) + 32 * (part & 1);
            const auto* high = b->qh + 32 * (part / 4);
            const unsigned skew = unsigned(reinterpret_cast<std::uintptr_t>(b) & 2);
            const unsigned shift = 8 * skew;
            const auto* low_words = reinterpret_cast<const unsigned*>(low + skew);
            const auto* high_words = reinterpret_cast<const unsigned*>(high + skew);
            unsigned previous_low = unsigned(read(reinterpret_cast<const unsigned short*>(low))) << 16;
            unsigned previous_high = unsigned(read(reinterpret_cast<const unsigned short*>(high))) << 16;
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                const unsigned next_low = read(low_words + j), next_high = read(high_words + j);
                const unsigned lo = __funnelshift_l(previous_low, next_low, shift);
                const unsigned hi = __funnelshift_l(previous_high, next_high, shift);
                previous_low = next_low;
                previous_high = next_high;
                const unsigned code =
                    ((lo >> (4 * ((part / 2) & 1))) & 0x0f0f0f0fu) | (((hi >> (2 * (part & 3))) << 4) & 0x30303030u);
                w.codes[j] = int((code + 0x60606060u) ^ 0x80808080u);
            }
            w.scale0 = read(b->scales + 2 * part);
            w.scale1 = read(b->scales + 2 * part + 1);
            w.dm = make_float2(__half2float(read(&b->d)), 0.f);
        } else {
            using Block = std::conditional_t<Format == GGML_TYPE_Q4_K, block_q4_K, block_q5_K>;
            const auto* b = static_cast<const Block*>(data) + block;
            const auto* low = reinterpret_cast<const unsigned*>(b->qs + 32 * (part / 2));
#pragma unroll
            for (int j = 0; j < 8; ++j) {
                unsigned code = (__ldcs(low + j) >> (4 * (part & 1))) & 0x0f0f0f0fu;
                if constexpr (Format == GGML_TYPE_Q5_K)
                    code |= ((__ldcs(reinterpret_cast<const unsigned*>(b->qh) + j) >> part) << 4) & 0x10101010u;
                w.codes[j] = int(code);
            }
            if (part < 4) {
                w.scale0 = __ldcs(b->scales + part) & 63;
                w.scale1 = __ldcs(b->scales + part + 4) & 63;
            } else {
                w.scale0 = (__ldcs(b->scales + part + 4) & 15) | ((__ldcs(b->scales + part - 4) >> 6) << 4);
                w.scale1 = (__ldcs(b->scales + part + 4) >> 4) | ((__ldcs(b->scales + part) >> 6) << 4);
            }
            w.dm = __half22float2(__ldcs(&b->dm));
        }
        return w;
    }
    __device__ static Weight load(const void* data, int block, int part) { return load_impl<false>(data, block, part); }
    __device__ static Weight load_streaming(const void* data, int block, int part) {
        return load_impl<true>(data, block, part);
    }
    __device__ static Activation load_activation(const block_q8_1* x, int part) {
        Activation a;
        const auto& v = x[part];
        a.scale = __low2float(v.ds);
        a.lo_sum = 0;
        a.hi_sum = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            a.codes[j] = get_int_b4(v.qs, j);
            if constexpr (Format != GGML_TYPE_Q6_K) {
                if (j < 4)
                    a.lo_sum = ggml_cuda_dp4a(0x01010101, a.codes[j], a.lo_sum);
                else
                    a.hi_sum = ggml_cuda_dp4a(0x01010101, a.codes[j], a.hi_sum);
            }
        }
        return a;
    }
    __device__ static float apply_activation(const Weight& w, const Activation& a) {
        int lo = 0, hi = 0;
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            if (j < 4)
                lo = ggml_cuda_dp4a(w.codes[j], a.codes[j], lo);
            else
                hi = ggml_cuda_dp4a(w.codes[j], a.codes[j], hi);
        }
        if constexpr (Format == GGML_TYPE_Q6_K)
            return w.dm.x * (a.scale * (lo * w.scale0 + hi * w.scale1));
        else
            return w.dm.x * (a.scale * ((lo + hi) * w.scale0)) -
                   w.dm.y * (a.scale * ((a.lo_sum + a.hi_sum) * w.scale1));
    }
};
template <> struct M1PreparedDot<GGML_TYPE_Q4_K> : M1PreparedAffineK<GGML_TYPE_Q4_K> {};
template <> struct M1PreparedDot<GGML_TYPE_Q5_K> : M1PreparedAffineK<GGML_TYPE_Q5_K> {};
template <> struct M1PreparedDot<GGML_TYPE_Q6_K> : M1PreparedAffineK<GGML_TYPE_Q6_K> {};
