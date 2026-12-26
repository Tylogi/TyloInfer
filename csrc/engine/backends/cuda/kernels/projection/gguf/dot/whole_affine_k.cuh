#pragma once

namespace tyloi::cuda::gguf {

// Whole 64-value groups reduce repeated metadata loads and affine scaling.
// The grouping follows Strata's moe_q4k.cuh; MIT: third_party/strata.LICENSE.
template <int Format> struct WholeAffineK {
    static_assert(Format == GGML_TYPE_Q4_K || Format == GGML_TYPE_Q5_K);
    static constexpr int qk = 256, parts = 4, step = 1;
    using Block = std::conditional_t<Format == GGML_TYPE_Q5_K, block_q5_K, block_q4_K>;
    struct Weight {
        uint4 low0, low1, high0{}, high1{};
        std::uint16_t aux[2];
        float2 dm;
        int shift;
    };
    struct Activation {
        const block_q8_1* input;
    };
    __device__ static uint4 words(const std::uint8_t* source) {
        if (!(reinterpret_cast<std::uintptr_t>(source) % alignof(uint4)))
            return __ldg(reinterpret_cast<const uint4*>(source));
        return make_uint4(get_int_b4(source, 0), get_int_b4(source, 1), get_int_b4(source, 2), get_int_b4(source, 3));
    }
    __device__ static Weight load(const void* data, int block, int part) {
        const auto* b = static_cast<const Block*>(data) + block;
        Weight w;
        w.low0 = words(b->qs + 32 * part);
        w.low1 = words(b->qs + 32 * part + 16);
        if constexpr (Format == GGML_TYPE_Q5_K) {
            w.high0 = words(b->qh);
            w.high1 = words(b->qh + 16);
        }
        const auto* s = reinterpret_cast<const std::uint16_t*>(b->scales);
        if (part < 2) {
            w.aux[0] = s[part] & 0x3f3f;
            w.aux[1] = s[part + 2] & 0x3f3f;
        } else {
            w.aux[0] = ((s[part + 2] >> 0) & 0x0f0f) | ((s[part - 2] & 0xc0c0) >> 2);
            w.aux[1] = ((s[part + 2] >> 4) & 0x0f0f) | ((s[part] & 0xc0c0) >> 2);
        }
        w.dm = __half22float2(b->dm);
        w.shift = 2 * part;
        return w;
    }
    __device__ static Activation load_activation(const block_q8_1* x, int part) { return {x + 2 * part}; }
    // The shared copy can reuse the sum word for the exact integer offset.
    // Its original FP16 value sums the input before quantization.
    __device__ static void stage_offsets(unsigned* words, int blocks) {
        static_assert(sizeof(block_q8_1) == 9 * sizeof(unsigned));
        for (int i = int(threadIdx.x); i < blocks; i += int(blockDim.x)) {
            auto* x = words + 9 * i;
            int sum = 0;
#pragma unroll
            for (int j = 1; j <= 8; ++j)
                sum = __dp4a(0x01010101, int(x[j]), sum);
            x[0] = (x[0] & 0xffffu) | (unsigned(sum) << 16);
        }
    }
    template <bool StagedOffsets = false>
    __device__ static float apply_activation(const Weight& w, const Activation& a) {
        const unsigned q[8] = {w.low0.x, w.low0.y, w.low0.z, w.low0.w, w.low1.x, w.low1.y, w.low1.z, w.low1.w};
        const unsigned h[8] = {w.high0.x, w.high0.y, w.high0.z, w.high0.w, w.high1.x, w.high1.y, w.high1.z, w.high1.w};
        int dl = 0, dh = 0, sl = 0, sh = 0;
#pragma unroll
        for (int i = 0; i < 8; ++i) {
            unsigned l = q[i] & 0x0f0f0f0fu, r = (q[i] >> 4) & 0x0f0f0f0fu;
            if constexpr (Format == GGML_TYPE_Q5_K) {
                l |= ((h[i] >> w.shift) << 4) & 0x10101010u;
                r |= ((h[i] >> (w.shift + 1)) << 4) & 0x10101010u;
            }
            const int al = get_int_b4(a.input[0].qs, i), ah = get_int_b4(a.input[1].qs, i);
            dl = __dp4a(int(l), al, dl);
            dh = __dp4a(int(r), ah, dh);
            if constexpr (!StagedOffsets) {
                sl = __dp4a(0x01010101, al, sl);
                sh = __dp4a(0x01010101, ah, sh);
            }
        }
        if constexpr (StagedOffsets) {
            sl = __half_as_short(__high2half(a.input[0].ds));
            sh = __half_as_short(__high2half(a.input[1].ds));
        }
        const auto* s = reinterpret_cast<const std::uint8_t*>(w.aux);
        const float x = __low2float(a.input[0].ds), y = __low2float(a.input[1].ds);
        return w.dm.x * (x * (dl * s[0]) + y * (dh * s[1])) - w.dm.y * (x * (sl * s[2]) + y * (sh * s[3]));
    }
};
} // namespace tyloi::cuda::gguf
