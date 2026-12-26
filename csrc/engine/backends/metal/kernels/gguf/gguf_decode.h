METAL_FUNC uint gguf_sign_mask(uint index) { return index | ((popcount(index) & 1u) << 7u); }

METAL_FUNC float gguf_mxfp4_scale(uint exponent) {
    return as_type<float>(exponent < 2u ? 0x00200000u << exponent : (exponent - 1u) << 23u);
}

METAL_FUNC float gguf_mxfp4_code(uint code) {
    constexpr char values[16] = {0, 1, 2, 3, 4, 6, 8, 12, 0, -1, -2, -3, -4, -6, -8, -12};
    return float(values[code]);
}

template <uint LANES, typename X> METAL_FUNC float gguf_ptq_dot128(device const uchar* row, X x, uint k, uint lane) {
    auto block = row + ulong(k / 128u) * 28u;
    constexpr uint powers[5] = {1u, 3u, 9u, 27u, 81u};
    float sum = 0.f;
    if constexpr (LANES == 8u) {
        uint codes = uint(block[lane]) | (uint(block[lane + 8u]) << 16u);
        float2 pair(0.f);
        for (uint digit = 0u; digit < 5u; ++digit) {
            codes *= 3u;
            const uint trits = (codes >> 8u) & 0x00030003u;
            codes &= 0x00ff00ffu;
            pair += float2(float(int(trits & 3u) - 1), float(int(trits >> 16u) - 1)) *
                    float2(float(x[k + lane + digit * 16u]), float(x[k + lane + 8u + digit * 16u]));
        }
        sum = pair.x + pair.y;
    } else
        for (uint byte = lane; byte < 16u; byte += LANES) {
            const uint code = block[byte];
            for (uint digit = 0u; digit < 5u; ++digit)
                sum += float(int((((code * powers[digit]) & 255u) * 3u) >> 8u) - 1) * float(x[k + byte + digit * 16u]);
        }
    for (uint byte = lane; byte < 8u; byte += LANES) {
        uint code = block[16u + byte];
        for (uint digit = 0u; digit < 5u; ++digit) {
            code *= 3u;
            sum += float(int(code >> 8u) - 1) * float(x[k + 80u + byte + digit * 8u]);
            code &= 255u;
        }
    }
    for (uint tail = lane; tail < 8u; tail += LANES) {
        const uint code = block[24u + tail % 2u];
        const uint digit = tail / 2u;
        sum += float(int((((code * powers[digit]) & 255u) * 3u) >> 8u) - 1) * float(x[k + 120u + tail]);
    }
    return float(*reinterpret_cast<device const half*>(block + 26u)) * sum;
}

template <uint V, typename X> METAL_FUNC float gguf_q2_dot(device const uchar* row, X input, uint k) {
    auto block = row + ulong(k / 64u) * 18u;
    auto codes = block + 2u + (k % 64u) / 4u;
    float sum = 0.f;
    for (uint j = 0u; j < V; j += 4u) {
        const uint4 values = (uint4(codes[j / 4u]) >> uint4(0u, 2u, 4u, 6u)) & 3u;
        sum += dot(float4(values) - 1.f, float4(input[k + j], input[k + j + 1u], input[k + j + 2u], input[k + j + 3u]));
    }
    return float(*reinterpret_cast<device const half*>(block)) * sum;
}

template <int F> METAL_FUNC uint gguf_gyro_hash(device const uchar* stream, uint step) {
    constexpr uint bits = F == 144 ? 8u : F == 145 || F == 148 ? 6u : F == 146 || F == 149 ? 7u : F == 151 ? 4u : 5u;
    constexpr uint steps = F >= 147 && F <= 149 ? 64u : 32u;
    constexpr uint bytes = steps * bits / 8u;
    uint state;
    if constexpr (F == 144)
        state = (uint(stream[(step + 31u) % 32u]) << 8u) | uint(stream[step]);
    else {
        const uint offset = (steps - 1u - step) * bits, byte = offset / 8u;
        const uint window =
            uint(stream[byte]) | (uint(stream[(byte + 1u) % bytes]) << 8u) | (uint(stream[(byte + 2u) % bytes]) << 16u);
        state = window >> (offset % 8u);
    }
    return (state & 32767u) * 0x9e3779b1u;
}

template <int F> METAL_FUNC uint2 gguf_gyro_hash_pair(device const uchar* stream, uint step) {
    constexpr uint bits = F == 147 ? 5u : F == 148 ? 6u : 7u;
    constexpr uint bytes = 8u * bits;
    const uint offset = (62u - step) * bits, byte = offset / 8u;
    const uint window = uint(stream[byte]) | (uint(stream[(byte + 1u) % bytes]) << 8u) |
                        (uint(stream[(byte + 2u) % bytes]) << 16u) | (uint(stream[(byte + 3u) % bytes]) << 24u);
    return ((uint2(window) >> uint2(offset + bits - byte * 8u, offset - byte * 8u)) & 32767u) * 0x9e3779b1u;
}

template <int F, uint V, typename X> METAL_FUNC float gguf_gyro_dot(device const uchar* row, X input, uint k) {
    constexpr uint bits = F == 144 ? 8u : F == 145 || F == 148 ? 6u : F == 146 || F == 149 ? 7u : F == 151 ? 4u : 5u;
    constexpr uint values = F >= 147 && F <= 149 ? 2u : 4u;
    auto block = row + ulong(k / 128u) * (2u + 128u / values * bits / 8u);
    auto stream = block + 2u;
    auto table = reinterpret_cast<constant const uint*>(gguf_gyro_codebook);
    float4 partial(0.f);
    uint4 hashes;
#pragma clang loop unroll(full)
    for (uint j = 0u; j < V; j += 4u) {
        const uint step = (k % 128u + j) / values;
        uint first, second;
        if constexpr (V >= 16u && F != 144) {
            constexpr uint span = values * 4u, bytes = 128u / values * bits / 8u;
            if (j % span == 0u) {
                const uint offset = (128u / values - 4u - step) * bits, byte = offset / 8u;
                const uint low = uint(stream[byte]) | (uint(stream[(byte + 1u) % bytes]) << 8u) |
                                 (uint(stream[(byte + 2u) % bytes]) << 16u) |
                                 (uint(stream[(byte + 3u) % bytes]) << 24u);
                const uint high = uint(stream[(byte + 4u) % bytes]) | (uint(stream[(byte + 5u) % bytes]) << 8u);
                const uint4 shifts = uint4(3u, 2u, 1u, 0u) * bits + offset % 8u;
                hashes = (((uint4(low) >> shifts) | ((uint4(high) << 1u) << (31u - shifts))) & 32767u) * 0x9e3779b1u;
            }
            if constexpr (values == 2u) {
                first = hashes[(j % span) / 2u] >> 21u;
                second = hashes[(j % span) / 2u + 1u] >> 21u;
            } else {
                const uint hash = hashes[j % span / 4u];
                first = hash >> 21u;
                second = (hash >> 10u) & 2047u;
            }
        } else if constexpr (values == 2u) {
            const auto hashes = gguf_gyro_hash_pair<F>(stream, step);
            first = hashes.x >> 21u;
            second = hashes.y >> 21u;
        } else {
            const uint hash = gguf_gyro_hash<F>(stream, step);
            first = hash >> 21u;
            second = (hash >> 10u) & 2047u;
        }
        const float4 codes(float2(as_type<half2>(table[first])), float2(as_type<half2>(table[second])));
        partial = fma(codes, float4(input[k + j], input[k + j + 1u], input[k + j + 2u], input[k + j + 3u]), partial);
    }
    return float(*reinterpret_cast<device const half*>(block)) * ((partial.x + partial.y) + (partial.z + partial.w));
}

template <int F> METAL_FUNC float gguf_value(device const uchar* row, uint k) {
    uint j = k % 32u, p = k % 256u;
    if constexpr (F >= 144 && F <= 151) {
        constexpr uint bits = F == 144               ? 8u
                              : F == 145 || F == 148 ? 6u
                              : F == 146 || F == 149 ? 7u
                              : F == 151             ? 4u
                                                     : 5u;
        constexpr uint values = F >= 147 && F <= 149 ? 2u : 4u;
        auto block = row + ulong(k / 128u) * (2u + 128u / values * bits / 8u);
        const uint local = k % 128u, hash = gguf_gyro_hash<F>(block + 2u, local / values);
        const uint index = local % values < 2u ? hash >> 21u : (hash >> 10u) & 2047u;
        return float(*reinterpret_cast<device const half*>(block)) *
               float(as_type<half>(gguf_gyro_codebook[index * 2u + local % 2u]));
    } else if constexpr (F == 143) {
        auto block = row + ulong(k / 128u) * 28u;
        const uint p = k % 128u;
        const uint index = p < 80u ? p % 16u : p < 120u ? 16u + (p - 80u) % 8u : 24u + (p - 120u) % 2u;
        const uint digit = p < 80u ? p / 16u : p < 120u ? (p - 80u) / 8u : (p - 120u) / 2u;
        constexpr uint powers[5] = {1u, 3u, 9u, 27u, 81u};
        const uint shifted = (uint(block[index]) * powers[digit]) & 255u;
        return float(*reinterpret_cast<device const half*>(block + 26u)) * (int((shifted * 3u) >> 8u) - 1);
    } else if constexpr (F == 39) {
        auto block = row + ulong(k / 32u) * 17u;
        const uint code = (uint(block[1u + j % 16u]) >> (4u * (j / 16u))) & 15u;
        return gguf_mxfp4_code(code) * gguf_mxfp4_scale(block[0]);
    } else if constexpr (F == 42) {
        auto block = row + ulong(k / 64u) * 18u;
        const float scale = float(*reinterpret_cast<device const half*>(block));
        const uint code = (block[2u + (k % 64u) / 4u] >> (2u * (k % 4u))) & 3u;
        return scale * (int(code) - 1);
    } else if constexpr (F == 2 || F == 3) {
        if constexpr (F == 2) {
            auto b = reinterpret_cast<device const block_q4_0*>(row) + k / 32u;
            return float(b->d) * (int((b->qs[j % 16u] >> (4u * (j / 16u))) & 15u) - 8);
        } else {
            auto b = reinterpret_cast<device const block_q4_1*>(row) + k / 32u;
            return float(b->d) * ((b->qs[j % 16u] >> (4u * (j / 16u))) & 15u) + float(b->m);
        }
    } else if constexpr (F == 6 || F == 7) {
        if constexpr (F == 6) {
            auto b = reinterpret_cast<device const block_q5_0*>(row) + k / 32u;
            uint high = (b->qh[j / 8u] >> (j % 8u)) & 1u;
            return float(b->d) * (int(((b->qs[j % 16u] >> (4u * (j / 16u))) & 15u) | (high << 4u)) - 16);
        } else {
            auto b = reinterpret_cast<device const block_q5_1*>(row) + k / 32u;
            uint high = (b->qh[j / 8u] >> (j % 8u)) & 1u;
            return float(b->d) * (((b->qs[j % 16u] >> (4u * (j / 16u))) & 15u) | (high << 4u)) + float(b->m);
        }
    } else if constexpr (F == 8) {
        auto b = reinterpret_cast<device const block_q8_0*>(row) + k / 32u;
        return float(b->d) * float(b->qs[j]);
    } else if constexpr (F == 10) {
        auto b = reinterpret_cast<device const block_q2_K*>(row) + k / 256u;
        uint scale = b->scales[p / 16u];
        uint q = (b->qs[(p / 128u) * 32u + p % 32u] >> (2u * ((p % 128u) / 32u))) & 3u;
        return float(b->d) * (scale & 15u) * q - float(b->dmin) * (scale >> 4u);
    } else if constexpr (F == 11) {
        auto b = reinterpret_cast<device const block_q3_K*>(row) + k / 256u;
        uint g = p / 16u;
        uint lo = (b->scales[g % 8u] >> (4u * (g / 8u))) & 15u;
        uint hi = (b->scales[8u + g % 4u] >> (2u * (g / 4u))) & 3u;
        uint q = (b->qs[(p / 128u) * 32u + p % 32u] >> (2u * ((p % 128u) / 32u))) & 3u;
        int value = int(q) - ((b->hmask[p % 32u] & (1u << (p / 32u))) ? 0 : 4);
        return float(b->d) * (int(lo | (hi << 4u)) - 32) * value;
    } else if constexpr (F == 12 || F == 13) {
        device const uchar* scales;
        float d, minimum;
        uint q;
        if constexpr (F == 12) {
            auto b = reinterpret_cast<device const block_q4_K*>(row) + k / 256u;
            d = float(b->d);
            minimum = float(b->dmin);
            scales = b->scales;
            q = (b->qs[(p / 64u) * 32u + p % 32u] >> (4u * ((p % 64u) / 32u))) & 15u;
        } else {
            auto b = reinterpret_cast<device const block_q5_K*>(row) + k / 256u;
            d = float(b->d);
            minimum = float(b->dmin);
            scales = b->scales;
            q = ((b->qs[(p / 64u) * 32u + p % 32u] >> (4u * ((p % 64u) / 32u))) & 15u) |
                (((b->qh[p % 32u] >> (p / 32u)) & 1u) << 4u);
        }
        uint g = p / 32u;
        uint s = g < 4u ? scales[g] & 63u : (scales[g + 4u] & 15u) | ((scales[g - 4u] >> 6u) << 4u);
        uint m = g < 4u ? scales[g + 4u] & 63u : (scales[g + 4u] >> 4u) | ((scales[g] >> 6u) << 4u);
        return d * s * q - minimum * m;
    } else if constexpr (F == 14) {
        auto b = reinterpret_cast<device const block_q6_K*>(row) + k / 256u;
        uint n = p % 128u, l = n % 32u, quarter = n / 32u;
        uint low = b->ql[(p / 128u) * 64u + (quarter % 2u) * 32u + l];
        uint high = b->qh[(p / 128u) * 32u + l];
        int q = int(((low >> (4u * (quarter / 2u))) & 15u) | (((high >> (2u * quarter)) & 3u) << 4u)) - 32;
        return float(b->d) * float(b->scales[p / 16u]) * q;
    } else if constexpr (F == 15) {
        auto b = reinterpret_cast<device const block_q8_K*>(row) + k / 256u;
        return b->d * float(b->qs[p]);
    } else if constexpr (F == 16) {
        auto b = reinterpret_cast<device const block_iq2_xxs*>(row) + k / 256u;
        uint group = p / 32u, sub = (p % 32u) / 8u, c = p % 8u;
        auto raw = reinterpret_cast<device const uchar*>(b->qs) + group * 8u;
        uint aux = uint(raw[4]) | (uint(raw[5]) << 8u) | (uint(raw[6]) << 16u) | (uint(raw[7]) << 24u);
        uint signs = gguf_sign_mask((aux >> (7u * sub)) & 127u);
        uint value = uint((iq2xxs_grid[raw[sub]] >> (8u * c)) & 255ul);
        return float(b->d) * (.5f + float(aux >> 28u)) * .25f * value * ((signs & (1u << c)) ? -1.f : 1.f);
    } else if constexpr (F == 17) {
        auto b = reinterpret_cast<device const block_iq2_xs*>(row) + k / 256u;
        uint group = p / 32u, sub = (p % 32u) / 8u, c = p % 8u;
        uint code = b->qs[group * 4u + sub], signs = gguf_sign_mask(code >> 9u);
        uint value = uint((iq2xs_grid[code & 511u] >> (8u * c)) & 255ul);
        uint scale = (b->scales[group] >> (4u * (sub / 2u))) & 15u;
        return float(b->d) * (.5f + scale) * .25f * value * ((signs & (1u << c)) ? -1.f : 1.f);
    } else if constexpr (F == 19 || F == 29) {
        uint code;
        float scale, delta;
        if constexpr (F == 19) {
            auto b = reinterpret_cast<device const block_iq1_s*>(row) + k / 256u;
            const uint high = b->qh[p / 32u];
            code = b->qs[p / 8u] | (((high >> (3u * (p % 32u / 8u))) & 7u) << 8u);
            scale = float(b->d) * (2u * ((high >> 12u) & 7u) + 1u);
            delta = high & 0x8000u ? -0.125f : 0.125f;
        } else {
            auto b = reinterpret_cast<device const block_iq1_m*>(row) + k / 256u;
            auto sc = reinterpret_cast<device const ushort*>(b->scales);
            const ushort d = (sc[0] >> 12u) | ((sc[1] >> 8u) & 0xf0u) | ((sc[2] >> 4u) & 0xf00u) | (sc[3] & 0xf000u);
            const uint high = b->qh[p / 16u] >> (4u * (p % 16u / 8u));
            code = b->qs[p / 8u] | ((high & 7u) << 8u);
            scale = float(as_type<half>(d)) * (2u * ((sc[p / 64u] >> (3u * (p % 64u / 16u))) & 7u) + 1u);
            delta = high & 8u ? -0.125f : 0.125f;
        }
        const uint value = (iq1s_grid_gpu[code] >> (8u * (p % 4u) + 4u * (p % 8u / 4u))) & 15u;
        return scale * (float(value) - 1.f + delta);
    } else if constexpr (F == 22) {
        auto b = reinterpret_cast<device const block_iq2_s*>(row) + k / 256u;
        uint group = p / 32u, sub = (p % 32u) / 8u, c = p % 8u;
        uint code = b->qs[group * 4u + sub] | (((uint(b->qh[group]) >> (2u * sub)) & 3u) << 8u);
        uint signs = b->qs[32u + group * 4u + sub];
        uint value = uint((iq2s_grid[code] >> (8u * c)) & 255ul);
        uint scale = (b->scales[group] >> (4u * (sub / 2u))) & 15u;
        return float(b->d) * (.5f + scale) * .25f * value * ((signs & (1u << c)) ? -1.f : 1.f);
    } else if constexpr (F == 18) {
        auto b = reinterpret_cast<device const block_iq3_xxs*>(row) + k / 256u;
        uint group = p / 32u, sub = (p % 32u) / 8u, c = p % 8u;
        auto raw = b->qs + 64u + group * 4u;
        uint aux = uint(raw[0]) | (uint(raw[1]) << 8u) | (uint(raw[2]) << 16u) | (uint(raw[3]) << 24u);
        uint signs = gguf_sign_mask((aux >> (7u * sub)) & 127u);
        uint grid = iq3xxs_grid[b->qs[group * 8u + sub * 2u + c / 4u]];
        uint value = (grid >> (8u * (c % 4u))) & 255u;
        return float(b->d) * (.5f + float(aux >> 28u)) * .5f * value * ((signs & (1u << c)) ? -1.f : 1.f);
    } else if constexpr (F == 21) {
        auto b = reinterpret_cast<device const block_iq3_s*>(row) + k / 256u;
        uint group = p / 32u, sub = (p % 32u) / 8u, c = p % 8u;
        uint code = b->qs[group * 8u + sub * 2u + c / 4u] | (((uint(b->qh[group]) >> (sub * 2u + c / 4u)) & 1u) << 8u);
        uint signs = b->signs[group * 4u + sub];
        uint value = (iq3s_grid[code] >> (8u * (c % 4u))) & 255u;
        uint scale = (b->scales[group / 2u] >> (4u * (group % 2u))) & 15u;
        return float(b->d) * (1u + 2u * scale) * value * ((signs & (1u << c)) ? -1.f : 1.f);
    } else if constexpr (F == 20) {
        auto b = reinterpret_cast<device const block_iq4_nl*>(row) + k / 32u;
        return float(b->d) * float(kvalues_iq4nl[(b->qs[j % 16u] >> (4u * (j / 16u))) & 15u]);
    } else if constexpr (F == 23) {
        auto b = reinterpret_cast<device const block_iq4_xs*>(row) + k / 256u;
        uint group = p / 32u;
        int scale = int(((b->scales_l[group / 2u] >> (4u * (group % 2u))) & 15u) |
                        (((uint(b->scales_h) >> (2u * group)) & 3u) << 4u)) -
                    32;
        uint code = (b->qs[group * 16u + j % 16u] >> (4u * (j / 16u))) & 15u;
        return float(b->d) * scale * float(kvalues_iq4nl[code]);
    }
    return 0.f;
}

template <int F> struct GgufConstantLookup {
    enum {
        signed_values = 0,
        entry_words = F == 18 || F == 21 ? 1 : 2,
        grid_words = F == 16   ? 512
                     : F == 17 ? 1024
                     : F == 22 ? 2048
                     : F == 18 ? 256
                     : F == 21 ? 512
                               : 0,
        words = grid_words,
        storage_size = words ? words : 1,
    };
    METAL_FUNC uint word(uint index, uint part) const {
        if constexpr (F == 16)
            return reinterpret_cast<constant uint*>(iq2xxs_grid)[index * 2u + part];
        if constexpr (F == 17)
            return reinterpret_cast<constant uint*>(iq2xs_grid)[index * 2u + part];
        if constexpr (F == 22)
            return reinterpret_cast<constant uint*>(iq2s_grid)[index * 2u + part];
        if constexpr (F == 18)
            return iq3xxs_grid[index];
        if constexpr (F == 21)
            return iq3s_grid[index];
        return 0u;
    }
    METAL_FUNC uint sign(uint index) const { return gguf_sign_mask(index); }
};

template <int F> struct GgufThreadgroupLookup {
    enum { signed_values = 0 };
    threadgroup const uint* table;
    METAL_FUNC uint word(uint index, uint part) const {
        return table[index * GgufConstantLookup<F>::entry_words + part];
    }
    METAL_FUNC uint sign(uint index) const { return gguf_sign_mask(index); }
};

template <int F> METAL_FUNC void gguf_load_lookup(threadgroup uint* table, uint local, uint threads) {
    const GgufConstantLookup<F> source;
    for (uint index = local; index < GgufConstantLookup<F>::grid_words; index += threads)
        table[index] =
            source.word(index / GgufConstantLookup<F>::entry_words, index % GgufConstantLookup<F>::entry_words);
}

template <int F, typename Lookup> METAL_FUNC float4 gguf_values4(device const uchar* row, uint k, Lookup lookup) {
    if constexpr (F >= 144 && F <= 151) {
        constexpr uint bits = F == 144               ? 8u
                              : F == 145 || F == 148 ? 6u
                              : F == 146 || F == 149 ? 7u
                              : F == 151             ? 4u
                                                     : 5u;
        constexpr uint values = F >= 147 && F <= 149 ? 2u : 4u;
        auto block = row + ulong(k / 128u) * (2u + 128u / values * bits / 8u);
        const uint step = (k % 128u) / values;
        uint2 hashes;
        if constexpr (values == 2u)
            hashes = gguf_gyro_hash_pair<F>(block + 2u, step);
        else
            hashes = uint2(gguf_gyro_hash<F>(block + 2u, step));
        const uint first = hashes.x >> 21u;
        const uint second = values == 2u ? hashes.y >> 21u : (hashes.x >> 10u) & 2047u;
        const auto a = as_type<half>(gguf_gyro_codebook[first * 2u]),
                   b = as_type<half>(gguf_gyro_codebook[first * 2u + 1u]);
        const auto c = as_type<half>(gguf_gyro_codebook[second * 2u]),
                   d = as_type<half>(gguf_gyro_codebook[second * 2u + 1u]);
        return float4(a, b, c, d) * float(*reinterpret_cast<device const half*>(block));
    } else if constexpr (F == 143) {
        auto block = row + ulong(k / 128u) * 28u;
        const uint p = k % 128u;
        const uint index = p < 80u ? p % 16u : p < 120u ? 16u + (p - 80u) % 8u : 24u;
        constexpr uint powers[5] = {1u, 3u, 9u, 27u, 81u};
        uint4 codes, power;
        if (p < 120u) {
            codes = uint4(block[index], block[index + 1u], block[index + 2u], block[index + 3u]);
            power = uint4(powers[p < 80u ? p / 16u : (p - 80u) / 8u]);
        } else {
            codes = uint4(block[24], block[25], block[24], block[25]);
            const uint digit = (p - 120u) / 2u;
            power = uint4(powers[digit], powers[digit], powers[digit + 1u], powers[digit + 1u]);
        }
        const uint4 trits = (((codes * power) & 255u) * 3u) >> 8u;
        return (float4(trits) - 1.f) * float(*reinterpret_cast<device const half*>(block + 26u));
    } else if constexpr (F == 39) {
        auto block = row + ulong(k / 32u) * 17u;
        const uint p = 1u + k % 16u, shift = 4u * ((k % 32u) / 16u);
        const uint4 codes = (uint4(block[p], block[p + 1u], block[p + 2u], block[p + 3u]) >> shift) & 15u;
        return float4(gguf_mxfp4_code(codes.x), gguf_mxfp4_code(codes.y), gguf_mxfp4_code(codes.z),
                      gguf_mxfp4_code(codes.w)) *
               gguf_mxfp4_scale(block[0]);
    } else if constexpr (F == 42) {
        auto block = row + ulong(k / 64u) * 18u;
        const uint codes = block[2u + (k % 64u) / 4u];
        const float scale = float(*reinterpret_cast<device const half*>(block));
        return (float4((uint4(codes) >> uint4(0u, 2u, 4u, 6u)) & 3u) - 1.f) * scale;
    } else if constexpr (F == 8) {
        auto block = reinterpret_cast<device const block_q8_0*>(row) + k / 32u;
        const uint col = k % 32u;
        return float4(block->qs[col], block->qs[col + 1u], block->qs[col + 2u], block->qs[col + 3u]) * float(block->d);
    } else if constexpr (F == 16 || F == 17 || F == 22) {
        const uint p = k % 256u, group = p / 32u, sub = (p % 32u) / 8u;
        uint codes;
        uint signs;
        float scale;
        if constexpr (F == 16) {
            auto b = reinterpret_cast<device const block_iq2_xxs*>(row) + k / 256u;
            auto raw = reinterpret_cast<device const uchar*>(b->qs) + group * 8u;
            const uint aux = uint(raw[4]) | (uint(raw[5]) << 8u) | (uint(raw[6]) << 16u) | (uint(raw[7]) << 24u);
            signs = lookup.sign((aux >> (7u * sub)) & 127u);
            codes = lookup.word(raw[sub], (p % 8u) / 4u);
            scale = float(b->d) * (.5f + float(aux >> 28u)) * .25f;
        } else if constexpr (F == 17) {
            auto b = reinterpret_cast<device const block_iq2_xs*>(row) + k / 256u;
            const uint code = b->qs[group * 4u + sub];
            signs = lookup.sign(code >> 9u);
            codes = lookup.word(code & 511u, (p % 8u) / 4u);
            scale = float(b->d) * (.5f + float((b->scales[group] >> (4u * (sub / 2u))) & 15u)) * .25f;
        } else {
            auto b = reinterpret_cast<device const block_iq2_s*>(row) + k / 256u;
            const uint code = b->qs[group * 4u + sub] | (((uint(b->qh[group]) >> (2u * sub)) & 3u) << 8u);
            signs = b->qs[32u + group * 4u + sub];
            codes = lookup.word(code, (p % 8u) / 4u);
            scale = float(b->d) * (.5f + float((b->scales[group] >> (4u * (sub / 2u))) & 15u)) * .25f;
        }
        const float4 values = float4(as_type<uchar4>(codes));
        const float4 sign =
            select(float4(1.f), float4(-1.f), (uint4(signs) & (uint4(1u, 2u, 4u, 8u) << (p % 8u))) != 0u);
        return (scale * values) * sign;
    } else if constexpr (F == 18 || F == 21) {
        const uint p = k % 256u, group = p / 32u, sub = (p % 32u) / 8u;
        uint grid, signs;
        float scale;
        if constexpr (F == 18) {
            auto b = reinterpret_cast<device const block_iq3_xxs*>(row) + k / 256u;
            auto raw = b->qs + 64u + group * 4u;
            const uint aux = uint(raw[0]) | (uint(raw[1]) << 8u) | (uint(raw[2]) << 16u) | (uint(raw[3]) << 24u);
            signs = lookup.sign((aux >> (7u * sub)) & 127u);
            grid = lookup.word(b->qs[group * 8u + sub * 2u + (p % 8u) / 4u], 0u);
            scale = float(b->d) * (.5f + float(aux >> 28u)) * .5f;
        } else {
            auto b = reinterpret_cast<device const block_iq3_s*>(row) + k / 256u;
            const uint index = sub * 2u + (p % 8u) / 4u;
            const uint code = b->qs[group * 8u + index] | (((uint(b->qh[group]) >> index) & 1u) << 8u);
            signs = b->signs[group * 4u + sub];
            grid = lookup.word(code, 0u);
            scale = float(b->d) * (1u + 2u * ((b->scales[group / 2u] >> (4u * (group % 2u))) & 15u));
        }
        const float4 values = float4(as_type<uchar4>(grid));
        const float4 sign =
            select(float4(1.f), float4(-1.f), (uint4(signs) & (uint4(1u, 2u, 4u, 8u) << (p % 8u))) != 0u);
        return (scale * values) * sign;
    } else if constexpr (F == 12 || F == 13) {
        const uint col = k % 256u, group = col / 32u;
        device const uchar* scales;
        device const uchar* codes;
        float d, minimum;
        uint4 high(0u);
        if constexpr (F == 12) {
            auto block = reinterpret_cast<device const block_q4_K*>(row) + k / 256u;
            scales = block->scales;
            codes = block->qs;
            d = float(block->d);
            minimum = float(block->dmin);
        } else {
            auto block = reinterpret_cast<device const block_q5_K*>(row) + k / 256u;
            scales = block->scales;
            codes = block->qs;
            d = float(block->d);
            minimum = float(block->dmin);
            auto h = block->qh + col % 32u;
            high = (uint4(h[0], h[1], h[2], h[3]) >> (col / 32u)) & 1u;
        }
        const uint scale =
            group < 4u ? scales[group] & 63u : (scales[group + 4u] & 15u) | ((scales[group - 4u] >> 6u) << 4u);
        const uint bias =
            group < 4u ? scales[group + 4u] & 63u : (scales[group + 4u] >> 4u) | ((scales[group] >> 6u) << 4u);
        auto q = codes + col / 64u * 32u + col % 32u;
        const uint4 values = ((uint4(q[0], q[1], q[2], q[3]) >> (4u * ((col % 64u) / 32u))) & 15u) | (high << 4u);
        return float4(values) * (d * float(scale)) - minimum * float(bias);
    } else {
        return float4(gguf_value<F>(row, k), gguf_value<F>(row, k + 1u), gguf_value<F>(row, k + 2u),
                      gguf_value<F>(row, k + 3u));
    }
}

template <int F> METAL_FUNC float4 gguf_values4(device const uchar* row, uint k) {
    return gguf_values4<F>(row, k, GgufConstantLookup<F>{});
}

METAL_FUNC uint gguf_read_u32(device const uchar* bytes) {
    const auto words = reinterpret_cast<device const ushort*>(bytes);
    return uint(words[0]) | (uint(words[1]) << 16u);
}

template <int F, typename X> METAL_FUNC float gguf_low_k_dot16(device const uchar* row, X input, uint k) {
    const uint p = k % 256u, group = p / 16u;
    device const uchar* codes;
    device const uchar* high = nullptr;
    float scale, minimum = 0.f;
    if constexpr (F == 10) {
        const auto block = reinterpret_cast<device const block_q2_K*>(row) + k / 256u;
        const uint s = block->scales[group];
        codes = block->qs + (p / 128u) * 32u + p % 32u;
        scale = float(block->d) * float(s & 15u);
        minimum = float(block->dmin) * float(s >> 4u);
    } else {
        const auto block = reinterpret_cast<device const block_q3_K*>(row) + k / 256u;
        const uint lo = (block->scales[group % 8u] >> (4u * (group / 8u))) & 15u;
        const uint hi = (block->scales[8u + group % 4u] >> (2u * (group / 4u))) & 3u;
        codes = block->qs + (p / 128u) * 32u + p % 32u;
        high = block->hmask + p % 32u;
        scale = float(block->d) * float(int(lo | (hi << 4u)) - 32);
    }
    float4 partial(0.f), total(0.f);
#pragma clang loop unroll(full)
    for (uint local = 0u; local < 16u; local += 4u) {
        const uint4 codes4 =
            (uint4(gguf_read_u32(codes + local)) >> uint4(0u, 8u, 16u, 24u)) >> (2u * ((p % 128u) / 32u));
        float4 values = float4(codes4 & 3u);
        if constexpr (F == 11) {
            const uint4 mask = uint4(gguf_read_u32(high + local)) >> uint4(0u, 8u, 16u, 24u);
            values -= select(float4(4.f), float4(0.f), (mask & (1u << (p / 32u))) != 0u);
        }
        const float4 x(input[k + local], input[k + local + 1u], input[k + local + 2u], input[k + local + 3u]);
        partial = fma(values, x, partial);
        if constexpr (F == 10)
            total += x;
    }
    const float sum = (partial.x + partial.y) + (partial.z + partial.w);
    if constexpr (F == 10)
        return scale * sum - minimum * ((total.x + total.y) + (total.z + total.w));
    else
        return scale * sum;
}

template <int F, typename X> METAL_FUNC float gguf_iq4_dot32(device const uchar* row, X input, uint k) {
    device const uchar* codes;
    float scale;
    if constexpr (F == 20) {
        const auto block = reinterpret_cast<device const block_iq4_nl*>(row) + k / 32u;
        codes = block->qs;
        scale = float(block->d);
    } else {
        const auto block = reinterpret_cast<device const block_iq4_xs*>(row) + k / 256u;
        const uint group = (k % 256u) / 32u;
        codes = block->qs + group * 16u;
        const int local_scale = int(((block->scales_l[group / 2u] >> (4u * (group % 2u))) & 15u) |
                                    (((uint(block->scales_h) >> (2u * group)) & 3u) << 4u)) -
                                32;
        scale = float(block->d) * float(local_scale);
    }
    float sum = 0.f;
    for (uint local = 0u; local < 16u; local += 4u) {
        const uint4 packed(codes[local], codes[local + 1u], codes[local + 2u], codes[local + 3u]);
        const uint4 lower = packed & 15u, upper = packed >> 4u;
        const float4 low(kvalues_iq4nl[lower.x], kvalues_iq4nl[lower.y], kvalues_iq4nl[lower.z],
                         kvalues_iq4nl[lower.w]);
        const float4 high(kvalues_iq4nl[upper.x], kvalues_iq4nl[upper.y], kvalues_iq4nl[upper.z],
                          kvalues_iq4nl[upper.w]);
        const uint first = k + local, second = first + 16u;
        sum += dot(low, float4(input[first], input[first + 1u], input[first + 2u], input[first + 3u]));
        sum += dot(high, float4(input[second], input[second + 1u], input[second + 2u], input[second + 3u]));
    }
    return scale * sum;
}

template <int F, int Values, typename X, typename Lookup>
METAL_FUNC float gguf_iq_dot_values(device const uchar* row, X input, uint k, Lookup lookup) {
    constexpr uint block_bytes = F == 16 ? 66u : F == 17 ? 74u : F == 22 ? 82u : F == 18 ? 98u : 110u;
    const auto block = row + ulong(k / 256u) * block_bytes;
    const uint group = (k % 256u) / 32u, first = Values == 32 ? 0u : (k % 32u) / 8u;
    uint auxiliary = 0u, scales = 0u;
    float scale = float(*reinterpret_cast<device const half*>(block));
    float high_scale = 0.f;
    if constexpr (F == 16 || F == 18) {
        auxiliary = gguf_read_u32(block + (F == 16 ? 6u + group * 8u : 66u + group * 4u));
        scale *= (.5f + float(auxiliary >> 28u)) * (F == 16 ? .25f : .5f);
    } else if constexpr (F == 17 || F == 22) {
        scales = block[(F == 17 ? 66u : 74u) + group];
        if constexpr (Values == 32)
            high_scale = scale * (.5f + float(scales >> 4u)) * .25f;
        scale *= (.5f + float((scales >> (4u * (first / 2u))) & 15u)) * .25f;
    } else {
        scale *= float(1u + 2u * ((block[106u + group / 2u] >> (4u * (group % 2u))) & 15u));
    }
    float sum = 0.f, high_sum = 0.f;
    uint high_bits = 0u;
    if constexpr (F == 21 || F == 22)
        high_bits = block[66u + group];
    for (uint section = 0u; section < Values / 8u; ++section) {
        const uint sub = first + section;
        uint signs, indices[2];
        if constexpr (F == 16) {
            indices[0] = indices[1] = block[2u + group * 8u + sub];
            signs = lookup.sign((auxiliary >> (7u * sub)) & 127u);
        } else if constexpr (F == 17) {
            const uint code = reinterpret_cast<device const ushort*>(block + 2u)[group * 4u + sub];
            indices[0] = indices[1] = code & 511u;
            signs = lookup.sign(code >> 9u);
        } else if constexpr (F == 22) {
            indices[0] = indices[1] = uint(block[2u + group * 4u + sub]) | (((high_bits >> (2u * sub)) & 3u) << 8u);
            signs = block[34u + group * 4u + sub];
        } else if constexpr (F == 18) {
            indices[0] = block[2u + group * 8u + sub * 2u];
            indices[1] = block[3u + group * 8u + sub * 2u];
            signs = lookup.sign((auxiliary >> (7u * sub)) & 127u);
        } else {
            indices[0] = uint(block[2u + group * 8u + sub * 2u]) | (((high_bits >> (sub * 2u)) & 1u) << 8u);
            indices[1] = uint(block[3u + group * 8u + sub * 2u]) | (((high_bits >> (sub * 2u + 1u)) & 1u) << 8u);
            signs = block[74u + group * 4u + sub];
        }
        for (uint part = 0u; part < 2u; ++part) {
            float4 signed_values;
            if constexpr ((F == 18 || F == 21) && Lookup::signed_values)
                signed_values = lookup.values(indices[part], signs, part * 4u);
            else {
                const uint word = lookup.word(indices[part], F == 18 || F == 21 ? 0u : part);
                const float4 values = float4(as_type<uchar4>(word));
                signed_values = select(values, -values, (uint4(signs >> (part * 4u)) & uint4(1u, 2u, 4u, 8u)) != 0u);
            }
            const uint offset = k + section * 8u + part * 4u;
            const float value =
                dot(signed_values, float4(input[offset], input[offset + 1u], input[offset + 2u], input[offset + 3u]));
            if constexpr (Values == 32 && (F == 17 || F == 22)) {
                if (section < 2u)
                    sum += value;
                else
                    high_sum += value;
            } else
                sum += value;
        }
    }
    if constexpr (Values == 32 && (F == 17 || F == 22))
        return scale * sum + high_scale * high_sum;
    else
        return scale * sum;
}

template <int F, typename X, typename Lookup>
METAL_FUNC float gguf_iq_dot16(device const uchar* row, X input, uint k, Lookup lookup) {
    return gguf_iq_dot_values<F, 16>(row, input, k, lookup);
}

template <typename X> METAL_FUNC float gguf_q6_dot16(device const uchar* row, X input, uint k) {
    const auto block = reinterpret_cast<device const block_q6_K*>(row) + k / 256u;
    const uint p = k % 256u, quarter = (p % 128u) / 32u;
    auto low = block->ql + (p / 128u) * 64u + (quarter % 2u) * 32u + p % 32u;
    auto high = block->qh + (p / 128u) * 32u + p % 32u;
    float sum = 0.f;
    for (uint local = 0u; local < 16u; local += 4u) {
        const uint4 lo(low[local], low[local + 1u], low[local + 2u], low[local + 3u]);
        const uint4 hi(high[local], high[local + 1u], high[local + 2u], high[local + 3u]);
        const uint4 q = ((lo >> (4u * (quarter / 2u))) & 15u) | (((hi >> (2u * quarter)) & 3u) << 4u);
        const float4 x(input[k + local], input[k + local + 1u], input[k + local + 2u], input[k + local + 3u]);
        sum += dot(float4(q) - 32.f, x);
    }
    return (float(block->d) * float(block->scales[p / 16u])) * sum;
}

template <int F, typename X> METAL_FUNC float gguf_q8_dot32(device const uchar* row, X input, uint k) {
    device const int8_t* codes;
    float scale;
    if constexpr (F == 8) {
        auto block = reinterpret_cast<device const block_q8_0*>(row) + k / 32u;
        codes = block->qs;
        scale = float(block->d);
    } else {
        auto block = reinterpret_cast<device const block_q8_K*>(row) + k / 256u;
        codes = block->qs + k % 256u;
        scale = block->d;
    }
    float sum = 0.f;
    for (uint j = 0u; j < 32u; j += 4u)
        sum += dot(float4(codes[j], codes[j + 1u], codes[j + 2u], codes[j + 3u]),
                   float4(input[k + j], input[k + j + 1u], input[k + j + 2u], input[k + j + 3u]));
    return scale * sum;
}

template <int F, typename X> METAL_FUNC float gguf_dot32(device const uchar* row, X input, uint k) {
    const uint group = (k % 256u) / 32u;
    device const uchar* scales;
    device const uchar* codes;
    device const uchar* high = nullptr;
    float scale, minimum;
    if constexpr (F == 12) {
        auto block = reinterpret_cast<device const block_q4_K*>(row) + k / 256u;
        scales = block->scales;
        codes = block->qs;
        scale = float(block->d);
        minimum = float(block->dmin);
    } else {
        auto block = reinterpret_cast<device const block_q5_K*>(row) + k / 256u;
        scales = block->scales;
        codes = block->qs;
        high = block->qh;
        scale = float(block->d);
        minimum = float(block->dmin);
    }
    const uint s = group < 4u ? scales[group] & 63u : (scales[group + 4u] & 15u) | ((scales[group - 4u] >> 6u) << 4u);
    const uint m = group < 4u ? scales[group + 4u] & 63u : (scales[group + 4u] >> 4u) | ((scales[group] >> 6u) << 4u);
    auto source = codes + group / 2u * 32u;
    float dot_value = 0.f, sum = 0.f;
    for (uint local = 0u; local < 32u; local += 4u) {
        uint4 q =
            (uint4(source[local], source[local + 1u], source[local + 2u], source[local + 3u]) >> (4u * (group % 2u))) &
            15u;
        if constexpr (F == 13)
            q |= ((uint4(high[local], high[local + 1u], high[local + 2u], high[local + 3u]) >> group) & 1u) << 4u;
        const float4 x(input[k + local], input[k + local + 1u], input[k + local + 2u], input[k + local + 3u]);
        dot_value += dot(float4(q), x);
        sum += x.x + x.y + x.z + x.w;
    }
    return (scale * float(s)) * dot_value - (minimum * float(m)) * sum;
}
