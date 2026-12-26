#pragma once

// Each warp processes a partition for a complete KV head. Scores use
// key positions as MMA rows and query heads as columns. The second
// product keeps the head columns and replaces positions with channels.
template <int Width, class Cache, bool Int8>
__global__ void attend_grouped_mma(const __half* q, Cache caches, const std::int64_t* lengths, BiasView bias,
                                   const float* sinks, float* partial, float* maxima, float* masses, int kv_heads,
                                   int group, int tokens, int width, int extent, int parts, float scale) {
#if __CUDA_ARCH__ >= 800
    constexpr int warp_count = Width <= 128 ? 4 : 2;
    constexpr int tile = 16, stride = Width + 8;
    struct Scratch {
        __half key[tile][stride], value[tile][stride];
        __half probability[8][tile];
    };
    __shared__ __align__(16) Scratch storage[warp_count];
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int part = blockIdx.x * warp_count + warp;
    if (part >= parts)
        return;
    const int batch = blockIdx.y / tokens, time = blockIdx.y % tokens, kv_head = blockIdx.z;
    auto& scratch = storage[warp];
    const auto cache = request_cache(caches, batch);
    const auto bank = cache.lane(batch, kv_head);
    const auto position = lengths[batch] - tokens + time;
    const auto from = window_begin(position, cache.window);
    const auto tiles = (position + tile - from) / tile;
    const auto start = from + tile * (tiles * part / parts);
    const auto stop = from + tile * (tiles * (part + 1) / parts);
    const auto head_base = (std::int64_t(batch) * kv_heads + kv_head) * group * tokens + time;
    const int row = lane / 4, col = lane % 4 * 2;
    const auto pack = [](__half x, __half y) {
        return unsigned(__half_as_ushort(x)) | (unsigned(__half_as_ushort(y)) << 16);
    };
    const auto load_pair = [](const __half* p) { return *reinterpret_cast<const unsigned*>(p); };
    const auto mma = [](float* acc, const unsigned* a, const unsigned* b) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
    };
    unsigned query[Width / tile][2]{};
    if (row < group) {
        const auto* source = q + (head_base + row * tokens) * width;
#pragma unroll
        for (int d = 0; d < Width / tile; ++d)
            if (d * tile < width) {
                query[d][0] = load_pair(source + d * tile + col);
                query[d][1] = load_pair(source + d * tile + col + 8);
            }
    }
    float maximum[2], mass[2];
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        maximum[h] = part == 0 && col + h < group ? sinks[head_base + (col + h) * tokens] : -CUDART_INF_F;
        mass[h] = !row && maximum[h] != -CUDART_INF_F ? 1.f : 0.f;
    }
    float result[Width / tile][4]{};
    for (auto first = start; first < stop; first += tile) {
        for (int i = lane; i < tile * Width / 8; i += 32) {
            const int t = i / (Width / 8), d = (i % (Width / 8)) * 8;
            const auto active = first + t <= position && d < width;
            const auto offset = active ? bank + (first + t) % cache.capacity * cache.stride : 0;
            if constexpr (Int8) {
                if (active) {
                    unpack_kv8(cache.keys + offset, &scratch.key[t][d], d, width);
                    unpack_kv8(cache.values + offset, &scratch.value[t][d], d, width);
                } else {
                    const uint4 zero{};
                    *reinterpret_cast<uint4*>(&scratch.key[t][d]) = zero;
                    *reinterpret_cast<uint4*>(&scratch.value[t][d]) = zero;
                }
                continue;
            }
            const unsigned key_addr = static_cast<unsigned>(__cvta_generic_to_shared(&scratch.key[t][d]));
            const unsigned val_addr = static_cast<unsigned>(__cvta_generic_to_shared(&scratch.value[t][d]));
            const int bytes = active ? 16 : 0;
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::"r"(key_addr),
                         "l"(cache.keys + offset + (active ? 2 * d : 0)), "r"(bytes)
                         : "memory");
            asm volatile("cp.async.cg.shared.global [%0],[%1],16,%2;" ::"r"(val_addr),
                         "l"(cache.values + offset + (active ? 2 * d : 0)), "r"(bytes)
                         : "memory");
        }
        if constexpr (!Int8)
            asm volatile("cp.async.commit_group;\ncp.async.wait_group 0;" ::: "memory");
        __syncwarp();
        float scores[4]{};
#pragma unroll
        for (int d = 0; d < Width / tile; ++d) {
            const auto* a0 = &scratch.key[row][d * tile + col];
            const auto* a1 = &scratch.key[row + 8][d * tile + col];
            const unsigned a[]{load_pair(a0), load_pair(a1), load_pair(a0 + 8), load_pair(a1 + 8)};
            mma(scores, a, query[d]);
        }
        float correction[2];
#pragma unroll
        for (int h = 0; h < 2; ++h) {
            const auto* bias_row = bias.row(batch, kv_head * group + (col + h < group ? col + h : 0), time);
            const auto distance0 = position - first - row, distance1 = distance0 - 8;
            const auto score = [&](float dot, std::int64_t distance) {
                if (col + h >= group || distance < 0)
                    return -CUDART_INF_F;
                return dot * scale + (distance < extent ? bias_row[distance] : 0.f);
            };
            const float score0 = score(scores[h], distance0), score1 = score(scores[h + 2], distance1);
            float top = fmaxf(maximum[h], fmaxf(score0, score1));
            for (int offset = 16; offset >= 4; offset >>= 1)
                top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, offset));
            correction[h] = maximum[h] == -CUDART_INF_F ? 0.f : __expf(maximum[h] - top);
            const float p0 = score0 == -CUDART_INF_F ? 0.f : __expf(score0 - top);
            const float p1 = score1 == -CUDART_INF_F ? 0.f : __expf(score1 - top);
            scratch.probability[col + h][row] = __float2half_rn(p0);
            scratch.probability[col + h][row + 8] = __float2half_rn(p1);
            mass[h] = fmaf(mass[h], correction[h], p0 + p1);
            maximum[h] = top;
        }
        __syncwarp();
        const unsigned probabilities[]{load_pair(&scratch.probability[row][col]),
                                       load_pair(&scratch.probability[row][col + 8])};
#pragma unroll
        for (int d = 0; d < Width / tile; ++d) {
            const int c0 = d * tile + row, c1 = c0 + 8;
            const unsigned value[]{pack(scratch.value[col][c0], scratch.value[col + 1][c0]),
                                   pack(scratch.value[col][c1], scratch.value[col + 1][c1]),
                                   pack(scratch.value[col + 8][c0], scratch.value[col + 9][c0]),
                                   pack(scratch.value[col + 8][c1], scratch.value[col + 9][c1])};
#pragma unroll
            for (int e = 0; e < 4; ++e)
                result[d][e] *= correction[e % 2];
            mma(result[d], value, probabilities);
        }
        __syncwarp();
    }
#pragma unroll
    for (int h = 0; h < 2; ++h) {
        for (int offset = 16; offset >= 4; offset >>= 1)
            mass[h] += __shfl_xor_sync(0xffffffffu, mass[h], offset);
        if (col + h >= group)
            continue;
        const auto section = (head_base + (col + h) * tokens) * parts + part;
        if (!row) {
            maxima[section] = maximum[h];
            masses[section] = mass[h];
        }
#pragma unroll
        for (int d = 0; d < Width / tile; ++d)
            if (d * tile < width) {
                partial[section * width + d * tile + row] = result[d][h];
                partial[section * width + d * tile + row + 8] = result[d][h + 2];
            }
    }
#endif
}

template <int Width, class Cache, bool Int8> bool relative_decode_mma_available(int device) {
    static thread_local int previous_device = -1;
    static thread_local bool available = false;
    if (previous_device != device) {
        int major = 0;
        cudaFuncAttributes attributes{};
        available = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                    major >= 8 &&
                    cudaFuncGetAttributes(&attributes, attend_grouped_mma<Width, Cache, Int8>) == cudaSuccess &&
                    attributes.ptxVersion >= 80;
        previous_device = device;
    }
    return available;
}
