#pragma once

// Query groups share one staged K/V tile. Each warp consumes its own
// distance bias and keeps its online softmax and output in registers.
template <int Width, class Caches, bool Int8>
__global__ void relative_prompt(const __half* q, Caches caches, const std::int64_t* lengths, BiasView bias,
                                const float* sinks, __half* output, int heads, int kv_heads, int heads_per_block,
                                int tokens, int width, int extent, float scale) {
#if __CUDA_ARCH__ >= 800
    constexpr int key_tile = 32, stride = Width + 8;
    const int query_tile = heads_per_block == 1 ? 64 : 32, warps_per_head = query_tile / 16;
    __shared__ __align__(16) __half keys[key_tile][stride], values[key_tile][stride];
    const int tid = threadIdx.x, lane = tid % 32, warp = tid / 32;
    const int row = lane / 4, pair = (lane % 4) * 2;
    const int ratio = heads / kv_heads, subdivisions = (ratio + heads_per_block - 1) / heads_per_block;
    const int heads_per_batch = kv_heads * subdivisions;
    const int batch = blockIdx.y / heads_per_batch, group = blockIdx.y % heads_per_batch;
    const int kv_head = group / subdivisions;
    const int local_head = group % subdivisions * heads_per_block + warp / warps_per_head;
    const int head = kv_head * ratio + local_head;
    const bool active_head = local_head < ratio;
    const int tile = int(gridDim.x - 1 - blockIdx.x) * query_tile;
    const int warp_offset = (warp % warps_per_head) * 16;
    const int local = tile + warp_offset + row;
    const int query_rows[]{local, local + 8};
    const auto start = lengths[batch] - tokens;
    const auto cache = request_cache(caches, batch);
    const auto bank = cache.lane(batch, kv_head);
    const auto q_head = (std::int64_t(batch) * heads + head) * tokens;
    const auto begin = start + tile + 1 > cache.window ? start + tile + 1 - cache.window : 0;
    const auto end = start + (tokens - tile < query_tile ? tokens : tile + query_tile);

    unsigned query[Width / 16][4];
    float maximum[2], mass[2];
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        maximum[r] = active_head && query_rows[r] < tokens ? sinks[q_head + query_rows[r]] : -CUDART_INF_F;
        mass[r] = (lane % 4 == 0 && maximum[r] != -CUDART_INF_F) ? 1.f : 0.f;
#pragma unroll
        for (int d = 0; d < Width / 16; ++d) {
            if (active_head && query_rows[r] < tokens && d * 16 < width) {
                const auto* source = q + (q_head + query_rows[r]) * width + d * 16 + pair;
                query[d][r] = *reinterpret_cast<const unsigned*>(source);
                query[d][r + 2] = *reinterpret_cast<const unsigned*>(source + 8);
            } else {
                query[d][r] = query[d][r + 2] = 0;
            }
        }
    }
    float result[Width / 8][4]{};
    const auto mma = [](float (&c)[4], const unsigned (&a)[4], unsigned b0, unsigned b1) {
        asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                     "{%0,%1,%2,%3},{%4,%5,%6,%7},{%8,%9},{%0,%1,%2,%3};"
                     : "+f"(c[0]), "+f"(c[1]), "+f"(c[2]), "+f"(c[3])
                     : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b0), "r"(b1));
    };
    for (auto first = begin / key_tile * key_tile; first < end; first += key_tile) {
        for (int item = tid; item < key_tile * Width / 8; item += blockDim.x) {
            const int k = item / (Width / 8), d = (item % (Width / 8)) * 8;
            const auto pos = first + k;
            const bool valid = pos >= begin && pos < end && d < width;
            const auto offset = bank + (pos % cache.capacity) * cache.stride;
            const uint4 zero{};
            if constexpr (Int8) {
                if (valid) {
                    unpack_kv8(cache.keys + offset, &keys[k][d], d, width);
                    unpack_kv8(cache.values + offset, &values[k][d], d, width);
                } else {
                    *reinterpret_cast<uint4*>(&keys[k][d]) = zero;
                    *reinterpret_cast<uint4*>(&values[k][d]) = zero;
                }
            } else {
                *reinterpret_cast<uint4*>(&keys[k][d]) =
                    valid ? *reinterpret_cast<const uint4*>(cache.keys + offset + 2 * d) : zero;
                *reinterpret_cast<uint4*>(&values[k][d]) =
                    valid ? *reinterpret_cast<const uint4*>(cache.values + offset + 2 * d) : zero;
            }
        }
        __syncthreads();
        const auto warp_start = start + tile + warp_offset;
        if (active_head && first <= warp_start + 15 && first + key_tile > warp_start + 1 - cache.window) {
            float scores[key_tile / 8][4]{};
#pragma unroll
            for (int d = 0; d < Width / 16; ++d) {
#pragma unroll
                for (int k = 0; k < key_tile / 8; ++k) {
                    const auto* ptr = &keys[k * 8 + (lane % 8)][d * 16 + 8 * (lane / 8 % 2)];
                    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
                    unsigned b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1},[%2];"
                                 : "=r"(b0), "=r"(b1)
                                 : "r"(address));
                    mma(scores[k], query[d], b0, b1);
                }
            }
            float next[2]{maximum[0], maximum[1]};
#pragma unroll
            for (int k = 0; k < key_tile / 8; ++k) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = e / 2;
                    const auto distance = start + query_rows[r] - (first + 8 * k + pair + e % 2);
                    const bool visible = query_rows[r] < tokens && distance >= 0 && distance < cache.window &&
                                         first + 8 * k + pair + e % 2 >= begin;
                    auto& score = scores[k][e];
                    score = visible ? score * scale +
                                          (distance < extent ? bias.row(batch, head, query_rows[r])[distance] : 0.f)
                                    : -CUDART_INF_F;
                    next[r] = fmaxf(next[r], score);
                }
            }
            float correction[2];
#pragma unroll
            for (int r = 0; r < 2; ++r) {
                next[r] = fmaxf(next[r], __shfl_xor_sync(0xffffffffu, next[r], 1));
                next[r] = fmaxf(next[r], __shfl_xor_sync(0xffffffffu, next[r], 2));
                correction[r] = maximum[r] == -CUDART_INF_F ? 0.f : __expf(maximum[r] - next[r]);
                mass[r] *= correction[r];
                maximum[r] = next[r];
            }
#pragma unroll
            for (int k = 0; k < key_tile / 8; ++k) {
#pragma unroll
                for (int e = 0; e < 4; ++e) {
                    const int r = e / 2;
                    auto& score = scores[k][e];
                    score = score == -CUDART_INF_F ? 0.f : __expf(score - maximum[r]);
                    mass[r] += score;
                }
            }
            unsigned probability[key_tile / 16][4];
#pragma unroll
            for (int k = 0; k < key_tile / 16; ++k) {
#pragma unroll
                for (int r = 0; r < 4; ++r) {
                    const float* p = scores[2 * k + r / 2] + (r % 2) * 2;
                    const auto halves = __floats2half2_rn(p[0], p[1]);
                    probability[k][r] = __half_as_ushort(halves.x) | (unsigned(__half_as_ushort(halves.y)) << 16);
                }
            }
#pragma unroll
            for (int d = 0; d < Width / 8; ++d) {
#pragma unroll
                for (int e = 0; e < 4; ++e)
                    result[d][e] *= correction[e / 2];
#pragma unroll
                for (int k = 0; k < key_tile / 16; ++k) {
                    const auto* ptr = &values[16 * k + lane % 16][8 * d];
                    const unsigned address = static_cast<unsigned>(__cvta_generic_to_shared(ptr));
                    unsigned b0, b1;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x2.trans.shared.b16 {%0,%1},[%2];"
                                 : "=r"(b0), "=r"(b1)
                                 : "r"(address));
                    mma(result[d], probability[k], b0, b1);
                }
            }
        }
        __syncthreads();
    }
#pragma unroll
    for (int r = 0; r < 2; ++r) {
        mass[r] += __shfl_xor_sync(0xffffffffu, mass[r], 1);
        mass[r] += __shfl_xor_sync(0xffffffffu, mass[r], 2);
        const float factor = mass[r] > 0.f ? 1.f / mass[r] : 0.f;
        if (!active_head || query_rows[r] >= tokens)
            continue;
#pragma unroll
        for (int d = 0; d < Width / 8; ++d) {
            if (const int col = 8 * d + pair; col < width) {
                auto* out = output + (q_head + query_rows[r]) * width + col;
                *reinterpret_cast<__half2*>(out) =
                    __floats2half2_rn(result[d][2 * r] * factor, result[d][2 * r + 1] * factor);
            }
        }
    }
#endif
}

template <int Width, class Caches, bool Int8> bool relative_prompt_available(int device) {
    static thread_local int previous_device = -1;
    static thread_local bool available = false;
    if (previous_device != device) {
        int major = 0;
        cudaFuncAttributes attributes{};
        available = cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) == cudaSuccess &&
                    major >= 8 &&
                    cudaFuncGetAttributes(&attributes, relative_prompt<Width, Caches, Int8>) == cudaSuccess &&
                    attributes.ptxVersion >= 80;
        previous_device = device;
    }
    return available;
}
