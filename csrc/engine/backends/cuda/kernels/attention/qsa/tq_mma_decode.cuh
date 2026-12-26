#pragma once
// Decode both 16-token steps before attention, retaining the original online
// softmax, half rounding and ordered FP32 accumulation. Singleton W=256 only.
// FP16 views bypass packed-format row descriptors; all other codecs retain the
// same decoder. No persistent KV expansion or partition-plan change.
// Two-tile partitions use sixteen warps to decode eight selected blocks in
// parallel. Only the first eight own MMA operands/accumulators; every thread
// still joins the tile barriers. Single-tile partitions retain eight warps.
template <bool Snapshots, int Threads = 256, bool StreamRows = false>
__global__ void __launch_bounds__(Threads, 1)
    sparse_attention_mma8_predecode(const float* query, const half* relative, const TqBlockView* blocks,
                                    const SelectedBlock* selected, const int64_t* positions, float* partial,
                                    float* stats, float* block_log_mass, int heads, int kv_heads, int width, int count,
                                    int parts) {
    constexpr int W = 256, HeadTiles = 1;
#if __CUDA_ARCH__ >= 800
    constexpr int P = W + 8, Rings = W / 256, TileHeads = 8 * HeadTiles;
    const int tid = threadIdx.x, lane = tid & 31, warp = tid / 32, part = blockIdx.x, token = blockIdx.z;
    const int gqa = heads / kv_heads, groups = (gqa + TileHeads - 1) / TileHeads, kh = blockIdx.y / groups,
              base = (blockIdx.y % groups) * TileHeads;
    extern __shared__ __align__(32) unsigned char memory[];
    auto* keys = reinterpret_cast<half*>(memory);
    auto* values = keys + 32 * P;
    auto* probability = values + 32 * P;
    auto* scores = reinterpret_cast<float*>(probability + TileHeads * 16);
    __shared__ TqRowView kr[32 * Rings], vr[32 * Rings];
    __shared__ SelectedBlock batch[8];
    __shared__ TqBlockView images[8];
    __shared__ float factors[TileHeads];
    // A warp retains one K eighth for each eight-head tile. Enlarging
    // the head tile reuses decoded KV while preserving this operand layout.
    unsigned query_words[HeadTiles][W / 64];
#pragma unroll
    for (int head_tile = 0; (Threads == 256 || tid < 256) && head_tile < HeadTiles; ++head_tile) {
        const int local = base + head_tile * 8 + lane / 4, qhead = kh * gqa + local, qk = (lane % 4) * 2;
#pragma unroll
        for (int i = 0; i < W / 128; ++i) {
            const int d = warp * 16 + i * 128 + qk;
            const auto* q = local < gqa ? query + (int64_t(token) * heads + qhead) * W + d : query;
            query_words[head_tile][2 * i] =
                local < gqa ? qsa_pack_half(__float2half_rn(q[0]), __float2half_rn(q[1])) : 0;
            query_words[head_tile][2 * i + 1] =
                local < gqa ? qsa_pack_half(__float2half_rn(q[8]), __float2half_rn(q[9])) : 0;
        }
    }
    float accum[HeadTiles][W / 128][4]{};
    float maximum = -CUDART_INF_F, mass = 0;
    const int tiles = (count + 3) / 4, begin = 4 * (part * tiles / parts),
              end = min(count, 4 * ((part + 1) * tiles / parts));
    const auto boundary = positions[token];
    for (int batch_first = begin; batch_first < end; batch_first += 8) {
        // Finish the previous PV reads before reusing the decoded batch.
        if (batch_first != begin)
            __syncthreads();
        if (tid < 8) {
            const auto item =
                batch_first + tid < end ? selected[int64_t(token) * count + batch_first + tid] : SelectedBlock{};
            batch[tid] = item;
            const bool valid = item.id >= 0 && item.token_mask;
            images[tid] =
                valid ? blocks[Snapshots ? int64_t(token) * count + batch_first + tid : item.id] : TqBlockView{};
        }
        __syncthreads();
        if (tid < 64 * Rings) {
            const int kind = tid / (32 * Rings), row = tid % (32 * Rings), b = row / (4 * Rings), r = row % (4 * Rings);
            const auto view = images[b];
            const auto* data = kind ? view.value : view.key;
            const auto bits = kind ? view.value_bits : view.key_bits;
            if (data && (bits & 255u))
                (kind ? vr : kr)[row] = tq_row(data, bits, kh * 4 * Rings + r, kv_heads * 4 * Rings, relative);
        }
        __syncthreads();
#pragma unroll
        for (int kind = 0; kind < 2; ++kind)
            for (int at = 4 * tid; at < 8 * W; at += Threads * 4) {
                const int b = at / W, d = at % W;
                const bool valid = batch[b].id >= 0 && batch[b].token_mask;
                // Sixteen-warp batches consume each decoded row immediately. Each
                // output still accumulates m=0,1,2,3 in order and rounds only once.
                // Keep the eight-warp schedule: its original register footprint
                // allows two resident blocks on devices with 64K registers/SM.
                if constexpr (Threads == 512 && StreamRows) {
                    float4 a[4]{};
                    const auto view = images[b];
                    const auto* fp16 = reinterpret_cast<const half*>(kind ? view.value : view.key);
                    const bool packed = (kind ? view.value_bits : view.key_bits) & 255u;
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const int r = (b * 4 + m) * Rings + d / 256;
                        float4 k;
                        if (valid && !packed) {
                            const auto* x = fp16 + (kh * 4 + m) * W + d;
                            const auto lo = __half22float2(*reinterpret_cast<const half2*>(x));
                            const auto hi = __half22float2(*reinterpret_cast<const half2*>(x + 2));
                            k = make_float4(lo.x, lo.y, hi.x, hi.y);
                        } else
                            k = valid ? tq_values4(kind ? vr[r] : kr[r], d & 255) : make_float4(0, 0, 0, 0);
#pragma unroll
                        for (int t = 0; t < 4; ++t) {
                            const float sign = (__popc(unsigned(t & m)) & 1) ? -.5f : .5f;
                            a[t].x += sign * k.x;
                            a[t].y += sign * k.y;
                            a[t].z += sign * k.z;
                            a[t].w += sign * k.w;
                        }
                    }
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        auto* kp = (kind ? values : keys) + (b * 4 + t) * P + d;
                        reinterpret_cast<half2*>(kp)[0] = __floats2half2_rn(a[t].x, a[t].y);
                        reinterpret_cast<half2*>(kp)[1] = __floats2half2_rn(a[t].z, a[t].w);
                    }
                } else {
                    float4 k[4];
                    const auto view = images[b];
                    const auto* fp16 = reinterpret_cast<const half*>(kind ? view.value : view.key);
                    const bool packed = (kind ? view.value_bits : view.key_bits) & 255u;
#pragma unroll
                    for (int m = 0; m < 4; ++m) {
                        const int r = (b * 4 + m) * Rings + d / 256;
                        if (valid && !packed) {
                            const auto* x = fp16 + (kh * 4 + m) * W + d;
                            const auto a = __half22float2(*reinterpret_cast<const half2*>(x));
                            const auto c = __half22float2(*reinterpret_cast<const half2*>(x + 2));
                            k[m] = make_float4(a.x, a.y, c.x, c.y);
                        } else
                            k[m] = valid ? tq_values4(kind ? vr[r] : kr[r], d & 255) : make_float4(0, 0, 0, 0);
                    }
#pragma unroll
                    for (int t = 0; t < 4; ++t) {
                        float4 a = make_float4(0, 0, 0, 0);
#pragma unroll
                        for (int m = 0; m < 4; ++m) {
                            const float sign = (__popc(unsigned(t & m)) & 1) ? -.5f : .5f;
                            a.x += sign * k[m].x;
                            a.y += sign * k[m].y;
                            a.z += sign * k[m].z;
                            a.w += sign * k[m].w;
                        }
                        auto* kp = (kind ? values : keys) + (b * 4 + t) * P + d;
                        reinterpret_cast<half2*>(kp)[0] = __floats2half2_rn(a.x, a.y);
                        reinterpret_cast<half2*>(kp)[1] = __floats2half2_rn(a.z, a.w);
                    }
                }
            }
        __syncthreads();
        for (int first = batch_first; first < min(end, batch_first + 8); first += 4) {
            auto* chosen = batch + first - batch_first;
            const auto* key = keys + (first - batch_first) * 4 * P;
            const auto* value = values + (first - batch_first) * 4 * P;
            for (int head_tile = 0; (Threads == 256 || tid < 256) && head_tile < HeadTiles; ++head_tile) {
                float c[4]{};
                const int r = lane / 4, k = (lane % 4) * 2;
#pragma unroll
                for (int i = 0; i < W / 128; ++i) {
                    const int d = warp * 16 + i * 128;
                    const unsigned a[4] = {*reinterpret_cast<const unsigned*>(key + r * P + d + k),
                                           *reinterpret_cast<const unsigned*>(key + (r + 8) * P + d + k),
                                           *reinterpret_cast<const unsigned*>(key + r * P + d + k + 8),
                                           *reinterpret_cast<const unsigned*>(key + (r + 8) * P + d + k + 8)};
                    const unsigned b[2] = {query_words[head_tile][2 * i], query_words[head_tile][2 * i + 1]};
                    qsa_mma16x8(c, a, b);
                }
                const int h = (lane % 4) * 2;
                scores[head_tile * 1024 + warp * 128 + h * 16 + r] = c[0];
                scores[head_tile * 1024 + warp * 128 + (h + 1) * 16 + r] = c[1];
                scores[head_tile * 1024 + warp * 128 + h * 16 + r + 8] = c[2];
                scores[head_tile * 1024 + warp * 128 + (h + 1) * 16 + r + 8] = c[3];
            }
            __syncthreads();
            // A half warp owns one complete16-token softmax row. Both halves
            // are live, so the mask remains uniform even for padded query heads.
            if (warp < 4 * HeadTiles) {
                const int local = 2 * warp + (lane >> 4), column = lane & 15;
                const int head = kh * gqa + base + local;
                const bool active = base + local < gqa;
                float score = -CUDART_INF_F;
                const auto* head_scores = scores + (local / 8) * 1024 + (local % 8) * 16 + column;
                const auto item = chosen[column / 4];
                if (active && item.id >= 0 && (item.token_mask & (1u << (column & 3))) &&
                    int64_t(item.id) * 4 + (column & 3) <= boundary)
                    score = (((head_scores[0] + head_scores[128]) + (head_scores[256] + head_scores[384])) +
                             ((head_scores[512] + head_scores[640]) + (head_scores[768] + head_scores[896]))) *
                            rsqrtf(float(width));
                float top = score;
#pragma unroll
                for (int delta = 8; delta; delta /= 2)
                    top = fmaxf(top, __shfl_xor_sync(0xffffffffu, top, delta, 16));
                top = fmaxf(maximum, top);
                const float factor = isfinite(maximum) ? expf(maximum - top) : 0;
                const float weight = isfinite(score) ? expf(score - top) : 0;
                if (!column)
                    factors[local] = factor;
                float total = weight;
#pragma unroll
                for (int delta = 8; delta; delta /= 2)
                    total += __shfl_xor_sync(0xffffffffu, total, delta, 16);
                mass = mass * factor + total;
                maximum = top;
                probability[local * 16 + column] = __float2half_rn(weight);
                if (block_log_mass) {
                    const float sum2 = weight + __shfl_xor_sync(0xffffffffu, weight, 1, 16);
                    const float sum4 = sum2 + __shfl_xor_sync(0xffffffffu, sum2, 2, 16);
                    if (active && !(column & 3) && first + column / 4 < end)
                        block_log_mass[(int64_t(token) * heads + head) * count + first + column / 4] =
                            sum4 > 0 ? top + logf(sum4) : -CUDART_INF_F;
                }
            }
            __syncthreads();
            const int row = lane / 4, k = (lane % 4) * 2, head_pair = (lane % 4) * 2;
            for (int head_tile = 0; (Threads == 256 || tid < 256) && head_tile < HeadTiles; ++head_tile)
                for (int tile = 0; tile < W / 128; ++tile) {
                    const int d = (tile * 8 + warp) * 16 + row;
                    const unsigned a[4] = {qsa_pack_half(value[k * P + d], value[(k + 1) * P + d]),
                                           qsa_pack_half(value[k * P + d + 8], value[(k + 1) * P + d + 8]),
                                           qsa_pack_half(value[(k + 8) * P + d], value[(k + 9) * P + d]),
                                           qsa_pack_half(value[(k + 8) * P + d + 8], value[(k + 9) * P + d + 8])};
                    const unsigned b[2] = {
                        *reinterpret_cast<unsigned*>(probability + (head_tile * 8 + row) * 16 + k),
                        *reinterpret_cast<unsigned*>(probability + (head_tile * 8 + row) * 16 + k + 8)};
                    float next[4]{};
                    qsa_mma16x8(next, a, b);
                    accum[head_tile][tile][0] =
                        fmaf(accum[head_tile][tile][0], factors[head_tile * 8 + head_pair], next[0]);
                    accum[head_tile][tile][1] =
                        fmaf(accum[head_tile][tile][1], factors[head_tile * 8 + head_pair + 1], next[1]);
                    accum[head_tile][tile][2] =
                        fmaf(accum[head_tile][tile][2], factors[head_tile * 8 + head_pair], next[2]);
                    accum[head_tile][tile][3] =
                        fmaf(accum[head_tile][tile][3], factors[head_tile * 8 + head_pair + 1], next[3]);
                }
            // The next QK only writes scores. Its following barrier also
            // completes these PV reads before softmax reuses probability/factors.
        }
    }

    for (int head_tile = 0; (Threads == 256 || tid < 256) && head_tile < HeadTiles; ++head_tile)
        for (int tile = 0; tile < W / 128; ++tile)
            for (int h = 0; h < 2; ++h) {
                const int local = base + head_tile * 8 + (lane % 4) * 2 + h, head = kh * gqa + local,
                          d = (tile * 8 + warp) * 16 + lane / 4;
                if (local < gqa) {
                    partial[((int64_t(token) * heads + head) * parts + part) * W + d] = accum[head_tile][tile][h];
                    partial[((int64_t(token) * heads + head) * parts + part) * W + d + 8] =
                        accum[head_tile][tile][h + 2];
                }
            }
    const int stat_local = 2 * warp + (lane >> 4);
    if (warp < 4 * HeadTiles && !(lane & 15) && base + stat_local < gqa) {
        const auto at = (int64_t(token) * heads + kh * gqa + base + stat_local) * parts + part;
        stats[at * 2] = maximum;
        stats[at * 2 + 1] = mass;
    }

#else
    // Lower-architecture PTX can be JIT-compiled on a newer device. Each
    // call covers eight heads with the same logical 8*HeadTiles group.
    for (int tile = 0; tile < HeadTiles; ++tile)
        sparse_attention_impl<W, Snapshots, 8 * HeadTiles>(query, relative, blocks, selected, positions, partial, stats,
                                                           block_log_mass, heads, kv_heads, width, count, parts,
                                                           8 * tile);
#endif
}
