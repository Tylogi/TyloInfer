// Adapted from Splash (Apache-2.0), metal/kernels/shared/gguf_linear.metal
// and decode/linear_gguf_sgmatrix.metal. Keep the staged QKV/Z/alpha tiles
// and the register beta reduction in one dispatch over the same padded input.
template<uint Rows>
kernel void gguf_gdn_q80(
    device bfloat* input [[buffer(0)]],
    device uchar* qkv [[buffer(1)]], device uchar* qkv_scale [[buffer(2)]],
    device uchar* z [[buffer(3)]], device uchar* z_scale [[buffer(4)]],
    device uchar* alpha [[buffer(5)]], device uchar* alpha_scale [[buffer(6)]],
    device const uint2* beta [[buffer(7)]], device const half* beta_scale [[buffer(8)]],
    device bfloat* result [[buffer(9)]], device coherent(device) float* partials [[buffer(10)]],
    device atomic_uint* counter [[buffer(11)]], constant uint2& config [[buffer(12)]],
    uint tile [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint qkv_tiles = 8192 / 64, z_end = qkv_tiles + 4096 / 64;
    constexpr uint wide_tiles = z_end + 1; // alpha has 32 columns padded to 64
    threadgroup half stage[kStagedStages];
    threadgroup half2 table[kQuantPairTableEntries];
    threadgroup uint arrival;
    if (tile < wide_tiles) {
        const uint local = tile < qkv_tiles ? tile : tile < z_end ? tile - qkv_tiles : 0;
        const uint origin = local * 64 + sg * 32;
        threadgroup half* scratch = stage + sg * kStagedSimdgroupStage;
        auto acc = staged_accumulator<Rows, 32, 32>(input, 2048, scratch);
        gguf_zero(acc);
        device uchar* weights = tile < qkv_tiles ? qkv : tile < z_end ? z : alpha;
        device uchar* scales = tile < qkv_tiles ? qkv_scale : tile < z_end ? z_scale : alpha_scale;
        staged_accumulate<FmtQ80, Rows, 32, 32>(input, weights, weights, scales, 2048, origin,
            scratch, table, lane, 0, 64, staged_first_step(local, 0, 64, config.y), acc);
        gguf_elements(acc, [&](uint row, uint col, float v) {
            result[row * wide_tiles * 64 + tile * 64 + sg * 32 + col] = bfloat(v);
        });
        return;
    }

    // Each SIMD group owns 16 beta columns. Read the original Q8_0 planes,
    // accumulating one group of 32 weights before applying its scale.
    constexpr uint blocks = Rows / 8;
    const uint split = tile - wide_tiles, splits = config.x;
    const uint begin = (split * 32 / splits) * 2, end = ((split + 1) * 32 / splits) * 2;
    const auto coord = sgmatrix::lane_map(lane);
    const uint m = coord.fm, n = coord.fn, base = sg * 16 + m;
    float2 acc[blocks][2] = {};
    for (uint g = begin; g < end; ++g) {
        bfloat2 weights[2][4];
        float scale[2];
        for (uint j = 0; j < 2; ++j) {
            const uint at = g * 64 + base + j * 8;
            scale[j] = float(beta_scale[at]);
            const uint2 w = beta[at * 4 + n / 2];
#pragma unroll
            for (uint f = 0; f < 4; ++f) {
                const auto pair = ushort((f < 2 ? w.x : w.y) >> (16 * (f & 1)));
                weights[j][f] = bfloat2(float2(as_type<char2>(pair)));
            }
        }
#pragma unroll
        for (uint r = 0; r < blocks; ++r) {
            const uint row = r * 8 + n;
            const uint origin = g * 32 + (m >> 1) * 4 + (m & 1);
            float2 dot[2] = {};
#pragma unroll
            for (uint f = 0; f < 4; ++f) {
                const uint k = origin + 16 * (f >> 1) + 2 * (f & 1);
                const bfloat2 x = {input[row * 2048 + k], input[(row + 1) * 2048 + k]};
                sgmatrix::mma_acc<bfloat>(dot[0], weights[0][f], x);
                sgmatrix::mma_acc<bfloat>(dot[1], weights[1][f], x);
            }
            for (uint j = 0; j < 2; ++j) acc[r][j] = fma(dot[j], scale[j], acc[r][j]);
        }
    }
    if (splits > 1) {
        for (uint r = 0; r < blocks; ++r) for (uint j = 0; j < 2; ++j) {
            const uint at = ((r * splits + split) * 8 + n) * 32 + base + 8 * j;
            partials[at] = acc[r][j].x;
            partials[at + 32] = acc[r][j].y;
        }
        if (!split_arrive_last(counter, splits, tid, &arrival)) return;
        for (uint r = 0; r < blocks; ++r) for (uint j = 0; j < 2; ++j)
            acc[r][j] = split_sum(acc[r][j], split, splits, [&](uint s) {
                const uint at = ((r * splits + s) * 8 + n) * 32 + base + 8 * j;
                return float2(partials[at], partials[at + 32]);
            });
        split_release(counter, tid);
    }
    device bfloat* out = result + Rows * wide_tiles * 64;
    for (uint r = 0; r < blocks; ++r) for (uint j = 0; j < 2; ++j) {
        const uint at = (r * 8 + n) * 32 + base + j * 8;
        out[at] = bfloat(acc[r][j].x);
        out[at + 32] = bfloat(acc[r][j].y);
    }
}

#define GDN_Q80(R) template [[host_name("gguf_gdn_q80_" #R)]] kernel decltype(gguf_gdn_q80<R>) gguf_gdn_q80<R>;
GDN_Q80(8)
GDN_Q80(16)
GDN_Q80(32)
#undef GDN_Q80
