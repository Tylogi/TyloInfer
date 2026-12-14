// The bounded handoff follows Splash 1.8.1, runtime/metal/kernels/shared/moe_gguf.metal
// (Apache-2.0). This implementation uses coherent intermediates, a separate
// packing grid and per-SIMD staging for TyloInfer's quantized expert tiles.

// A coherent buffer is required to publish the gate/up cells across threadgroups.
// Stage it in the consuming SIMD group, since MPP tensor inputs exclude coherent(device) pointers.
template<class F>
inline void gguf_chain_down(MoeGgufSegment weight, device coherent(device) bfloat* x,
        device bfloat* out, bool column, uint rows, uint K, uint N, uint origin,
        threadgroup half* stage, threadgroup half2* table,
        threadgroup uint4* activations, uint tid, uint lane) {
    quant_pair_table<F>(table, tid, 64);
    StagedColumn<F> w;
    const uint steps = N / 32;
    w.begin(weight.w0, weight.w1, weight.meta, N, origin, lane, 0, true);
    if (column) {
        float acc[MOE_GGUF_COLUMN_ROWS] = {};
        for (uint s = 0; s < steps; ++s) {
            half4 v[8];
            dequant32_chunks<F>(w.packed, w.hdr, s % F::MetaGroups, table,
                 [&](ushort i, half4 a, half4 b) __attribute__((always_inline)) {
                    v[i] = a; v[i + 4] = b;
                 });
            if (s + 1 < steps) w.load(s, s + 1);
#pragma unroll
            for (ushort r = 0; r < MOE_GGUF_COLUMN_ROWS; ++r) {
                if (r >= rows) break;
                auto input = reinterpret_cast<device coherent(device) uint4*>(x + r * N + s * 32);
                float sum = 0;
#pragma unroll
                for (ushort i = 0; i < 4; ++i) {
                    uint4 item = input[i];
#pragma unroll
                    for (ushort j = 0; j < 2; ++j) {
                        float4 a = float4(as_type<bfloat4>(j ? item.zw : item.xy));
                        float4 b = float4(v[i * 2 + j]);
                        sum += a.x * b.x; sum += a.y * b.y; sum += a.z * b.z; sum += a.w * b.w;
                    }
                }
                acc[r] += sum;
            }
        }
        for (uint r = 0; r < rows; ++r) out[r * K + origin + lane] = bfloat(acc[r]);
        return;
    }
    constexpr auto desc = matmul2d_descriptor(8, 32, 32, false, true, false,
                                matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> mm;
    auto words = reinterpret_cast<device coherent(device) const uint4*>(x);
    auto input = [&](uint s) {
        auto base = reinterpret_cast<threadgroup bfloat*>(activations + (s & 1) * 32);
        return tensor(base, extents<int, 32, 8>(), array<int, 2>{1, 32});
    };
    auto block = [&](uint s) {
        return tensor(stage + (s & 1) * 32 * 32, extents<int, 32, 32>(), array<int, 2>{1, 32});
    };
    auto acc = mm.template get_destination_cooperative_tensor<decltype(input(0)), decltype(block(0)), float>();
    gguf_zero(acc);
    for (uint s = 0; s < steps; ++s) {
        const uint i = (lane >> 2) * (N / 8) + (lane & 3);
        activations[(s & 1) * 32 + lane] = words[i + 4 * s];
        w.stage(s, table, stage + (s & 1) * 32 * 32, lane);
        if (s + 1 < steps) w.load(s, s + 1);
        simdgroup_barrier(mem_flags::mem_threadgroup);
        auto a = input(s);
        auto b = block(s);
        mm.run(a, b, acc);
    }
    simdgroup_barrier(mem_flags::mem_threadgroup);
    gguf_elements(acc, [&](uint r, uint c, float v) { out[r * K + origin + c] = bfloat(v); });
}

// A packed verify tile has an independent G-to-D dependency. Prepare an
// indirect grid and one completion word plus a token for each down stripe.
kernel void moe_expert_gguf_pack_chain(device const bfloat* x [[buffer(0)]],
    device const uint* routes [[buffer(1)]], device const MoeTileDescriptor* tiles [[buffer(2)]],
    device const uint* count [[buffer(3)]], device bfloat* dst [[buffer(4)]],
    device uint* flags [[buffer(5)]], device uint* grid [[buffer(6)]], constant uint4& args [[buffer(7)]],
    uint2 group [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    const uint t = group.x, K = args.x, D = K / 64, G = args.y / 32;
    if (t == 0 && group.y == 0 && tid == 0) {
        grid[0] = (D + G) * count[0];
        grid[1] = 1;
        grid[2] = 1;
    }
    if (t >= count[0]) return;
    if (group.y == 0 && tid <= D) flags[t * (D + 1) + tid] = 0;
    const uint r = tid / 32;
    if (r >= moe_staged_rows(tiles, t, 8)) return;
    const uint idx = t * 8 + r, route = routes[idx], offset = group.y * 256 + (tid % 32) * 8;
    const auto src = reinterpret_cast<device const uint4*>(x);
    auto out = reinterpret_cast<device uint4*>(dst);
    out[(idx * K + offset) / 8] = route == ~0u ? uint4(0) : src[((route / args.z) * K + offset) / 8];
}

struct TileChain {
    MoeGgufGateUpParams upper;
    MoeGgufExpertParams lower;
};

kernel void moe_expert_gguf_chain(device bfloat* activations [[buffer(0)]],
    device const MoeTileDescriptor* tiles [[buffer(1)]], device const uint* count [[buffer(2)]],
    device uchar* g0 [[buffer(3)]], device uchar* g1 [[buffer(4)]], device uchar* gm [[buffer(5)]],
    device uchar* gs0 [[buffer(6)]], device uchar* gs1 [[buffer(7)]], device uchar* gsm [[buffer(8)]],
    device uchar* u0 [[buffer(9)]], device uchar* u1 [[buffer(10)]], device uchar* um [[buffer(11)]],
    device uchar* us0 [[buffer(12)]], device uchar* us1 [[buffer(13)]], device uchar* usm [[buffer(14)]],
    device coherent(device) bfloat* middle [[buffer(15)]], device const uint* slots [[buffer(16)]],
    device uchar* d0 [[buffer(17)]], device uchar* d1 [[buffer(18)]], device uchar* dm [[buffer(19)]],
    device uchar* ds0 [[buffer(20)]], device uchar* ds1 [[buffer(21)]], device uchar* dsm [[buffer(22)]],
    device bfloat* dst [[buffer(23)]], device atomic_uint* flags [[buffer(24)]],
    constant TileChain& p [[buffer(25)]], uint id [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    const uint K = p.upper.input_size, N = p.upper.output_size, G = N / 32, D = K / 64;
    constexpr uint ready = 1, deferred = 2, polls = 512;
    const uint boundary = count[0] * G;
    const bool producer = id < boundary;
    const uint y = producer ? id / G : (id - boundary) / D;
    device atomic_uint* status = flags + y * (D + 1);
    threadgroup half scratch[kStagedStages];
    threadgroup half2 table[kQuantPairTableEntries];
    // One stripe per 64 outputs, at most 2048 / 64 for this plan.
    threadgroup uint last, todo[32];
    threadgroup uint4 lane_input[2 * 2 * 32];
    const auto lower = [&](uint x) {
        const auto tile = tiles[y];
        const auto w = moe_gguf_segment(tile.expert, p.lower, slots, d0, d1, dm, ds0, ds1, dsm);
        auto calc = [&](auto f) {
            gguf_chain_down<decltype(f)>(w, middle + ulong(y) * 8 * N, dst + ulong(y) * 8 * K, moe_column_tile(tiles, y),
                tile.rows, K, N, x * 64 + sg * 32, scratch + sg * kStagedSimdgroupStage, table, lane_input + sg * 64, tid, lane);
        };
        switch (w.format) {
            case FmtQ80::Id: calc(FmtQ80()); break;
            case FmtQ6K::Id: calc(FmtQ6K()); break;
            case FmtQ5K::Id: calc(FmtQ5K()); break;
        }
    };
    if (producer) {
        const auto tile = tiles[y];
        const bool up = sg == 1;
        const auto s = moe_gguf_segment(tile.expert, p.upper.experts, K, N,
            p.upper.gate_routed_format, p.upper.gate_shared_format, slots,
            up ? u0 : g0, up ? u1 : g1, up ? um : gm, up ? us0 : gs0, up ? us1 : gs1, up ? usm : gsm);
        const uint col = (id % G) * 32;
        auto x = activations + ulong(y) * 8 * K;
        auto temp = scratch + sg * kStagedSimdgroupStage;
        auto gate = reinterpret_cast<threadgroup bfloat*>(scratch);
        const ulong start = ulong(y) * 8 * N;
        auto calc = [&](auto format) {
            using F = decltype(format);
            // Gate and up have the same format for each tile. Their two
            // SIMD groups share the IQ4_XS codebook, filled before either dot.
            quant_pair_table<F>(table, tid, 64);
            if (moe_column_tile(tiles, y)) {
                float sums[MOE_GGUF_COLUMN_ROWS];
                column_dot<F, MOE_GGUF_COLUMN_ROWS>(x, tile.rows, K, s.w0, s.w1, s.meta,
                    col + lane, 0, K / 32, table, sums);
                for (uint r = 0; r < tile.rows; ++r) {
                    const auto v = bfloat(sums[r]);
                    reinterpret_cast<threadgroup bfloat*>(temp)[32 * r + lane] = v;
                }
            } else {
                auto a = staged_accumulator<8, 32, 32>(x, K, temp);
                gguf_zero(a);
                staged_accumulate<F, 8, 32, 32>(x, s.w0, s.w1, s.meta, K, col, temp, table, lane, 0, K / 32, 0, a);
                gguf_elements(a, [&](uint row, uint c, float v) {
                    reinterpret_cast<threadgroup bfloat*>(temp)[row * 32 + c] = bfloat(v);
                });
            }
        };
        switch (s.format) {
            case FmtQ80::Id: calc(FmtQ80()); break;
            case FmtQ4K::Id: calc(FmtQ4K()); break;
            case FmtQ5K::Id: calc(FmtQ5K()); break;
            case FmtIQ4XS::Id: calc(FmtIQ4XS()); break;
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint row = sg; row < moe_staged_rows(tiles, y, 8); row += 2) {
            const uint i = 32 * row + lane;
            middle[start + ulong(row) * N + col + lane] =
                bfloat(splash_silu(float(gate[i])) * float(gate[i + kStagedSimdgroupStage]));
        }
        if (!split_arrive_last(status, G, tid, &last)) return;
        // Each consumer exchanges its token once. Whichever side comes
        // second owns the down stripe. The consumer has a bounded wait.
        if (tid < D) {
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
            todo[tid] = atomic_exchange_explicit(status + 1 + tid, ready, memory_order_relaxed);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint j = 0; j < D; ++j) {
            if (todo[j] == deferred) {
                threadgroup_barrier(mem_flags::mem_threadgroup);
                lower(j);
            }
        }
    } else {
        const uint j = (id - boundary) % D;
        if (tid == 0) {
            auto state = status + 1 + j;
            // A late consumer sees 1 (release from the last producer).
            // An early one leaves 2 and exits, so producers cannot be
            // starved by threadgroups waiting for data on the same GPU.
            uint choice = 0;
            for (uint check = 0; check < polls && choice == 0; ++check)
                choice = atomic_load_explicit(state, memory_order_relaxed);
            if (choice == 0)
                choice = atomic_exchange_explicit(state, deferred, memory_order_relaxed);
            last = choice;
            atomic_thread_fence(mem_flags::mem_device, memory_order_seq_cst, thread_scope_device);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup | mem_flags::mem_device);
        if (last == ready) lower(j);
    }
}
