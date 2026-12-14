// Four independent stream projections of the same low-rank row tile.
// Once the matrix multiply finishes, reuse its staging area for the
// rounded gates. Only the mixed branch has to leave the threadgroup.
template <ushort Rows>
kernel void gguf_hyper_up_q80(device bfloat* low [[buffer(0)]],
                             device uchar* packed [[buffer(1)]],
                             device uchar* scales [[buffer(2)]],
                             device const bfloat* normalized [[buffer(3)]],
                             device bfloat* mixed [[buffer(4)]],
                             uint2 group [[threadgroup_position_in_grid]],
                             uint stream [[simdgroup_index_in_threadgroup]],
                             uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint hidden = 2048, rank = 256, width = 4 * hidden;
    constexpr uint columns = 32;
    static_assert(Rows * columns <= kStagedSimdgroupStage);
    threadgroup half storage[4 * kStagedSimdgroupStage];
    threadgroup half2 unused[1];
    const uint first = group.y * Rows, column = group.x * columns;
    auto tile = storage + stream * kStagedSimdgroupStage;
    auto input = low + first * rank;
    auto acc = staged_accumulator<Rows, columns, 32>(input, rank, tile);
    gguf_zero(acc);
    staged_accumulate<FmtQ80, Rows, columns, 32>(input, packed, packed, scales,
        rank, stream * hidden + column, tile, unused, lane, 0, rank / 32, 0, acc);
    auto gates = reinterpret_cast<threadgroup bfloat*>(storage);
    gguf_elements(acc, [&](uint row, uint col, float value) {
        gates[stream * kStagedSimdgroupStage + row * columns + col] = bfloat(value);
    });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = stream; row < Rows; row += 4) {
        const uint d = column + lane, offset = (first + row) * width + d;
        float sum = 0.f;
        for (uint i = 0; i < 4; ++i) {
            const float g = float(gates[i * kStagedSimdgroupStage + row * columns + lane]);
            sum += float(normalized[offset + i * hidden]) * splash_sigmoid(g);
        }
        mixed[(first + row) * hidden + d] = bfloat(sum * 0.25f);
    }
}

using HyperQ80 = void(device bfloat*, device uchar*, device uchar*, device const bfloat*, device bfloat*,
                      uint2, uint, uint);
template [[host_name("gguf_hyper_up_q80_m8")]] kernel HyperQ80 gguf_hyper_up_q80<8>;
template [[host_name("gguf_hyper_up_q80_m16")]] kernel HyperQ80 gguf_hyper_up_q80<16>;
template [[host_name("gguf_hyper_up_q80_m32")]] kernel HyperQ80 gguf_hyper_up_q80<32>;
