// Each quantized group feeds two consecutive 16-wide products.
// Share one unpacked tile across both sets of rows for the wide case.
template <ushort Rows, class Store>
inline void q80_hyper_product(device bfloat* x, device uchar* packed, device uchar* meta,
        uint width, uint start, uint first, uint last, Store store) {
    static_assert(Rows == 8 || Rows == 16 || Rows == 32);
    constexpr ushort height = Rows == 8 ? 8 : 16;
    constexpr auto desc = matmul2d_descriptor(height, 32, 16, false, true, false,
        matmul2d_descriptor::mode::multiply_accumulate);
    matmul2d<desc, execution_simdgroups<1>> mm;
    auto groups = reinterpret_cast<device const char4*>(packed);
    auto scale = reinterpret_cast<device const half*>(meta);
    const auto section = [&](uint k) __attribute__((always_inline)) {
        return tensor(x + k, extents<int, 16, height>(), array<int, 2>{1, int(width)});
    };
    auto a = mm.template get_right_input_cooperative_tensor<bfloat,half,float>();
    auto b = mm.template get_right_input_cooperative_tensor<bfloat,half,float>();
    auto acc = mm.template get_destination_cooperative_tensor<decltype(section(0)),decltype(a),float>();
    auto next = mm.template get_destination_cooperative_tensor<decltype(section(0)),decltype(b),float>();
    const auto clear = [](thread auto& values) {
#pragma unroll
        for (ushort i = 0; i < values.get_capacity(); ++i) values[i] = 0.f;
    };
    clear(acc);
    if constexpr (Rows == 32) clear(next);
    const uint plane = (start / 64) * (width / 32) * 64 + start % 64;
    for (uint k = first; k < last; ++k) {
#pragma unroll
        for (ushort part = 0; part < a.get_capacity(); ++part) {
            if (!a.is_valid_element(part)) continue;
            const auto index = a.get_multidimensional_index(part);
            const uint q = plane + 64 * k + uint(index[1]);
            // Packed Q8_0 puts the two four-byte halves of each chunk
            // side by side. Use MPP coordinates rather than lane numbers.
            const uint offset = q * 8 + (uint(index[0]) / 4) * 2;
            const uint byte = uint(index[0]) % 4;
            const auto d = scale[q];
            a[part] = half(groups[offset][byte]) * d;
            b[part] = half(groups[offset + 1][byte]) * d;
        }
        auto lo = section(32 * k), hi = section(32 * k + 16);
        mm.run(lo, a, acc);
        mm.run(hi, b, acc);
        if constexpr (Rows == 32) {
            auto lo_next = section(width * 16 + 32 * k);
            auto hi_next = section(width * 16 + 32 * k + 16);
            mm.run(lo_next, a, next);
            mm.run(hi_next, b, next);
        }
    }
    const auto write = [&](thread auto& values, uint first_row) {
#pragma unroll
        for (ushort i = 0; i < values.get_capacity(); ++i) {
            if (!values.is_valid_element(i)) continue;
            const auto pos = values.get_multidimensional_index(i);
            store(first_row + uint(pos[1]), uint(pos[0]), float(values[i]));
        }
    };
    write(acc, 0);
    if constexpr (Rows == 32) write(next, 16);
}

template <ushort Rows>
kernel void gguf_hyper_down_q80(device bfloat* input [[buffer(0)]],
    device uchar* packed [[buffer(1)]], device uchar* scales [[buffer(2)]],
    device float* partials [[buffer(3)]], constant uint& splits [[buffer(4)]],
    uint3 group [[threadgroup_position_in_grid]], uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint width = 8192, rank = 256;
    const uint column = group.x * 32;
    const uint steps = width / 32 / splits;
    const uint base = (group.z * splits + group.y) * Rows * rank + column;
    q80_hyper_product<Rows>(input + group.z * Rows * width, packed, scales, width, column,
        group.y * steps, (group.y + 1) * steps,
        [&](uint r, uint c, float v) { partials[base + r * rank + c] = v; });
}
using DownQ80 = void(device bfloat*, device uchar*, device uchar*, device float*, constant uint&, uint3, uint);
template [[host_name("gguf_hyper_down_q80_m8")]] kernel DownQ80 gguf_hyper_down_q80<8>;
template [[host_name("gguf_hyper_down_q80_m16")]] kernel DownQ80 gguf_hyper_down_q80<16>;
template [[host_name("gguf_hyper_down_q80_m32")]] kernel DownQ80 gguf_hyper_down_q80<32>;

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
    const uint first = group.y * Rows, column = group.x * columns;
    threadgroup bfloat gates[4 * Rows * columns];
    q80_hyper_product<Rows>(low + first * rank, packed, scales, rank, stream * hidden + column, 0, rank / 32,
        [&](uint row, uint c, float v) { gates[(stream * Rows + row) * columns + c] = bfloat(v); });
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint row = stream; row < Rows; row += 4) {
        const uint d = column + lane, offset = (first + row) * width + d;
        float sum = 0.f;
        for (uint i = 0; i < 4; ++i) {
            const float g = float(gates[(i * Rows + row) * columns + lane]);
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

// Reduce in input order, rounding to the same BF16 boundary as the
// ordinary projection before applying the four-stream SiLU activation.
kernel void gguf_hyper_q80_low(device const float* partials [[buffer(0)]],
    device bfloat* low [[buffer(1)]], constant uint2& params [[buffer(2)]],
    uint2 pos [[thread_position_in_grid]]) {
    const uint size = params.x * 256;
    const uint base = pos.y * size;
    auto src = partials + base * params.y + pos.x;
    float sum = 0.f;
    if (params.y < 4) {
        sum = src[0];
        if (params.y == 2) sum += src[size];
    } else {
        for (uint i = 0; i < params.y; i += 4) {
            sum += src[i * size];
            sum += src[(i + 1) * size];
            sum += src[(i + 2) * size];
            sum += src[(i + 3) * size];
        }
    }
    low[base + pos.x] = bfloat(splash_silu(.25f * float(bfloat(sum))));
}
