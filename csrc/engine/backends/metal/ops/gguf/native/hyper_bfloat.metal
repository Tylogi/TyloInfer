template <typename Input, uint Hidden>
kernel void hyper_norm_loaded(device const Input* input [[buffer(0)]],
    device const float* norm [[buffer(1)]], device const float* inject [[buffer(2)]],
    device bfloat* normalized [[buffer(3)]], device float* weights [[buffer(4)]],
    constant HyperConnectionParams& p [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) {
        if constexpr (Hidden == 2048) {
            for (uint col = tid; col < Hidden * kStreams; col += kRowThreads)
                normalized[ulong(row) * Hidden * kStreams + col] = 0;
        }
        return;
    }
    static_assert(Hidden % kRowThreads == 0, "a stream has a whole number of values per thread");
    constexpr uint width = kStreams * Hidden, Values = Hidden / kRowThreads;
    const auto source = input + ulong(row) * width;
    const auto output = normalized + ulong(row) * width;
    threadgroup float scratch[kSimdgroups * kStreams];
    float values[kStreams][Values];
    for (uint stream = 0; stream < kStreams; ++stream)
        for (uint i = 0; i < Values; ++i)
            values[stream][i] = float(source[stream * Hidden + tid + i * kRowThreads]);
    float squares[kStreams] = {0.f, 0.f, 0.f, 0.f};
    for (uint stream = 0; stream < kStreams; ++stream)
        for (uint i = 0; i < Values; ++i)
            squares[stream] += values[stream][i] * values[stream][i];
    reduce_streams(squares, kStreams, scratch, lane, sg);
    float inverse[kStreams];
    for (uint stream = 0; stream < kStreams; ++stream)
        inverse[stream] = rsqrt(squares[stream] / Hidden + kRmsEpsilon);
    float projection[kStreams] = {0.f, 0.f, 0.f, 0.f};
    for (uint stream = 0; stream < kStreams; ++stream) {
        float coefficients[Values];
        for (uint i = 0; i < Values; ++i)
            coefficients[i] = norm[stream * Hidden + tid + i * kRowThreads];
        for (uint i = 0; i < Values; ++i) {
            const uint column = stream * Hidden + tid + i * kRowThreads;
            const float value = values[stream][i] * inverse[stream] * coefficients[i];
            output[column] = bfloat(value);
            if (p.inject)
                for (uint j = 0; j < kStreams; ++j)
                    projection[j] += inject[ulong(j) * width + column] * value;
        }
    }
    if (!p.inject) return;
    reduce_streams(projection, kStreams, scratch, lane, sg);
    if (tid < kStreams)
        weights[row * kStreams + tid] = 2.f * splash_sigmoid(projection[tid] / kStreams);
}

template <typename Input, uint Hidden>
kernel void hyper_norm_quarters(device const Input* input [[buffer(0)]],
    device const float* norm [[buffer(1)]], device const float* inject [[buffer(2)]],
    device bfloat* normalized [[buffer(3)]], device float* weights [[buffer(4)]],
    constant HyperConnectionParams& p [[buffer(5)]], uint row [[threadgroup_position_in_grid]],
    uint thread_id [[thread_index_in_threadgroup]], uint lane [[thread_index_in_simdgroup]],
    uint sg [[simdgroup_index_in_threadgroup]]) {
    if (row >= p.rows) {
        if constexpr (Hidden == 2048) {
            for (uint col = thread_id; col < Hidden * kStreams; col += kRowThreads * kStreams)
                normalized[ulong(row) * Hidden * kStreams + col] = 0;
        }
        return;
    }
    static_assert(Hidden % kRowThreads == 0, "a stream has a whole number of values per thread");
    constexpr uint width = kStreams * Hidden, Values = Hidden / kRowThreads;
    const uint quarter = thread_id / kRowThreads, tid = thread_id % kRowThreads;
    const auto source = input + ulong(row) * width;
    const auto output = normalized + ulong(row) * width;
    threadgroup float scratch[kStreams * kSimdgroups];
    threadgroup float inverse[kStreams];
    float values[Values];
    for (uint i = 0; i < Values; ++i)
        values[i] = float(source[quarter * Hidden + tid + i * kRowThreads]);
    float squares = 0.f;
    for (uint i = 0; i < Values; ++i) squares += values[i] * values[i];
    squares = simd_sum(squares);
    if (!lane) scratch[sg] = squares;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!tid) {
        float total = 0.f;
        for (uint group = 0; group < kSimdgroups; ++group)
            total += scratch[quarter * kSimdgroups + group];
        inverse[quarter] = rsqrt(total / Hidden + kRmsEpsilon);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float projection = 0.f;
    for (uint stream = 0; stream < kStreams; ++stream) {
        const float scale = inverse[stream];
        float xs[Values], ns[Values], ws[Values];
        for (uint i = 0; i < Values; ++i) {
            const uint column = stream * Hidden + tid + i * kRowThreads;
            xs[i] = float(source[column]);
            ns[i] = norm[column];
            ws[i] = inject[ulong(quarter) * width + column];
        }
        for (uint i = 0; i < Values; ++i) {
            const uint column = stream * Hidden + tid + i * kRowThreads;
            const float value = xs[i] * scale * ns[i];
            if (stream == quarter) output[column] = bfloat(value);
            projection += ws[i] * value;
        }
    }
    projection = simd_sum(projection);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (!lane) scratch[sg] = projection;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid) return;
    float total = 0.f;
    for (uint group = 0; group < kSimdgroups; ++group)
        total += scratch[quarter * kSimdgroups + group];
    weights[row * kStreams + quarter] = 2.f * splash_sigmoid(total / kStreams);
}

template <typename Input>
using HyperNormKernel = void(device const Input*, device const float*, device const float*, device bfloat*,
    device float*, constant HyperConnectionParams&, uint, uint, uint, uint);

template [[host_name("hyper_connection_norm_bfloat_loaded")]]
    kernel HyperNormKernel<bfloat> hyper_norm_loaded<bfloat, kNormHidden>;
template [[host_name("hyper_connection_norm_bfloat_quarters")]]
    kernel HyperNormKernel<bfloat> hyper_norm_quarters<bfloat, kNormHidden>;
template [[host_name("hyper_connection_norm_bfloat_2048_loaded")]]
    kernel HyperNormKernel<bfloat> hyper_norm_loaded<bfloat, 2048>;
template [[host_name("hyper_connection_norm_bfloat_2048_quarters")]]
    kernel HyperNormKernel<bfloat> hyper_norm_quarters<bfloat, 2048>;
template [[host_name("hyper_connection_norm_float_2048_loaded")]]
    kernel HyperNormKernel<float> hyper_norm_loaded<float, 2048>;
template [[host_name("hyper_connection_norm_float_2048_quarters")]]
    kernel HyperNormKernel<float> hyper_norm_quarters<float, 2048>;
