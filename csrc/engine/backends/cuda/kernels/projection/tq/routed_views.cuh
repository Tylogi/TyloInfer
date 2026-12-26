#pragma once

template <class Id>
__global__ void tq_prepare_resident_indexed_kernel(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                                   const TrellisProjectionView* down, const Id* ids,
                                                   TrellisIndexedProjectionJob* gate_up,
                                                   TrellisIndexedProjectionJob* output_jobs, int slots, int routes,
                                                   int experts, int input, int hidden, int output, int tile,
                                                   const std::uint8_t* ready, const std::uint64_t* admission_ready) {
    const auto slot = int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (slot >= slots)
        return;
    TrellisIndexedProjectionJob g{}, d{};
    const auto expert = ids[slot];
    if (expert >= 0 && expert < experts && (!ready || ready[expert])) {
        int preceding = 0;
        for (int64_t i = 0; i < slot; ++i)
            preceding += ids[i] == expert;
        if (preceding % tile == 0) {
            tyloi::cuda::detail::wait_system_ready_at(admission_ready, expert);
            g.weight = gate[expert];
            g.second = up[expert];
            d.weight = down[expert];
            for (int64_t i = slot; i < slots && g.count < tile; ++i)
                if (ids[i] == expert) {
                    const auto at = g.count++;
                    g.input_offsets[at] = (i / routes) * input;
                    g.output_offsets[at] = i * hidden;
                    d.input_offsets[at] = i * hidden;
                    d.output_offsets[at] = i * output;
                }
            d.count = g.count;
        }
    }
    gate_up[slot] = g;
    output_jobs[slot] = d;
}

extern "C" int mfq_tq_prepare_resident_indexed_native(
    const TrellisProjectionView* gate, const TrellisProjectionView* up, const TrellisProjectionView* down,
    const void* ids, int id_bytes, TrellisIndexedProjectionJob* gate_up, TrellisIndexedProjectionJob* output_jobs,
    int slots, int routes, int experts, int input, int hidden, int output, int tile, cudaStream_t stream,
    const std::uint8_t* ready, const std::uint64_t* admission_ready) {
    if (!gate || !up || !down || !ids || !gate_up || !output_jobs || gate_up == output_jobs || slots < 1 ||
        routes < 1 || slots % routes || experts < 1 || input < 1 || hidden < 1 || output < 1 || tile < 1 || tile > 4)
        return -1;
    const auto launch = [&]<class Id>() {
        tq_prepare_resident_indexed_kernel<Id><<<(uint64_t(slots) + 127) / 128, 128, 0, stream>>>(
            gate, up, down, static_cast<const Id*>(ids), gate_up, output_jobs, slots, routes, experts, input, hidden,
            output, tile, ready, admission_ready);
    };
    if (id_bytes == sizeof(std::int32_t))
        launch.template operator()<std::int32_t>();
    else if (id_bytes == sizeof(std::int64_t))
        launch.template operator()<std::int64_t>();
    else
        return -1;
    return int(cudaGetLastError());
}

extern "C" int mfq_tq_prepare_resident_indexed(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                               const TrellisProjectionView* down, const int64_t* ids,
                                               TrellisIndexedProjectionJob* gate_up,
                                               TrellisIndexedProjectionJob* output_jobs, int slots, int routes,
                                               int experts, int input, int hidden, int output, int tile,
                                               cudaStream_t stream, const std::uint8_t* ready,
                                               const std::uint64_t* admission_ready) {
    return mfq_tq_prepare_resident_indexed_native(gate, up, down, ids, sizeof(*ids), gate_up, output_jobs, slots,
                                                  routes, experts, input, hidden, output, tile, stream, ready,
                                                  admission_ready);
}

template <class Id>
__global__ void tq_snapshot_resident_slots(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                           const TrellisProjectionView* down, const uint8_t* ready, const Id* ids,
                                           TrellisProjectionView* selected, int routes, int experts,
                                           const std::uint64_t* admission_ready) {
    for (int slot = threadIdx.x; slot < routes; slot += blockDim.x) {
        const auto expert = ids[slot];
        TrellisProjectionView g{}, u{}, d{};
        if (expert >= 0 && expert < experts && ready[expert]) {
            tyloi::cuda::detail::wait_system_ready_at(admission_ready, expert);
            g = gate[expert];
            u = up[expert];
            d = down[expert];
        }
        selected[slot] = g;
        selected[routes + slot] = u;
        selected[2 * routes + slot] = d;
    }
}

extern "C" int mfq_tq_snapshot_resident_slots_native(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                                     const TrellisProjectionView* down, const uint8_t* ready,
                                                     const void* ids, int id_bytes, TrellisProjectionView* slots,
                                                     int routes, int experts, cudaStream_t stream,
                                                     const std::uint64_t* admission_ready) {
    if (!gate || !up || !down || !ready || !ids || !slots || routes < 1 || routes > 65535 || experts < 1)
        return -1;
    const auto launch = [&]<class Id>() {
        tq_snapshot_resident_slots<Id><<<1, 128, 0, stream>>>(gate, up, down, ready, static_cast<const Id*>(ids), slots,
                                                              routes, experts, admission_ready);
    };
    if (id_bytes == sizeof(std::int32_t))
        launch.template operator()<std::int32_t>();
    else if (id_bytes == sizeof(std::int64_t))
        launch.template operator()<std::int64_t>();
    else
        return -1;
    return int(cudaGetLastError());
}

extern "C" int mfq_tq_snapshot_resident_slots(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                              const TrellisProjectionView* down, const uint8_t* ready,
                                              const int64_t* ids, TrellisProjectionView* slots, int routes, int experts,
                                              cudaStream_t stream, const std::uint64_t* admission_ready) {
    return mfq_tq_snapshot_resident_slots_native(gate, up, down, ready, ids, sizeof(*ids), slots, routes, experts,
                                                 stream, admission_ready);
}

template <int DT, bool SlotViews = false>
__global__ __launch_bounds__(256) void tq_routed_gu_kernel(const TrellisProjectionView* gate,
                                                           const TrellisProjectionView* up, const int64_t* ids,
                                                           const Scalar<DT>* x, Scalar<DT>* hidden, float limit,
                                                           int stride) {
    const int warp = threadIdx.x / 32, role = warp & 1, slot = warp / 2;
    const auto expert = SlotViews ? int64_t(blockIdx.y) : ids[blockIdx.y];
    const auto m = role ? up[expert] : gate[expert];
    if constexpr (SlotViews)
        if (!gate[expert].words)
            return;
    const int row = blockIdx.x * 4 + slot;
    float value = row < m.rows ? matrix_dot<DT, 1, false>(m, row, x) : 0.f;
#pragma unroll
    for (int step = 16; step; step /= 2)
        value += __shfl_down_sync(0xffffffff, value, step);
    __shared__ float joined[4][2];
    if ((threadIdx.x & 31) == 0) {
        if (row < m.rows && m.bias)
            value += __ldg(m.bias + row);
        joined[slot][role] = scalar_float<DT>(scalar_round<DT>(value));
    }
    __syncthreads();
    if (!role && row < m.rows && (threadIdx.x & 31) == 0) {
        float g = joined[slot][0], u = joined[slot][1];
        if (limit > 0) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(u, limit));
        }
        hidden[std::size_t(blockIdx.y) * stride + row] = scalar_round<DT>(u * (g / (1.f + expf(-g))));
    }
}

template <int DT, bool SlotViews = false>
__global__ __launch_bounds__(128) void tq_routed_down_kernel(const TrellisProjectionView* weights, const int64_t* ids,
                                                             const Scalar<DT>* hidden, Scalar<DT>* output, int xs,
                                                             int ys) {
    const auto expert = SlotViews ? int64_t(blockIdx.y) : ids[blockIdx.y];
    const auto m = weights[expert];
    if constexpr (SlotViews)
        if (!m.words)
            return;
    const int row = blockIdx.x * 4 + threadIdx.x / 32;
    if (row >= m.rows)
        return;
    float value = matrix_dot<DT, 1, true>(m, row, hidden + std::size_t(blockIdx.y) * xs);
#pragma unroll
    for (int step = 16; step; step /= 2)
        value += __shfl_down_sync(0xffffffff, value, step);
    if ((threadIdx.x & 31) == 0) {
        if (m.bias)
            value += __ldg(m.bias + row);
        output[std::size_t(blockIdx.y) * ys + row] = scalar_round<DT>(value);
    }
}

extern "C" int mfq_tq_routed_swiglu(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                    const int64_t* ids, const void* x, void* hidden, int routes, int rows, int dtype,
                                    float limit, cudaStream_t stream) {
    if (!gate || !up || !ids || !x || !hidden || x == hidden || routes < 1 || routes > 65535 || rows < 1 ||
        !std::isfinite(limit) || limit < 0)
        return -1;
#define ROUTED_GU(D)                                                                                                   \
    tq_routed_gu_kernel<D><<<dim3((uint64_t(rows) + 3) / 4, routes), 256, 0, stream>>>(                                \
        gate, up, ids, static_cast<const Scalar<D>*>(x), static_cast<Scalar<D>*>(hidden), limit, rows)
    if (dtype == 0) {
        ROUTED_GU(0);
    } else if (dtype == 1) {
        ROUTED_GU(1);
    } else if (dtype == 2) {
        ROUTED_GU(2);
    } else
        return -1;
#undef ROUTED_GU
    return int(cudaGetLastError());
}

extern "C" int mfq_tq_routed_down(const TrellisProjectionView* down, const int64_t* ids, const void* hidden,
                                  void* output, int routes, int rows, int width, int dtype, cudaStream_t stream) {
    if (!down || !ids || !hidden || !output || hidden == output || routes < 1 || routes > 65535 || rows < 1 ||
        width < 1)
        return -1;
#define ROUTED_DOWN(D)                                                                                                 \
    tq_routed_down_kernel<D><<<dim3((uint64_t(rows) + 3) / 4, routes), 128, 0, stream>>>(                              \
        down, ids, static_cast<const Scalar<D>*>(hidden), static_cast<Scalar<D>*>(output), width, rows)
    if (dtype == 0) {
        ROUTED_DOWN(0);
    } else if (dtype == 1) {
        ROUTED_DOWN(1);
    } else if (dtype == 2) {
        ROUTED_DOWN(2);
    } else
        return -1;
#undef ROUTED_DOWN
    return int(cudaGetLastError());
}

extern "C" int mfq_tq_resident_slot_swiglu(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                           const void* x, void* hidden, int routes, int rows, int dtype, float limit,
                                           cudaStream_t stream) {
    if (!gate || !up || !x || !hidden || x == hidden || routes < 1 || routes > 65535 || rows < 1 ||
        !std::isfinite(limit) || limit < 0)
        return -1;
#define RESIDENT_SLOT_GU(D)                                                                                            \
    tq_routed_gu_kernel<D, true><<<dim3((uint64_t(rows) + 3) / 4, routes), 256, 0, stream>>>(                          \
        gate, up, nullptr, static_cast<const Scalar<D>*>(x), static_cast<Scalar<D>*>(hidden), limit, rows)
    if (dtype == 0) {
        RESIDENT_SLOT_GU(0);
    } else if (dtype == 1) {
        RESIDENT_SLOT_GU(1);
    } else if (dtype == 2) {
        RESIDENT_SLOT_GU(2);
    } else
        return -1;
#undef RESIDENT_SLOT_GU
    return int(cudaGetLastError());
}

extern "C" int mfq_tq_resident_slot_down(const TrellisProjectionView* down, const void* hidden, void* output,
                                         int routes, int rows, int width, int dtype, cudaStream_t stream) {
    if (!down || !hidden || !output || hidden == output || routes < 1 || routes > 65535 || rows < 1 || width < 1)
        return -1;
#define RESIDENT_SLOT_DOWN(D)                                                                                          \
    tq_routed_down_kernel<D, true><<<dim3((uint64_t(rows) + 3) / 4, routes), 128, 0, stream>>>(                        \
        down, nullptr, static_cast<const Scalar<D>*>(hidden), static_cast<Scalar<D>*>(output), width, rows)
    if (dtype == 0) {
        RESIDENT_SLOT_DOWN(0);
    } else if (dtype == 1) {
        RESIDENT_SLOT_DOWN(1);
    } else if (dtype == 2) {
        RESIDENT_SLOT_DOWN(2);
    } else
        return -1;
#undef RESIDENT_SLOT_DOWN
    return int(cudaGetLastError());
}

// Only fixed pinned image tables use this path. Dynamic admission keeps its
// snapshot/publication fence and speculative windows keep indexed plans.
__device__ __forceinline__ bool tq_fixed_view_present(TrellisProjectionView m) {
    return m.words && m.descriptors && m.scales && m.relative && m.rows > 0 && m.input_columns > 0;
}
template <class Id>
__device__ __forceinline__ bool tq_fixed_route(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                               const TrellisProjectionView* down, const Id* ids, int experts,
                                               int64_t& expert) {
    expert = ids[blockIdx.y];
    return expert >= 0 && expert < experts && tq_fixed_view_present(gate[expert]) &&
           tq_fixed_view_present(up[expert]) && tq_fixed_view_present(down[expert]);
}

template <class Id>
__global__ __launch_bounds__(128) void tq_fixed_resident_gu(const TrellisProjectionView* gate,
                                                            const TrellisProjectionView* up,
                                                            const TrellisProjectionView* down, const Id* ids,
                                                            const uint16_t* input, uint16_t* output, int rows,
                                                            int experts, float limit) {
    const int warp = threadIdx.x / 32, role = warp & 1, slot = warp / 2, row = blockIdx.x * 2 + slot,
              lane = threadIdx.x & 31;
    int64_t expert = 0;
    if (!tq_fixed_route(gate, up, down, ids, experts, expert)) {
        if (!role && !lane && row < rows)
            output[size_t(blockIdx.y) * rows + row] = 0;
        return;
    }
    const auto m = role ? up[expert] : gate[expert];
    float value[1]{};
    if (row < m.rows && row < rows) {
        if (m.columns)
            multi_dispatch<1, true>(m, row, input, 0, 1, 0, value);
        else
            multi_dispatch<1, false>(m, row, input, 0, 1, 0, value);
    }
#pragma unroll
    for (int step = 16; step; step /= 2)
        value[0] += __shfl_down_sync(0xffffffff, value[0], step);
    __shared__ float joined[2][2];
    if (!lane) {
        if (row < m.rows && m.bias)
            value[0] += __ldg(m.bias + row);
        joined[slot][role] = __half2float(__float2half_rn(value[0]));
    }
    __syncthreads();
    if (!role && !lane && row < rows) {
        float g = joined[slot][0], u = joined[slot][1];
        if (limit > 0) {
            g = fminf(g, limit);
            u = fmaxf(-limit, fminf(u, limit));
        }
        output[size_t(blockIdx.y) * rows + row] = __half_as_ushort(__float2half_rn(u * (g / (1.f + expf(-g)))));
    }
}

template <class Id>
__global__ __launch_bounds__(128) void tq_fixed_resident_down(const TrellisProjectionView* gate,
                                                              const TrellisProjectionView* up,
                                                              const TrellisProjectionView* down, const Id* ids,
                                                              const uint16_t* hidden, uint16_t* output, int rows,
                                                              int width, int experts) {
    const int row = blockIdx.x * 4 + threadIdx.x / 32, lane = threadIdx.x & 31;
    if (row >= rows)
        return;
    int64_t expert = 0;
    if (!tq_fixed_route(gate, up, down, ids, experts, expert)) {
        if (!lane)
            output[size_t(blockIdx.y) * rows + row] = 0;
        return;
    }
    const auto m = down[expert];
    float value = row < m.rows ? matrix_dot<0, 1, true>(m, row, hidden + size_t(blockIdx.y) * width) : 0.f;
#pragma unroll
    for (int step = 16; step; step /= 2)
        value += __shfl_down_sync(0xffffffff, value, step);
    if (!lane) {
        if (row < m.rows && m.bias)
            value += __ldg(m.bias + row);
        output[size_t(blockIdx.y) * rows + row] = __half_as_ushort(__float2half_rn(value));
    }
}

extern "C" int mfq_tq_fixed_resident_swiglu_f16(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                                const TrellisProjectionView* down, const void* ids, int id_bytes,
                                                const void* input, void* hidden, int routes, int rows, int experts,
                                                float limit, cudaStream_t stream) {
    if (!gate || !up || !down || !ids || !input || !hidden || input == hidden || routes < 1 || routes > 65535 ||
        rows < 1 || experts < 1 || !std::isfinite(limit) || limit < 0)
        return -1;
#define FIXED_GU(Id)                                                                                                   \
    tq_fixed_resident_gu<Id><<<dim3((uint64_t(rows) + 1) / 2, routes), 128, 0, stream>>>(                              \
        gate, up, down, static_cast<const Id*>(ids), static_cast<const uint16_t*>(input),                              \
        static_cast<uint16_t*>(hidden), rows, experts, limit)
    if (id_bytes == 4) {
        FIXED_GU(int32_t);
    } else if (id_bytes == 8) {
        FIXED_GU(int64_t);
    } else
        return -1;
#undef FIXED_GU
    return int(cudaGetLastError());
}
extern "C" int mfq_tq_fixed_resident_down_f16(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                              const TrellisProjectionView* down, const void* ids, int id_bytes,
                                              const void* hidden, void* output, int routes, int rows, int width,
                                              int experts, cudaStream_t stream) {
    if (!gate || !up || !down || !ids || !hidden || !output || hidden == output || routes < 1 || routes > 65535 ||
        rows < 1 || width < 1 || experts < 1)
        return -1;
#define FIXED_DOWN(Id)                                                                                                 \
    tq_fixed_resident_down<Id><<<dim3((uint64_t(rows) + 3) / 4, routes), 128, 0, stream>>>(                            \
        gate, up, down, static_cast<const Id*>(ids), static_cast<const uint16_t*>(hidden),                             \
        static_cast<uint16_t*>(output), rows, width, experts)
    if (id_bytes == 4) {
        FIXED_DOWN(int32_t);
    } else if (id_bytes == 8) {
        FIXED_DOWN(int64_t);
    } else
        return -1;
#undef FIXED_DOWN
    return int(cudaGetLastError());
}

// Eight routes share one CTA per output column. Keep each pair's FP16
// rounding and the reduction operator's ordered FP32 multiply/add sequence.
template <class Id>
__global__ __launch_bounds__(256) void tq_fixed_resident_down_reduce(const TrellisProjectionView* gate,
                                                                     const TrellisProjectionView* up,
                                                                     const TrellisProjectionView* down, const Id* ids,
                                                                     const uint16_t* hidden, const float* weights,
                                                                     uint16_t* output, int width, int experts) {
    const int row = blockIdx.x, route = threadIdx.x / 32, lane = threadIdx.x & 31;
    const int64_t expert = ids[route];
    const bool valid = expert >= 0 && expert < experts && tq_fixed_view_present(gate[expert]) &&
                       tq_fixed_view_present(up[expert]) && tq_fixed_view_present(down[expert]);
    float value = 0.f;
    if (valid) {
        const auto m = down[expert];
        if (row < m.rows)
            value = matrix_dot<0, 1, true>(m, row, hidden + size_t(route) * width);
    }
#pragma unroll
    for (int step = 16; step; step /= 2)
        value += __shfl_down_sync(0xffffffff, value, step);
    __shared__ float pairs[8];
    if (!lane) {
        if (valid && row < down[expert].rows && down[expert].bias)
            value += __ldg(down[expert].bias + row);
        pairs[route] = __half2float(__float2half_rn(value));
    }
    __syncthreads();
    if (!threadIdx.x) {
        float sum = 0.f;
#pragma unroll
        for (int r = 0; r < 8; ++r)
            sum = __fadd_rn(sum, __fmul_rn(__ldg(weights + r), pairs[r]));
        output[row] = __half_as_ushort(__float2half_rn(sum));
    }
}
extern "C" int mfq_tq_fixed_resident_down_reduce_f16(const TrellisProjectionView* gate, const TrellisProjectionView* up,
                                                     const TrellisProjectionView* down, const void* ids, int id_bytes,
                                                     const void* hidden, const float* weights, void* output, int rows,
                                                     int width, int experts, cudaStream_t stream) {
    if (!gate || !up || !down || !ids || !hidden || !weights || !output || hidden == output || rows < 1 || width < 1 ||
        experts < 1)
        return -1;
#define FIXED_REDUCE(Id)                                                                                               \
    tq_fixed_resident_down_reduce<Id><<<unsigned(rows), 256, 0, stream>>>(                                             \
        gate, up, down, static_cast<const Id*>(ids), static_cast<const uint16_t*>(hidden), weights,                    \
        static_cast<uint16_t*>(output), width, experts)
    if (id_bytes == 4) {
        FIXED_REDUCE(int32_t);
    } else if (id_bytes == 8) {
        FIXED_REDUCE(int64_t);
    } else
        return -1;
#undef FIXED_REDUCE
    return int(cudaGetLastError());
}
