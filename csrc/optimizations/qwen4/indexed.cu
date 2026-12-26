#include "plugins/cuda/qwen4/indexed.h"
#include "plugins/cuda/trellis.h"
#include "engine/backends/cuda/kernels/kernel_dispatch_trace.h"
#include <cuda_fp16.h>
#include <cstdint>
#include <algorithm>
#include <map>
namespace tyloi::optimizations::qwen4 {
static_assert(sizeof(TrellisIndexedWideProjectionJob) == 200 && alignof(TrellisIndexedWideProjectionJob) == 8);
static_assert(offsetof(TrellisIndexedWideProjectionJob, input_offsets) == 64 &&
              offsetof(TrellisIndexedWideProjectionJob, output_offsets) == 128 &&
              offsetof(TrellisIndexedWideProjectionJob, count) == 192);
namespace {
template <class ReadPtx> constexpr bool supports_indexed_down(int major, ReadPtx read_ptx) {
    return major >= 8 && read_ptx() >= 80;
}
static_assert([] {
    bool queried = false;
    return !supports_indexed_down(7,
                                  [&] {
                                      queried = true;
                                      return 80;
                                  }) &&
           !queried && !supports_indexed_down(9, [] { return 75; }) && supports_indexed_down(8, [] { return 80; });
}());

// Full column-scaled K512 matrices and aligned FP16 offsets are checked
// before launch. Gaussian rounding and all 32 MMA K16 steps match Core.
__device__ __forceinline__ uint32_t fast_mma_pair(TrellisProjectionView m, uint64_t d, int col, float scale) {
    const int bits = int((d >> 32) & 7) + 1, pos = (254 - (col & 255)) * bits, first = pos >> 5;
    const auto* p = m.words + uint32_t(d) + (col >> 8) * (8 * bits);
    const uint32_t lo = __ldg(p + first), hi = __ldg(p + (first + 1 < 8 * bits ? first + 1 : 0));
    const auto window = __funnelshift_r(lo, hi, pos & 31);
    const auto a = __dp4a(((window >> bits) & 65535) * 0x83dcd12du, 0x01010101u, 0x6400u);
    const auto b = __dp4a((window & 65535) * 0x83dcd12du, 0x01010101u, 0x6400u);
    const half2 gaussian = __hfma2(__halves2half2(__ushort_as_half(uint16_t(a)), __ushort_as_half(uint16_t(b))),
                                   __half2half2(__ushort_as_half(0x1eee)), __half2half2(__ushort_as_half(0xc931)));
    const uint32_t cs = __ldg(reinterpret_cast<const uint32_t*>(static_cast<const half*>(m.scales) + col));
    const float s0 = __fmul_rn(scale, __half2float(__ushort_as_half(uint16_t(cs)))),
                s1 = __fmul_rn(scale, __half2float(__ushort_as_half(uint16_t(cs >> 16))));
    const float2 z = __half22float2(gaussian);
    return uint32_t(__half_as_ushort(__float2half_rn(__fmul_rn(z.x, s0)))) |
           uint32_t(__half_as_ushort(__float2half_rn(__fmul_rn(z.y, s1)))) << 16;
}
__device__ __forceinline__ uint32_t fast_mma_input(const uint16_t* p, int col, int width) {
    return __ldg(reinterpret_cast<const uint32_t*>(p + col));
}
template <bool Columns, class Job>
__device__ __forceinline__ void fast_grouped_loop(TrellisProjectionView m, const Job* job, const uint16_t* x, int tile,
                                                  int lane, int row0, int row1, int part, uint64_t d0, uint64_t d1,
                                                  float (&dot)[4], int first_k, int last_k) {
    const int count = min(tile, job->count);
    const float anchor0 = __half2float(__ushort_as_half(uint16_t(d0 >> 40)));
    const float anchor1 = __half2float(__ushort_as_half(uint16_t(d1 >> 40)));
    const int span = Columns ? m.input_columns : (1 << m.gslog);
    const size_t groups = Columns ? 0 : (size_t(m.stored_columns) + span - 1) / span;
    for (int64_t group = int64_t(first_k / span) * span; group < last_k; group += span) {
        const int64_t last = min(int64_t(last_k), group + span);
        float scale0 = anchor0, scale1 = anchor1;
        if constexpr (!Columns) {
            const auto load = [&](int row, float anchor) {
                if (row >= m.rows)
                    return 0.f;
                const size_t index = size_t(row) * groups + (group >> m.gslog);
                const uint8_t code = __ldg(static_cast<const uint8_t*>(m.scales) + (index >> 1));
                return __fmul_rn(anchor, __half2float(__ldg(static_cast<const half*>(m.relative) +
                                                            ((code >> ((index & 1) * 4)) & 15))));
            };
            scale0 = load(row0, anchor0);
            scale1 = load(row1, anchor1);
        }
        float groupdot[4]{};
        float (&acc)[4] = Columns ? dot : groupdot;
        for (int64_t at = max(int64_t(first_k), group); at < last; at += 16) {
            const int base = int(at);
            uint32_t a[4] = {fast_mma_pair(m, d0, base + part, scale0), fast_mma_pair(m, d1, base + part, scale1),
                             fast_mma_pair(m, d0, base + part + 8, scale0),
                             fast_mma_pair(m, d1, base + part + 8, scale1)};
            uint32_t b[2]{};
            const int token = lane >> 2;
            if (token < count) {
                const auto* input = x + job->input_offsets[token];
                b[0] = fast_mma_input(input, base + part, m.input_columns);
                b[1] = fast_mma_input(input, base + part + 8, m.input_columns);
            }
#if __CUDA_ARCH__ >= 800
            asm volatile("mma.sync.aligned.m16n8k16.row.col.f32.f16.f16.f32 "
                         "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                         : "+f"(acc[0]), "+f"(acc[1]), "+f"(acc[2]), "+f"(acc[3])
                         : "r"(a[0]), "r"(a[1]), "r"(a[2]), "r"(a[3]), "r"(b[0]), "r"(b[1]));
#endif
        }
        if constexpr (!Columns) {
            dot[0] = __fmaf_rn(scale0, groupdot[0], dot[0]);
            dot[1] = __fmaf_rn(scale0, groupdot[1], dot[1]);
            dot[2] = __fmaf_rn(scale1, groupdot[2], dot[2]);
            dot[3] = __fmaf_rn(scale1, groupdot[3], dot[3]);
        }
    }
}
template <int Warps>
__global__ __launch_bounds__(Warps * 32) void candidate_down(const TrellisIndexedWideProjectionJob* jobs,
                                                             const uint16_t* x, uint16_t* output, int tile) {
    const auto* job = jobs + blockIdx.y;
    if (!job->count)
        return;
    auto m = job->weight;
    m.rows = 2048;
    m.stored_columns = m.input_columns = 512;
    m.column_offset = 0;
    m.columns = 1;
    const int lane = threadIdx.x & 31, warp = threadIdx.x / 32;
    const int first = blockIdx.x * (Warps * 16) + warp * 16, row0 = first + (lane >> 2), row1 = row0 + 8,
              part = (lane & 3) * 2;
    const uint64_t d0 = __ldg(m.descriptors + row0), d1 = __ldg(m.descriptors + row1);
    float dot[4]{};
    fast_grouped_loop<true>(m, job, x, tile, lane, row0, row1, part, d0, d1, dot, 0, 512);
#pragma unroll
    for (int j = 0; j < 4; ++j) {
        int row = j < 2 ? row0 : row1, token = part + (j & 1);
        if (token < min(tile, job->count)) {
            float v = dot[j];
            if (m.bias)
                v += __ldg(m.bias + row);
            output[job->output_offsets[token] + row] = __half_as_ushort(__float2half_rn(v));
        }
    }
}
} // namespace
bool tq_indexed_down_cuda(const void* host_jobs, const void* device_jobs, std::uint32_t job_size, const void* input,
                          void* output, int count, int rows, cudaStream_t stream) {
    if (!host_jobs || !device_jobs || !input || !output || input == output ||
        job_size != sizeof(TrellisIndexedWideProjectionJob) || count < 1 || rows != 2048 ||
        (reinterpret_cast<std::uintptr_t>(input) & 3))
        return false;
    // A pre-SM80 PTX image lacks the MMA instruction even on newer devices.
    static thread_local std::map<int, bool> devices;
    int device = 0;
    if (cudaGetDevice(&device) != cudaSuccess)
        return false;
    auto cached = devices.find(device);
    if (cached == devices.end()) {
        int major = 0;
        if (cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
        const bool supported = supports_indexed_down(major, [] {
            cudaFuncAttributes image{};
            if (cudaFuncGetAttributes(&image, candidate_down<1>) != cudaSuccess) {
                (void)cudaGetLastError();
                return 0;
            }
            return image.ptxVersion;
        });
        cached = devices.emplace(device, supported).first;
    }
    if (!cached->second)
        return false;
    const auto* jobs = static_cast<const TrellisIndexedWideProjectionJob*>(host_jobs);
    for (int i = 0; i < count; ++i) {
        const auto& j = jobs[i];
        const auto& m = j.weight;
        if (j.count < 0 || j.count > 8 || (j.count > 0 && j.count < 5))
            return false;
        if (!j.count)
            continue;
        if (!m.words || !m.descriptors || !m.scales || !m.columns || m.column_offset || m.rows != 2048 ||
            m.stored_columns != 512 || m.input_columns != 512 || (reinterpret_cast<std::uintptr_t>(m.scales) & 3))
            return false;
        for (int t = 0; t < j.count; ++t)
            if (j.input_offsets[t] < 0 || (j.input_offsets[t] & 1) || j.output_offsets[t] < 0)
                return false;
    }
    for (std::int64_t first = 0; first < count; first += 65535) {
        const int size = int(std::min<std::int64_t>(65535, count - first));
        candidate_down<1><<<dim3(128, size), 32, 0, stream>>>(
            static_cast<const TrellisIndexedWideProjectionJob*>(device_jobs) + first,
            static_cast<const std::uint16_t*>(input), static_cast<std::uint16_t*>(output), 8);
    }
    if (cuda::dispatch_trace::enabled())
        cuda::dispatch_trace::record(stream, "qwen4_tq_indexed_down", reinterpret_cast<const void*>(candidate_down<1>),
                                     "K=512 N=2048 tile=5..8 jobs=" + std::to_string(count) + " ordered_mma=1");
    return true;
}
} // namespace tyloi::optimizations::qwen4
