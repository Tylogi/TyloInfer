#include "dependent.cuh"
#include "plugins/cuda/qwen4/residual.h"
#include "engine/backends/cuda/kernels/kernel_dispatch_trace.h"
#include <cuda_fp16.h>

namespace tyloi::optimizations::qwen4 {
namespace {
// Qwen4 TQ's native BF16 residual projections consume an F32 normalization.
// Replicas partition stores, while each retains the original 256-thread sum
// and its exact addition tree. The first warp replaces eight block barriers.
template <class Branch, bool Post>
__global__ void native_input(const float* residual, const Branch* branch, const float* prior, const float* weight,
                             float* updated, float* normalized, float eps) {
    cuda::dependent_release();
    constexpr int Hidden = 2048, Threads = 256;
    const int sid = blockIdx.y, base = sid * Hidden, tid = threadIdx.x;
    const int column = int(blockIdx.x) * Threads + tid;
    const float norm_weight = weight[base + column];
    cuda::dependent_wait();
    const auto value_at = [&](int column) {
        if constexpr (Post)
            return __fadd_rn(residual[base + column], __fmul_rn(float(branch[column]), prior[sid]));
        else
            return residual[base + column];
    };
    float sum = 0;
    for (int column = tid; column < Hidden; column += Threads) {
        const float value = value_at(column);
        sum = __fadd_rn(sum, __fmul_rn(value, value));
    }
    __shared__ float partial[Threads];
    partial[tid] = sum;
    __syncthreads();
    if (tid < 32) {
        float columns[8];
#pragma unroll
        for (int i = 0; i < 8; ++i)
            columns[i] = partial[tid + 32 * i];
#pragma unroll
        for (int stride = 4; stride; stride >>= 1)
#pragma unroll
            for (int i = 0; i < stride; ++i)
                columns[i] = __fadd_rn(columns[i], columns[i + stride]);
        float value = columns[0];
#pragma unroll
        for (int stride = 16; stride; stride >>= 1)
            value = __fadd_rn(value, __shfl_down_sync(0xffffffffu, value, stride));
        if (!tid)
            partial[0] = value;
    }
    __syncthreads();
    const float inverse = __fdiv_rn(1.f, __fsqrt_rn(__fadd_rn(__fdiv_rn(partial[0], float(Hidden)), eps)));
    const float value = value_at(column);
    if constexpr (Post)
        updated[base + column] = value;
    normalized[base + column] = __fmul_rn(__fmul_rn(value, inverse), __fadd_rn(norm_weight, 1.f));
}
} // namespace

bool tq_residual_input_cuda(const float* residual, const void* branch, bool half_branch, const float* prior,
                            const float* norm, int tokens, int hidden, int streams, float eps, float* updated,
                            float* normalized, cudaStream_t stream) {
    if (tokens != 1 || hidden != 2048 || streams != 4 || !residual || !norm || !normalized ||
        bool(branch) != bool(prior) || normalized == residual ||
        (branch && (!updated || updated == residual || updated == normalized)))
        return false;
    const auto launch = [&]<class Branch, bool Post>() {
        const auto function = native_input<Branch, Post>;
        launch_dependent(function, dim3(8, 4), 256, 0, stream, residual, static_cast<const Branch*>(branch), prior,
                         norm, updated, normalized, eps);
        if (tyloi::cuda::dispatch_trace::enabled())
            tyloi::cuda::dispatch_trace::record(stream, "qwen4_package_tq_native_norm",
                                                reinterpret_cast<const void*>(function),
                                                "M=1 hidden=2048 streams=4 replicas=8");
    };
    if (!branch)
        launch.template operator()<float, false>();
    else if (half_branch)
        launch.template operator()<__half, true>();
    else
        launch.template operator()<float, true>();
    return true;
}
} // namespace tyloi::optimizations::qwen4
