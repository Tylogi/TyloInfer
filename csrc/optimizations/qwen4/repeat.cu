#include "dependent.cuh"
#include "plugins/cuda/qwen4/repeat.h"

#include <cuda_fp16.h>
#include <algorithm>

namespace tyloi::optimizations::qwen4 {
namespace {

__device__ __forceinline__ __half to_half(__half value) { return value; }
__device__ __forceinline__ __half to_half(float value) { return __float2half_rn(value); }

template <class T>
__global__ void repeat_hidden(const T* input, __half* output, std::int64_t count, std::int64_t width,
                              std::int64_t streams) {
    cuda::dependent_release();
    cuda::dependent_wait();
    for (std::int64_t i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x; i < count;
         i += std::int64_t(gridDim.x) * blockDim.x) {
        const __half value = to_half(input[i]);
        const auto base = (i / width) * width * streams + i % width;
        for (std::int64_t s = 0; s < streams; ++s)
            output[base + s * width] = value;
    }
}

} // namespace

bool probe_cuda() {
    cudaFuncAttributes attributes{};
    const auto result = cudaFuncGetAttributes(&attributes, repeat_hidden<__half>);
    if (result != cudaSuccess) {
        cudaGetLastError();
        return false;
    }
    return attributes.maxThreadsPerBlock >= 256;
}

void repeat_hidden_cuda(const void* input, void* output, std::int64_t count, std::int64_t width, std::int64_t streams,
                        bool half_input, cudaStream_t stream) {
    if (!count)
        return;
    const auto blocks = int(std::min<std::int64_t>((count - 1) / 256 + 1, 65535));
    if (half_input)
        launch_dependent(repeat_hidden<__half>, blocks, 256, 0, stream, static_cast<const __half*>(input),
                         static_cast<__half*>(output), count, width, streams);
    else
        launch_dependent(repeat_hidden<float>, blocks, 256, 0, stream, static_cast<const float*>(input),
                         static_cast<__half*>(output), count, width, streams);
}

} // namespace tyloi::optimizations::qwen4
