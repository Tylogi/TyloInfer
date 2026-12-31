#pragma once
#include "engine/backends/cuda/kernels/dependent_launch.cuh"

namespace tyloi::optimizations::qwen4 {
template <class... Parameters, class... Arguments>
void launch_dependent(void (*kernel)(Parameters...), dim3 grid, dim3 block, std::size_t shared, cudaStream_t stream,
                      Arguments... arguments) {
    cuda::launch_dependent(true, kernel, grid, block, shared, stream, arguments...);
}
} // namespace tyloi::optimizations::qwen4
