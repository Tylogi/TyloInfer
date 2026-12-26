#pragma once
#include "engine/backends/cuda/kernels/dependent_launch.cuh"
#include "engine/backends/cuda/native/env.h"
#include <string_view>

namespace tyloi::optimizations::qwen4 {
inline bool dependent_enabled() {
    const auto* value = cuda::env_lookup("TYLOINFER_QWEN4_PDL");
    if (!value)
        return true;
    if (std::string_view(value) == "0")
        return false;
    if (std::string_view(value) == "1")
        return true;
    throw std::invalid_argument("TYLOINFER_QWEN4_PDL must be 0 or 1");
}
template <class... Parameters, class... Arguments>
void launch_dependent(void (*kernel)(Parameters...), dim3 grid, dim3 block, std::size_t shared, cudaStream_t stream,
                      Arguments... arguments) {
    cuda::launch_dependent(dependent_enabled(), kernel, grid, block, shared, stream, arguments...);
}
} // namespace tyloi::optimizations::qwen4
