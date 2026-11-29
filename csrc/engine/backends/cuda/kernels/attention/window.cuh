#pragma once

#include <cstdint>

namespace tyloi::cuda::attention {

__device__ inline std::int64_t window_begin(std::int64_t position, int window) {
    return position >= window ? position + 1 - window : 0;
}

} // namespace tyloi::cuda::attention
