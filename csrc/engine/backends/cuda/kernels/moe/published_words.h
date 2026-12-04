#pragma once

#include <cstdint>
#if defined(__CUDACC__)
#include <cuda_runtime.h>
#endif

namespace tyloi::cuda {

// A small mapped control packet published by the same signal as the payload.
struct PublishedWords {
    const std::uint32_t* mapped = nullptr;
    std::uint32_t* device = nullptr;
    std::int64_t count = 0;
};

#if defined(__CUDACC__)
namespace detail {
__device__ __forceinline__ void snapshot_published_words(PublishedWords words, bool published) {
    const auto* source = static_cast<const volatile std::uint32_t*>(words.mapped);
    for (auto i = std::int64_t(threadIdx.x); i < words.count; i += blockDim.x)
        words.device[i] = published ? source[i] : 0;
}
} // namespace detail
#endif

} // namespace tyloi::cuda
