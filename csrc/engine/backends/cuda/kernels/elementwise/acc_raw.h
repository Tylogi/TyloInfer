#pragma once

#include "../numeric_type.h"
#include <cuda_runtime_api.h>
#include <cstdint>

namespace tyloi::cuda::acc_raw {

inline constexpr int rms_threads = 256;

// The pair and scalar reductions round at different points. Fused packet
// producers must use the same tree and input alignment as the standalone RMS.
inline bool f16_rms_pairs(std::int64_t width, const void* residual, const void* projection, bool projection_float,
                          const void* weight, const void* sum, const void* normalized) noexcept {
    const auto aligned = [](const void* pointer, std::uintptr_t alignment) {
        return (reinterpret_cast<std::uintptr_t>(pointer) & (alignment - 1)) == 0;
    };
    return width >= 2 * rms_threads * 4 && width % 2 == 0 && aligned(residual, 4) &&
           aligned(projection, projection_float ? 8 : 4) && aligned(weight, 8) && aligned(sum, 4) &&
           aligned(normalized, 4);
}

/** Add two contiguous activation buffers. */
void add(const void*, const void*, void*, int count, NumericType, cudaStream_t);
/** Add and normalize contiguous rows, with the requested normalized output type. */
void rms(const void*, const void*, const float*, void*, void*, int rows, int width, float eps, float offset,
         NumericType input_type, NumericType added_type, NumericType output_type, cudaStream_t);
/** Compute Gemma attention residual and three pre-normalized outputs. */
void gemma_pre(const void*, const void*, const float*, const float*, const float*, const float*, void*, void*, float*,
               void*, int rows, int width, float eps, cudaStream_t);
/** Merge Gemma dense, expert and residual branches. */
void gemma_merge(const void*, const void*, const void*, const float*, const float*, const float*, const void*, void*,
                 int rows, int width, float eps, cudaStream_t);
/** Commit one graph decode token and advance counters in place. */
void commit(const std::int64_t*, std::int64_t*, std::int64_t*, std::int64_t*, std::int64_t*, std::int64_t*,
            cudaStream_t);

} // namespace tyloi::cuda::acc_raw
