#include "residual_prepare.h"
#include "residual_prepare.cuh"

namespace tyloi::cuda::gguf {
void prepare_residual_input(const float* residual, const void* branch, bool half_branch, const void* injection,
                            bool half_injection, const float* norm, std::int64_t tokens, std::int64_t hidden,
                            std::int64_t streams, float eps, float* updated, float* normalized, void* native_q8,
                            cudaStream_t stream) {
    residual_detail::launch_residual_input<false>(residual, branch, half_branch, injection, half_injection, norm,
                                                  tokens, hidden, streams, eps, updated, normalized, native_q8, stream);
}
} // namespace tyloi::cuda::gguf
