#pragma once
#include "engine/tensor/tensor.h"
#include <cstdint>

namespace tyloi::ops {
/** Numerical policy for multi-head connection mixing. */
struct MhcConfig {
    std::int64_t iterations = 0;
    double rms_eps = 0, coefficient_eps = 0;
};
/** Own the collapsed branch and its residual mixing coefficients. */
struct MhcResult {
    tensor::Tensor branch, next_pre, post, combination;
};
/** Collapse a residual stream and produce coefficients for its later expansion. */
MhcResult mhc_collapse(const tensor::Tensor& residual, const tensor::Tensor& previous_pre,
                       const tensor::Tensor& function, const tensor::Tensor& scale, const tensor::Tensor& base,
                       const tensor::Tensor& norm, MhcConfig config);
/** Compute the normalized input for a source-only attention stage. */
tensor::Tensor mhc_input(const tensor::Tensor& residual, const tensor::Tensor& previous_pre, const tensor::Tensor& norm,
                         double rms_eps);
/** Expand a computed branch back into its original residual streams. */
tensor::Tensor mhc_expand(const tensor::Tensor& branch, const tensor::Tensor& residual, const MhcResult& mix);
struct TwoStreamMix {
    tensor::Tensor branch, post, combination;
};
TwoStreamMix mix_two_streams(const tensor::Tensor& streams, const tensor::Tensor& function, const tensor::Tensor& bias,
                             float pre_scale, int iterations, bool fixed_identity);
void prepare_two_streams(const tensor::Tensor& function, const tensor::Tensor& bias, float pre_scale, int iterations,
                         bool fixed_identity);
tensor::Tensor merge_two_streams(const tensor::Tensor& streams, const tensor::Tensor& branch, const TwoStreamMix& mix);
} // namespace tyloi::ops
