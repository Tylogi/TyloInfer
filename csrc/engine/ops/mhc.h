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
    Tensor branch, next_pre, post, combination;
};
/** Collapse a residual stream and produce coefficients for its later expansion. */
MhcResult mhc_collapse(const Tensor& residual, const Tensor& previous_pre, const Tensor& function, const Tensor& scale,
                       const Tensor& base, const Tensor& norm, MhcConfig config);
/** Compute the normalized input for a source-only attention stage. */
Tensor mhc_input(const Tensor& residual, const Tensor& previous_pre, const Tensor& norm, double rms_eps);
/** Expand a computed branch back into its original residual streams. */
Tensor mhc_expand(const Tensor& branch, const Tensor& residual, const MhcResult& mix);
struct TwoStreamMix {
    Tensor branch, post, combination;
};
TwoStreamMix mix_two_streams(const Tensor& streams, const Tensor& function, const Tensor& bias, float pre_scale,
                             int iterations, bool fixed_identity);
void prepare_two_streams(const Tensor& function, const Tensor& bias, float pre_scale, int iterations,
                         bool fixed_identity);
Tensor merge_two_streams(const Tensor& streams, const Tensor& branch, const TwoStreamMix& mix);
} // namespace tyloi::ops
