#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"

namespace tyloi::cuda {

struct IndependentHcMix {
    DenseTensor branch;
    DenseTensor post;
};

struct TwoStreamMhcMix {
    DenseTensor branch;
    DenseTensor post;
    DenseTensor combination;
};

// The router projects all streams jointly. With one scale the operator only
// reduces the streams for the prediction head. Two scales also emit post gates.
IndependentHcMix independent_hc_prepare(const DenseTensor& streams, const DenseTensor& function,
                                        const DenseTensor& scale, const DenseTensor& bias, float rms_epsilon,
                                        float gate_epsilon, float post_magnitude);

DenseTensor independent_hc_merge(const DenseTensor& streams, const DenseTensor& branch, const DenseTensor& post);

TwoStreamMhcMix two_stream_mhc_prepare(const DenseTensor& streams, const DenseTensor& function, const DenseTensor& bias,
                                       float epsilon, float pre_scale, int sinkhorn_iterations, bool fixed_identity);

DenseTensor two_stream_mhc_merge(const DenseTensor& streams, const DenseTensor& branch, const TwoStreamMhcMix& mix);

} // namespace tyloi::cuda
