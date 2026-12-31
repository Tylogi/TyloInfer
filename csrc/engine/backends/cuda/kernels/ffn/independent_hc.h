#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"

namespace tyloi::cuda {

struct IndependentHcMix {
    tensor::DenseTensor branch;
    tensor::DenseTensor post;
};

struct TwoStreamMhcMix {
    tensor::DenseTensor branch;
    tensor::DenseTensor post;
    tensor::DenseTensor combination;
};

// The router projects all streams jointly. With one scale the operator only
// reduces the streams for the prediction head. Two scales also emit post gates.
IndependentHcMix independent_hc_prepare(const tensor::DenseTensor& streams, const tensor::DenseTensor& function,
                                        const tensor::DenseTensor& scale, const tensor::DenseTensor& bias,
                                        float rms_epsilon, float gate_epsilon, float post_magnitude);

tensor::DenseTensor independent_hc_merge(const tensor::DenseTensor& streams, const tensor::DenseTensor& branch,
                                         const tensor::DenseTensor& post);

TwoStreamMhcMix two_stream_mhc_prepare(const tensor::DenseTensor& streams, const tensor::DenseTensor& function,
                                       const tensor::DenseTensor& bias, float epsilon, float pre_scale,
                                       int sinkhorn_iterations, bool fixed_identity);

tensor::DenseTensor two_stream_mhc_merge(const tensor::DenseTensor& streams, const tensor::DenseTensor& branch,
                                         const TwoStreamMhcMix& mix);

} // namespace tyloi::cuda
