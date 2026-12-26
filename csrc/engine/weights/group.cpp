#include "engine/weights/group.h"

#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/weights/encoding/tq/tensor.h"

#include <stdexcept>
#include <utility>
#include <vector>

namespace {} // namespace

namespace tyloi::weights {

std::vector<::tyloi::Tensor> pack_projections(std::vector<::tyloi::Tensor> weights, bool group_nint, bool cpu_layer) {
    if (weights.empty() || cpu_layer)
        return weights;
    const ::tyloi::encoding::TqTensor* first = nullptr;
    std::vector<::tyloi::encoding::TqTensor> tq_weights;
    for (const auto& weight : weights) {
        const auto* tq = weight.representation<::tyloi::encoding::TqTensor>();
        if (!tq || !tq->is_cuda())
            continue;
        if (first && (weight.size(1) != first->size(1) || tq->device() != first->device()))
            return weights;
        if (!first)
            first = tq;
        tq_weights.push_back(*tq);
    }
    if (tq_weights.size() >= 2) {
        tyloi::cuda::tq::validate_group(tq_weights);
        return weights;
    }
    return weights;
}

} // namespace tyloi::weights
