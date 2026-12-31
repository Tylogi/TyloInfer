#include "projection.h"
#include "engine/backends/cuda/executor/residency/mfe.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"
#include "engine/backends/cuda/native/collectives.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/profile.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/ops/ops.h"
#include "engine/backends/cuda/executor/residency/prepare/projection.h"

#include <algorithm>
#include <cstddef>
#include <cstring>
#include <stdexcept>
#include <vector>
#include <utility>

namespace tyloi::cuda {

tensor::DenseTensor Projector::run(const tensor::Tensor& weight, tensor::DenseTensor input,
                                   const MoeRoutePlan& route) const {
    if (route.ids.dim() == 2 && supports_indexed_experts(weight, route.ids.size(0), route.ids.size(1)))
        return run(weight, std::move(input), weights::group_expert_rows(route.ids, weight.size(0)));
    const auto* mfe = weight.representation<MfeTensor>();
    if (!mfe)
        throw std::invalid_argument("unsupported expert tensor layout");
    return run(*mfe, std::move(input), route);
}

tensor::DenseTensor Projector::run(const MfeTensor& weight, tensor::DenseTensor input, const MoeRoutePlan& route,
                                   bool prequantized, int epilogue) const {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

tensor::DenseTensor Projector::glu(const MfeTensor& weight, tensor::DenseTensor input, const MoeRoutePlan& route,
                                   bool gelu) const {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

tensor::DenseTensor Projector::gated(const MfeTensor& weight, tensor::DenseTensor input, const MoeRoutePlan& route,
                                     bool gelu) const {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

tensor::DenseTensor Projector::clamped(const MfeTensor& weight, tensor::DenseTensor input, const MoeRoutePlan& route,
                                       double limit) const {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

tensor::DenseTensor Projector::run(const TqMoeBanks& banks, tensor::DenseTensor input, tensor::DenseTensor ids,
                                   tensor::DenseTensor weights, float limit, std::int64_t row_offset,
                                   std::int64_t row_total, bool independent, bool prefill,
                                   RouteReadback* route_readback, ::tyloi::ops::ExpertIndexedDown indexed_down,
                                   ::tyloi::ops::ExpertIndexedShort indexed_short, bool stage_indexed_jobs) const {
    if (banks.slices.empty())
        return banks.forward(tq_, std::move(input), std::move(ids), std::move(weights), limit, &profiler_, 0, -1,
                             row_offset, row_total, independent, prefill, route_readback, indexed_down, indexed_short,
                             stage_indexed_jobs);
    if (!banks.gate)
        throw std::invalid_argument("TQ expert parallelism requires a Gate bank");
    std::vector<tensor::DenseTensor> partials(banks.slices.size());
    for (size_t launch = 0; launch < banks.slices.size(); ++launch) {
        const auto index = parallel_index(options_.peer_first, launch, banks.slices.size());
        const auto& slice = banks.slices[index];
        const MfqCudaGuard guard(slice.device);
        auto local_input = collectives_.copy(input, slice.device);
        auto local_ids = collectives_.copy(ids, slice.device);
        auto local_weights = collectives_.copy(weights, slice.device);
        partials[index] = banks.forward(tq_, std::move(local_input), std::move(local_ids), std::move(local_weights),
                                        limit, &profiler_, slice.begin, slice.end, row_offset, row_total, independent,
                                        prefill, nullptr, indexed_down, indexed_short, stage_indexed_jobs);
    }
    return collectives_.sum(std::move(partials), primary_, options_.reduce_to_primary, options_.fp16_reduce);
}

} // namespace tyloi::cuda
