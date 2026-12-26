#pragma once
#include "backend.h"
#include "engine/weights/encoding/tq/tensor.h"
#include "engine/backends/cuda/kernels/projection/tq/ops.h"
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

class TqGemmResources;
namespace tyloi::cuda {
class BlasResources;
}
namespace tyloi::cuda::gguf {
struct GgufPrefillProduct;
}

namespace tyloi::cuda::tq {
TrellisProjectionView view(const ::tyloi::encoding::TqTensor& weight);
// Temporary arithmetic storage only; image residency and activations are separate.
std::size_t projection_scratch_bytes(std::int64_t outputs, std::int64_t columns, std::int64_t tokens, ScalarType type,
                                     std::int64_t groups = 1);
DenseTensor project(const ::tyloi::encoding::TqTensor& weight, BlasResources*, DenseTensor input,
                    TqGemmResources* = nullptr);
gguf::GgufPrefillProduct prefill_product(const encoding::TqTensor& weight, const DenseTensor& input,
                                         const DenseTensor& input_exponents = {});
DenseTensor project_prefill_residual(const ::tyloi::encoding::TqTensor& weight, const DenseTensor& input,
                                     const DenseTensor& residual);
DenseTensor residual_epilogue(const encoding::TqTensor& weight, DenseTensor input, const DenseTensor& normalized,
                              std::int64_t streams, bool injection);
std::vector<DenseTensor> residual_down(const encoding::TqTensor& weight, DenseTensor input,
                                       const DenseTensor& injection, std::int64_t streams);
DenseTensor groupwise(const ::tyloi::encoding::TqTensor& weight, BlasResources*, DenseTensor input,
                      std::int64_t groups);
DenseTensor embedding(const ::tyloi::encoding::TqTensor& weight, DenseTensor ids);
void validate_group(const std::vector<::tyloi::encoding::TqTensor>& weights);
} // namespace tyloi::cuda::tq
class TqGemmResources;

class TqProjectionGroup {
    friend class TqGemmResources;
    struct Plan;
    std::vector<::tyloi::encoding::TqTensor> weights_;
    std::shared_ptr<const Plan> plan_;
    std::size_t joined_prefix_ = 1;
    std::int64_t joined_rows_ = 0;
    TqProjectionGroup(std::vector<::tyloi::encoding::TqTensor>, std::shared_ptr<const Plan>);
    static bool expired(const Plan&);
    static bool matches(const Plan&, const std::vector<::tyloi::encoding::TqTensor>&);
    void retain_for_compute() const;

  public:
    TqProjectionGroup() = default;
    explicit TqProjectionGroup(std::vector<::tyloi::encoding::TqTensor>);
    void join_prefix(std::size_t count);
    bool defined() const noexcept { return !weights_.empty(); }
    std::vector<::tyloi::DenseTensor> forward(tyloi::cuda::BlasResources*, ::tyloi::DenseTensor,
                                              TqGemmResources* = nullptr) const;
    ::tyloi::DenseTensor swiglu(tyloi::cuda::BlasResources*, ::tyloi::DenseTensor, TqGemmResources* = nullptr) const;
};
