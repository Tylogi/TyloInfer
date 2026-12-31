#pragma once
#include "backend.h"
#include "engine/tensor/encoding/tq/tensor.h"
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
std::size_t projection_scratch_bytes(std::int64_t outputs, std::int64_t columns, std::int64_t tokens,
                                     tensor::ScalarType type, std::int64_t groups = 1);
tensor::DenseTensor project(const ::tyloi::encoding::TqTensor& weight, BlasResources*, tensor::DenseTensor input,
                            TqGemmResources* = nullptr);
gguf::GgufPrefillProduct prefill_product(const encoding::TqTensor& weight, const tensor::DenseTensor& input,
                                         const tensor::DenseTensor& input_exponents = {});
tensor::DenseTensor project_prefill_residual(const ::tyloi::encoding::TqTensor& weight,
                                             const tensor::DenseTensor& input, const tensor::DenseTensor& residual);
tensor::DenseTensor residual_epilogue(const encoding::TqTensor& weight, tensor::DenseTensor input,
                                      const tensor::DenseTensor& normalized, std::int64_t streams, bool injection);
std::vector<tensor::DenseTensor> residual_down(const encoding::TqTensor& weight, tensor::DenseTensor input,
                                               const tensor::DenseTensor& injection, std::int64_t streams);
tensor::DenseTensor groupwise(const ::tyloi::encoding::TqTensor& weight, BlasResources*, tensor::DenseTensor input,
                              std::int64_t groups);
tensor::DenseTensor embedding(const ::tyloi::encoding::TqTensor& weight, tensor::DenseTensor ids);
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
    std::vector<tyloi::tensor::DenseTensor> forward(tyloi::cuda::BlasResources*, tyloi::tensor::DenseTensor,
                                                    TqGemmResources* = nullptr) const;
    tyloi::tensor::DenseTensor swiglu(tyloi::cuda::BlasResources*, tyloi::tensor::DenseTensor,
                                      TqGemmResources* = nullptr) const;
};
