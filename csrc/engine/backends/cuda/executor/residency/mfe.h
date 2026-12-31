#pragma once

#include "engine/tensor/tensor.h"
#include "engine/backends/cuda/executor/residency/prepare/pool.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"

#include <memory>
#include <vector>

struct MixedNvqDispatch;
struct MixedNintDispatch;
class MoeCachedSource;
namespace tyloi::weights {
class MfqExpertImageSource;
}

namespace tyloi {

class MfeTensor final : public tensor::TensorImpl, public weights::ExpertImageProvider {
  public:
    struct Shard {
        int device = 0;
        std::int64_t expert_begin = 0, expert_end = 0;
        std::shared_ptr<const MfeTensor> weight;
    };
    int n_experts = 0;
    int out_per_expert = 0;
    int neuron_len = 0;
    bool partial_experts = false;
    // Streamed prompt groups remain prefill even when a rare expert has few rows.
    bool prefill_only = false;
    std::vector<MixedMoePool> pools;
    std::shared_ptr<MixedNvqDispatch> nvq_dispatch;
    std::shared_ptr<MixedNintDispatch> nint_dispatch;
    std::shared_ptr<const std::vector<MfePoolWeight>> compact;
    std::shared_ptr<MoeCachedSource> cached_source;
    std::shared_ptr<weights::RoutedExpertBank> routed_bank;
    std::shared_ptr<const weights::MfqExpertImageSource> representation;
    std::vector<Shard> shards;
    tensor::Device source_device;

    const weights::RoutedExpertBank* expert_images(tensor::Device device) const override {
        return routed_bank && device == routed_bank->target ? routed_bank.get() : nullptr;
    }

    bool nint_only() const;
    bool defined() const noexcept override;
    std::int64_t dim() const noexcept override { return 3; }
    std::int64_t numel() const override;
    std::size_t nbytes() const override;
    std::size_t backing_nbytes() const override;
    std::int64_t size(std::int64_t dimension) const override;
    tensor::ScalarType scalar_type() const noexcept override { return tensor::kFloat16; }
    const tensor::Device& device() const noexcept override;
    bool is_contiguous() const noexcept override { return false; }
    bool is_encoded() const noexcept override { return true; }
    std::vector<const tensor::DenseTensor*> buffers() const override;
    void record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime = {}) const override;
    std::shared_ptr<tensor::TensorImpl> relocated(tensor::Device target) const override;
};

} // namespace tyloi

namespace tyloi::cuda {

bool supports_projection_glu_epilogue(const MfeTensor& weight);
bool can_reuse_activation_for(const MfeTensor& producer, const MfeTensor& consumer);
bool supports_clamped_swiglu(const MfeTensor& weight);
} // namespace tyloi::cuda

std::shared_ptr<const tyloi::MfeTensor> stage_cpu_mixed_moe(const std::shared_ptr<const tyloi::MfeTensor>& runtime,
                                                            bool heterogeneous);
