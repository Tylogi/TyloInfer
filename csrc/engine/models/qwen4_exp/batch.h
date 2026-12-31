#pragma once

#include "engine/models/batch.h"
#include "engine/models/qwen4_exp/state.h"

namespace tyloi::models::qwen4_exp {
struct Model;

// Each admitted request owns one independent model state.
class Batch : public models::Batch {
  public:
    Batch(Model&, const BatchConfig&, bool batch_attention_projections);
    std::unique_ptr<BatchState> make_state(std::int64_t) override;
    bool supports_sessions() const noexcept override { return true; }
    bool supports_mtp() const noexcept override { return true; }
    bool supports_target_taps() const noexcept override { return true; }
    bool supports_decode_raw() const noexcept override { return true; }
    bool supports_tree_verification(BatchState&, std::int64_t) const noexcept override;
    BatchGrowth step_growth(std::span<const BatchGrowthRow>, const ForwardOptions&) const override;
    bool supports_packed() const override { return true; }
    std::size_t prefill_row_bytes() const override;
    bool supports_prefill_workspace_loan() const override;
    StepSequence<std::vector<Decoded>> prefill(std::vector<BatchState*>, std::vector<tensor::Tensor>) override;
    StepSequence<std::vector<Decoded>> verify(std::vector<BatchState*>, std::vector<tensor::Tensor>,
                                              std::span<const VerificationRow>) override;
    tensor::Tensor decode(std::span<const BatchRow>, tensor::Tensor ids, const tensor::Tensor& host_ids) override;
    StepSequence<std::unique_ptr<Plan>> plan(std::span<const BatchRow>, bool) override { return {}; }
    StepSequence<std::optional<tensor::Tensor>> capture(std::span<const BatchRow>, const tensor::Tensor&, bool,
                                                        const Plan&) override {
        return {};
    }
    void clear() override {}
    engine::Metrics metrics() const override { return {}; }

  protected:
    std::vector<State*> active(std::span<const BatchRow>) const;
    Model& model_;

  private:
    StepSequence<std::vector<Decoded>> forward(std::vector<BatchState*>, std::vector<tensor::Tensor>, bool verify,
                                               std::vector<VerificationRow> trees = {});
    bool batch_attention_projections_;
};
} // namespace tyloi::models::qwen4_exp
