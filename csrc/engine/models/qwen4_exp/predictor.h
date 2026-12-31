#pragma once

#include "engine/models/common/mtp.h"
#include "engine/models/session/snapshot.h"
#include "engine/models/qwen4_exp/config.h"
#include "engine/models/qwen4_exp/layer.h"

namespace tyloi::weights {
struct Loader;
}
namespace tyloi::models {
struct LoadOptions;
}

namespace tyloi::ops {
class Residual;
}

namespace tyloi::models::qwen4_exp {
struct Layer;
struct LayerState;
struct Predictor;
struct PredictorGraphs;

struct PredictorState final : tyloi::models::MtpState {
    explicit PredictorState(const Predictor& owner, bool initialize_layers = true);
    ~PredictorState() override;
    int64_t position() const noexcept override;
    std::vector<tensor::Tensor> storage() const override;
    std::unique_ptr<tyloi::models::Restore> prepare_restore(const MtpSessionState&) override;
    void release_graphs() noexcept override { graphs.reset(); }

    const Predictor& owner;
    std::vector<std::unique_ptr<LayerState>> layer_states;
    std::vector<tensor::Tensor> positions;
    std::vector<int64_t> lengths;
    int64_t batch = 0;
    std::shared_ptr<PredictorGraphs> graphs;
};

struct Predictor final : tyloi::models::Mtp {
    tyloi::models::qwen4_exp::Config config;
    tensor::Tensor embedding, output;
    tensor::Tensor draft_output, draft_token_ids;
    double softcap = 0;
    tensor::Device device;
    tensor::Tensor embedding_norm, hidden_norm;
    tensor::Tensor embedding_fusion, hidden_fusion;
    std::unique_ptr<tyloi::ops::Residual> final_mixer;
    std::vector<std::unique_ptr<Layer>> layers;

    Predictor();
    ~Predictor() override;
    Predictor(Predictor&&) noexcept;
    Predictor& operator=(Predictor&&) noexcept;

    static std::optional<Predictor> load_if_present(const tyloi::weights::Loader& weights,
                                                    const tyloi::models::LoadOptions& options,
                                                    const tyloi::models::qwen4_exp::Config& main,
                                                    tensor::Tensor embedding, tensor::Tensor output, double softcap,
                                                    LayerFactory factory = nullptr);

    tensor::Tensor embed(tensor::Tensor ids) const;
    tensor::Tensor logits(tensor::Tensor hidden) const;
    tensor::Tensor fuse(const tensor::Tensor& hidden, tensor::Tensor embeddings) const;

    std::unique_ptr<tyloi::models::MtpState> make_state() const override;
    void reset(tyloi::models::MtpState&, int64_t next_batch = 1) const override;
    void reset_for_request(tyloi::models::MtpState&, int64_t next_batch = 1) const override;
    std::vector<std::pair<tensor::Device, std::size_t>> growth(const tyloi::models::MtpState&,
                                                               const tensor::Tensor& hidden, const tensor::Tensor& ids,
                                                               const tensor::Tensor& positions,
                                                               const tyloi::models::ForwardOptions&) const override;

    std::pair<tensor::Tensor, tensor::Tensor> evaluate(tyloi::models::MtpState&, const tensor::Tensor& hidden,
                                                       const tensor::Tensor& ids, int64_t depth = 0, bool cache = true,
                                                       const tensor::Tensor& supplied_positions = {},
                                                       const tensor::Tensor& supplied_embeddings = {},
                                                       bool history_only = false) const;

    tyloi::models::MtpStep step(tyloi::models::MtpState&, const tensor::Tensor& hidden, const tensor::Tensor& ids,
                                const tensor::Tensor& positions = {},
                                const tyloi::models::ForwardOptions& = {}) const override;
    std::vector<tyloi::models::MtpStep> batch_step(std::span<const tyloi::models::MtpRow>,
                                                   const tyloi::models::ForwardOptions& = {}) const override;
#if TYLOINFER_HAS_CUDA
    StepSequence<MtpStep> graph_step(const CausalModel&, MtpRow, MtpStepMode, const ForwardOptions&) const override;
    StepSequence<std::vector<MtpStep>> graph_batch_step(const CausalModel&, std::span<const MtpRow>,
                                                        const ForwardOptions&) const override;
    StepSequence<MtpDraft> greedy_draft(const CausalModel&, MtpRow, int, const ForwardOptions&) const override;
#endif
    void trim_cache_to(tyloi::models::MtpState&, int64_t position) const override;

    bool teacher_forced_prompt_prime() const noexcept override;

    bool target_bootstrap_decode() const noexcept override;

    bool preserve_output_dtype() const noexcept override;
    std::int64_t prefill_chunk_size(std::int64_t requested) const noexcept override {
        return std::min<std::int64_t>(1024, requested);
    }
    bool stream_prompt_history(std::int64_t tokens) const override;
    bool host_prompt_history(std::int64_t tokens, std::size_t available, std::size_t raw_row_bytes) const override;
    bool bootstrap_before_publication() const override;
    std::size_t predictor_history_merge_limit() const override { return 128; }
    std::size_t predictor_history_flush_threshold() const override;
    std::size_t predictor_parked_history_flush_threshold() const override;
    std::size_t prefill_workspace_bytes(std::int64_t tokens) const override;
    tyloi::models::MtpStep prefill(tyloi::models::MtpState&, const tensor::Tensor& hidden, const tensor::Tensor& ids,
                                   const tensor::Tensor& positions,
                                   const tyloi::models::ForwardOptions& options) const override;
    std::unique_ptr<tyloi::engine::mtp::DepthPolicy> depth_policy(int maximum_depth,
                                                                  tyloi::engine::mtp::PolicyState& state,
                                                                  tyloi::engine::mtp::DepthCost cost) const override;
    bool supports_session_state(const tyloi::models::MtpState&) const noexcept override;
    MtpSessionState capture_session_state(const tyloi::models::MtpState&, int64_t,
                                          const tensor::Tensor&) const override;
    std::optional<MtpSessionState> capture_host_session_state(const tyloi::models::MtpState&, std::int64_t,
                                                              const tensor::Tensor&) const override;

  private:
    MtpSessionState capture_session(const tyloi::models::MtpState&, std::int64_t, const tensor::Tensor&,
                                    bool host) const;
    static void validate_positions(const tensor::Tensor& positions, int64_t batch, int64_t tokens);
    tensor::Tensor normalize_positions(const tensor::Tensor& positions, int64_t batch, int64_t tokens) const;
    std::size_t position_growth(const tensor::Tensor& positions, int64_t batch, int64_t tokens) const;
};

} // namespace tyloi::models::qwen4_exp
