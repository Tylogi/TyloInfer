#pragma once

#include "engine/models/source/model_graph.h"
#include "engine/models/causal_model.h"
#include "engine/models/metadata.h"
#include "engine/metrics.h"
#include "engine/models/input.h"
#include "engine/models/qwen4/layer.h"
#include "engine/models/qwen4/config.h"

#include <memory>
#include <cstdint>
#include <string_view>
#include <vector>

namespace tyloi::models::qwen4 {
struct Components;
class State;

// The model record owns weights and load-time state.
struct Model : tyloi::models::CausalModel {
    using CausalConfig = tyloi::models::qwen4::Config;
    bool accepts_backbone(std::string_view backbone) const {
        return config.variant == Variant::preview ? backbone == "qwen4_exp"
                                                  : backbone == "qwen4" || backbone == "qwen4_moe";
    }

    virtual std::string_view optimization_package() const noexcept { return {}; }
    virtual LayerFactory layer_factory() const { return {}; }

    // ---- tyloi::models::CausalModel
    tyloi::models::Info info() const override;
    ModelCapabilities capabilities() const override;
    tyloi::engine::Metrics metrics() const override;
    tyloi::models::Mtp* predictor() const noexcept override;
    std::unique_ptr<tyloi::models::State> make_state() const override;
    tyloi::StepSequence<tyloi::models::Prepared> prepare(const std::vector<std::int64_t>& tokens,
                                                         const engine::MultimodalInput& media,
                                                         tyloi::models::State& state) const override;
    tensor::Tensor embedding(const tensor::Tensor& ids, int primary = 0) const override;
    tensor::Tensor normalize(const tensor::Tensor& hidden, std::int64_t batch, std::int64_t tokens) const override;
    tensor::Tensor softcap(const tensor::Tensor& logits) const override;
    tensor::Tensor
    logits(const tensor::Tensor& hidden, bool capped = true,
           tyloi::models::LogitPrecision precision = tyloi::models::LogitPrecision::model) const override;
    tensor::Tensor forward(tyloi::models::Input input, tyloi::models::State& state,
                           const tyloi::models::ForwardOptions& options = {}) const override;
    tyloi::models::PrefillPlan prefill_plan(const tyloi::models::State&,
                                            const tyloi::models::PrefillOptions&) const override;
    tyloi::StepSequence<tyloi::models::Prefill> prefill(tyloi::models::Input, tyloi::models::State&,
                                                        const tyloi::models::ForwardOptions&,
                                                        const tyloi::models::PrefillOptions&) const override;
    tyloi::StepSequence<tyloi::models::Decoded> decode(tyloi::models::Input, tyloi::models::State&,
                                                       const tyloi::models::ForwardOptions&,
                                                       const tyloi::models::DecodeOptions&) const override;
    tyloi::StepSequence<tyloi::models::Decoded> warmup(tyloi::models::State&,
                                                       const tyloi::models::DecodeOptions&) const override;
    std::unique_ptr<tyloi::models::Batch> make_batch(const tyloi::models::BatchConfig&) const override;

    // ---- speculative contract used by the MTP sequence
    bool supports_speculation() const noexcept override { return true; }
    bool supports_suffix_speculation() const noexcept override { return true; }
    std::size_t prefetch_token_rows(State& state, const tensor::Tensor& ids, bool early_prefix = false) const;

    // ---- weights and load-time state
    tyloi::models::CausalLmMetadata metadata;
    std::unique_ptr<Components> parts;
    tensor::Device device;
    tensor::ScalarType activation_type = tensor::kFloat16;
    bool host_tokens = false;
    std::shared_ptr<const tyloi::ModelSource> source;
    tyloi::ModelGraph graph;
    tensor::Tensor embed;
    tensor::Tensor lm_head;
    CausalConfig config{};
    std::unique_ptr<tyloi::ops::Residual> final_mixer;
    std::vector<std::unique_ptr<qwen4::Layer>> layers;

    tensor::Tensor device_ids(const tensor::Tensor& ids) const;
    tensor::Tensor embed_tokens(const tensor::Tensor& ids) const;
    std::int64_t hidden_size() const noexcept { return metadata.hidden_size; }
    std::int64_t max_position_embeddings() const noexcept { return config.maximum; }
    std::int64_t num_hidden_layers() const noexcept { return config.layers; }
    bool tie_word_embeddings() const noexcept { return metadata.tie_word_embeddings; }
    void load_config(std::string_view payload);
    virtual tensor::Tensor repeat_hidden(const tensor::Tensor& hidden, std::int64_t streams) const;
    explicit Model(Variant variant = Variant::released);
    ~Model();
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;
};

} // namespace tyloi::models::qwen4
