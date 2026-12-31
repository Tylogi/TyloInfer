#pragma once

#include "engine/models/common/ffn.h"
#include "engine/models/common/attention.h"
#include "engine/backends/cuda/ops/projection/quant_linear.h"
#include "engine/models/nemotron_h/config.h"
#include "engine/models/metadata.h"
#include "engine/models/source/model.h"
#include "engine/models/causal_model.h"

#include <array>
#include <cstdint>
#include <memory>
#include <variant>
#include <vector>

namespace tyloi::cuda::nemotron_h {

using DenseTensor = tensor::DenseTensor;
using Config = tyloi::models::nemotron_h::Config;

struct Components;

struct Mamba {
    int layer = -1;
    int64_t mamba_heads = 0, mamba_head_dim = 0, ssm_state_size = 0;
    int64_t mamba_groups = 0, conv_kernel = 0;
    double rms_norm_eps = 1e-6, time_step_limit_lo = 0.0, time_step_limit_hi = 0.0;
    tensor::Tensor mixer_norm;
    tensor::Tensor in_proj;
    tensor::Tensor conv_weight, conv_bias, a_log, d, dt_bias, scan_norm;
    tensor::Tensor out_proj;
};

struct Moe {
    int layer = -1;
    double rms_norm_eps = 1e-6;
    tensor::Tensor ffn_norm;
    ::tyloi::models::Ffn ffn;
};

struct Layer {
    std::variant<Mamba, ::tyloi::models::FullAttention, Moe> weights;
    int device = 0;
};

struct Model : tyloi::models::CausalModel {
    bool preallocate_kv = false;
    tyloi::state::KvQuantization kv_quantization;
    std::shared_ptr<const tyloi::ModelSource> source;
    tyloi::ModelGraph graph;
    Config config;
    tyloi::models::CausalLmMetadata metadata;
    tensor::Tensor embed, lm_head;
    tensor::Tensor output_norm;
    std::vector<Layer> layers;
    int primary = 0;
    std::unique_ptr<Components> parts;

    Model();
    ~Model();
    Model(Model&&) noexcept;
    Model& operator=(Model&&) noexcept;
    tyloi::models::Mtp* predictor() const noexcept override;
    tyloi::models::Info info() const override;
    bool supports_speculation() const noexcept override;
    models::ModelCapabilities capabilities() const override;
    tyloi::engine::Metrics metrics() const override;
    std::unique_ptr<tyloi::models::State> make_state() const override;
    tyloi::StepSequence<tyloi::models::Prepared>
    prepare(const std::vector<std::int64_t>&, const engine::MultimodalInput&, tyloi::models::State&) const override;
    tensor::Tensor embedding(const tensor::Tensor& ids, int primary = 0) const override;
    tensor::Tensor normalize(const tensor::Tensor&, std::int64_t, std::int64_t) const override;
    tensor::Tensor softcap(const tensor::Tensor&) const override;
    tensor::Tensor
    logits(const tensor::Tensor&, bool capped = true,
           tyloi::models::LogitPrecision precision = tyloi::models::LogitPrecision::model) const override;
    tensor::Tensor forward(tyloi::models::Input, tyloi::models::State&,
                           const tyloi::models::ForwardOptions& = {}) const override;
};

} // namespace tyloi::cuda::nemotron_h
