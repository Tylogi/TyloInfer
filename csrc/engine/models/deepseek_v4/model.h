#pragma once

#include "engine/models/source/model_graph.h"
#include "engine/models/common/ffn.h"
#include "engine/ops/ops.h"
#include "engine/models/metadata.h"
#include "engine/models/causal_model.h"
#include "engine/models/deepseek_v4/config.h"
#include "engine/models/source/model.h"

#include <cstdint>
#include <memory>
#include <vector>

namespace tyloi::cuda::deepseek_v4 {
using DenseTensor = tensor::DenseTensor;
using Config = tyloi::models::deepseek_v4::Config;
struct PoolState;

struct Compressor {
    int64_t ratio = 0, head_dim = 0, cache_quant_mode = 0;
    bool overlap = false;
    tensor::Tensor projection;
    tensor::Tensor ape, norm;

    std::vector<tensor::DenseTensor> project(tensor::DenseTensor x, int64_t batch, int64_t tokens) const;
    void update(PoolState&, tensor::DenseTensor kv, tensor::DenseTensor gate, tensor::DenseTensor length,
                const tyloi::ops::TailRopeTable&) const;
    int64_t prefill(PoolState&, const tensor::DenseTensor& kv, const tensor::DenseTensor& gate,
                    const tyloi::ops::TailRopeTable&) const;
};

struct Layer {
    int layer = -1, device = 0;
    int64_t max_positions = 0, compress_ratio = 0, hidden_size = 4096, heads = 64;
    int64_t head_dim = 512, groups = 8, hc_mult = 4, hc_iterations = 20;
    double eps = 1e-6, hc_eps = 1e-6;
    tensor::Tensor attn_norm, ffn_norm, q_a_norm, kv_norm, sinks;
    tensor::Tensor hc_attn_fn, hc_attn_scale, hc_attn_base, hc_ffn_fn, hc_ffn_scale, hc_ffn_base;
    tensor::Tensor q_a, q_b, kv, output_a, output_b;
    Compressor compressor, indexer_compressor;
    tensor::Tensor indexer_q;
    tensor::Tensor indexer_weight;
    tyloi::models::Moe ffn;
    tyloi::ops::TailRopeTable attention_rope;
};

struct OutputHeadWeights {
    tensor::Tensor function, scale, base;
};

/** Shared DeepSeek V4 weights and model configuration. */
struct Model : public tyloi::models::CausalModel {
    /** Return the model's dimensions and execution capabilities. */
    tyloi::models::Info info() const override;
    /** Return the capabilities of the assembled text model. */
    models::ModelCapabilities capabilities() const override;
    /** Return declared and available component metrics. */
    tyloi::engine::Metrics metrics() const override;
    /** Create a request state; this model must outlive it and stay at the same address. */
    std::unique_ptr<tyloi::models::State> make_state() const override;
    /** Reject media preparation, which is unavailable for this model. */
    tyloi::StepSequence<tyloi::models::Prepared>
    prepare(const std::vector<std::int64_t>&, const engine::MultimodalInput&, tyloi::models::State&) const override;
    /** Embed token IDs on the primary device. */
    tensor::Tensor embedding(const tensor::Tensor& ids, int primary = 0) const override;
    /** Normalize output hidden states. */
    tensor::Tensor normalize(const tensor::Tensor& hidden, std::int64_t batch, std::int64_t tokens) const override;
    /** Apply the configured logit soft cap. */
    tensor::Tensor softcap(const tensor::Tensor& logits) const override;
    /** Project hidden states to optionally capped logits. */
    tensor::Tensor
    logits(const tensor::Tensor& hidden, bool capped = true,
           tyloi::models::LogitPrecision precision = tyloi::models::LogitPrecision::model) const override;
    /** Execute using a request state created by this model. */
    tensor::Tensor forward(tyloi::models::Input input, tyloi::models::State& state,
                           const tyloi::models::ForwardOptions& options = {}) const override;
    std::shared_ptr<const tyloi::ModelSource> source;
    tyloi::ModelGraph graph;
    Config config;
    tyloi::models::CausalLmMetadata metadata;
    tensor::Tensor embed, lm_head;
    tensor::Tensor output_norm;
    OutputHeadWeights output_head;
    std::vector<Layer> layers;
};
} // namespace tyloi::cuda::deepseek_v4
