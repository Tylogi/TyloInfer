#pragma once

#include "engine/models/glm_dsa/config.h"
#include "engine/models/metadata.h"
#include "engine/models/causal_model.h"
#include "engine/models/source/model_graph.h"
#include "engine/models/source/model.h"
#include "engine/backends/cuda/ops/rope/rope.h"
#include "engine/models/common/ffn.h"
#include "engine/weights/moe/spec.h"

#include <memory>
#include <unordered_map>
#include <vector>

namespace tyloi::cuda::glm_dsa {
using DenseTensor = tensor::DenseTensor;
using Config = tyloi::models::glm_dsa::Config;

struct Layer {
    Config config;
    int layer = -1;
    bool full_indexer = false;
    int device = 0;
    tensor::Tensor attn_norm, ffn_norm, q_a_norm, kv_a_norm, index_k_norm, index_k_bias;
    std::vector<tensor::Tensor> input_proj, q_proj;
    tensor::Tensor embed_q, unembed_out;
    tensor::Tensor o_proj;
    ::tyloi::models::Ffn ffn;
};

struct Model : tyloi::models::CausalModel {
    tyloi::models::Info info() const override;
    models::ModelCapabilities capabilities() const override;
    tyloi::engine::Metrics metrics() const override;
    std::unique_ptr<tyloi::models::State> make_state() const override;
    tyloi::StepSequence<tyloi::models::Prepared>
    prepare(const std::vector<std::int64_t>&, const engine::MultimodalInput&, tyloi::models::State&) const override;
    tensor::Tensor embedding(const tensor::Tensor&, int primary = 0) const override;
    tensor::Tensor normalize(const tensor::Tensor&, std::int64_t, std::int64_t) const override;
    tensor::Tensor softcap(const tensor::Tensor&) const override;
    tensor::Tensor
    logits(const tensor::Tensor&, bool = true,
           tyloi::models::LogitPrecision precision = tyloi::models::LogitPrecision::model) const override;
    tensor::Tensor forward(tyloi::models::Input, tyloi::models::State&,
                           const tyloi::models::ForwardOptions& = {}) const override;
    std::shared_ptr<const tyloi::ModelSource> source;
    tyloi::ModelGraph graph;
    Config config;
    tyloi::models::CausalLmMetadata metadata;
    tensor::Tensor embed, lm_head;
    tensor::Tensor output_norm;
    tyloi::ops::RopeTable rope;
    std::unordered_map<int, tyloi::ops::RopeTable> device_ropes;
    std::vector<Layer> layers;
};
} // namespace tyloi::cuda::glm_dsa
