#pragma once

// Read-only weights and configuration shared by one Qwen4 layer.

#include "engine/models/common/ple.h"
#include "engine/models/common/ffn.h"
#include "engine/ops/ffn.h"
#include "engine/ops/gdn.h"
#include "engine/ops/qsa.h"
#include "engine/ops/residual.h"
#include "engine/models/qwen4/config.h"

#include <cstdint>
#include <memory>

namespace tyloi::models::qwen4 {

using common::NgramEmbedding;
using common::Ple;
using common::PleWeights;

struct Layer {
    struct RoutingInput {
        tensor::Tensor source, logits;
    };
    virtual ~Layer() = default;
    virtual void configure_residual(ops::ResidualConfig&) const {}
    virtual void configure_experts(ops::ExpertSpec&) const {}
    virtual void configure_gdn(ops::GdnWeights&) const {}
    virtual void configure_qsa(ops::QsaWeights&) const {}
    virtual RoutingInput prepare_routing(const tensor::Tensor& input, const Moe& weights,
                                         std::int64_t projection_rows = 0) const;
    virtual tensor::Tensor router_logits(const tensor::Tensor& input, const tensor::Tensor& weight,
                                         std::int64_t projection_rows = 0) const {
        return ops::Ffn::project(input, weight, projection_rows);
    }
    virtual ops::SelectedExperts select_experts(const tensor::Tensor& logits, const Moe& weights) const {
        return ops::topk(logits, weights.top_k, weights.routing);
    }
    // Placement, as the layer loop sets it for CPU-offloaded layers.
    tensor::Device device;
    Config config;
    tyloi::ops::Residual attention_gr, ffn_gr;
    tyloi::models::Ffn ffn;
    std::unique_ptr<tyloi::ops::Gdn> gdn;
    std::unique_ptr<tyloi::ops::Qsa> qsa;
    std::unique_ptr<Ple> ple;
};

// Per-request recurrent and attention storage for one shared layer.
struct LayerState {
    tyloi::ops::Gdn::State gdn;
    std::unique_ptr<tyloi::ops::Qsa::State> qsa;
    Ple::State ple;
    bool retain_graph_storage = false, retained_prefix = false;

    explicit LayerState(const Layer& layer);
    void reset(const Layer& layer);
    void commit(const Layer& layer);
    void rollback(const Layer& layer, std::int64_t keep, bool recorded_committed = false);
    std::vector<tensor::Tensor*> graph_state(const Layer& layer);
};

using LayerFactory = std::unique_ptr<Layer> (*)();

tensor::Tensor feed_forward(const Layer& weights, const tensor::Tensor& input, std::int64_t projection_rows = 0,
                            std::int64_t prefill_offset = 0, std::int64_t prefill_rows = 0,
                            ops::MoeExecution execution = {});

tensor::Tensor forward(const Layer& weights, LayerState& request, tensor::Tensor x, const tensor::Tensor& ids,
                       const tensor::Tensor& positions, const tensor::Tensor& full_positions, int64_t confirmed = 0,
                       const tensor::Tensor& host_ids = {}, std::int64_t prefill_offset = 0,
                       std::int64_t prefill_rows = 0, tensor::Tensor* attention_input = nullptr,
                       const ops::Residual::Result* previous = nullptr, ops::Residual::Result* deferred = nullptr);

tensor::Tensor prefill_ple(const Layer& weights, LayerState& request, tensor::Tensor x, const tensor::Tensor& ids,
                           const tensor::Tensor& host_ids);

tensor::Tensor prefill_attention_core(const Layer& weights, LayerState& request, const tensor::Tensor& input,
                                      const tensor::Tensor& positions, const tensor::Tensor& full_positions);

/** Prepare the attention and residual inputs used by layer-major prefill. */
tyloi::ops::Residual::Result prefill_attention(const Layer& weights, LayerState& request, tensor::Tensor x,
                                               const tensor::Tensor& ids, const tensor::Tensor& host_ids,
                                               const tensor::Tensor& positions, const tensor::Tensor& full_positions,
                                               tensor::Tensor* attention_input = nullptr);

} // namespace tyloi::models::qwen4
