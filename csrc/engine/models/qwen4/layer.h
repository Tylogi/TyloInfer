#pragma once

// Read-only weights and configuration shared by one Qwen4 layer.

#include "engine/models/qwen4/model.h"
#include "engine/models/common/ffn.h"
#include "engine/ops/ffn.h"
#include "engine/ops/gdn.h"
#include "engine/ops/qsa.h"
#include "engine/ops/residual.h"
#include "engine/models/qwen4/config.h"

#include <cstdint>
#include <memory>

namespace tyloi::models::qwen4 {
struct LayerState;

struct Layer {
    struct RoutingInput { Tensor source, logits; };
    virtual ~Layer() = default;
    virtual void configure_residual(ops::ResidualConfig&) const {}
    virtual void configure_experts(ops::ExpertSpec&) const {}
    virtual void configure_gdn(ops::GdnWeights&) const {}
    virtual void configure_qsa(ops::QsaWeights&) const {}
    virtual RoutingInput prepare_routing(const Tensor& input, const Moe& weights,
        std::int64_t projection_rows = 0) const;
    virtual Tensor router_logits(const Tensor& input, const Tensor& weight,
        std::int64_t projection_rows = 0) const {
        return ops::Ffn::project(input, weight, projection_rows);
    }
    virtual ops::SelectedExperts select_experts(const Tensor& logits, const Moe& weights) const {
        return ops::topk(logits, weights.top_k, weights.routing);
    }
    // Placement, as the layer loop sets it for CPU-offloaded layers.
    ::tyloi::Device device;
    tyloi::models::qwen4::Config config;
    tyloi::ops::Residual attention_gr, ffn_gr;
    tyloi::models::Ffn ffn;
    std::unique_ptr<tyloi::ops::Gdn> gdn;
    std::unique_ptr<tyloi::ops::Qsa> qsa;
    std::unique_ptr<Ple> ple;
};

using LayerFactory = std::unique_ptr<Layer> (*)();

Tensor feed_forward(const Layer& weights, const Tensor& input,
                    std::int64_t projection_rows = 0, std::int64_t prefill_offset = 0,
                    std::int64_t prefill_rows = 0, ops::MoeExecution execution = {});

Tensor forward(const Layer& weights, LayerState& request,
                    Tensor x, const Tensor& ids,
                    const Tensor& positions, const Tensor& full_positions,
                    int64_t confirmed = 0, const Tensor& host_ids = {},
                    std::int64_t prefill_offset = 0, std::int64_t prefill_rows = 0,
                    Tensor* attention_input = nullptr,
                    const ops::Residual::Result* previous = nullptr, ops::Residual::Result* deferred = nullptr);

Tensor prefill_ple(const Layer& weights, LayerState& request,
                        Tensor x, const Tensor& ids, const Tensor& host_ids);

Tensor prefill_attention_core(const Layer& weights, LayerState& request,
                                   const Tensor& input, const Tensor& positions,
                                   const Tensor& full_positions);

/** Prepare the attention and residual inputs used by layer-major prefill. */
tyloi::ops::Residual::Result prefill_attention(const Layer& weights, LayerState& request,
                                        Tensor x, const Tensor& ids,
                                        const Tensor& host_ids, const Tensor& positions,
                                        const Tensor& full_positions, Tensor* attention_input = nullptr);

} // namespace tyloi::models::qwen4
