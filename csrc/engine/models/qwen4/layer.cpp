#include "engine/models/qwen4/layer.h"
#include "engine/weights/moe/spec.h"

#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::models::qwen4 {

LayerState::LayerState(const Layer& layer) {
    if (layer.qsa)
        qsa = std::make_unique<tyloi::ops::Qsa::State>(*layer.qsa);
}

void LayerState::reset(const Layer& layer) {
    if (layer.gdn)
        layer.gdn->reset(gdn, retain_graph_storage);
    if (layer.qsa)
        layer.qsa->reset(*qsa, retain_graph_storage);
    if (layer.ple)
        layer.ple->reset(ple, retain_graph_storage);
}

void LayerState::commit(const Layer& layer) {
    if (layer.gdn)
        layer.gdn->commit(gdn);
    if (layer.ple)
        layer.ple->commit(ple);
}

void LayerState::rollback(const Layer& layer, std::int64_t keep, bool recorded_committed) {
    if (layer.gdn && (!recorded_committed || gdn.saved_conv.defined()))
        layer.gdn->rollback(gdn, keep);
    if (layer.qsa)
        layer.qsa->truncate(*qsa, keep);
    if (layer.ple)
        layer.ple->rollback(ple, keep);
}

std::vector<tensor::Tensor*> LayerState::graph_state(const Layer& layer) {
    std::vector<tensor::Tensor*> result;
    if (layer.gdn)
        for (auto* value : layer.gdn->graph_state(gdn))
            if (value->defined())
                result.push_back(value);
    if (layer.ple)
        for (auto* value : layer.ple->graph_state(ple))
            if (value->defined())
                result.push_back(value);
    return result;
}

Layer::RoutingInput Layer::prepare_routing(const tensor::Tensor& input, const Moe& weights,
                                           std::int64_t projection_rows) const {
    auto source = ops::contiguous(ops::cast(ops::reshape(input, {-1, input.size(-1)}),
                                            ops::Ffn::input_type(weights.gate_up.front(), input.scalar_type())));
    auto logits = router_logits(source, weights.router, projection_rows);
    return {std::move(source), std::move(logits)};
}

tensor::Tensor feed_forward(const Layer& layer, const tensor::Tensor& input, std::int64_t projection_rows,
                            std::int64_t prefill_offset, std::int64_t prefill_rows, ops::MoeExecution execution) {
    const auto& ffn = layer.ffn;
    if (const auto* dense = std::get_if<Mlp>(&ffn))
        return mlp(*dense, input);
    const auto& weights = std::get<Moe>(ffn);
    if (!input || input.dim() < 2 || weights.gate_up.empty() || !weights.router ||
        input.size(-1) != weights.router.size(1))
        throw std::invalid_argument("invalid Qwen4 FFN input");
    std::vector<std::int64_t> shape;
    for (std::int64_t axis = 0; axis < input.dim(); ++axis)
        shape.push_back(input.size(axis));
    if (weights.fused)
        if (auto output = weights.fused->forward(ops::reshape(input, {-1, input.size(-1)}), execution))
            return ops::reshape(*output, shape);
    auto [source, logits] = layer.prepare_routing(input, weights, projection_rows);
    auto selected = layer.select_experts(logits, weights);
    tyloi::weights::ExpertBatch batch(weights.gate_up, weights.down, selected.ids, prefill_offset,
                                      prefill_rows ? prefill_rows : source.size(0), weights.activation,
                                      prefill_rows != 0);
    ops::ExpertSpec spec{weights.activation, weights.swiglu_limit, weights.layer};
    layer.configure_experts(spec);
    auto output = ops::Ffn::routed_shared(source, selected.weights, batch, weights.shared.gate_up(),
                                          weights.shared.down(), source, weights.shared_gate, spec, projection_rows);
    return ops::reshape(output, shape);
}

tensor::Tensor forward(const Layer& weights, LayerState& request, tensor::Tensor x, const tensor::Tensor& ids,
                       const tensor::Tensor& positions, const tensor::Tensor& full_positions, int64_t confirmed,
                       const tensor::Tensor& host_ids, std::int64_t prefill_offset, std::int64_t prefill_rows,
                       tensor::Tensor* attention_input, const ops::Residual::Result* previous,
                       ops::Residual::Result* deferred) {
    request.retained_prefix = confirmed > 0 && ids.size(1) <= 8;
    const auto device = weights.device;
    if (weights.ple) {
        ::tyloi::ops::ProfileRange range("prefill.ple", device);
        auto ple =
            weights.ple->forward(request.ple, x, ids, true, confirmed, host_ids, full_positions.size(-1) - ids.size(1));
        range.finish();
        x = tyloi::ops::add(x, ple);
    }
    tyloi::ops::Residual::Result attention_mix;
    {
        ::tyloi::ops::ProfileRange range("prefill.gr_attention", device);
        attention_mix = previous ? weights.attention_gr.pre_after(x, previous->residual, previous->gate)
                                 : weights.attention_gr.pre(x);
        range.finish();
    }
    if (attention_input)
        *attention_input = attention_mix.mixed;
    tensor::Tensor attention_output;
    {
        ::tyloi::ops::ProfileRange range(weights.gdn ? "prefill.gdn" : "prefill.qsa", device);
        attention_output =
            weights.gdn ? weights.gdn->forward(request.gdn, attention_mix.mixed, true, confirmed,
                                               full_positions.size(-1) - ids.size(1))
                        : weights.qsa->forward(*request.qsa, attention_mix.mixed, positions, full_positions, true);
        range.finish();
    }
    tyloi::ops::Residual::Result ffn_mix;
    {
        ::tyloi::ops::ProfileRange range("prefill.gr_ffn_pre", device);
        ffn_mix = weights.ffn_gr.pre_after(attention_output, attention_mix.residual, attention_mix.gate);
        range.finish();
    }
    attention_output = {};
    tensor::Tensor ffn_output;
    {
        ::tyloi::ops::ProfileRange range("prefill.ffn", device);
        ffn_output = feed_forward(weights, ffn_mix.mixed, 0, prefill_offset, prefill_rows, {confirmed > 0, false});
        range.finish();
    }
    if (deferred) {
        *deferred = std::move(ffn_mix);
        return ffn_output;
    }
    ::tyloi::ops::ProfileRange range("prefill.gr_ffn_post", device);
    auto output = weights.ffn_gr.post(ffn_output, ffn_mix.residual, ffn_mix.gate);
    range.finish();
    return output;
}

tensor::Tensor prefill_ple(const Layer& weights, LayerState& request, tensor::Tensor x, const tensor::Tensor& ids,
                           const tensor::Tensor& host_ids) {
    if (weights.ple) {
        ::tyloi::ops::ProfileRange range("prefill.ple", weights.device);
        auto ple = weights.ple->forward(request.ple, x, ids, true, 0, host_ids);
        range.finish();
        x = tyloi::ops::add(x, ple);
    }
    return x;
}

tensor::Tensor prefill_attention_core(const Layer& weights, LayerState& request, const tensor::Tensor& input,
                                      const tensor::Tensor& positions, const tensor::Tensor& full_positions) {
    ::tyloi::ops::ProfileRange range(weights.gdn ? "prefill.gdn" : "prefill.qsa", weights.device);
    auto output = weights.gdn ? weights.gdn->forward(request.gdn, input, true, 0)
                              : weights.qsa->forward(*request.qsa, input, positions, full_positions, true);
    range.finish();
    return output;
}

tyloi::ops::Residual::Result prefill_attention(const Layer& weights, LayerState& request, tensor::Tensor x,
                                               const tensor::Tensor& ids, const tensor::Tensor& host_ids,
                                               const tensor::Tensor& positions, const tensor::Tensor& full_positions,
                                               tensor::Tensor* attention_input) {
    const auto device = weights.device;
    x = prefill_ple(weights, request, std::move(x), ids, host_ids);
    tyloi::ops::Residual::Result mix;
    {
        ::tyloi::ops::ProfileRange range("prefill.gr_attention", device);
        mix = weights.attention_gr.pre(x);
        range.finish();
    }
    if (attention_input)
        *attention_input = mix.mixed;
    auto attention_output = prefill_attention_core(weights, request, mix.mixed, positions, full_positions);
    ::tyloi::ops::ProfileRange range("prefill.gr_ffn_pre", device);
    auto output = weights.ffn_gr.pre_after(attention_output, mix.residual, mix.gate);
    range.finish();
    return output;
}

} // namespace tyloi::models::qwen4
