#pragma once

#include "engine/models/source/model_config.h"
#include "engine/models/common/ffn.h"
#include "engine/ops/ops.h"
#include "engine/weights/layout/prefetch.h"

#include <memory>
#include <string>
#include <string_view>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::weights {
struct Loader;
}

namespace tyloi::models {

enum class ExpertProjection { gate, up, gate_up, down };
enum class DenseFfnRole { target_layer, shared_expert, predictor, auxiliary };

Mlp assemble_mlp(const weights::Loader& weights, Mlp mlp, DenseFfnRole role);

// Canonical parameter relationships are shared; the loader materializes native
// weights and chooses packing, projection fusion and device placement.
template <class Loader>
Mlp load_dense_ffn(Loader& ops, const ModelConfig& config, const std::string& prefix, DenseFfnRole role) {
    const weights::Resident resident(weights::Resident::Kind::dense_weight);
    Mlp result;
    const auto down = prefix + "down.weight", gate = prefix + "gate.weight", up = prefix + "up.weight";
    result.down() = ops.linear(down);
    result.gate_up() = ops.gate_up({gate, up}, result.down());
    ops.important_neurons(config.hidden_size, config.intermediate_size, result, down, gate, up);
    return assemble_mlp(ops.weights, std::move(result), role);
}

template <class Loader> bool split_experts(Loader& ops, const std::string& prefix, int layer) {
    const bool split = ops.has(prefix + "experts.gate.weight");
    const bool fused = ops.has(prefix + "experts.gate_up.weight");
    if (split != ops.has(prefix + "experts.up.weight") || fused == split || !ops.has(prefix + "experts.down.weight"))
        throw std::runtime_error("routed MoE requires Down and exactly one fused or split "
                                 "Gate/Up representation at layer " +
                                 std::to_string(layer));
    return split;
}

template <class Loader> bool has_moe_latent(Loader& ops, const std::string& prefix, int layer) {
    const bool has_in = ops.has(prefix + "latent.down.weight");
    if (has_in != ops.has(prefix + "latent.up.weight"))
        throw std::runtime_error("latent MoE requires both Down and Up latent projections at layer " +
                                 std::to_string(layer));
    return has_in;
}

// Routed banks may be gated (gate/up or fused gate_up) or ungated (up only).
// An ungated expert's activation is relu^2, never a gate projection alias.
template <class Loader>
Moe load_moe_weights(Loader& ops, const std::string& prefix, int layer, bool router_bias_required = false,
                     bool ungated_experts = false, bool ungated_shared = false) {
    const auto gate_up = prefix + "experts.gate_up.weight", gate = prefix + "experts.gate.weight",
               up = prefix + "experts.up.weight", down = prefix + "experts.down.weight";
    const bool has_up = ops.has(up), has_down = ops.has(down);
    const bool has_gate = ops.has(gate), has_gate_up = ops.has(gate_up);
    Moe result;
    result.layer = layer;
    if (ungated_experts) {
        if (!has_up || !has_down || has_gate || has_gate_up)
            throw std::runtime_error("ungated routed MoE requires only Up and Down at layer " + std::to_string(layer));
        // Up is the sole routed projection and relu-squared supplies its activation.
        result.gate_up = {ops.expert(ExpertProjection::up, up, layer)};
        result.activation = tyloi::ops::MlpActivation::relu_squared;
    } else {
        const bool split = split_experts(ops, prefix, layer);
        if (split) {
            result.gate_up = {ops.expert(ExpertProjection::gate, gate, layer),
                              ops.expert(ExpertProjection::up, up, layer)};
        } else {
            result.gate_up = {ops.expert(ExpertProjection::gate_up, gate_up, layer)};
        }
    }
    result.down = ops.expert(ExpertProjection::down, down, layer);
    const auto latent_in = prefix + "latent.down.weight";
    const auto latent_out = prefix + "latent.up.weight";
    if (has_moe_latent(ops, prefix, layer)) {
        result.latent_in = ops.linear(latent_in);
        result.latent_out = ops.linear(latent_out);
    }
    result.router = ops.router_parameter(prefix + "router.weight");
    if (router_bias_required || ops.has(prefix + "router.bias"))
        result.router_bias = ops.router_parameter(prefix + "router.bias");
    result.shared.down() = ops.linear(prefix + "shared_expert.down.weight");
    const auto shared_gate = prefix + "shared_expert.gate.weight";
    const auto shared_up = prefix + "shared_expert.up.weight";
    if (ungated_shared) {
        if (ops.has(shared_gate) || !ops.has(shared_up))
            throw std::runtime_error("ungated shared expert requires Up without a Gate at layer " +
                                     std::to_string(layer));
        result.shared.activation = tyloi::ops::MlpActivation::relu_squared;
        result.shared.gate_up() = ops.gate_up({shared_up}, result.shared.down());
    } else {
        result.shared.gate_up() = ops.gate_up({shared_gate, shared_up}, result.shared.down());
    }
    return result;
}

// Geometry and projections of one canonical attention mixer. Blocks that also
// carry a separate FFN norm load it through their own adapter.
template <class Block, class Loader>
void load_attention_mixer(Block& block, Loader& ops, const ModelConfig& config, int layer, const std::string& prefix,
                          double norm_offset, bool output_gate = false) {
    block.layer = layer;
    block.attention_heads = config.num_attention_heads;
    block.kv_heads = config.num_key_value_heads;
    block.attention_head_dim = config.head_dim;
    block.max_position_embeddings = config.max_position_embeddings;
    block.rms_norm_eps = config.rms_norm_eps;
    block.norm_weight_offset = norm_offset;
    block.attention_output_gate = output_gate;
    block.no_rope = config.positional_encoding == PositionalEncoding::none;
    block.attn_norm = tensor::Tensor(ops.dense(prefix + "attention.norm.weight"));
    const auto attention = prefix + "attention.";
    ops.qkv(block, {attention + "query.weight", attention + "key.weight", attention + "value.weight"});
    ops.output(block, attention + "output.weight");
    if (ops.has(attention + "query_norm.weight"))
        block.q_norm = tensor::Tensor(ops.dense(attention + "query_norm.weight"));
    if (ops.has(attention + "key_norm.weight"))
        block.k_norm = tensor::Tensor(ops.dense(attention + "key_norm.weight"));
}

template <class Block, class Loader>
void load_full_attention(Block& block, Loader& ops, const ModelConfig& config, int layer, const std::string& prefix,
                         double norm_offset, bool output_gate = false) {
    load_attention_mixer(block, ops, config, layer, prefix, norm_offset, output_gate);
    block.ffn_norm = ops.dense(prefix + "mlp.norm.weight");
}

} // namespace tyloi::models

namespace tyloi::weights {
struct ParallelConfig;
struct LayerPlacementConfig;
} // namespace tyloi::weights
namespace tyloi {
class ModelSource;
}
namespace tyloi::models {
struct FullAttention;
}

struct TransformerWeightLoader {
    const tyloi::weights::Loader& weights;
    bool preserve_projection_boundaries = false;
    bool cpu_offloaded = false;
    std::size_t shared_gate_up_compatible_prefix = 2;
    bool keep_quantized_router = false;

    bool has(const std::string& name) const;
    tyloi::tensor::Tensor dense(const std::string& name) const;
    tyloi::tensor::Tensor router_parameter(const std::string& name) const;
    tyloi::tensor::Tensor linear(const std::string& name) const;
    std::vector<tyloi::tensor::Tensor> projections(const std::vector<std::string>& names) const;
    std::vector<tyloi::tensor::Tensor> gate_up(const std::vector<std::string>& names,
                                               const tyloi::tensor::Tensor& down) const;
    void qkv(tyloi::models::FullAttention& attention, const std::vector<std::string>& names) const;
    void output(tyloi::models::FullAttention& attention, const std::string& name) const;
    void important_neurons(int64_t hidden, int64_t intermediate, tyloi::models::Mlp& ffn, const std::string& down,
                           const std::string& gate, const std::string& up) const;
    tyloi::tensor::Tensor expert(tyloi::models::ExpertProjection projection, const std::string& name, int layer) const;
    tyloi::tensor::Tensor headwise(const std::string& name) const;
    static std::vector<std::int64_t> shape(const tyloi::tensor::DenseTensor& value);
    static int64_t elements(const tyloi::tensor::DenseTensor& value);
    static auto shape(const tyloi::tensor::Tensor& value) {
        std::vector<int64_t> result;
        if (value)
            for (int64_t i = 0; i < value.dim(); ++i)
                result.push_back(value.size(i));
        return result;
    }
    static int64_t elements(const tyloi::tensor::Tensor& value) { return value ? value.numel() : 0; }
};
struct MoeWeightLoadOptions {
    int layer;
    bool cpu_offloaded = false;
    bool router_bias_required = false;
    bool ungated_experts = false;
    bool ungated_shared = false;
    std::size_t shared_gate_up_compatible_prefix = 2;
};

tyloi::models::Moe load_moe_weights(const tyloi::weights::Loader& weights, std::string_view prefix,
                                    const MoeWeightLoadOptions& options);

namespace tyloi::models {

std::string configure_yarn(tyloi::ops::YarnScaling& yarn, bool extend, std::string definition,
                           std::string_view backbone, int64_t context);

void validate_native_placement(const weights::ParallelConfig&, const weights::LayerPlacementConfig&, int gpu_layers);

} // namespace tyloi::models
