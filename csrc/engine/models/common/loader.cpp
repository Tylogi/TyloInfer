#include "engine/models/common/load.h"
#include "engine/models/common/mlp.h"
#include "engine/models/common/attention.h"
#include "engine/residency.h"
#include "engine/weights/loader.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <cmath>
#include <memory>
#include <stdexcept>
#include <string>
#include "engine/weights/source/meta.h"

namespace tyloi::models {

namespace {
void load_important_branch(const tyloi::weights::Loader& weights, int64_t hidden_size, int64_t intermediate_size,
                           Mlp& f, const std::string& down_name, const std::string& gate_name,
                           const std::string& up_name) {
    const std::string down_high = down_name + ".in_high";
    const std::string gate_high = gate_name + ".in_high";
    const std::string up_high = up_name + ".in_high";
    const bool has_down = tyloi::weights::has_tensor(weights.source, down_high);
    const bool has_gate = tyloi::weights::has_tensor(weights.source, gate_high);
    const bool has_up = tyloi::weights::has_tensor(weights.source, up_high);
    if (!has_down && !has_gate && !has_up) {
        return;
    }
    if (!has_down || !has_gate || !has_up) {
        throw std::runtime_error("important-neuron FFN requires matching gate/up/down .in_high records");
    }
    auto high = std::make_unique<Mlp>();
    high->down() = weights.weight(down_high, weights::TensorParallelAxis::Input);
    high->gate_up() = weights.gate_up({gate_high, up_high}, high->down());
    high->swiglu_limit = f.swiglu_limit;
    high->activation = f.activation;

    if (f.gate_up().size() != 2 || high->gate_up().size() != 2 || f.gate_up()[0].size(0) != f.gate_up()[1].size(0) ||
        high->gate_up()[0].size(0) != high->gate_up()[1].size(0) || f.down().size(0) != hidden_size ||
        high->down().size(0) != hidden_size || f.down().size(1) != f.gate_up()[0].size(0) ||
        high->down().size(1) != high->gate_up()[0].size(0) ||
        f.down().size(1) + high->down().size(1) != intermediate_size) {
        throw std::runtime_error("important-neuron FFN tensor shapes disagree with model config");
    }
    f.important_neurons = std::move(high);
}
} // namespace

Mlp assemble_mlp(const weights::Loader& weights, Mlp mlp, DenseFfnRole role) {
    if (role == DenseFfnRole::target_layer)
        weights.residency.register_dense(mlp.projections);
    return mlp;
}

std::string configure_yarn(tyloi::ops::YarnScaling& yarn, bool extend, std::string definition,
                           std::string_view backbone, int64_t context) {
    yarn = {};
    if (extend) {
        if (backbone != "qwen3_5" && backbone != "qwen4_exp" && backbone != "qwen4" && backbone != "qwen4_moe")
            throw std::invalid_argument("YaRN extension requires a Qwen model");
        auto config = tyloi::weights::Metadata::parse(definition);
        auto& text = config.contains("text_config")       ? config["text_config"]
                     : config.contains("language_config") ? config["language_config"]
                                                          : config;
        auto rope = text.value("rope_parameters", text.value("rope_scaling", tyloi::weights::Metadata::object()));
        if (rope.contains("full_attention"))
            rope = tyloi::weights::Metadata(rope.at("full_attention"));
        auto native = text.value("max_position_embeddings", int64_t(0));
        const auto kind = rope.value("rope_type", rope.value("type", std::string("default")));
        if (kind == "yarn")
            native = rope.value("original_max_position_embeddings", native);
        const auto maximum = rope.value("factor", 4.0);
        if ((kind != "default" && kind != "yarn") || native <= 0 || !std::isfinite(maximum) || maximum < 1 ||
            context > std::floor(native * maximum))
            throw std::invalid_argument("context exceeds Qwen YaRN limit");
        yarn.original_context = native;
        yarn.factor = std::max(1.0, double(context) / native);
        yarn.beta_fast = rope.value("beta_fast", 32.0);
        yarn.beta_slow = rope.value("beta_slow", 1.0);
        if (yarn.enabled())
            text["max_position_embeddings"] = context;
        definition = config.dump();
    }
    return definition;
}

void validate_native_placement(const weights::ParallelConfig& tensor, const weights::LayerPlacementConfig& layers,
                               int gpu_layers) {
    if (tensor.enabled() || layers.enabled() || gpu_layers >= 0)
        throw std::runtime_error("native attention adapter supports expert parallelism, but "
                                 "tensor/layer parallelism and offload require a different placement path");
}

} // namespace tyloi::models

tyloi::tensor::Tensor TransformerWeightLoader::dense(const std::string& name) const { return weights.tensor(name); }
tyloi::tensor::Tensor TransformerWeightLoader::linear(const std::string& name) const { return weights.weight(name); }
bool TransformerWeightLoader::has(const std::string& name) const {
    return tyloi::weights::has_tensor(weights.source, name);
}
tyloi::tensor::Tensor TransformerWeightLoader::router_parameter(const std::string& name) const {
    if (keep_quantized_router && name.ends_with("router.weight") &&
        tyloi::weights::require_tensor(weights.source, name).dtype == "TQ")
        return linear(name);
    auto value = weights.tensor(name);
    auto converted = tyloi::ops::cast(value, tyloi::tensor::kFloat32);
    return tyloi::ops::contiguous(converted);
}
std::vector<tyloi::tensor::Tensor> TransformerWeightLoader::projections(const std::vector<std::string>& names) const {
    return weights.group(names);
}
std::vector<tyloi::tensor::Tensor> TransformerWeightLoader::gate_up(const std::vector<std::string>& names,
                                                                    const tyloi::tensor::Tensor& down) const {
    return weights.gate_up(names, down, shared_gate_up_compatible_prefix, preserve_projection_boundaries);
}
void TransformerWeightLoader::qkv(tyloi::models::FullAttention& block, const std::vector<std::string>& names) const {
    const bool mirror_kv =
        block.attention_output_gate && weights.options.mirror_attention_kv &&
        tyloi::weights::is_quant_dtype(tyloi::weights::require_tensor(weights.source, names[1]).dtype) &&
        tyloi::weights::is_quant_dtype(tyloi::weights::require_tensor(weights.source, names[2]).dtype);
    if (mirror_kv) {
        block.split_q_kv_projections = true;
        block.q_projection = weights.weight(names[0]);
        block.k_projection = weights.weight(names[1], tyloi::weights::TensorParallelAxis::Mirrored);
        block.v_projection = weights.weight(names[2], tyloi::weights::TensorParallelAxis::Mirrored);
    } else {
        block.qkv = weights.group(names, 2, nullptr, preserve_projection_boundaries);
    }
}
void TransformerWeightLoader::output(tyloi::models::FullAttention& block, const std::string& name) const {
    block.o = weights.weight(name);
}
void TransformerWeightLoader::important_neurons(int64_t hidden, int64_t intermediate, tyloi::models::Mlp& ffn,
                                                const std::string& down, const std::string& gate,
                                                const std::string& up) const {
    tyloi::models::load_important_branch(weights, hidden, intermediate, ffn, down, gate, up);
}
tyloi::tensor::Tensor TransformerWeightLoader::expert(tyloi::models::ExpertProjection projection,
                                                      const std::string& name, int layer) const {
    using Role = tyloi::models::ExpertProjection;
    const auto& record = tyloi::weights::require_tensor(weights.source, name);
    const char* role = nullptr;
    switch (projection) {
    case Role::gate:
        role = "gate";
        break;
    case Role::up:
        role = "up";
        break;
    case Role::gate_up:
        role = "gate_up";
        break;
    case Role::down:
        role = "down";
        break;
    }
    if (record.dtype == "F32" || record.dtype == "F16" || record.dtype == "BF16") {
        if (weights.placement.target.is_cuda())
            return weights.experts(name, true, layer, role, cpu_offloaded);
        if (cpu_offloaded)
            throw std::runtime_error("CPU-offloaded MoE cannot materialize a dense expert bank at layer " +
                                     std::to_string(layer));
        if (projection == Role::gate_up)
            throw std::runtime_error("dense fused Gate/Up expert banks require separate Gate and Up records at layer " +
                                     std::to_string(layer));
        auto bank = weights.native(name);
        if (bank.dim() != 3)
            throw std::runtime_error("dense routed expert tensor must be [experts,out,in]: " + name);
        return bank;
    }

    if (record.dtype == "TQ" || record.dtype == "MLX-AFFINE" || record.dtype.starts_with("GGUF_"))
        return weights.experts(name, true, layer, role, cpu_offloaded);

    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}
tyloi::tensor::Tensor TransformerWeightLoader::headwise(const std::string& name) const {
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}
