#include "engine/models/source/model.h"
#include "engine/models/load.h"
#include "engine/ops/ops.h"
#include "engine/models/minicpmo45/model.h"
#include "engine/backends/cuda/ops/rope/rope.h"
#include "engine/models/common/load.h"
#include "engine/weights/loader.h"
#include "engine/models/source/model_graph.h"
#include "engine/models/minicpmo45/state.h"
#include "engine/models/minicpmo45/forward.h"
#include <algorithm>

#include <iostream>
#include <stdexcept>
#include <utility>

namespace tyloi::cuda::minicpmo45 {

tyloi::models::Info Model::info() const { return tyloi::models::model_info(metadata); }
models::ModelCapabilities Model::capabilities() const {
    return {graph.architecture, graph.has_component("text"), false, false, false, false, false, false, "model-graph"};
}
tyloi::engine::Metrics Model::metrics() const {
    return {{"kv_memory_supported", 0.0},
            {"kv_quantization_supported", 0.0},
            {"kv_quantization_bits", 0.0},
            {"vision_declared", double(graph.has_component("vision"))},
            {"vision_supported", 0.0},
            {"vision_available", 0.0},
            {"mtp_declared", double(graph.has_component("predictor"))},
            {"mtp_supported", 0.0},
            {"mtp_available", 0.0}};
}

Model read(std::shared_ptr<const tyloi::ModelSource> source, std::string_view definition, int64_t context) {
    ::tyloi::models::validate_model_source(*source);
    Model model;
    model.source = std::move(source);
    model.graph = tyloi::models::graph(*model.source);
    if (model.graph.backbone != "minicpmo_tts")
        throw std::runtime_error("MiniCPM TTS loading requires the minicpmo_tts backbone");
    auto& config = model.config;
    config = tyloi::models::ModelConfig::from_json(definition);
    if (config.num_hidden_layers != model.graph.topology.text_layers)
        throw std::runtime_error("model graph/config text-layer topology mismatch");
    if (context > 0) {
        if (context > config.max_position_embeddings)
            throw std::runtime_error("--ctx-size exceeds max_position_embeddings");
        config.max_position_embeddings = context;
    }
    for (const auto& type : config.layer_types)
        if (type != "full_attention")
            throw std::runtime_error("unsupported MiniCPM layer type: " + type);
    auto& metadata = model.metadata;
    metadata.vocab_size = config.vocab_size;
    metadata.hidden_size = config.hidden_size;
    metadata.num_hidden_layers = config.num_hidden_layers;
    metadata.num_attention_heads = config.num_attention_heads;
    metadata.num_key_value_heads = config.num_key_value_heads;
    metadata.head_dim = config.head_dim;
    metadata.max_position_embeddings = config.max_position_embeddings;
    metadata.rotary_dim = config.rotary_dim;
    metadata.rope_base = config.rope_base;
    metadata.rms_norm_eps = config.rms_norm_eps;
    metadata.norm_weight_offset = 1.0;
    metadata.tie_word_embeddings = config.tie_word_embeddings;
    metadata.model_type = config.model_type;
    metadata.layer_types = config.layer_types;
    return model;
}

void load(Model& model, const tyloi::weights::Loader& weights, const LayerPlacementConfig& placement, int cpu_layers,
          const tyloi::ops::YarnScaling& yarn) {
    const auto& config = model.config;
    MfqCudaGuard guard(weights.placement.target.index);
    const auto make_rope = [&](::tyloi::Device device) {
        RopeCache rope(config.max_position_embeddings, config.rotary_dim, config.rope_base, 0, -1, device, false, yarn);

        return rope.view();
    };
    model.rope = make_rope(::tyloi::Device(::tyloi::kCUDA, weights.placement.target.index));
    if (cpu_layers > 0)
        model.cpu_rope = make_rope(::tyloi::Device(::tyloi::kCPU));
    if (placement.enabled())
        for (int device : placement.devices) {
            MfqCudaGuard device_guard(device);
            model.device_ropes.emplace(device, make_rope(::tyloi::Device(::tyloi::kCUDA, device)));
        }
    const bool separate = !config.tie_word_embeddings && weights.has("model.output.weight");
    model.embed = weights.embedding("model.token_embedding.weight", separate);
    model.output_norm = weights.tensor("model.output_norm.weight");
    model.lm_head = separate ? weights.weight("model.output.weight", TensorParallelAxis::Output)
                    : weights.placement.tensor.enabled()
                        ? weights.weight("model.token_embedding.weight", TensorParallelAxis::Output)
                        : model.embed;
    model.layers.reserve(config.num_hidden_layers);
    for (int index = 0; index < config.num_hidden_layers; ++index) {
        const auto progress = weights.track_layer(index, config.num_hidden_layers);
        auto& layer = model.layers.emplace_back();
        layer.device = placement.device_for_layer(index);
        layer.cpu = index < cpu_layers;
        MfqCudaGuard layer_guard(layer.device);
        std::cerr << "loading layer " << index << " full_attention " << (layer.cpu ? "CPU" : "CUDA") << '\n';
        const auto placed = weights.for_layer(layer.cpu ? ::tyloi::Device(::tyloi::kCPU)
                                                        : ::tyloi::Device(::tyloi::kCUDA, layer.device));
        TransformerWeightLoader loader{placed};
        const auto prefix = "model.block." + std::to_string(index) + ".";
        tyloi::models::load_attention_mixer(layer.attention, loader, config, index, prefix, 1.0);
        layer.ffn_norm = placed.tensor(prefix + "mlp.norm.weight");
        layer.ffn =
            tyloi::models::load_dense_ffn(loader, config, prefix + "mlp.", tyloi::models::DenseFfnRole::target_layer);
    }
}

void load(std::unique_ptr<tyloi::models::CausalModel>& owner, std::shared_ptr<const tyloi::ModelSource> source,
          std::string_view definition, const tyloi::weights::Loader& weights, LayerPlacementConfig& placement,
          const tyloi::models::LoadOptions& options) {
    owner = std::make_unique<Model>(read(std::move(source), definition, options.context));
    auto* model = static_cast<Model*>(owner.get());
    if (options.expert_parallel)
        throw std::runtime_error("--expert-parallel requires a model with routed experts");
    placement.prepare(model->config.num_hidden_layers);
    const int cpu_layers =
        options.gpu_layers < 0
            ? 0
            : static_cast<int>(std::max<int64_t>(model->config.num_hidden_layers - options.gpu_layers, 0));
    if (cpu_layers > 0 && (weights.placement.tensor.enabled() || placement.enabled()))
        throw std::runtime_error("--n-gpu-layers cannot be combined with tensor/expert/layer parallelism");
    load(*model, weights, placement, cpu_layers, options.yarn);
}

} // namespace tyloi::cuda::minicpmo45
