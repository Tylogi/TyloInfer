#include "engine/models/source/model.h"
#include "engine/ops/ops.h"
#include "engine/ops/mhc.h"
#include "engine/models/qwen35/load.h"
#include "engine/weights/memory.h"

#include "engine/models/qwen35/config.h"
#include "engine/models/metadata.h"
#include "engine/models/qwen35/mtp.h"
#include "engine/models/qwen35/weights.h"

#include "engine/models/common/load.h"
#include "engine/models/load.h"
#include "engine/models/source/model_graph.h"
#include "engine/weights/loader.h"
#include "engine/weights/moe/spec.h"
#include "engine/residency.h"
#include "engine/weights/source/source.h"

#if TYLOINFER_HAS_CUDA
#include "engine/backends/cuda/native/device.h"
#endif
#include "engine/models/dflash2/load.h"

#include <algorithm>
#include <iostream>
#include <map>
#include <optional>
#include <stdexcept>
#include <utility>

namespace tyloi::models::qwen35 {
namespace {

models::CausalLmMetadata metadata_from_config(const Config& config) {
    models::CausalLmMetadata metadata;
    metadata.vocab_size = config.vocab_size;
    metadata.hidden_size = config.hidden_size;
    metadata.num_hidden_layers = config.num_hidden_layers;
    metadata.num_attention_heads = config.num_attention_heads;
    metadata.num_key_value_heads = config.num_key_value_heads;
    metadata.head_dim = config.head_dim;
    metadata.max_position_embeddings = config.max_position_embeddings;
    metadata.rotary_dim = config.rotary_dim;
    metadata.num_experts = config.num_experts;
    metadata.rope_base = config.rope_base;
    metadata.rms_norm_eps = config.rms_norm_eps;
    metadata.norm_weight_offset = config.legacy_tensor_layout.norm_weight_offset;
    metadata.tie_word_embeddings = config.tie_word_embeddings;
    metadata.model_type = config.model_type;
    metadata.layer_types = config.layer_types;
    return metadata;
}

struct LayerLoader : TransformerWeightLoader {
    bool mirror_scalars = true;

    void linear_projections(::tyloi::models::LinearAttention& attention,
                            const tyloi::models::qwen35::LinearWeightNames& names, bool split_qkv) const {
        const auto dense_group = [&](std::initializer_list<std::pair<std::string, int64_t>> names) {
            std::vector<tensor::Tensor> parts;
            for (const auto& [name, rows] : names) {
                auto weight = weights.tensor(name);
                if (weight.dim() != 2)
                    throw std::runtime_error("dense linear group expects 2D weights");
                if (weight.size(0) != rows)
                    throw std::runtime_error("dense linear group output width mismatch");
                if (!parts.empty() && weight.size(1) != parts.front().size(1))
                    throw std::runtime_error("cannot group dense tensors with different input width");
                parts.push_back(tyloi::ops::cast(weight, tensor::kFloat32));
            }
            return tyloi::ops::contiguous(tyloi::ops::cat(parts, 0));
        };
        if (split_qkv) {
            attention.split_in_proj = true;
            attention.qkv_proj = weights.group({names.qk, names.value});
            if (weights::is_quant_dtype(weights::require_tensor(weights.source, names.gate).dtype)) {
                attention.z_proj = weights.weight(names.gate);
                const bool alpha_quant =
                    weights::is_quant_dtype(weights::require_tensor(weights.source, names.alpha).dtype);
                const bool beta_quant =
                    weights::is_quant_dtype(weights::require_tensor(weights.source, names.beta).dtype);
                if (alpha_quant != beta_quant)
                    throw std::runtime_error("linear_attn alpha/beta must use the same storage kind");
                attention.ab_is_nint = alpha_quant;
                if (attention.ab_is_nint) {
                    const auto scalar_axis =
                        mirror_scalars
                            ? std::optional<weights::TensorParallelAxis>(weights::TensorParallelAxis::Mirrored)
                            : std::nullopt;
                    if (mirror_scalars && weights.placement.tensor.enabled()) {
                        attention.ab_nint_proj = {weights.weight(names.alpha, scalar_axis),
                                                  weights.weight(names.beta, scalar_axis)};
                    } else {
                        attention.ab_nint_proj = weights.group({names.alpha, names.beta});
                    }
                } else {
                    attention.ab_proj =
                        dense_group({{names.alpha, attention.value_heads}, {names.beta, attention.value_heads}});
                }
            } else {
                attention.split_dense_zab = true;
                attention.zab_proj = dense_group({{names.gate, attention.value_heads * attention.value_dim},
                                                  {names.alpha, attention.value_heads},
                                                  {names.beta, attention.value_heads}});
            }
            return;
        }

        const bool alpha_quant = weights::is_quant_dtype(weights::require_tensor(weights.source, names.alpha).dtype);
        const bool beta_quant = weights::is_quant_dtype(weights::require_tensor(weights.source, names.beta).dtype);
        if (alpha_quant != beta_quant)
            throw std::runtime_error("linear_attention alpha/beta must use the same storage kind");
        if (alpha_quant) {
            attention.in_proj = weights.group({names.qkv, names.gate, names.alpha, names.beta});
        } else {
            attention.dense_ab_tail = true;
            attention.in_proj = weights.group({names.qkv, names.gate});
            attention.ab_proj =
                dense_group({{names.alpha, attention.value_heads}, {names.beta, attention.value_heads}});
        }
    }

    void linear_output(::tyloi::models::LinearAttention& attention, const std::string& name) const {
        if (weights::is_quant_dtype(weights::require_tensor(weights.source, name).dtype)) {
            attention.out_proj = weights.weight(name);
        } else {
            attention.dense_out_proj = true;
            attention.out_proj_dense = weights.tensor(name);
            if (weights::require_tensor(weights.source, name).dtype == "F16")
                attention.out_proj_dense =
                    tyloi::ops::contiguous(tyloi::ops::cast(attention.out_proj_dense, tensor::kFloat16));
            if (attention.out_proj_dense.dim() != 2)
                throw std::runtime_error("dense linear_attention output projection must be 2D");
        }
    }

    void load_linear_attention(::tyloi::models::LinearAttention& attention, const Config& config, int layer,
                               std::string_view tensor_root) const {
        const auto prefix = std::string(tensor_root) + ".block." + std::to_string(layer) + ".";
        const auto linear = prefix + "linear_attention.";
        tyloi::models::qwen35::LinearWeightNames names{linear + "qkv.weight",   linear + "qk.weight",
                                                       linear + "value.weight", linear + "gate.weight",
                                                       linear + "alpha.weight", linear + "beta.weight"};
        linear_projections(attention, names, has(names.qk) && has(names.value));
        attention.conv_weight = weights.tensor(linear + "conv.weight");
        if (has(linear + "conv.bias"))
            attention.conv_bias = weights.tensor(linear + "conv.bias");
        attention.dt_bias = weights.tensor(linear + "dt_bias");
        auto a = weights.tensor(linear + "a");
        attention.a_log = config.legacy_tensor_layout.linear_attention_a_is_log ? a : ::tyloi::ops::log_negative(a);
        attention.linear_norm = weights.tensor(linear + "norm.weight");
        linear_output(attention, linear + "output.weight");
        if (!attention.split_in_proj && !attention.dense_out_proj && !attention.conv_bias &&
            attention.key_dim == attention.value_dim && attention.conv_kernel == 4)
            ::tyloi::ops::prepare_linear_kernels(attention.conv_weight, attention.dt_bias, attention.a_log,
                                                 attention.linear_norm, attention.out_proj, attention.key_heads,
                                                 attention.value_heads, attention.value_dim, attention.rms_norm_eps,
                                                 attention.tiled_v_heads);
    }
};

Mlp share_loop_mlp(const Mlp& weights) {
    Mlp shared{weights.projections, weights.activation, weights.swiglu_limit, {}};
    if (weights.important_neurons)
        shared.important_neurons = std::make_unique<Mlp>(share_loop_mlp(*weights.important_neurons));
    return shared;
}

Layer share_loop_layer(const Layer& source, int visit) {
    Layer layer;
    layer.device = source.device;
    layer.loop_mix = source.loop_mix;
    std::visit(
        [&](const auto& weights) {
            using Block = std::decay_t<decltype(weights)>;
            auto& shared = layer.weights.emplace<Block>(
                Block{weights.attention, weights.ffn_norm, share_loop_mlp(std::get<Mlp>(weights.ffn))});
            if constexpr (std::is_same_v<Block, Full>)
                shared.attention.layer = visit;
        },
        source.weights);
    return layer;
}

std::optional<Predictor> load_predictor(LayerLoader&, const Model&, tyloi::state::KvQuantization);

} // namespace

void load_layer(Layer& result, const ::tyloi::weights::Loader& weights, const Config& config, int index,
                const std::string& type, bool mirror_scalars, std::string_view tensor_root,
                tyloi::state::KvQuantization quantization) {
    if (index < 0 || index >= config.num_hidden_layers)
        throw std::out_of_range("Qwen layer index is outside the configured model");
    if (static_cast<std::size_t>(index) < config.layer_types.size() &&
        config.layer_types[static_cast<std::size_t>(index)] != type)
        throw std::invalid_argument("Qwen layer type disagrees with model config");
    tyloi::ops::DeviceScope scope(weights.placement.target);
    result.device = weights.placement.target;
    LayerLoader loader{{weights}, mirror_scalars};
    if (Config::attention_kind(type) == Config::AttentionKind::full) {
        auto& full = result.weights.emplace<Full>();
        full.attention.kv_quantization = quantization;
        tyloi::models::load_attention_mixer(
            full.attention, loader, config, index, std::string(tensor_root) + ".block." + std::to_string(index) + ".",
            config.legacy_tensor_layout.norm_weight_offset, config.attention_output_gate);
        full.attention.attention_rotary_dim = config.rotary_dim;
        full.attention.no_rope = config.positional_encoding == tyloi::models::PositionalEncoding::none;
        full.ffn_norm =
            weights.tensor(std::string(tensor_root) + ".block." + std::to_string(index) + ".mlp.norm.weight");
        full.ffn = tyloi::models::qwen35::load_ffn(loader, config, index, tensor_root);
    } else {
        auto& linear = result.weights.emplace<Linear>();
        linear.attention.key_heads = config.linear_num_key_heads;
        linear.attention.value_heads = config.linear_num_value_heads;
        linear.attention.key_dim = config.linear_key_head_dim;
        linear.attention.value_dim = config.linear_value_head_dim;
        linear.attention.conv_kernel = config.linear_conv_kernel_dim;
        linear.attention.rms_norm_eps = config.rms_norm_eps;
        linear.attention.norm_weight_offset = config.legacy_tensor_layout.norm_weight_offset;
        linear.attention.tiled_v_heads = config.legacy_tensor_layout.qwen_gdn_gguf_layout;
        const auto prefix = std::string(tensor_root) + ".block." + std::to_string(index) + ".";
        linear.attention.attn_norm = weights.tensor(prefix + "attention.norm.weight");
        linear.ffn_norm = weights.tensor(prefix + "mlp.norm.weight");
        loader.load_linear_attention(linear.attention, config, index, tensor_root);
        linear.ffn = tyloi::models::qwen35::load_ffn(loader, config, index, tensor_root);
    }
    if (weights.placement.target.is_metal())
        std::visit(
            [](auto& layer) {
                if (auto* moe = std::get_if<models::Moe>(&layer.ffn))
                    models::prepare_moe(*moe);
            },
            result.weights);
    if (weights.placement.target.is_cuda())
        std::visit(
            [](const auto& layer) {
                if (const auto* moe = std::get_if<models::Moe>(&layer.ffn))
                    tyloi::weights::prepare_experts(moe->gate_up, moe->down, moe->top_k, moe->swiglu_limit);
            },
            result.weights);
}

Layer load_layer(const ::tyloi::weights::Loader& weights, const Config& config, int index, const std::string& type,
                 bool mirror_scalars, std::string_view tensor_root, tyloi::state::KvQuantization quantization) {
    Layer result;
    load_layer(result, weights, config, index, type, mirror_scalars, tensor_root, quantization);
    return result;
}

Model read(std::shared_ptr<const tyloi::ModelSource> source, std::string_view definition, std::int64_t context) {
    tyloi::models::validate_model_source(*source);
    Model model;
    model.source = std::move(source);
    const auto& source_ref = *model.source;
    model.graph = tyloi::models::graph(source_ref);
    for (const auto& component : model.graph.components)
        if (component.kind != "text" && component.kind != "vision" && component.kind != "predictor")
            throw std::runtime_error("unsupported Qwen component: " + component.kind);
    if (const auto* vision = model.graph.component("vision");
        vision &&
        (vision->tensor_root != "vision" || vision->implementation != "grid_vit" ||
         vision->input_contract != kGridVisionInputContract || vision->position_policy != kGridMropePositionPolicy))
        throw std::runtime_error("Qwen vision requires grid_vit/grid_vision/grid_mrope");
    if (const auto* predictor = model.graph.component("predictor");
        predictor && (predictor->tensor_root != "predictor" || predictor->implementation != "next_token_prediction" ||
                      !predictor->input_contract.empty() || !predictor->position_policy.empty()))
        throw std::runtime_error("unsupported Qwen predictor declaration");
    if (model.graph.backbone != "qwen3_5" && model.graph.backbone != "generic_qwen")
        throw std::runtime_error("Qwen3.5 loading requires a Qwen-compatible model graph");
    if (model.graph.backbone != "qwen3_5" &&
        (model.graph.has_component("vision") || model.graph.has_component("predictor")))
        throw std::runtime_error("generic Qwen does not support vision or predictor components");
    model.config = Config::from_json(definition, model.graph);
    model.config.legacy_tensor_layout = source_ref.tensor_layout();
    if (context > 0) {
        if (context > model.config.max_position_embeddings)
            throw std::runtime_error("--ctx-size exceeds max_position_embeddings");
        model.config.max_position_embeddings = context;
    }
    if (model.config.num_hidden_layers != model.graph.topology.text_layers)
        throw std::runtime_error("model graph/config text-layer topology mismatch");
    model.metadata = tyloi::models::qwen35::metadata_from_config(model.config);
    model.decision = decision_spec(source_ref);
    return model;
}

std::unique_ptr<Model> load(std::shared_ptr<const tyloi::ModelSource> source, std::string_view definition,
                            const ::tyloi::weights::Loader& weights, weights::LayerPlacementConfig& placement,
                            const tyloi::models::LoadOptions& options, int& cpu_layers) {
    auto model = std::make_unique<Model>(read(std::move(source), definition, options.context));
    const auto cpu_prefix =
        options.gpu_layers < 0 ? 0 : std::max<std::int64_t>(model->config.num_hidden_layers - options.gpu_layers, 0);
    bool full_attention = false, packed_storage = weights.placement.target.is_cuda();
    for (std::size_t index = 0; index < model->config.layer_types.size(); ++index) {
        if (Config::attention_kind(model->config.layer_types[index]) != Config::AttentionKind::full)
            continue;
        full_attention = true;
        packed_storage &= static_cast<std::int64_t>(index) >= cpu_prefix;
    }
    const auto capability = !full_attention  ? state::KvPrecisionCapability::no_persistent_kv
                            : packed_storage ? state::KvPrecisionCapability::packed
                                             : state::KvPrecisionCapability::unchanged;
    const auto quantization = options.kv_precision.resolve(capability, options.kv_quantization);
    load(*model, weights, placement, options.yarn, cpu_layers,
         {.gpu_layers = options.gpu_layers,
          .expert_parallel = options.expert_parallel,
          .mirror_scalars = options.mirror_scalars,
          .recurrent_transposed = options.recurrent_transposed,
          .kv_quantization = quantization,
          .stream_layer_weights = options.stream_layer_weights,
          .prefetch_layer_weights = options.prefetch_layer_weights,
          .transient_layer_weights = options.transient_layer_weights});
    return model;
}

void load(Model& model, const ::tyloi::weights::Loader& weights, weights::LayerPlacementConfig& placement,
          const tyloi::ops::YarnScaling& yarn, int& cpu_layers, const LoadOptions& options) {
    model.device = weights.placement.target;
    model.recurrent_transposed = options.recurrent_transposed;
    model.kv_quantization = options.kv_quantization;
    if (options.expert_parallel && model.config.num_experts <= 0)
        throw std::runtime_error("--expert-parallel requires a model with routed experts");

    placement.prepare(model.config.num_hidden_layers);
    const int placed_cpu_layers =
        options.gpu_layers < 0
            ? 0
            : static_cast<int>(std::max<int64_t>(model.config.num_hidden_layers - options.gpu_layers, 0));
    if (placed_cpu_layers > 0) {
        if (weights.placement.tensor.enabled() || options.expert_parallel || placement.enabled())
            throw std::runtime_error("--n-gpu-layers cannot be combined with tensor/expert/layer parallelism");
        bool supported = model.config.num_experts <= 0;
        for (const auto& layer_type : model.config.layer_types)
            supported = supported && (layer_type == "full_attention" || layer_type == "linear_attention");
        if (!supported)
            throw std::runtime_error("--n-gpu-layers currently supports dense Qwen-style blocks only");
        std::cerr << "dense_layer_placement cpu=0-" << placed_cpu_layers - 1 << " gpu=" << placed_cpu_layers << '-'
                  << model.config.num_hidden_layers - 1 << std::endl;
    }
    if (model.graph.has_component("vision") && placed_cpu_layers > 0)
        throw std::runtime_error("CUDA grid-Vision currently requires GPU-resident text layers");

    cpu_layers = placed_cpu_layers;
    const auto& config = model.config;
    tyloi::ops::DeviceScope scope(model.device);
#if TYLOINFER_HAS_CUDA
    const bool streamed =
        model.device.is_cuda() && options.stream_layer_weights.value_or(bool(model.decision) && options.load_layers);
    if (streamed) {
        if (!options.load_layers || cpu_layers || placement.enabled() || weights.placement.tensor.enabled() ||
            options.expert_parallel || config.num_experts > 0)
            throw std::invalid_argument("layer weight streaming requires single-device dense Qwen layers");
    }
#else
    constexpr bool streamed = false;
#endif
    if (config.loop && ((!model.device.is_cuda() && !model.device.is_metal()) || placed_cpu_layers > 0 || streamed ||
                        weights.placement.tensor.enabled()))
        throw std::invalid_argument("SenseNova loop requires GPU-resident text layers");

    if (model.decision) {
        if ((!model.device.is_cuda() && !model.device.is_metal()) ||
            (model.decision->attention != DecisionAttention::causal &&
             (cpu_layers > 0 || (!model.device.is_cuda() && model.kv_quantization.enabled()))))
            throw std::invalid_argument("decision attention is unsupported by the selected placement or KV encoding");
        if (!model.decision->vocabulary_readout) {
            auto matrix = read_decision_matrix(*model.source, config.hidden_size);
            auto host = ops::clone(ops::from_blob(matrix.bytes.data() + matrix.offset, {255, config.hidden_size},
                                                  tensor::TensorOptions{}.device(tensor::kCPU).dtype(matrix.dtype)));
            model.decision_head = ops::copy(ops::cast(host, tensor::kFloat32), model.device);
            tyloi::weights::observe_weight(model.decision_head);
        }
    }
    if (config.positional_encoding != tyloi::models::PositionalEncoding::none) {
        const auto make_rope = [&](tensor::Device device) {
            return tyloi::ops::make_rope(config.max_position_embeddings, config.rotary_dim, config.rope_base, device,
                                         config.mrope_sections, config.mrope_interleaved,
                                         model.metadata.rope_interleaved, yarn);
        };
        model.rope = make_rope(model.device);
        if (cpu_layers > 0)
            model.cpu_rope = make_rope(tensor::Device(tensor::kCPU));
        if (placement.enabled()) {
            for (int device : placement.devices)
                model.device_ropes.emplace(device, make_rope(tensor::Device(model.device.type, device)));
        }
    }

    if (options.load_input_output) {
        const auto output_name = std::string("model.output.weight");
        const bool independent_output = !config.tie_word_embeddings && weights.has(output_name);
        using Mode = ::tyloi::weights::Loader::EmbeddingMode;
        const auto mode = streamed ? Mode::streamed : model.decision ? Mode::device : Mode::automatic;
        model.embed =
            weights.embedding("model.token_embedding.weight", independent_output, &model.ram_embedding_bytes, mode);
        model.output_norm = weights.tensor("model.output_norm.weight");
        if (config.tie_word_embeddings || !weights.has(output_name)) {
            model.lm_head = weights.placement.tensor.enabled()
                                ? weights.weight("model.token_embedding.weight", weights::TensorParallelAxis::Output)
                                : model.embed;
        } else if (streamed && model.decision) {
            model.lm_head = weights.embedding(output_name, true, &model.ram_head_bytes, mode);
        } else {
            model.lm_head = weights.weight(output_name, weights::TensorParallelAxis::Output);
        }
        if (options.load_layers) {
#if TYLOINFER_HAS_CUDA
            const auto layer_weights =
                streamed ? weights.for_streamed_layers("model.block.", options.transient_layer_weights) : weights;
#else
            const auto& layer_weights = weights;
#endif
            model.layers.reserve(static_cast<std::size_t>(config.num_hidden_layers));
            std::map<std::pair<int, int>, int> loop_sources;
            for (int index = 0; index < config.num_hidden_layers; ++index) {
                const auto progress = weights.track_layer(index, config.num_hidden_layers);
                const int device = placement.device_for_layer(index);
                const bool cpu = index < cpu_layers;
                std::cerr << "loading layer " << index << ' ' << config.layer_types.at(static_cast<std::size_t>(index))
                          << ' '
                          << (streamed ? "CUDA-streamed"
                              : cpu    ? "CPU"
                                       : "device")
                          << std::endl;
                const auto target = cpu ? tensor::Device(tensor::kCPU) : tensor::Device(model.device.type, device);
                const auto loader = layer_weights.for_layer(streamed ? tensor::Device(tensor::kCPU) : target);
                const auto source_index = config.loop ? int(config.loop->layers.source_layer(index)) : index;
                if (config.loop) {
                    const auto [first, added] = loop_sources.try_emplace({source_index, device}, index);
                    if (!added) {
                        model.layers.push_back(share_loop_layer(model.layers.at(first->second), index));
                        continue;
                    }
                }
                auto layer =
                    load_layer(loader, config, source_index, config.layer_types.at(static_cast<std::size_t>(index)),
                               options.mirror_scalars, "model", model.kv_quantization);
                layer.device = target;
                if (config.loop) {
                    if (auto* full = std::get_if<Full>(&layer.weights))
                        full->attention.layer = index;
                    const auto physical = config.loop->layers.physical_layer(index);
                    if (config.loop->mhc_start <= physical && physical < config.loop->mhc_end) {
                        ops::DeviceScope layer_scope(target);
                        const auto root = "model.block." + std::to_string(source_index);
                        const auto parameter = [&](const char* name) {
                            return ops::contiguous(ops::cast(loader.tensor(root + name), tensor::kFloat32));
                        };
                        layer.loop_mix = std::make_shared<LoopMix>(
                            LoopMix{parameter(".attention.mhc.pre.function"), parameter(".attention.mhc.pre.bias"),
                                    parameter(".mlp.mhc.pre.function"), parameter(".mlp.mhc.pre.bias")});
                        for (const auto& pair : {std::pair{layer.loop_mix->attention, layer.loop_mix->attention_bias},
                                                 std::pair{layer.loop_mix->ffn, layer.loop_mix->ffn_bias}})
                            ::tyloi::ops::prepare_two_streams(pair.first, pair.second, config.loop->pre_scale,
                                                              config.loop->iterations, config.loop->fixed_identity);
                    }
                }
                model.layers.push_back(std::move(layer));
            }
#if TYLOINFER_HAS_CUDA
            if (streamed)
                model.layer_stream =
                    tyloi::weights::LayerStream::prepare(model.device, options.prefetch_layer_weights, model.layers,
                                                         layer_weights.layer_files(), options.transient_layer_weights);
#endif
        }
    } else {
        if (options.load_layers)
            throw std::invalid_argument("streamed model setup requires deferred layers");
        model.output_norm = weights.tensor("model.output_norm.weight");
    }
}

void load_vision(Model& model, const ::tyloi::weights::Loader& weights, bool resident) {
    if (const auto* component = model.graph.component("vision")) {
        const auto& config = model.config;
        if (!config.grid_vision || !config.image_token_id || !config.video_token_id)
            throw std::runtime_error("grid-Vision configuration is incomplete");
        model.vision.emplace(tyloi::models::grid::Vision::load(
            weights, *component, *config.grid_vision, *config.image_token_id, *config.video_token_id, resident));
    }
}

void load_components(Model& model, const ::tyloi::weights::Loader& weights,
                     const weights::LayerPlacementConfig& placement, int cpu_layers,
                     const tyloi::models::LoadOptions& options) {
    const bool mtp_allowed = !placement.enabled() && cpu_layers == 0 && options.cpu_offload_layers.empty() &&
                             !weights.residency.routing().shared_slots;

    load_vision(model, weights, options.vision_resident);
    if (!options.dflash2_draft_path.empty()) {
        if (!mtp_allowed || !weights.residency.empty() || model.metadata.num_experts ||
            (!model.device.is_cuda() && !model.device.is_metal()) || !model.supports_speculation())
            throw std::invalid_argument("DFlash2 requires dense device-resident Qwen3.5 layers");
        const auto& m = model.metadata;
        model.mtp = dflash2::load_predictor(model, options.dflash2_draft_path, model.device, m.hidden_size,
                                            m.vocab_size, m.num_hidden_layers);
        return;
    }
    if (options.native_predictor && model.graph.has_component("predictor")) {
        if (mtp_allowed && model.metadata.num_experts == 0 && model.supports_speculation()) {
            LayerLoader loader{{weights}};
            auto predictor = load_predictor(loader, model, model.kv_quantization);
            if (predictor)
                model.mtp = std::make_unique<Mtp>(std::move(*predictor), options.preallocate);
        } else {
            std::cerr << "qwen_mtp unavailable: requires dense device-resident Qwen blocks\n";
        }
    }
}

namespace {
std::optional<tyloi::models::qwen35::Predictor> load_predictor(LayerLoader& loader, const Model& target,
                                                               tyloi::state::KvQuantization quantization) {
    const auto& config = target.config;
    const bool fusion_present = loader.has("predictor.fusion.weight");
    const bool any = fusion_present || loader.has("predictor.hidden_norm.weight") ||
                     loader.has("predictor.embedding_norm.weight") || loader.has("predictor.output_norm.weight") ||
                     loader.has("predictor.block.0.attention.query.weight");
    if (!fusion_present) {
        if (any)
            throw std::runtime_error("Qwen model source contains an incomplete MTP head");
        return {};
    }
    if (config.mtp_num_hidden_layers <= 0)
        throw std::runtime_error("Qwen MTP requires declared predictor layers");
    tyloi::models::qwen35::Predictor model;
    model.config = config;
    model.embedding = config.mtp_use_dedicated_embeddings
                          ? loader.weights.embedding("predictor.token_embedding.weight", false)
                          : target.embed;
    model.rope = target.rope;
    model.device = target.device;
    model.hidden_norm = loader.weights.tensor("predictor.hidden_norm.weight");
    model.embedding_norm = loader.weights.tensor("predictor.embedding_norm.weight");
    model.output_norm = loader.weights.tensor("predictor.output_norm.weight");
    model.fusion = loader.linear("predictor.fusion.weight");
    if (!(model.fusion.size(1) == 2 * config.hidden_size && model.fusion.size(0) == config.hidden_size &&
          model.hidden_norm.numel() == config.hidden_size && model.embedding_norm.numel() == config.hidden_size &&
          model.output_norm.numel() == config.hidden_size))
        throw std::runtime_error("Qwen MTP component dimensions disagree with the backbone");
    model.layers.reserve(config.mtp_num_hidden_layers);
    for (int index = 0; index < config.mtp_num_hidden_layers; ++index) {
        const auto prefix = "predictor.block." + std::to_string(index) + ".";
        tyloi::models::qwen35::Predictor::Layer layer;
        layer.attention.kv_quantization = quantization;
        tyloi::models::load_attention_mixer(layer.attention, loader, config, index, prefix,
                                            config.legacy_tensor_layout.norm_weight_offset,
                                            config.attention_output_gate);
        layer.ffn_norm = loader.weights.tensor(prefix + "mlp.norm.weight");
        const auto mlp = prefix + "mlp.";
        if (loader.has(mlp + "experts.gate_up.weight") || loader.has(mlp + "experts.gate.weight") ||
            loader.has(mlp + "experts.up.weight") || loader.has(mlp + "experts.down.weight"))
            throw std::runtime_error("Qwen MTP requires dense predictor projections");
        layer.ffn = tyloi::models::load_dense_ffn(loader, config, mlp, tyloi::models::DenseFfnRole::predictor);
        model.layers.push_back(std::move(layer));
    }
    return model;
}

} // namespace
} // namespace tyloi::models::qwen35
