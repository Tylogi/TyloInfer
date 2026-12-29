#include "engine/models/qwen4/model.h"
#include "engine/models/qwen4/load.h"
#include "engine/models/qwen4/factory.h"
#include "engine/models/qwen4/components.h"
#include "engine/models/qwen4/layer.h"
#include "engine/weights/loader.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/tensor/encoding/dense/blob.h"
#include "engine/weights/memory.h"
#include "engine/weights/source/source.h"
#include "engine/weights/moe/spec.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/ops/ffn.h"
#include "engine/ops/gdn.h"
#include "engine/ops/qsa.h"
#include "engine/ops/residual.h"

#include "engine/models/load.h"
#include "engine/models/common/load.h"
#include "engine/models/source/model_config.h"
#include "engine/models/source/model_graph.h"
#include "engine/models/source/model.h"
#include "engine/residency.h"

#include <algorithm>
#include <initializer_list>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <unordered_map>
#include <utility>

namespace tyloi::models::qwen4 {
namespace {

struct LayerLoader : tyloi::weights::Loader {
    const tyloi::ops::YarnScaling& yarn;
    const tyloi::state::KvQuantization& kv_quantization;
    LayerFactory factory = nullptr;

    LayerLoader(const weights::Loader& weights, const ops::YarnScaling& yarn,
                const state::KvQuantization& kv_quantization, LayerFactory factory, Variant variant)
        : Loader(weights), yarn(yarn), kv_quantization(kv_quantization), factory(factory) {
        role = variant == Variant::preview ? "qwen4_exp" : "qwen4";
    }

    ops::Residual residual(const std::string& root, const Config& c, bool final = false,
                           const Layer* layer = nullptr) const {
        ops::ResidualWeights values;
        if (c.streams == 1) {
            values.norm = norm(root + (final ? ".output_norm.weight" : ".norm.weight"), c.hidden);
        } else {
            const auto prefix = root + ".mhc.pre.";
            values.norm = ops::contiguous(ops::cast(dense(prefix + "norm.weight"), tensor::kFloat32));
            values.down = weight(prefix + "down.weight");
            values.up = weight(prefix + "up.weight");
            if (!final)
                values.injection = weight(root + ".mhc.post.inject.weight");
        }
        ops::ResidualConfig config{c.hidden,
                                   c.streams,
                                   c.eps,
                                   final,
                                   placement.target,
                                   placement.target.is_metal() && source.metadata().contains("gguf_metadata"),
                                   c.norm_weight_offset};
        if (layer)
            layer->configure_residual(config);
        else if (final && factory && c.variant == Variant::released)
            factory()->configure_residual(config);
        return ops::Residual(std::move(values), config);
    }
    std::unique_ptr<ops::Gdn> gdn(const std::string& p, const Config& c, const Layer& layer) const {
        const bool independent = has(p + ".query.weight") || has(p + ".key.weight") || has(p + ".value.weight");
        if (independent && has(p + ".qkv.weight"))
            throw std::runtime_error("ambiguous Qwen4 GDN input projections");
        tyloi::ops::GdnWeights w;
        if (independent)
            for (const auto* name : {"query", "key", "value"})
                w.input_projection.push_back(weight(p + "." + name + ".weight"));
        else
            w.input_projection.push_back(weight(p + ".qkv.weight"));
        w.input_projection.push_back(weight(p + ".gate.weight"));
        w.input_projection.push_back(weight(p + ".alpha.weight"));
        w.input_projection.push_back(weight(p + ".beta.weight"));
        w.qkv_count = independent ? 3 : 1;
        w.output = weight(p + ".output.weight");
        w.conv = dense(p + ".conv.weight");
        w.dt_bias = dense(p + ".dt_bias");
        w.a_log = dense(p + ".a");
        w.norm = dense(p + ".norm.weight");
        w.tiled_heads = c.linear_tiled_heads;
        w.input_projection =
            weights::pack_projections(std::move(w.input_projection), options.grouped, placement.target.is_cpu());
        layer.configure_gdn(w);
        return std::make_unique<ops::Gdn>(std::move(w), c.key_heads, c.value_heads, c.linear_width, c.kernel, c.eps,
                                          c.silu_gate, placement.target);
    }
    std::unique_ptr<ops::Qsa> qsa(const std::string& p, const Config& c, const Layer& layer) const {
        tyloi::ops::QsaWeights w;
        for (const auto* name : {"query", "key", "value"})
            w.input_projection.push_back(weight(p + "." + name + ".weight"));
        if (has(p + ".indexer.query_key.weight")) {
            w.input_projection.push_back(weight(p + ".indexer.query_key.weight"));
        } else {
            w.split_index_projection = {weight(p + ".indexer.query.weight"), weight(p + ".indexer.key.weight")};
        }
        w.output = weight(p + ".output.weight");
        w.query_norm = dense(p + ".query_norm.weight");
        w.key_norm = dense(p + ".key_norm.weight");
        w.index_query_norm = dense(p + ".indexer.query_norm.weight");
        w.index_key_norm = dense(p + ".indexer.key_norm.weight");
        if (has(p + ".indexer.pre_key_norm.weight"))
            w.index_pre_key_norm = dense(p + ".indexer.pre_key_norm.weight");
        if (has(p + ".gate.weight")) {
            w.input_projection.push_back(weight(p + ".gate.weight"));
            w.has_gate = true;
        }
        w.input_projection =
            weights::pack_projections(std::move(w.input_projection), options.grouped, placement.target.is_cpu());
        for (auto* norm : {&w.query_norm, &w.key_norm, &w.index_query_norm, &w.index_key_norm, &w.index_pre_key_norm})
            if (norm->defined())
                *norm = tyloi::ops::contiguous(tyloi::ops::cast(*norm, tensor::kFloat32));
        tyloi::ops::QsaConfig geometry{
            c.heads, c.kv_heads, c.width,     c.index_heads, c.index_width, c.pool, c.budget,         c.maximum,
            c.eps,   c.rotary,   c.rope_base, c.sections,    c.interleaved, yarn,   placement.target, kv_quantization};
        layer.configure_qsa(w);
        return std::make_unique<ops::Qsa>(std::move(w), std::move(geometry));
    }
    Ffn ffn(const std::string& root, const Config& c, int layer, DenseFfnRole role) const {
        if (!c.experts) {
            const weights::Resident resident(weights::Resident::Kind::dense_weight);
            Mlp result;
            result.down() = weight(root + ".down.weight", weights::TensorParallelAxis::Input);
            if (!(result.down().dim() == 2 && result.down().size(0) == c.hidden &&
                  result.down().size(1) == c.moe_width))
                throw std::runtime_error("dense Qwen4 FFN down projection disagrees with its config");
            result.gate_up() = gate_up({root + ".gate.weight", root + ".up.weight"}, result.down());
            if (!(result.gate_up().size() == 2 ||
                  (result.gate_up().size() == 1 && c.moe_width <= std::numeric_limits<std::int64_t>::max() / 2)))
                throw std::runtime_error("invalid dense Qwen4 FFN projection group");
            const auto rows = result.gate_up().size() == 1 ? c.moe_width * 2 : c.moe_width;
            for (const auto& projection : result.gate_up())
                if (!(projection.dim() == 2 && projection.size(0) == rows && projection.size(1) == c.hidden))
                    throw std::runtime_error("dense Qwen4 FFN gate/up projections disagree with its config");
            return assemble_mlp(*this, std::move(result), role);
        }
        tyloi::models::Moe f;
        f.gate_up = routed_gate_up(root, layer, c.experts, c.moe_width, c.hidden);
        f.down = routed(root + ".experts.down.weight", layer, c.experts, c.hidden, c.moe_width);
        f.router = weight(root + ".router.weight");
        f.shared_gate = weight(root + ".shared_expert.router.weight");
        f.shared.gate_up() = {weight(root + ".shared_expert.gate.weight"), weight(root + ".shared_expert.up.weight")};
        if (placement.target.is_metal())
            f.shared.gate_up() = weights::pack_projections(std::move(f.shared.gate_up()), true, false);
        f.shared.down() = weight(root + ".shared_expert.down.weight");
        f.routing = c.routing();
        f.top_k = c.topk;
        f.layer = layer;
        if (!(f.router && f.router.dim() == 2 && f.router.size(0) == c.experts && f.router.size(1) == c.hidden &&
              f.top_k > 0 && f.top_k <= f.router.size(0) && f.shared_gate && f.shared.gate_up()[0] &&
              f.shared.gate_up()[1] && f.shared.down() && f.down && f.down.dim() == 3 && f.down.size(0) == c.experts &&
              f.down.size(1) == c.hidden && f.down.size(2) == c.moe_width))
            throw std::runtime_error("Qwen4 shared and routed expert projections are incomplete");
        prepare_moe(f);
        return f;
    }
    std::vector<int64_t> integers(const std::string& name) const {
        const auto& type = weights::require_tensor(source, name).dtype;
        if (type != "I64" && type != "I32")
            throw std::runtime_error("Qwen4 PLE metadata must be a dense integer array: " + name);
        auto value = host(name);
        if (value.dim() != 1)
            throw std::runtime_error("Qwen4 PLE metadata must be a vector");
        return tyloi::ops::read_integers(value);
    }
    std::unique_ptr<Ple> ple(const std::string& root, const Config& c) const {
        std::vector<tensor::Tensor> shards;
        const auto width = c.hidden / ((c.ngram - 1) * c.ngram_heads);
        std::int64_t row_count = 0;
        for (std::int64_t i = 0; i < c.shards; ++i) {
            auto table = rows(root + ".ngram.shard." + std::to_string(i) + ".weight");
            if (!(table.size(1) == width && table.size(0) > 0 && (!row_count || table.size(0) == row_count)))
                throw std::runtime_error("Qwen4 PLE embedding shard dimensions disagree");
            row_count = table.size(0);
            shards.push_back(std::move(table));
        }
        auto multipliers = integers(root + ".ngram.layer_multipliers");
        auto offsets = integers(root + ".ngram.head_offsets");
        auto sizes = integers(root + ".ngram.head_vocab_sizes");
        PleWeights values{weight(root + ".key.weight"),      weight(root + ".value.weight"),
                          dense(root + ".key_norm.weight"),  dense(root + ".query_norm.weight"),
                          dense(root + ".conv_norm.weight"), dense(root + ".conv.weight")};
        NgramEmbedding embedding(std::move(shards), row_count, width, c.ngram, c.ngram_heads, c.eos,
                                 std::move(multipliers), std::move(offsets), std::move(sizes));
        return std::make_unique<Ple>(std::move(embedding), std::move(values), c.hidden, c.streams, c.ngram, c.eps);
    }
    void append_layer(std::vector<std::unique_ptr<Layer>>& layers, const Config& c, int layer, bool predictor) const;
};

void LayerLoader::append_layer(std::vector<std::unique_ptr<Layer>>& layers, const Config& c, int layer,
                               bool predictor) const {
    const auto root = std::string(predictor ? "predictor" : "model") + ".block." + std::to_string(layer);
    // Publish ownership before the first upload, including for partially loaded layers.
    auto& result = layers.emplace_back(factory ? factory() : std::make_unique<Layer>());
    result->device = placement.target;
    result->config = c;
    result->attention_gr = residual(root + ".attention", c, false, result.get());
    result->ffn_gr = residual(root + ".mlp", c, false, result.get());
    result->ffn = ffn(root + ".mlp", c, layer, predictor ? DenseFfnRole::predictor : DenseFfnRole::target_layer);
    if (c.linear_layer(layer, predictor))
        result->gdn = gdn(root + ".linear_attention", c, *result);
    else
        result->qsa = qsa(root + ".attention", c, *result);
    if (c.position_embedding_layer(layer, predictor))
        result->ple = ple(root + ".position_embedding", c);
    if (const auto* routed = std::get_if<Moe>(&result->ffn))
        tyloi::weights::prepare_experts(routed->gate_up, routed->down, routed->top_k, routed->swiglu_limit);
}

std::size_t add_predictor_bytes(std::size_t total, std::uint64_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - total)
        throw std::overflow_error("Qwen4 predictor weight bytes overflow");
    return total + static_cast<std::size_t>(bytes);
}

bool predictor_tensor_shape(const weights::TensorMetadata& tensor, std::span<const std::int64_t> expected) {
    const auto& shape = *tensor.shape;
    if (std::ranges::equal(shape, expected))
        return true;
    if (tensor.dtype != "TQ" || expected.size() != 3 || (shape.size() != 2 && shape.size() != 3) ||
        shape.back() != expected.back())
        return false;
    if (expected[0] > std::numeric_limits<std::int64_t>::max() / expected[1])
        return false;
    const auto rows = expected[0] * expected[1];
    // The routed TQ reader validates the total row count regardless of storage rank.
    if (shape.size() == 2)
        return shape[0] == rows;
    return shape[0] > 0 && rows % shape[0] == 0 && shape[1] == rows / shape[0];
}

std::size_t predictor_weight_bytes(const LayerLoader& loader, const Config& c) {
    std::size_t bytes = 0, conversion = 0;
    std::unordered_map<std::string_view, std::size_t> routed_resident;

    const auto require = [&](const std::string& name,
                             std::initializer_list<std::int64_t> shape = {}) -> const weights::TensorMetadata& {
        const auto& tensor = weights::require_tensor(loader.source, name);
        if (!shape.size())
            return tensor;
        if (tensor.shape) {
            if (!predictor_tensor_shape(tensor, {shape.begin(), shape.size()}))
                throw std::runtime_error("Qwen4 predictor tensor shape mismatch: " + name);
        } else if (tensor.dtype == "BF16" || tensor.dtype == "F16" || tensor.dtype == "F32") {
            // Native records without a declared shape carry it in the tensor prefix.
            std::vector<std::uint8_t> prefix(sizeof(std::uint32_t) + shape.size() * sizeof(std::int64_t));
            loader.source.read_range_into(name, 0, reinterpret_cast<std::byte*>(prefix.data()), prefix.size());
            const auto item_size = tensor.dtype == "F32" ? sizeof(float) : sizeof(std::uint16_t);
            encoding::dense::parse(prefix, item_size, std::vector<std::int64_t>(shape),
                                   add_predictor_bytes(0, tensor.nbytes));
        }
        return tensor;
    };
    const auto routed = [&](const std::string& name, std::initializer_list<std::int64_t> shape) {
        const auto& tensor = require(name, shape);
        routed_resident.emplace(tensor.name, loader.routed_resident_bytes(name));
    };
    const auto norm = [&](const std::string& name, std::int64_t width = 0, bool source_cast = true) {
        const auto& tensor = width ? require(name, {width}) : require(name);
        if (tensor.dtype == "BF16" || tensor.dtype == "F16") {
            // The final float norm replaces the half-precision backing.
            bytes = add_predictor_bytes(bytes, tensor.nbytes);
            if (source_cast)
                conversion = std::max(conversion, static_cast<std::size_t>(tensor.nbytes));
        }
    };
    const auto residual = [&](const std::string& root, bool final = false) {
        if (c.streams == 1) {
            norm(root + (final ? ".output_norm.weight" : ".norm.weight"), c.hidden, false);
            return;
        }
        norm(root + ".mhc.pre.norm.weight");
        require(root + ".mhc.pre.down.weight");
        require(root + ".mhc.pre.up.weight");
        if (!final)
            require(root + ".mhc.post.inject.weight");
    };

    norm("predictor.embedding_norm.weight", c.hidden, false);
    norm("predictor.hidden_norm.weight", c.hidden * c.streams, false);
    require("predictor.fusion.embedding.weight", {c.hidden, c.hidden});
    require("predictor.fusion.hidden.weight", {c.hidden, c.hidden});
    residual("predictor", true);
    for (std::int64_t i = 0; i < c.predictor_layers; ++i) {
        const auto root = "predictor.block." + std::to_string(i);
        const auto attention = root + ".attention";
        const auto ffn = root + ".mlp";
        residual(attention);
        residual(ffn);
        for (const auto* field : {"query", "key", "value", "output"})
            require(attention + "." + field + ".weight");
        if (loader.has(attention + ".indexer.query_key.weight")) {
            require(attention + ".indexer.query_key.weight");
        } else {
            require(attention + ".indexer.query.weight");
            require(attention + ".indexer.key.weight");
        }
        for (const auto* field : {"query_norm", "key_norm", "indexer.query_norm", "indexer.key_norm"})
            norm(attention + "." + field + ".weight");
        if (loader.has(attention + ".indexer.pre_key_norm.weight"))
            norm(attention + ".indexer.pre_key_norm.weight");
        if (!c.experts) {
            require(ffn + ".gate.weight", {c.moe_width, c.hidden});
            require(ffn + ".up.weight", {c.moe_width, c.hidden});
            require(ffn + ".down.weight", {c.hidden, c.moe_width});
            continue;
        }
        const auto experts = ffn + ".experts";
        const bool gate = loader.has(experts + ".gate.weight"), up = loader.has(experts + ".up.weight");
        if (gate != up)
            throw std::runtime_error("incomplete routed Gate/Up pair under " + experts);
        if (gate) {
            routed(experts + ".gate.weight", {c.experts, c.moe_width, c.hidden});
            routed(experts + ".up.weight", {c.experts, c.moe_width, c.hidden});
        } else {
            routed(experts + ".gate_up.weight", {c.experts, 2 * c.moe_width, c.hidden});
        }
        routed(experts + ".down.weight", {c.experts, c.hidden, c.moe_width});
        require(ffn + ".router.weight", {c.experts, c.hidden});
        for (const auto* field : {"router", "gate", "up", "down"})
            require(ffn + ".shared_expert." + field + ".weight");
    }
    for (const auto& tensor : loader.source.tensors()) {
        if (!tensor.name.starts_with("predictor."))
            continue;
        const auto resident = routed_resident.find(tensor.name);
        bytes = add_predictor_bytes(bytes, resident == routed_resident.end() ? tensor.nbytes : resident->second);
    }
    return add_predictor_bytes(bytes, conversion);
}

tensor::Tensor predictor_vocabulary(const LayerLoader& loader, const Config& c) {
    constexpr auto head = "predictor.output.weight";
    constexpr auto tokens = "predictor.output.token_ids";
    const bool has_head = loader.has(head), has_tokens = loader.has(tokens);
    if (has_head != has_tokens)
        throw std::runtime_error("MTP draft output requires both weights and vocabulary IDs");
    if (!has_head)
        return {};
    const auto& metadata = weights::require_tensor(loader.source, tokens);
    if (!(metadata.dtype == "I64" || metadata.dtype == "I32"))
        throw std::runtime_error("MTP draft vocabulary IDs must be integers");
    auto ids = loader.host(tokens);
    const auto& weight = weights::require_tensor(loader.source, head);
    if (!(ids.dim() == 1 && ids.numel() > 0 && weight.shape &&
          *weight.shape == std::vector<int64_t>({ids.numel(), c.hidden})))
        throw std::runtime_error("MTP draft output geometry differs from target");
    auto ordered = tyloi::ops::read_integers(ids);
    std::sort(ordered.begin(), ordered.end());
    if (!(ordered.front() >= 0 && ordered.back() < c.vocab &&
          std::adjacent_find(ordered.begin(), ordered.end()) == ordered.end()))
        throw std::runtime_error("MTP draft vocabulary contains invalid or duplicate IDs");
    return ids;
}

} // namespace

void Predictor::load(const weights::Loader& weights, const LoadOptions& options, const Config& main,
                     tensor::Tensor embed, tensor::Tensor head, double softcap, LayerFactory factory) {
    LayerLoader loader{weights, options.yarn, options.kv_quantization, factory, main.variant};
    if (!loader.has("predictor.embedding_norm.weight") || main.predictor_layers <= 0) {
        if (loader.has_prefix("predictor"))
            throw std::runtime_error("Qwen4 model source contains an incomplete or undeclared MTP head");
        throw std::runtime_error("Qwen4 graph declares the predictor component but the source has no MTP weights");
    }
    if (main.dedicated_predictor_embeddings)
        throw std::runtime_error("Qwen4 dedicated predictor embeddings are not supported");
    embedding = std::move(embed);
    output = std::move(head);
    this->softcap = softcap;
    device = weights.placement.target;
    config = main;
    const auto ids = predictor_vocabulary(loader, main);
    if (options.defer_predictor_weights) {
        auto bytes = predictor_weight_bytes(loader, main);
        if (ids && ids.scalar_type() == tensor::kInt32)
            bytes = add_predictor_bytes(bytes, ids.nbytes());
        auto eager = options;
        eager.defer_predictor_weights = false;
        defer_weights({{device, bytes}}, [weights, eager, factory](tyloi::models::Mtp& value,
                                                                   const std::function<void()>& before_publish) {
            auto& predictor = dynamic_cast<Predictor&>(value);
            Predictor loaded;
            try {
                loaded.load(weights, eager, predictor.config, predictor.embedding, predictor.output, predictor.softcap,
                            factory);
                before_publish();
            } catch (...) {
                // This unpublished candidate is outside the initial model owner's lifetime guard.
                weights.drain();
                throw;
            }
            predictor = std::move(loaded);
        });
        return;
    }
    embedding_norm = loader.norm("predictor.embedding_norm.weight", main.hidden);
    hidden_norm = loader.norm("predictor.hidden_norm.weight", main.hidden * main.streams);
    embedding_fusion = loader.weight("predictor.fusion.embedding.weight");
    hidden_fusion = loader.weight("predictor.fusion.hidden.weight");
    final_mixer = std::make_unique<ops::Residual>(loader.residual("predictor", main, true));
    layers.reserve(main.predictor_layers);
    for (std::int64_t i = 0; i < main.predictor_layers; ++i)
        loader.append_layer(layers, main, static_cast<int>(i), true);
    if (ids) {
        draft_output = loader.weight("predictor.output.weight", weights::TensorParallelAxis::Mirrored);
        draft_token_ids = tyloi::ops::contiguous(tyloi::ops::copy(tyloi::ops::cast(ids, tensor::kInt64), device));
        tyloi::weights::observe_weight(draft_token_ids);
    }
}

static void read_config(Model& model, std::string_view definition, std::int64_t context_size) {
    validate_model_source(*model.source);
    if (!model.accepts_backbone(model.graph.backbone))
        throw std::runtime_error("model backbone does not match the requested causal model");
    for (const auto& component : model.graph.components)
        if (component.kind != "text" && component.kind != "vision" && component.kind != "predictor")
            throw std::runtime_error("unsupported Qwen4 component: " + component.kind);
    if (const auto* vision = model.graph.component("vision");
        vision &&
        (vision->tensor_root != "vision" || vision->implementation != "grid_vit" ||
         vision->input_contract != kGridVisionInputContract || vision->position_policy != kGridMropePositionPolicy))
        throw std::runtime_error("Qwen4 vision requires grid_vit/grid_vision/grid_mrope");
    if (const auto* predictor = model.graph.component("predictor");
        predictor && (predictor->tensor_root != "predictor" || predictor->implementation != "next_token_prediction" ||
                      !predictor->input_contract.empty() || !predictor->position_policy.empty()))
        throw std::runtime_error("unsupported Qwen4 predictor declaration");
    model.load_config(definition);
    if (model.graph.backbone != model.metadata.model_type)
        throw std::runtime_error("Qwen4 model graph and FFN variant disagree");
    const auto layout = model.source->tensor_layout();
    model.config.norm_weight_offset = layout.norm_weight_offset;
    model.config.linear_tiled_heads |= layout.qwen_gdn_gguf_layout;
    if (model.num_hidden_layers() != model.graph.topology.text_layers)
        throw std::runtime_error("model graph/config text-layer topology mismatch");
    if (context_size > 0) {
        if (context_size > model.max_position_embeddings())
            throw std::runtime_error("--ctx-size exceeds max_position_embeddings");
        model.config.maximum = context_size;
        model.metadata.max_position_embeddings = context_size;
    }
}

static void load_weights(Model& model, const tyloi::weights::Loader& tensors, weights::LayerPlacementConfig& placement,
                         const tyloi::models::LoadOptions& options) {
    tyloi::models::validate_native_placement(tensors.placement.tensor, placement, options.gpu_layers);
    if (placement.devices.empty())
        placement.devices = {tensors.placement.target.index};
    if (placement.primary_device() != tensors.placement.target.index)
        throw std::invalid_argument("Qwen4 weight and layer primary devices differ");
    if (options.expert_parallel && model.metadata.num_experts <= 0)
        throw std::runtime_error("--expert-parallel requires a model with routed experts");
    placement.prepare(model.num_hidden_layers());
    const int dense_cpu_layer_count =
        options.gpu_layers >= 0
            ? static_cast<int>(std::max<std::int64_t>(model.num_hidden_layers() - options.gpu_layers, 0))
            : 0;
    if (dense_cpu_layer_count > 0) {
        if (tensors.placement.tensor.enabled() || options.expert_parallel || placement.enabled())
            throw std::runtime_error("--n-gpu-layers cannot be combined with tensor/expert/layer parallelism");
        std::cerr << "dense_layer_placement cpu=0-" << (dense_cpu_layer_count - 1) << " gpu=" << dense_cpu_layer_count
                  << '-' << (model.num_hidden_layers() - 1) << std::endl;
    }
    tyloi::ops::DeviceScope model_guard(tensors.placement.target);
    if (model.graph.has_component("vision") && dense_cpu_layer_count > 0)
        throw std::runtime_error("CUDA grid-Vision currently requires GPU-resident text layers");
    model.device = tensors.placement.target;
    model.activation_type = model.device.is_metal() && tensors.source.metadata().contains("gguf_metadata")
                                ? tensor::kBFloat16
                                : tensor::kFloat16;
    constexpr auto embedding = "model.token_embedding.weight";
    constexpr auto output = "model.output.weight";
    const bool independent = !model.tie_word_embeddings() && tensors.has(output);
    model.embed = tensors.embedding(embedding, independent);
    // A package inspects the checkpoint once for this set of layers. Each
    // layer still checks its placement and operator constraints independently.
    LayerLoader loader{tensors, options.yarn, options.kv_quantization, model.layer_factory(), model.config.variant};
    std::cerr << "model_optimization="
              << (model.optimization_package().empty() ? "generic" : model.optimization_package()) << std::endl;
    model.final_mixer = std::make_unique<ops::Residual>(loader.residual("model", model.config, true));
    model.lm_head = independent ? tensors.weight(output, weights::TensorParallelAxis::Output)
                    : tensors.placement.tensor.enabled()
                        ? tensors.weight(embedding, weights::TensorParallelAxis::Output)
                        : model.embed;
    model.layers.reserve(static_cast<std::size_t>(model.num_hidden_layers()));
    for (int layer = 0; layer < model.num_hidden_layers(); ++layer) {
        const auto progress = tensors.track_layer(layer, model.num_hidden_layers());
        const tensor::Device device(tensors.placement.target.type, placement.device_for_layer(layer));
        const bool cpu = layer < dense_cpu_layer_count;
        tyloi::ops::DeviceScope layer_guard(cpu ? tensor::Device(tensor::kCPU) : device);
        std::cerr << "loading layer " << layer << ' ' << model.metadata.layer_types.at(static_cast<std::size_t>(layer))
                  << ' '
                  << (cpu                ? "CPU"
                      : device.is_cuda() ? "CUDA"
                                         : "Metal")
                  << std::endl;
        LayerLoader placed{tensors.for_layer(cpu ? tensor::Device(tensor::kCPU) : device), options.yarn,
                           options.kv_quantization, loader.factory, model.config.variant};
        placed.append_layer(model.layers, model.config, layer, false);
    }
}

void load(std::unique_ptr<tyloi::models::CausalModel>& owner, std::shared_ptr<const tyloi::ModelSource> source,
          std::string_view definition, const tyloi::weights::Loader& weights, weights::LayerPlacementConfig& placement,
          const tyloi::models::LoadOptions& options) {
    if (!options.cpu_offload_layers.empty())
        throw std::invalid_argument("Qwen4 does not support --cpu-offload-layers");
    if (!source)
        throw std::invalid_argument("Qwen4 requires a model source");
    auto model_graph = graph(*source);
    const auto variant = model_graph.backbone == "qwen4_exp" ? Variant::preview : Variant::released;
    auto selected = make_model(weights.placement.target, variant);
    auto& model = *selected;
    // Keep partially loaded weights alive until the caller drains the device.
    owner = std::move(selected);
    model.host_tokens = options.host_tokens;
    model.source = std::move(source);
    model.graph = std::move(model_graph);
    read_config(model, definition, options.context);
    load_weights(model, weights, placement, options);
    model.parts = std::make_unique<Components>();
    load_components(*model.parts, model, weights, options);
}

} // namespace tyloi::models::qwen4
