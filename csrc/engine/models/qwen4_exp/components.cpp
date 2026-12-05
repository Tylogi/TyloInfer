#include "engine/models/qwen4_exp/components.h"

#include "engine/models/load.h"
#include "engine/models/source/model_config.h"
#include "engine/models/qwen4_exp/ops.h"
#include "engine/models/qwen4_exp/predictor.h"
#include "engine/weights/loader.h"

#if TYLOINFER_HAS_CUDA
#include "engine/models/dflash2/model.h"
#endif

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace tyloi::models::qwen4_exp {

Model::Model() = default;
Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

tyloi::models::Info Model::info() const {
    const bool decode_graph = device.is_cuda();
    auto result = tyloi::models::Info{metadata.vocab_size, config.maximum, metadata.model_type,
        std::size_t(metadata.hidden_size) * sizeof(float) * 8, decode_graph, decode_graph};
    result.streamed_kv = device.is_cuda() && std::any_of(layers.begin(), layers.end(),
        [](const auto& layer) { return bool(layer->qsa); });
    result.decision_readout = device.is_cuda();
    result.graph = device.is_cuda() ? tyloi::models::GraphOwner::model : tyloi::models::GraphOwner::executor;
    result.graph_weights = tyloi::models::GraphWeights::native;
    result.raw_row_bytes = std::size_t(metadata.hidden_size) * metadata.hc_mult * sizeof(std::uint16_t);
    if (const auto* draft = predictor(); draft && !draft->target_layers().empty())
        result.raw_row_bytes = std::size_t(metadata.hidden_size) * draft->target_layers().size() * sizeof(float);
    return result;
}

MfqModelCapabilities Model::capabilities() const {
    const bool vision = parts && parts->grid_vision.has_value();
    return {graph.architecture, graph.has_component("text"), vision, false,
        false, false, false, predictor() != nullptr, "model"};
}

tyloi::engine::Metrics Model::metrics() const {
    const bool vision = parts && parts->grid_vision.has_value();
    const bool vision_declared = graph.has_component("vision");
    const auto* draft = predictor();
    const bool mtp_declared = graph.has_component("predictor") || (draft && !draft->target_layers().empty());
    return {{"kv_memory_supported", 0.0}, {"kv_quantization_supported", 0.0},
        {"kv_quantization_bits", 0.0}, {"vision_declared", double(vision_declared)},
        {"vision_supported", double(vision_declared)}, {"vision_available", double(vision)},
        {"mtp_declared", double(mtp_declared)}, {"mtp_supported", double(mtp_declared)},
        {"mtp_available", double(draft != nullptr)}};
}

tyloi::models::Mtp* Model::predictor() const noexcept { return parts ? parts->mtp.get() : nullptr; }

std::unique_ptr<tyloi::models::State> Model::make_state() const {
    auto state = std::make_unique<State>(*this);
    if (auto* mtp = predictor(); mtp && mtp->weights_ready()) state->predictor = mtp->make_state();
    return state;
}

tyloi::StepSequence<tyloi::models::Prepared> Model::prepare(
        const std::vector<std::int64_t>& tokens, const MfqMultimodalInput& media,
        tyloi::models::State& state_value) const {
    auto* state = dynamic_cast<State*>(&state_value);
    if (!state || !state->belongs_to(*this))
        throw std::invalid_argument("Qwen4 state belongs to a different model");
    if (!parts) throw std::invalid_argument("model has no multimodal component");
    return parts->prepare(*this, state->images, device, tokens, media);
}

tyloi::engine::Metrics Components::profile_metrics(const Model&, const State& state) const {
    return state.graph_registry ? state.graph_registry->metrics() : tyloi::engine::Metrics{};
}

std::optional<tyloi::engine::Metrics> Components::memory_metrics(const Model&, const State& state) const {
    auto result = state.metrics();
    std::erase_if(result, [](const auto& entry) {
        return entry.first == "decode_graph_count" || entry.first.starts_with("cuda_graph_profile_");
    });
    return result;
}

tyloi::StepSequence<tyloi::models::Prepared> Components::prepare(
        const Model& language, tyloi::cache::Media& images,
        Device device,
        const std::vector<int64_t>& tokens, const MfqMultimodalInput& media) const {
    if (grid_vision) return grid_vision->prepare(
        language, images, device, tokens, media);
    throw std::invalid_argument("model has no multimodal component");
}

void load_components(
        Components& result,
        Model& model,
        const tyloi::weights::Loader& weights,
        bool load_optional_components, const tyloi::models::LoadOptions& load_options) {
    if (!load_optional_components) return;
    if (const auto* component = model.graph.component("vision")) {
        const auto document = nlohmann::json::parse(
            tyloi::models::config_json(*model.source));
        const auto& vision = document.at("vision_config");
        if (vision.value("hidden_act", std::string("gelu_pytorch_tanh")) != "gelu_pytorch_tanh" ||
                !vision.value("deepstack_visual_indexes", std::vector<int>{}).empty())
            throw std::runtime_error("unsupported Qwen4 grid-ViT activation or deepstack");
        tyloi::GridVisionConfig config;
        config.hidden_size = vision.at("hidden_size").get<int64_t>();
        config.intermediate_size = vision.at("intermediate_size").get<int64_t>();
        config.depth = vision.at("depth").get<int64_t>();
        config.num_heads = vision.at("num_heads").get<int64_t>();
        config.in_channels = vision.value("in_channels", int64_t{3});
        config.patch_size = vision.at("patch_size").get<int64_t>();
        config.temporal_patch_size = vision.at("temporal_patch_size").get<int64_t>();
        config.spatial_merge_size = vision.value("spatial_merge_size", int64_t{2});
        config.out_hidden_size = vision.at("out_hidden_size").get<int64_t>();
        config.num_position_embeddings = vision.at("num_position_embeddings").get<int64_t>();
        config.rope_theta = vision.value("rope_theta", 10000.0);
        if (vision.contains("rope_parameters"))
            config.rope_theta = vision.at("rope_parameters").value("rope_theta", config.rope_theta);
        config.layer_norm_eps = vision.value("layer_norm_eps", 1e-6);
        config.validate();
        const auto image = document.at("image_token_id").get<int64_t>();
        const auto video = document.at("video_token_id").get<int64_t>();
        if (config.out_hidden_size != model.config.hidden || model.config.sections.size() != 3 ||
                image < 0 || video < 0 || image >= model.config.vocab || video >= model.config.vocab || image == video)
            throw std::runtime_error("invalid Qwen4 grid-ViT text geometry or placeholder IDs");
        result.grid_vision.emplace(
            tyloi::models::grid::Vision::load(
                weights, weights.cache(), config, image, video,
                component->input_contract, component->position_policy, load_options.vision_resident));
    }
    if (!load_options.dflash2_draft_path.empty()) {
#if TYLOINFER_HAS_CUDA
        auto draft = dflash2::load(model, load_options.dflash2_draft_path, model.device,
            model.hidden_size(), model.metadata.vocab_size, model.num_hidden_layers());
        if (draft->target_layers().back() + 1 >= model.num_hidden_layers())
            throw std::invalid_argument("Qwen4 draft taps require a following attention layer");
        draft->cache_key += "\nattention-input-v1";
        result.mtp = std::move(draft);
        return;
#else
        throw std::invalid_argument("DFlash2 requires CUDA");
#endif
    }
    if (!load_options.native_predictor || !model.graph.has_component("predictor")) return;
    if (!model.supports_speculation())
        throw std::runtime_error("invalid Qwen4 predictor model");
    auto predictor = Predictor::load_if_present(
        weights, load_options, model.config, model.embed, model.lm_head,
        model.metadata.final_logit_softcapping, model.layer_factory());
    if (!predictor.has_value())
        throw std::runtime_error("Qwen4 graph declares the predictor component but the source has no MTP weights");
    result.mtp = std::make_unique<Predictor>(std::move(*predictor));
}

} // namespace tyloi::models::qwen4_exp
