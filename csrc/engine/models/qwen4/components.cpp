#include "engine/models/qwen4/components.h"

#include "engine/models/common/qsa.h"
#include "engine/models/load.h"
#include "engine/models/qwen4/ops.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/weights/loader.h"

#include "engine/models/dflash2/load.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace tyloi::models::qwen4 {

Model::Model() = default;
Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

tyloi::models::Info Model::info() const {
    const bool decode_graph = device.is_cuda();
    auto result = tyloi::models::Info{metadata.vocab_size, config.maximum, metadata.model_type,
        std::size_t(metadata.hidden_size) * sizeof(float) * 8, decode_graph, decode_graph};
    result.streamed_kv = device.is_cuda() && first_qsa(layers);
    result.decision_readout = device.is_cuda() || device.is_metal();
    result.graph = device.is_cuda() ? tyloi::models::GraphOwner::model : tyloi::models::GraphOwner::executor;
    result.graph_weights = tyloi::models::GraphWeights::native;
    result.raw_row_bytes = std::size_t(metadata.hidden_size) * metadata.hc_mult * sizeof(std::uint16_t);
    if (const auto* draft = predictor(); draft && !draft->target_layers().empty())
        result.raw_row_bytes = std::size_t(metadata.hidden_size) * draft->target_layers().size() * sizeof(float);
    return result;
}

MfqModelCapabilities Model::capabilities() const {
    const bool vision = parts && parts->vision.has_value();
    const bool video = vision && parts->vision->supports_video(device);
    return {graph.architecture, graph.has_component("text"), vision, video,
        false, false, false, predictor() != nullptr, "model", video, "qwen_grid"};
}

tyloi::engine::Metrics Model::metrics() const {
    const bool vision = parts && parts->vision.has_value();
    const bool vision_declared = graph.has_component("vision");
    const auto* draft = predictor();
    const bool mtp_declared = graph.has_component("predictor") || (draft && !draft->target_layers().empty());
    const auto* qsa = first_qsa(layers);
    return {{"kv_memory_supported", 0.0}, {"kv_quantization_supported", double(qsa != nullptr)},
        {"kv_quantization_bits", qsa ? qsa->kv_quantization().bits : 0.0}, {"vision_declared", double(vision_declared)},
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
    if (!parts || !parts->vision) throw std::invalid_argument("model has no multimodal component");
    return parts->vision->prepare(*this, state->images, device, tokens, media);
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

void load_components(
        Components& result,
        Model& model,
        const tyloi::weights::Loader& weights,
        bool load_optional_components, const tyloi::models::LoadOptions& load_options) {
    if (!load_optional_components) return;
    if (const auto* component = model.graph.component("vision")) {
        if (model.config.sections.size() != 3)
            throw std::runtime_error("Qwen4 grid-ViT requires three M-RoPE sections");
        result.vision.emplace(grid::Vision::load_qwen4(weights, *model.source, *component,
            model.config.hidden, model.config.vocab, load_options.vision_resident));
    }
    if (!load_options.dflash2_draft_path.empty()) {
        auto draft = dflash2::load_predictor(model, load_options.dflash2_draft_path, model.device,
            model.hidden_size(), model.metadata.vocab_size, model.num_hidden_layers(), "\nattention-input");
        if (draft->target_layers().back() + 1 >= model.num_hidden_layers())
            throw std::invalid_argument("Qwen4 draft taps require a following attention layer");
        result.mtp = std::move(draft);
        return;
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

} // namespace tyloi::models::qwen4
