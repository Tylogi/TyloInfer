#include "engine/models/common/mtp.h"
#include "engine/models/nemotron_h/vision.h"
#include "engine/models/source/model_config.h"
#include "engine/models/nemotron_h/forward.h"
#include "engine/models/nemotron_h/mtp.h"
#include "engine/models/nemotron_h/state.h"
#include "engine/models/load.h"

#include <memory>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda::nemotron_h {

struct Components {
    std::optional<Vision> vision;
    std::unique_ptr<tyloi::models::Mtp> mtp;
};

Model::Model() = default;
Model::~Model() = default;
Model::Model(Model&&) noexcept = default;
Model& Model::operator=(Model&&) noexcept = default;

tyloi::models::Info Model::info() const { return tyloi::models::model_info(metadata); }

models::ModelCapabilities Model::capabilities() const {
    const bool vision = parts && parts->vision.has_value();
    return {graph.architecture,
            graph.has_component("text"),
            vision,
            false,
            false,
            false,
            false,
            predictor() != nullptr,
            "model",
            false,
            "radio"};
}

tyloi::engine::Metrics Model::metrics() const {
    const bool vision = parts && parts->vision.has_value();
    const bool vision_declared = graph.has_component("vision");
    const bool mtp_declared = graph.has_component("predictor");
    return {{"kv_memory_supported", 0.0},
            {"kv_quantization_supported", 0.0},
            {"kv_quantization_bits", 0.0},
            {"vision_declared", double(vision_declared)},
            {"vision_supported", double(vision_declared)},
            {"vision_available", double(vision)},
            {"mtp_declared", double(mtp_declared)},
            {"mtp_supported", double(mtp_declared)},
            {"mtp_available", double(predictor() != nullptr)}};
}

tyloi::models::Mtp* Model::predictor() const noexcept { return parts ? parts->mtp.get() : nullptr; }

std::unique_ptr<tyloi::models::State> Model::make_state() const {
    auto state = std::make_unique<State>(*this);
    if (auto* predictor = this->predictor())
        state->predictor = predictor->make_state();
    return state;
}

tyloi::StepSequence<tyloi::models::Prepared> Model::prepare(const std::vector<std::int64_t>& tokens,
                                                            const engine::MultimodalInput& media,
                                                            tyloi::models::State& state_value) const {
    auto* state = dynamic_cast<State*>(&state_value);
    if (!state || !state->belongs_to(*this))
        throw std::invalid_argument("Nemotron-H state belongs to a different model");
    if (!parts || !parts->vision)
        throw std::invalid_argument("model has no multimodal component");
    return parts->vision->prepare(*this, state->images, tokens, media);
}

Components load_components(Model& model, const tyloi::weights::Loader& weights, bool load_optional_components,
                           bool native_predictor) {
    Components result;
    if (!load_optional_components)
        return result;
    if (const auto* component = model.graph.component("vision")) {
        const auto vision =
            tyloi::models::nemotron_h::RadioVisionConfig::from_json(tyloi::models::config_json(*model.source));
        result.vision.emplace(Vision::load(weights, *component, vision));
    }
    if (!native_predictor || !model.graph.has_component("predictor"))
        return result;
    if (!supports_speculation(model))
        throw std::runtime_error("invalid Nemotron-H predictor model");
    auto predictor = Mtp::load_if_present(weights, model);
    if (!predictor)
        throw std::runtime_error("Nemotron-H graph declares the predictor component but the source has no MTP weights");
    result.mtp = std::make_unique<Mtp>(std::move(*predictor));
    return result;
}

void load(std::unique_ptr<tyloi::models::CausalModel>& owner, std::shared_ptr<const tyloi::ModelSource> source,
          std::string_view definition, const tyloi::weights::Loader& weights, weights::LayerPlacementConfig& placement,
          const tyloi::models::LoadOptions& options) {
    if (!options.cpu_offload_layers.empty())
        throw std::invalid_argument("Nemotron-H does not support --cpu-offload-layers");
    owner = std::make_unique<Model>(read(std::move(source), definition, options.context));
    auto* model = static_cast<Model*>(owner.get());
    model->preallocate_kv = options.preallocate;
    model->kv_quantization = options.kv_quantization;
    load(*model, weights, placement, options.gpu_layers, options.expert_parallel);
    model->parts = std::make_unique<Components>(
        load_components(*model, weights, options.optional_components, options.native_predictor));
}

} // namespace tyloi::cuda::nemotron_h
