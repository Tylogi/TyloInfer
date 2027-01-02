#include "engine/models/qwen4/components.h"

#include "engine/models/load.h"
#include "engine/models/qwen4/model.h"
#include "engine/models/qwen4/predictor.h"
#include "engine/weights/loader.h"

#include "engine/models/dflash2/load.h"
#include "engine/models/qwen4/runtime_family.h"

#include <stdexcept>
#include <utility>

namespace tyloi::models::qwen4 {

void load_components(Components& result, Model& model, const tyloi::weights::Loader& weights,
                     const tyloi::models::LoadOptions& load_options) {
    if (!load_options.optional_components)
        return;
    if (const auto* component = model.graph.component("vision")) {
        if (model.config.sections.size() != 3)
            throw std::runtime_error("Qwen4 grid-ViT requires three M-RoPE sections");
        result.vision.emplace(grid::Vision::load_qwen4(weights, *model.source, *component, model.config.hidden,
                                                       model.config.vocab, load_options.vision_resident));
    }
    if (!load_options.dflash2_draft_path.empty()) {
        const auto tap_plan = target_tap_plan(model.config.variant);
        result.mtp = dflash2::load_predictor(
            model, load_options.dflash2_draft_path, model.device, model.hidden_size(), model.metadata.vocab_size,
            tap_plan.available_layers(model.num_hidden_layers()), tap_plan.feature_key());
        return;
    }
    if (!load_options.native_predictor || !model.graph.has_component("predictor"))
        return;
    if (!model.supports_speculation())
        throw std::runtime_error("invalid Qwen4 predictor model");
    auto predictor = std::make_unique<Predictor>();
    auto& draft = *predictor;
    result.mtp = std::move(predictor);
    draft.load(weights, load_options, model.config, model.embed, model.lm_head, model.metadata.final_logit_softcapping,
               model.layer_factory());
}

} // namespace tyloi::models::qwen4
