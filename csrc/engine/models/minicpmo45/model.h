#pragma once

#include "engine/models/minicpmo45/layer.h"
#include "engine/models/source/model_config.h"
#include "engine/ops/ops.h"
#include "engine/models/metadata.h"
#include "engine/models/causal_model.h"
#include "engine/models/source/model_graph.h"
#include "engine/models/source/model.h"

#include <memory>
#include <unordered_map>
#include <vector>
namespace tyloi::weights {
struct LayerPlacementConfig;
}
namespace tyloi::weights {
struct Loader;
}
namespace tyloi::models {
struct LoadOptions;
}

namespace tyloi::cuda::minicpmo45 {

// The standalone TTS checkpoint uses offset RMS weights, unlike composite Tts.
struct Model : tyloi::models::CausalModel {
    tyloi::models::Info info() const override;
    models::ModelCapabilities capabilities() const override;
    tyloi::engine::Metrics metrics() const override;
    std::unique_ptr<tyloi::models::State> make_state() const override;
    tyloi::StepSequence<tyloi::models::Prepared>
    prepare(const std::vector<std::int64_t>&, const engine::MultimodalInput&, tyloi::models::State&) const override;
    tensor::Tensor embedding(const tensor::Tensor&, int primary = 0) const override;
    tensor::Tensor normalize(const tensor::Tensor&, std::int64_t batch, std::int64_t tokens) const override;
    tensor::Tensor softcap(const tensor::Tensor&) const override;
    tensor::Tensor
    logits(const tensor::Tensor&, bool capped = true,
           tyloi::models::LogitPrecision precision = tyloi::models::LogitPrecision::model) const override;
    tensor::Tensor forward(tyloi::models::Input, tyloi::models::State&,
                           const tyloi::models::ForwardOptions& = {}) const override;
    std::shared_ptr<const tyloi::ModelSource> source;
    tyloi::ModelGraph graph;
    tyloi::models::ModelConfig config;
    tyloi::models::CausalLmMetadata metadata;
    tyloi::ops::RopeTable rope, cpu_rope;
    std::unordered_map<int, tyloi::ops::RopeTable> device_ropes;
    tensor::Tensor embed, lm_head;
    tensor::Tensor output_norm;
    std::vector<Layer> layers;
};

Model read(std::shared_ptr<const tyloi::ModelSource>, std::string_view definition, int64_t context);
void load(Model&, const tyloi::weights::Loader&, const weights::LayerPlacementConfig&, int cpu_layers,
          const tyloi::ops::YarnScaling&);
void load(std::unique_ptr<tyloi::models::CausalModel>&, std::shared_ptr<const tyloi::ModelSource>,
          std::string_view definition, const tyloi::weights::Loader&, weights::LayerPlacementConfig&,
          const tyloi::models::LoadOptions&);

} // namespace tyloi::cuda::minicpmo45
