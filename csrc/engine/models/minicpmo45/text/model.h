#pragma once

#include "engine/models/minicpmo45/layer.h"
#include "engine/models/minicpmo45/config.h"
#include "engine/backends/cuda/ops/rope/rope.h"
#include "engine/models/metadata.h"
#include "engine/models/causal_model.h"
#include "engine/models/source/model_graph.h"
#include "engine/models/source/model.h"

#include <memory>
#include <unordered_map>
#include <vector>

struct MiniCPMO45VisionEncoder;
struct MiniCPMO45Resampler;
struct MiniCPMO45AudioEncoder;
namespace tyloi::cuda::minicpmo45 {
struct Tts;
}

namespace tyloi::cuda::minicpmo45::text {
using Config = tyloi::models::minicpmo45::Config;

struct Model : tyloi::models::CausalModel {
    bool preallocate_kv = false;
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
    Config config;
    tyloi::models::CausalLmMetadata metadata;
    int primary = 0;
    tensor::Tensor embed, lm_head;
    tensor::Tensor output_norm;
    tyloi::ops::RopeTable rope, cpu_rope;
    std::unordered_map<int, tyloi::ops::RopeTable> device_ropes;
    std::vector<Layer> layers;
    std::shared_ptr<MiniCPMO45VisionEncoder> vision;
    std::shared_ptr<MiniCPMO45Resampler> resampler;
    std::shared_ptr<MiniCPMO45AudioEncoder> audio;
    std::shared_ptr<Tts> tts;
};
} // namespace tyloi::cuda::minicpmo45::text
