#pragma once
#include "engine/models/source/model.h"
#include "engine/models/input.h"
#include "engine/models/deepseek_v41/axial_patch_encoder.h"
#include "ops.h"
#include "engine/requests/media.h"
#include "engine/generation/sequence.h"
#include "engine/state/media.h"

#include <span>

namespace tyloi::cuda::deepseek_v41_runtime {

class Vision {
  public:
    /** Load the streamed vision adapter from its model source. */
    static Vision load(std::shared_ptr<const tyloi::ModelSource> source, tyloi::weights::Loader weights,
                       const CommonConfig& config);
    /** Prepare vision embeddings and participation masks using the model state's media cache. */
    tyloi::StepSequence<tyloi::models::Prepared> prepare(const deepseek_v41::Model& language,
                                                         tyloi::cache::Media& images,
                                                         const std::vector<int64_t>& tokens,
                                                         const engine::MultimodalInput& media) const;

  private:
    Vision(std::shared_ptr<const tyloi::ModelSource> source, tyloi::weights::Loader weights, CommonConfig config);
    tyloi::StepSequence<tensor::Tensor> encode(std::span<const float> pixels, int height, int width,
                                               tensor::Device device) const;
    std::shared_ptr<const tyloi::ModelSource> source_;
    tyloi::weights::Loader weights_;
    CommonConfig config_;
    axial_patch_vision::Encoder encoder_;
};

} // namespace tyloi::cuda::deepseek_v41_runtime
