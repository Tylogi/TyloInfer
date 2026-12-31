#pragma once

#include "engine/tensor/tensor.h"
#include "engine/models/deepseek_v41/axial_patch_vision.h"
#include "engine/generation/sequence.h"
#include "engine/weights/loader.h"

#include <cstdint>
#include <utility>

namespace tyloi::cuda::axial_patch_vision {

using Config = tyloi::models::axial_patch_vision::Config;

class Encoder {
  public:
    static Encoder load(const weights::Loader& loader, const Config& config);

    // Patches are [H*W,3,P,P] or [H*W,3*P*P]. Each block borrows its own workspace.
    StepSequence<tensor::Tensor> encode(tensor::Tensor patches, int height, int width) const;

  private:
    Encoder(weights::Loader loader, Config config) : loader_(std::move(loader)), config_(std::move(config)) {}

    weights::Loader loader_;
    Config config_;
};

} // namespace tyloi::cuda::axial_patch_vision
