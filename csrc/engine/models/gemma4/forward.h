#pragma once

#include "engine/models/gemma4/model.h"
#include "engine/models/gemma4/state.h"

namespace tyloi::cuda::gemma4 {

tensor::Tensor forward_layer(const Layer&, tyloi::state::KvView&, const tensor::Tensor&,
                             const ::tyloi::models::AttentionStep&, const Model::Options&);

} // namespace tyloi::cuda::gemma4
