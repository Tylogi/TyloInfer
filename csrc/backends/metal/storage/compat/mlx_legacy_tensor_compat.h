#pragma once

#include "engine/models/source/model_graph.h"

namespace tyloi::metal {

class MfqContainer;

// Map record aliases before inferring components from tensor names.
void install_legacy_tensor_compatibility(MfqContainer& model);

tyloi::ModelGraph effective_model_graph(const MfqContainer& model);

} // namespace tyloi::metal
