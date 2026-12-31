#pragma once

#include "engine/models/load.h"

namespace tyloi::models::inkling2 {

void load(std::unique_ptr<CausalModel>&, std::shared_ptr<const ModelSource>, std::string_view, const weights::Loader&,
          weights::LayerPlacementConfig&, const LoadOptions&);

} // namespace tyloi::models::inkling2
