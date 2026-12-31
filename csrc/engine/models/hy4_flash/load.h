#pragma once

#include "engine/models/load.h"

namespace tyloi::models::hy4_flash {

void load(std::unique_ptr<CausalModel>& model, std::shared_ptr<const ModelSource> source, std::string_view definition,
          const weights::Loader& loader, weights::LayerPlacementConfig& placement, const LoadOptions& options);

} // namespace tyloi::models::hy4_flash
