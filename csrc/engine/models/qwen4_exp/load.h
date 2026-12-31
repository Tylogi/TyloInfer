#pragma once

#include <memory>
#include <string_view>
namespace tyloi::weights {
struct LayerPlacementConfig;
}
namespace tyloi {
class ModelSource;
}
namespace tyloi::weights {
struct Loader;
}
namespace tyloi::models {
class CausalModel;
struct LoadOptions;
} // namespace tyloi::models

namespace tyloi::models::qwen4_exp {

void load(std::unique_ptr<tyloi::models::CausalModel>& owner, std::shared_ptr<const tyloi::ModelSource> source,
          std::string_view definition, const tyloi::weights::Loader& weights, weights::LayerPlacementConfig& placement,
          const tyloi::models::LoadOptions& options);

} // namespace tyloi::models::qwen4_exp
