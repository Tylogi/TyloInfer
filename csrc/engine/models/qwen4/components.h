#pragma once

#include "engine/models/common/mtp.h"
#include "engine/models/common/vision/grid_encoder.h"

#include <memory>
#include <optional>

namespace tyloi::weights {
struct Loader;
}
namespace tyloi::models {
struct LoadOptions;
}

namespace tyloi::models::qwen4 {

struct Model;

struct Components {
    std::optional<tyloi::models::grid::Vision> vision;
    std::unique_ptr<tyloi::models::Mtp> mtp;
};

/** Load supported optional components using the model's configuration. */
void load_components(Components& result, Model& model, const tyloi::weights::Loader& weights,
                     const tyloi::models::LoadOptions& options);

} // namespace tyloi::models::qwen4
