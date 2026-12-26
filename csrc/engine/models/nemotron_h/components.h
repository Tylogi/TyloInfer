#pragma once

#include "engine/models/common/mtp.h"
#include "engine/models/nemotron_h/vision.h"

#include <memory>
#include <optional>
#include <vector>

namespace tyloi::weights {
struct Loader;
}

namespace tyloi::cuda::nemotron_h {

struct Components {
    std::optional<Vision> vision;
    std::unique_ptr<tyloi::models::Mtp> mtp;
};

Components load_components(Model& model, const tyloi::weights::Loader& weights, bool load_optional_components,
                           bool native_predictor = true);

} // namespace tyloi::cuda::nemotron_h
