#pragma once

#include "engine/ops/qsa.h"

namespace tyloi::models {

// All QSA layers share the KV policy selected at load time.
inline const ops::Qsa* first_qsa(const auto& layers) noexcept {
    for (const auto& layer : layers)
        if (layer && layer->qsa)
            return layer->qsa.get();
    return nullptr;
}

} // namespace tyloi::models
