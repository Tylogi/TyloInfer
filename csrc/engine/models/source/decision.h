#pragma once

#include "engine/models/source/model.h"
#include "engine/tensor/tensor.h"
#include "engine/requests/decision.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::models {

inline constexpr char decision_config_asset[] = "__mfq_asset__/decision_config.json";
inline constexpr char decision_readout_asset[] = "__mfq_asset__/readout.safetensors";
inline constexpr std::size_t decision_config_limit = 1u << 20;
inline constexpr std::size_t decision_readout_limit = 256u << 20;

inline std::size_t decision_asset_limit(std::string_view name) {
    if (name == decision_config_asset)
        return decision_config_limit;
    if (name == decision_readout_asset)
        return decision_readout_limit;
    return std::numeric_limits<std::size_t>::max();
}

std::optional<DecisionSpec> decision_spec(const ModelSource& source);
struct DecisionMatrix {
    std::vector<std::byte> bytes;
    std::size_t offset;
    ScalarType dtype;
};
DecisionMatrix read_decision_matrix(const ModelSource& source, std::int64_t hidden);

} // namespace tyloi::models
