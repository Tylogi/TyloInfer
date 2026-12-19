#pragma once

#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tyloi { class ModelSource; }

namespace tyloi {

inline constexpr std::string_view kModelGraphAsset =
    "__mfq_asset__/model_graph.json";
inline constexpr std::string_view kHfSourceMapAsset =
    "__mfq_asset__/hf/source_tensor_map.json";
inline constexpr std::string_view kCanonicalTensorNamespace =
    "mfq.tensor";
inline constexpr std::string_view kGridVisionInputContract =
    "grid_vision";
inline constexpr std::string_view kGridMropePositionPolicy =
    "grid_mrope";
// Cropped-position-embedding towers (RADIO) take normalized row-major patches
// and expose no multimodal position policy.
inline constexpr std::string_view kRadioCpeInputContract =
    "radio_cpe";

struct ModelGraphTopology {
    std::int64_t text_layers = 0;
    std::int64_t vision_layers = 0;
    std::int64_t predictor_layers = 0;
};

// A component describes one composable part of the inference graph. The
// implementation and policies are stable semantic IDs validated by the
// family's loader; they are not source-model class names.
struct ModelGraphComponent {
    std::string kind;
    std::string tensor_root;
    std::string implementation;
    std::string policy;
    std::string input_contract;
    std::string position_policy;
    std::unordered_map<std::string, std::string> options;
};

struct ModelGraph {
    std::string architecture;
    std::string graph_kind;
    std::string backbone;
    std::string tensor_namespace;
    std::vector<std::string> component_roots;
    ModelGraphTopology topology;
    std::vector<ModelGraphComponent> components;
    std::vector<std::string> capabilities;

    static ModelGraph from_json(std::string_view payload);
    // GGUF and other sources without model_graph.json describe components implicitly.
    static ModelGraph infer(std::string_view architecture, std::string_view config_json,
        const std::function<bool(std::string_view)>& contains_tensor);

    const ModelGraphComponent* component(std::string_view kind) const noexcept;
    bool has_component(std::string_view kind) const noexcept {
        return component(kind) != nullptr;
    }
    bool has_capability(std::string_view capability) const noexcept;
};

namespace models {

ModelGraph graph(const ModelSource& source);

} // namespace models

} // namespace tyloi
