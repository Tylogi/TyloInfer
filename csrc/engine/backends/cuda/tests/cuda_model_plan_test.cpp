#include "engine/models/source/model_graph.h"
#include "nlohmann/json.hpp"

#include <iostream>
#include <stdexcept>
#include <string>
#include <string_view>

namespace {

using nlohmann::json;

void require(bool value, const char* message) {
    if (!value) throw std::runtime_error(message);
}

struct Plan {
    std::string_view backbone;
    std::string_view vision;
    std::string_view input;
    std::string_view positions;
    std::string_view predictor;
};

json describe(const Plan& plan) {
    json roots = json::array({"model"});
    json components = json::array({
        {{"kind", "text"}, {"tensor_root", "model"},
         {"implementation", plan.backbone}, {"policy", "decoder"}},
    });
    json topology = {{"text_layers", 4}};
    json capabilities = json::array({"text"});
    if (!plan.vision.empty()) {
        roots.push_back("vision");
        components.push_back({
            {"kind", "vision"}, {"tensor_root", "vision"},
            {"implementation", plan.vision}, {"policy", "optional"},
            {"input_contract", plan.input}, {"position_policy", nullptr},
        });
        if (!plan.positions.empty()) {
            components.back()["position_policy"] = plan.positions;
        }
        topology["vision_layers"] = 2;
        capabilities.push_back("vision");
    }
    if (!plan.predictor.empty()) {
        roots.push_back("predictor");
        components.push_back({
            {"kind", "predictor"}, {"tensor_root", "predictor"},
            {"implementation", plan.predictor}, {"policy", "optional"},
            {"options", {{"history", "target_hidden"}}},
        });
        topology["predictor_layers"] = 1;
        capabilities.push_back("speculative_prediction");
    }
    return {
        {"schema_version", 1}, {"architecture", plan.backbone},
        {"canonical_naming", {{"namespace", tyloi::kCanonicalTensorNamespace},
                             {"version", 1}, {"component_roots", roots}}},
        {"graph", {{"kind", "causal_lm"}, {"backbone", plan.backbone},
                   {"components", components}}},
        {"topology", topology}, {"capabilities", capabilities},
    };
}

void check_description(const Plan& plan) {
    const auto graph = tyloi::ModelGraph::from_json(describe(plan).dump());
    const auto* text = graph.component("text");
    require(graph.schema_version == 1 && graph.tensor_naming_version == 1 &&
            graph.architecture == plan.backbone && graph.backbone == plan.backbone &&
            graph.graph_kind == "causal_lm" &&
            graph.tensor_namespace == tyloi::kCanonicalTensorNamespace &&
            graph.topology.text_layers == 4 && text && text->policy == "decoder" &&
            text->tensor_root == "model" && text->implementation == plan.backbone &&
            graph.has_capability("text"), "text graph declaration changed");

    const auto* vision = graph.component("vision");
    const bool declares_vision = !plan.vision.empty();
    require((vision != nullptr) == declares_vision &&
            graph.has_capability("vision") == declares_vision &&
            graph.topology.vision_layers == (declares_vision ? 2 : 0),
            "optional vision declaration changed");
    if (vision) {
        require(vision->tensor_root == "vision" && vision->policy == "optional" &&
                vision->implementation == plan.vision &&
                vision->input_contract == plan.input &&
                vision->position_policy == plan.positions,
                "vision input or position contract changed");
    }

    const auto* predictor = graph.component("predictor");
    const bool declares_predictor = !plan.predictor.empty();
    require((predictor != nullptr) == declares_predictor &&
            graph.has_capability("speculative_prediction") == declares_predictor &&
            graph.topology.predictor_layers == (declares_predictor ? 1 : 0) &&
            graph.component_roots.size() ==
                1 + static_cast<std::size_t>(declares_vision) +
                    static_cast<std::size_t>(declares_predictor),
            "optional predictor declaration changed");
    if (predictor) {
        require(predictor->tensor_root == "predictor" &&
                predictor->policy == "optional" &&
                predictor->implementation == plan.predictor &&
                predictor->options.at("history") == "target_hidden",
                "predictor metadata changed");
    }
    require(!graph.has_capability("audio_output") && !graph.has_component("audio"),
            "undeclared graph capability or component appeared");
}

void reject(const json& invalid, const char* message) {
    try {
        (void)tyloi::ModelGraph::from_json(invalid.dump());
    } catch (const std::invalid_argument&) {
        return;
    }
    throw std::runtime_error(message);
}

void check_constraints() {
    const auto valid = describe({
        "qwen3_5", "grid_vit", tyloi::kGridVisionInputContract,
        tyloi::kGridMropePositionPolicy, "next_token_prediction"});
    auto invalid = valid;
    invalid["graph"]["components"][0]["implementation"] = "qwen4_exp";
    reject(invalid, "backbone and text component disagreed");
    invalid = valid;
    invalid["canonical_naming"]["component_roots"].push_back("unreferenced");
    reject(invalid, "unused tensor root was accepted");
    invalid = valid;
    invalid["graph"]["components"][1]["tensor_root"] = "foreign";
    reject(invalid, "undeclared tensor root was accepted");
    invalid = valid;
    invalid["graph"]["components"][1]["position_policy"] = "Other Position";
    reject(invalid, "invalid position identity was accepted");
    invalid = valid;
    invalid["graph"]["components"][2]["options"]["history"] = 12;
    reject(invalid, "non-textual predictor option was accepted");
    invalid = valid;
    invalid["topology"]["predictor_layers"] = 0;
    reject(invalid, "predictor with missing topology was accepted");
    invalid = valid;
    invalid["capabilities"].push_back("vision");
    reject(invalid, "duplicate capability was accepted");
}

} // namespace

int main() try {
    // These cases exercise graph metadata. Model loaders establish actual availability.
    for (const Plan& plan : {
            Plan{"qwen3_5", "grid_vit", tyloi::kGridVisionInputContract,
                 tyloi::kGridMropePositionPolicy, "next_token_prediction"},
            Plan{"qwen3_5", {}, {}, {}, "experimental_draft"},
            Plan{"qwen4_exp", {}, {}, {}, "next_token_prediction"},
            Plan{"glm5_next", {}, {}, {}, "next_token_prediction"},
            Plan{"gemma4", {}, {}, {}, {}},
            Plan{"minicpmo45", "minicpmo45_vision", "minicpmo45_vision.v1", {}, {}},
            Plan{"nemotron_h", "radio", tyloi::kRadioCpeInputContract, {},
                 "next_token_prediction"},
            Plan{"deepseek_v4", {}, {}, {}, "dspark"},
            Plan{"deepseek_v41", "deepseek_v41_vision", "deepseek_v41_vision.v1",
                 "deepseek_v41_positions", "deepseek_v41_dspark"},
            Plan{"unknown_experimental", {}, {}, {}, {}}}) {
        check_description(plan);
        check_description({plan.backbone, {}, {}, {}, {}});
    }
    check_constraints();
    std::cout << "Model graph declaration tests passed\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
