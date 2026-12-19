#include "model_graph.h"

#include "engine/models/source/model_config.h"
#include "nlohmann/json.hpp"
#include "engine/models/source/model.h"

#include <algorithm>
#include <cctype>
#include <limits>
#include <stdexcept>
#include <unordered_set>

namespace tyloi {
namespace {

using json = nlohmann::json;

std::int64_t nonnegative_integer(
    const json& object,
    const char* key,
    std::int64_t fallback = 0) {
    const auto found = object.find(key);
    if (found == object.end()) return fallback;
    if (!found->is_number_integer()) {
        throw std::invalid_argument(
            std::string("model graph field must be an integer: ") + key);
    }
    const auto value = found->get<std::int64_t>();
    if (value < 0) {
        throw std::invalid_argument(
            std::string("model graph field must be non-negative: ") + key);
    }
    return value;
}

std::string required_identity(const json& object, const char* key) {
    const auto found = object.find(key);
    if (found == object.end() || !found->is_string()) {
        throw std::invalid_argument(
            std::string("model graph is missing string field: ") + key);
    }
    auto value = found->get<std::string>();
    if (value.empty() || value.size() > 128 ||
        std::any_of(value.begin(), value.end(), [](unsigned char character) {
            return !(character == '_' || character == '-' || character == '.' ||
                     character >= '0' && character <= '9' ||
                     character >= 'a' && character <= 'z');
        })) {
        throw std::invalid_argument(
            std::string("model graph field is not a stable identity: ") + key);
    }
    return value;
}

std::string optional_identity(const json& object, const char* key) {
    const auto found = object.find(key);
    if (found == object.end() || found->is_null()) return {};
    return required_identity(object, key);
}

std::string normalize_input_contract(std::string value) {
    // Older model graph assets carried a suffix on these semantic contracts.
    // Normalize that external spelling once while reading the asset; no
    // backend should need to know about the retired spelling.
    static constexpr std::string_view legacy[] = {
        "grid_vision.v1", "radio_cpe.v1", "deepseek_v4_vision.v1",
        "deepseek_v41_vision.v1", "minicpmo45.v1"};
    static constexpr std::string_view current[] = {
        "grid_vision", "radio_cpe", "deepseek_v4_vision",
        "deepseek_v41_vision", "minicpmo45"};
    for (size_t index = 0; index < sizeof(legacy) / sizeof(*legacy); ++index) {
        if (value == legacy[index]) return std::string(current[index]);
    }
    return value;
}

ModelGraphComponent parse_component(const json& value) {
    if (!value.is_object()) {
        throw std::invalid_argument("model graph component must be an object");
    }
    ModelGraphComponent result;
    result.kind = required_identity(value, "kind");
    result.tensor_root = required_identity(value, "tensor_root");
    result.implementation = required_identity(value, "implementation");
    result.policy = optional_identity(value, "policy");
    result.input_contract = normalize_input_contract(
        optional_identity(value, "input_contract"));
    result.position_policy = optional_identity(value, "position_policy");
    const auto options = value.find("options");
    if (options != value.end()) {
        if (!options->is_object()) {
            throw std::invalid_argument(
                "model graph component options must be an object");
        }
        for (auto item = options->begin(); item != options->end(); ++item) {
            if (!item.value().is_string()) {
                throw std::invalid_argument(
                    "model graph component option must be a string");
            }
            result.options.emplace(item.key(), item.value().get<std::string>());
        }
    }
    return result;
}

std::string identity(std::string_view value) {
    std::string result(value);
    std::transform(
        result.begin(), result.end(), result.begin(),
        [](unsigned char character) {
            return character == '-' ? '_' :
                static_cast<char>(std::tolower(character));
        });
    return result;
}

const json& object_or(const json& parent, const char* key) {
    const auto found = parent.find(key);
    return found != parent.end() && found->is_object() ? *found : parent;
}

std::string string_value(const json& value, const char* key) {
    const auto found = value.find(key);
    return found != value.end() && found->is_string()
        ? found->get<std::string>() : std::string{};
}

std::int64_t integer_value(
        const json& value, const char* key, std::int64_t fallback = 0) {
    const auto found = value.find(key);
    return found != value.end() && found->is_number_integer()
        ? found->get<std::int64_t>() : fallback;
}

bool starts_with(std::string_view value, std::string_view prefix) {
    return value.substr(0, prefix.size()) == prefix;
}

} // namespace

namespace models {

ModelGraph graph(const ModelSource& source) {
    if (auto stored = source.model_graph()) return *stored;
    const auto config = config_json(source);
    return ModelGraph::infer(
        source.architecture(), config,
        [&](std::string_view name) { return source.find_tensor(name) != nullptr; });
}

} // namespace models

ModelGraph ModelGraph::from_json(std::string_view payload) {
    json root;
    try {
        root = json::parse(payload);
    } catch (const json::exception& error) {
        throw std::invalid_argument(
            std::string("invalid MFQ model graph JSON: ") + error.what());
    }
    if (!root.is_object()) {
        throw std::invalid_argument("MFQ model graph must be an object");
    }

    ModelGraph result;
    const auto version = nonnegative_integer(root, "schema_version");
    if (version <= 0 ||
        version > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument("unsupported MFQ model graph schema version");
    }
    result.architecture = required_identity(root, "architecture");

    const auto naming = root.find("canonical_naming");
    if (naming == root.end() || !naming->is_object()) {
        throw std::invalid_argument(
            "MFQ model graph has no canonical_naming contract");
    }
    result.tensor_namespace = required_identity(*naming, "namespace");
    if (result.tensor_namespace != kCanonicalTensorNamespace) {
        throw std::invalid_argument(
            "MFQ model graph uses an unsupported tensor namespace");
    }
    const auto naming_version = nonnegative_integer(*naming, "version");
    if (naming_version <= 0 ||
        naming_version > std::numeric_limits<std::int32_t>::max()) {
        throw std::invalid_argument(
            "MFQ model graph has an invalid tensor naming version");
    }
    const auto roots = naming->find("component_roots");
    if (roots == naming->end() || !roots->is_array() || roots->empty()) {
        throw std::invalid_argument(
            "MFQ model graph must declare canonical component_roots");
    }
    std::unordered_set<std::string> declared_roots;
    for (const auto& root : *roots) {
        if (!root.is_string()) {
            throw std::invalid_argument(
                "MFQ model graph component root must be a string");
        }
        json wrapper = {{"root", root}};
        auto identity = required_identity(wrapper, "root");
        if (!declared_roots.insert(identity).second) {
            throw std::invalid_argument(
                "MFQ model graph component root is duplicated: " + identity);
        }
        result.component_roots.push_back(std::move(identity));
    }

    const auto topology = root.find("topology");
    if (topology == root.end() || !topology->is_object()) {
        throw std::invalid_argument("MFQ model graph has no topology");
    }
    result.topology = {
        nonnegative_integer(*topology, "text_layers"),
        nonnegative_integer(*topology, "vision_layers"),
        nonnegative_integer(*topology, "predictor_layers"),
    };

    const auto graph = root.find("graph");
    const json* components = nullptr;
    if (graph != root.end()) {
        if (!graph->is_object()) {
            throw std::invalid_argument("MFQ model graph.graph must be an object");
        }
        result.graph_kind = required_identity(*graph, "kind");
        result.backbone = required_identity(*graph, "backbone");
        const auto found = graph->find("components");
        if (found != graph->end()) components = &*found;
    }
    if (result.graph_kind.empty() || result.backbone.empty()) {
        throw std::invalid_argument(
            "MFQ model graph must declare graph.kind and graph.backbone");
    }
    if (components == nullptr) {
        const auto found = root.find("components");
        if (found != root.end()) components = &*found;
    }
    if (components == nullptr || !components->is_array() || components->empty()) {
        throw std::invalid_argument(
            "MFQ model graph must declare a non-empty component list");
    }
    std::unordered_set<std::string> component_kinds;
    for (const auto& component : *components) {
        auto parsed = parse_component(component);
        if (!component_kinds.insert(parsed.kind).second) {
            throw std::invalid_argument(
                "MFQ model graph declares a component kind twice: " +
                parsed.kind);
        }
        if (declared_roots.find(parsed.tensor_root) == declared_roots.end()) {
            throw std::invalid_argument(
                "MFQ model graph component uses an undeclared tensor root: " +
                parsed.tensor_root);
        }
        result.components.push_back(std::move(parsed));
    }
    for (const auto& root : declared_roots) {
        if (std::none_of(
                result.components.begin(), result.components.end(),
                [&](const ModelGraphComponent& component) {
                    return component.tensor_root == root;
                })) {
            throw std::invalid_argument(
                "MFQ model graph declares an unused tensor root: " + root);
        }
    }
    if (!result.has_component("text")) {
        throw std::invalid_argument(
            "MFQ model graph must declare exactly one text component");
    }
    if (result.component("text")->implementation != result.backbone) {
        throw std::invalid_argument(
            "MFQ model graph text implementation/backbone disagree");
    }
    if (result.topology.text_layers <= 0) {
        throw std::invalid_argument(
            "MFQ model graph text topology must be positive");
    }
    if (result.has_component("vision") != (result.topology.vision_layers > 0)) {
        throw std::invalid_argument(
            "MFQ model graph Vision component/topology disagree");
    }
    if (result.has_component("predictor") !=
        (result.topology.predictor_layers > 0)) {
        throw std::invalid_argument(
            "MFQ model graph predictor component/topology disagree");
    }

    const auto capabilities = root.find("capabilities");
    if (capabilities != root.end()) {
        if (!capabilities->is_array()) {
            throw std::invalid_argument(
                "MFQ model graph capabilities must be an array");
        }
        std::unordered_set<std::string> seen;
        for (const auto& capability : *capabilities) {
            if (!capability.is_string()) {
                throw std::invalid_argument(
                    "MFQ model graph capability must be a string");
            }
            const auto identity = capability.get<std::string>();
            if (!seen.insert(identity).second) {
                throw std::invalid_argument(
                    "MFQ model graph capability is duplicated: " + identity);
            }
            result.capabilities.push_back(identity);
        }
    }
    return result;
}

const ModelGraphComponent* ModelGraph::component(
        std::string_view kind) const noexcept {
    const auto found = std::find_if(
        components.begin(), components.end(),
        [kind](const ModelGraphComponent& value) {
            return value.kind == kind;
        });
    return found == components.end() ? nullptr : &*found;
}

bool ModelGraph::has_capability(std::string_view capability) const noexcept {
    return std::find(capabilities.begin(), capabilities.end(), capability) !=
        capabilities.end();
}

ModelGraph ModelGraph::infer(
    std::string_view artifact_architecture,
    std::string_view model_config_json,
    const std::function<bool(std::string_view)>& contains_tensor) {
    json config;
    try {
        config = json::parse(model_config_json);
    } catch (const json::exception& error) {
        throw std::invalid_argument(
            std::string("invalid model config: ") + error.what());
    }
    if (!config.is_object()) {
        throw std::invalid_argument("model config must be an object");
    }
    const auto& text = object_or(config, "text_config");
    const auto& vision = object_or(config, "vision_config");
    const auto config_family = identity(string_value(config, "model_type"));
    const auto text_family = identity(string_value(text, "model_type"));
    const auto stored_family = identity(artifact_architecture);

    std::string family;
    std::string backbone;
    if (stored_family == text_family && (text_family == "inkling2_loop" || text_family == "hy_v4_flash")) {
        family = backbone = text_family;
    } else if (stored_family == "sensenova_loop" && text_family == "sensenova_loop") {
        family = "sensenova_loop";
        backbone = "qwen3_5";
    } else if (starts_with(text_family, "qwen3_5") ||
        starts_with(stored_family, "qwen3_5") ||
        starts_with(stored_family, "qwen35") ||
        starts_with(stored_family, "qwen3_6") ||
        starts_with(stored_family, "qwen3_8")) {
        family = backbone = "qwen3_5";
    } else if (text_family == "qwen4_moe" || text_family == "qwen4_moe_text" ||
               config_family == "qwen4_moe" || config_family == "qwen4_moe_text" ||
               starts_with(stored_family, "qwen4_moe")) {
        family = backbone = "qwen4_moe";
    } else if (starts_with(text_family, "qwen4_exp") ||
               starts_with(config_family, "qwen4_exp") ||
               starts_with(stored_family, "qwen4_exp")) {
        family = backbone = "qwen4_exp";
    } else if (text_family == "qwen4" || text_family == "qwen4_text" ||
               config_family == "qwen4" || config_family == "qwen4_text" ||
               stored_family == "qwen4" || starts_with(stored_family, "qwen4_")) {
        family = backbone = "qwen4";
    } else if (starts_with(text_family, "glm5_next") ||
               starts_with(config_family, "glm5_next") ||
               starts_with(stored_family, "glm5_next")) {
        family = backbone = "glm5_next";
    } else if (starts_with(text_family, "deepseek_v41") ||
               starts_with(config_family, "deepseek_v41") ||
               starts_with(stored_family, "deepseek_v41")) {
        family = backbone = "deepseek_v41";
    } else if (starts_with(text_family, "deepseek_v4") ||
               starts_with(config_family, "deepseek_v4") ||
               starts_with(stored_family, "deepseek_v4")) {
        family = backbone = "deepseek_v4";
    } else if (starts_with(config_family, "minicpmtts") ||
               starts_with(stored_family, "minicpmtts")) {
        family = backbone = "minicpmo_tts";
    } else if (starts_with(config_family, "minicpmo") ||
               starts_with(stored_family, "minicpmo")) {
        family = "minicpmo";
        backbone = "minicpmo45";
    } else if (starts_with(text_family, "glm_moe_dsa") ||
               starts_with(stored_family, "glm_moe_dsa")) {
        family = backbone = "glm_dsa";
    } else if (starts_with(text_family, "gemma4") ||
               starts_with(stored_family, "gemma4")) {
        family = backbone = "gemma4";
    } else {
        // Pre-schema dense runtimes historically accepted Qwen-compatible
        // configs without registering every checkpoint alias.  Keep that
        // behaviour inside this compatibility boundary, but normalize it to a
        // backend-neutral semantic implementation.
        family = !config_family.empty() ? config_family : stored_family;
        if (family.empty()) family = "legacy_causal_lm";
        backbone = "generic_qwen";
    }

    ModelGraph graph;
    graph.architecture = family;
    graph.graph_kind = "causal_lm";
    graph.backbone = backbone;
    graph.tensor_namespace = std::string(kCanonicalTensorNamespace);
    graph.topology.text_layers = std::max<std::int64_t>(
        1, integer_value(text, "num_hidden_layers", 1));
    graph.component_roots.push_back("model");
    graph.components.push_back({
        "text", "model", backbone, "decoder", {}, {}, {}});
    graph.capabilities.push_back("text");

    auto add_optional = [&](
            std::string kind, std::string root, std::string implementation,
            std::string input_contract = {},
            std::string position_policy = {}) mutable {
        graph.component_roots.push_back(root);
        graph.components.push_back({
            kind, std::move(root), std::move(implementation), "optional",
            std::move(input_contract), std::move(position_policy), {}});
        if (kind == "vision") graph.capabilities.push_back("vision");
        if (kind == "predictor") {
            graph.capabilities.push_back("speculative_prediction");
        }
    };

    const bool qwen_grid = family == "qwen3_5" || backbone == "qwen4_exp" || family == "qwen4" || family == "qwen4_moe" ||
        family == "sensenova_loop";
    const bool glm_grid = family == "glm5_next";
    const bool has_grid_vision =
        contains_tensor("vision.patch_embedding.weight") ||
        contains_tensor("model.visual.patch_embed.proj.weight");
    if ((qwen_grid || glm_grid) && has_grid_vision) {
        graph.topology.vision_layers = std::max<std::int64_t>(
            1, integer_value(vision, "depth",
                integer_value(vision, "num_hidden_layers", 1)));
        add_optional(
            "vision", "vision", "grid_vit",
            std::string(kGridVisionInputContract),
            std::string(kGridMropePositionPolicy));
    }

    std::int64_t predictor_layers = integer_value(
        text, "mtp_num_hidden_layers",
        integer_value(text, "num_mtp_layers", integer_value(text, "num_nextn_predict_layers", 0)));
    bool has_predictor = contains_tensor("predictor.fusion.weight") ||
        contains_tensor("predictor.fusion.embedding.weight") ||
        contains_tensor("predictor.fusion.hidden.weight") ||
        contains_tensor("mtp.fc.weight") ||
        contains_tensor("mtp.fc_embedding.weight") ||
        contains_tensor("mtp.fc_hidden.weight");
    if (family == "glm5_next" && predictor_layers > 0) {
        const auto prefix = "model.language_model.layers." +
            std::to_string(graph.topology.text_layers) + ".eh_proj.weight";
        has_predictor = has_predictor || contains_tensor(prefix);
    }
    if ((qwen_grid || glm_grid || family == "sensenova_loop") && has_predictor) {
        graph.topology.predictor_layers = std::max<std::int64_t>(
            1, predictor_layers);
        add_optional(
            "predictor", "predictor", "next_token_prediction");
    }

    if (family == "deepseek_v4") {
        if (contains_tensor("vision.patch_embedding.weight") ||
            contains_tensor("vision.patch_embed.weight")) {
            graph.topology.vision_layers = 1;
            add_optional(
                "vision", "vision", "deepseek_v4_vision",
                "deepseek_v4_vision", "deepseek_v4_positions");
        }
        if (contains_tensor("predictor.stage.0.main_projection.weight") ||
            contains_tensor("mtp.0.main_proj.weight")) {
            graph.topology.predictor_layers = std::max<std::int64_t>(
                1, predictor_layers);
            add_optional("predictor", "predictor", "dspark");
        }
    }

    if (family == "deepseek_v41") {
        if (contains_tensor("vision.patch_embedding.weight")) {
            graph.topology.vision_layers = 1;
            add_optional(
                "vision", "vision", "deepseek_v41_vision",
                "deepseek_v41_vision", "deepseek_v41_positions");
        }
        if (contains_tensor("predictor.stage.0.main_projection.weight")) {
            graph.topology.predictor_layers = std::max<std::int64_t>(
                1, predictor_layers);
            add_optional(
                "predictor", "predictor", "deepseek_v41_dspark");
        }
    }

    if (family == "minicpmo") {
        const bool has_vision =
            contains_tensor("vision.patch_embedding.weight") ||
            contains_tensor("vpm.embeddings.patch_embedding.weight");
        const bool has_audio = contains_tensor("audio.patch_embedding.weight") ||
            contains_tensor("apm.conv1.weight");
        const bool has_tts = contains_tensor("tts.token_embedding.weight") ||
            contains_tensor("tts.emb_text.weight");
        if (has_vision) {
            graph.topology.vision_layers = 1;
            add_optional(
                "vision", "vision", "minicpmo45_vision",
                "minicpmo45", "minicpmo45_positions");
        }
        if (has_audio) {
            add_optional("audio_input", "audio", "minicpmo45_audio");
        }
        if (has_tts) {
            add_optional("audio_output", "tts", "minicpmo45_tts");
        }
        if (has_audio && has_tts) {
            add_optional("duplex", "runtime", "minicpmo45_duplex");
        }
    }
    return graph;
}

} // namespace tyloi
