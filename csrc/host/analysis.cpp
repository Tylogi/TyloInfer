#include "host.h"
#include "engine/models/source/model.h"
#include "engine/models/source/mfq_source.h"

#include <nlohmann/json.hpp>
#include <array>
#include <cstring>
#include <stdexcept>

namespace tyloi::host {
namespace {
using nlohmann::json;

json graph_json(const ModelSource& source) {
    if (source.has_asset(kModelGraphAsset)) {
        const auto asset = source.read_asset(kModelGraphAsset);
        return json::parse(reinterpret_cast<const char*>(asset.data()), reinterpret_cast<const char*>(asset.data()) + asset.size());
    }
    const auto g = models::graph(source);
    auto components = json::array();
    for (const auto& c : g.components) {
        json item{{"kind", c.kind},
                  {"tensor_root", c.tensor_root},
                  {"implementation", c.implementation},
                  {"policy", c.policy}};
        if (!c.input_contract.empty())
            item["input_contract"] = c.input_contract;
        if (!c.position_policy.empty())
            item["position_policy"] = c.position_policy;
        if (!c.options.empty())
            item["options"] = c.options;
        components.push_back(std::move(item));
    }
    auto optional = json::object();
    for (const auto* kind : {"vision", "predictor", "audio_input", "audio_output", "duplex"})
        optional[kind] = g.has_component(kind);
    return {{"architecture", g.architecture},
            {"graph", {{"kind", g.graph_kind}, {"backbone", g.backbone}}},
            {"topology",
             {{"text_layers", g.topology.text_layers},
              {"vision_layers", g.topology.vision_layers},
              {"predictor_layers", g.topology.predictor_layers}}},
            {"components", std::move(components)},
            {"capabilities", g.capabilities},
            {"optional_components", std::move(optional)},
            {"canonical_naming", {{"namespace", g.tensor_namespace}, {"component_roots", g.component_roots}}}};
}

void analyze(const ModelSource& source, json& inspection) {
    auto& warnings = inspection["warnings"] = json::array();
    try {
        inspection["graph"] = graph_json(source);
    } catch (const std::exception& e) {
        warnings.push_back(std::string("Graph: ") + e.what());
    }
    if (!dynamic_cast<const models::MfqSource*>(&source))
        return;
    auto& tensors = inspection.at("tensors");
    for (const auto& tensor : source.tensors()) {
        if (tensor.dtype == "I32" || tensor.dtype == "I64" || tensor.dtype == "BLOB") {
            tensors.erase(tensor.name);
            continue;
        }
        try {
            auto& record = tensors.at(tensor.name);
            auto [shape, sizes] = models::stored_shape(source, tensor);
            if (!shape.empty())
                record["shape"] = std::move(shape);
            if (!sizes.empty()) {
                record["expertBytes"] = std::move(sizes);
                record["granularity"] = "row";
            }
        } catch (const std::exception& e) {
            tensors.at(tensor.name).erase("shape");
            warnings.push_back(tensor.name + ": " + e.what());
        }
    }
}
} // namespace

std::string inspect(const ModelSource& source, const std::string& config, std::optional<InspectionOptions> options) {
    auto result = json::parse(inspect_config(source, config));
    for (const auto& tensor : source.tensors()) {
        if (tensor.name.starts_with("__mfq_asset__/"))
            continue;
        auto& record = result["tensors"][tensor.name];
        record = {{"dtype", tensor.dtype}, {"nbytes", tensor.nbytes}};
        if (tensor.shape)
            record["shape"] = *tensor.shape;
    }
    if (options) {
        if (options->analysis)
            analyze(source, result);
        auto& records = result.at("tensors");
        result["tensor_count"] = records.size();
        if (!options->include_tensors) {
            if (options->limit) {
                auto page = json::object();
                for (auto& [name, record] : records.items()) {
                    if (options->offset) {
                        --options->offset;
                        continue;
                    }
                    if (page.size() == *options->limit)
                        break;
                    page[name] = std::move(record);
                }
                records = std::move(page);
            } else {
                result.erase("tensors");
            }
        }
    }
    return result.dump();
}
} // namespace tyloi::host
