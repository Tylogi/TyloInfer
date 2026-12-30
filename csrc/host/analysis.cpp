#include "host.h"

#include "model/inspect.h"

#include <nlohmann/json.hpp>

#include <string>

namespace tyloi::host {
namespace {
using nlohmann::json;

json tensor_json(const model::TensorEntry& tensor) {
    json result{{"dtype", tensor.dtype}, {"nbytes", tensor.nbytes}};
    if (!tensor.shape.empty())
        result["shape"] = tensor.shape;
    if (!tensor.expert_bytes.empty())
        result["expertBytes"] = tensor.expert_bytes;
    if (!tensor.granularity.empty())
        result["granularity"] = tensor.granularity;
    return result;
}

json inspection_json(const model::Inspection& value, bool analysis = false) {
    json result{{"architecture", value.architecture},
                {"config", json::parse(value.config_json)},
                {"paths", value.paths},
                {"tensors", json::object()},
                {"default_context_size", value.default_context_size},
                {"sparse_attention", value.sparse_attention},
                {"structured_decisions", value.capabilities.decision}};
    if (value.decision_vocabulary_readout)
        result["decision_vocabulary_readout"] = *value.decision_vocabulary_readout;
    if (value.vision_resident)
        result["vision_resident"] = *value.vision_resident;
    if (!value.qsa_cache_layout.empty())
        result["qsa_cache_layout"] = value.qsa_cache_layout;
    if (analysis) {
        if (!value.graph_json.empty())
            result["graph"] = json::parse(value.graph_json);
        result["warnings"] = value.warnings;
    }
    for (const auto& tensor : value.tensors)
        result["tensors"][tensor.name] = tensor_json(tensor);
    return result;
}
} // namespace

std::string inspect_config(const ModelSource& source, const std::string& config) {
    model::InspectRequest request;
    request.config_path = config;
    request.include_tensors = false;
    return inspection_json(model::inspect_source(source, request)).dump();
}

std::string inspect(const ModelSource& source, const std::string& config, std::optional<InspectionOptions> options) {
    model::InspectRequest request;
    request.config_path = config;
    request.analysis = options && options->analysis;
    request.include_tensors = !options || options->include_tensors;
    if (options) {
        request.offset = options->offset;
        request.limit = options->limit;
    }
    const auto inspection = model::inspect_source(source, request);
    auto result = inspection_json(inspection, request.analysis);
    if (options)
        result["tensor_count"] = inspection.tensor_count;
    if (options && !options->include_tensors && !options->limit)
        result.erase("tensors");
    return result.dump();
}
} // namespace tyloi::host
