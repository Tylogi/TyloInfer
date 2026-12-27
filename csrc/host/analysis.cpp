#include "host.h"
#include "engine/models/source/model.h"
#include "engine/models/source/mfq_source.h"
#include "engine/weights/encoding/tq/rows.h"
#include "engine/weights/source/read.h"

#include <nlohmann/json.hpp>
#include <array>
#include <cstring>
#include <stdexcept>

namespace tyloi::host {
namespace {
using nlohmann::json;

json graph_json(const ModelSource& source) {
    if (source.has_asset(kModelGraphAsset)) {
        return json::parse(read_asset_text(source, kModelGraphAsset));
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

// Use the same TQ row readers as inference. Charge container metadata per
// expert, and split each expert's own header and scales across its projections.
void tq_info(const ModelSource& source, const TensorMetadata& tensor, json& record) {
    TqRead read = [&](auto offset, auto* data, auto bytes) {
        source.read_range_into(tensor.name, offset, data, bytes);
    };
    const auto shape = tq_tensor_shape(tensor.nbytes, read, tensor.shape.value_or(std::vector<int64_t>{}));
    record["shape"] = shape;
    if (tensor.name.find(".mlp.experts.") == std::string::npos)
        return;

    const size_t experts = shape.size() == 3 ? shape[0] : 1;
    const size_t rows = shape[shape.size() - 2];
    const size_t parts = tensor.name.find(".gate_up") == std::string::npos ? 1 : 2;
    if (rows % parts)
        throw std::invalid_argument("Fused Gate/Up has an odd output size");
    if (experts > 65536)
        throw std::invalid_argument("Too many experts");
    auto segments = tq_row_segments(tensor.nbytes, read, shape.back());
    auto sizes = json::array();
    double directory = tensor.nbytes;
    for (const auto& segment : segments)
        directory -= segment->layout().bytes;
    for (size_t i = 0; i < experts; ++i) {
        const auto& segment = *segments[segments.size() == 1 ? 0 : i];
        const auto& layout = segment.layout();
        const size_t first = segments.size() == 1 ? i * rows : 0;
        const auto overhead = directory / experts + double(layout.packed) * rows / layout.rows;
        for (size_t p = 0; p < parts; ++p) {
            const auto begin = first + p * (rows / parts);
            sizes.push_back(segment.packed_row_bytes(begin, begin + rows / parts) + overhead / parts);
        }
    }
    record["expertBytes"] = std::move(sizes);
    record["granularity"] = "row";
}

// Read only the shape prefix, never the weight payload.
void stored_shape(const ModelSource& source, const TensorMetadata& tensor, json& record) {
    const auto& dtype = tensor.dtype;
    if (dtype == "TQ")
        return tq_info(source, tensor, record);
    if (dtype == "MXFP4" || dtype == "MXFP8") {
        std::array<uint8_t, 24> head{};
        source.read_range_into(tensor.name, 0, reinterpret_cast<std::byte*>(head.data()), head.size());
        const auto rows = TqLayout::integer(head.data() + 8, 8), width = TqLayout::integer(head.data() + 16, 8);
        if (std::memcmp(head.data(), "MXT1", 4) || head[4] != 1 || head[6] || head[7] || !rows || !width)
            throw std::invalid_argument("Invalid MX geometry");
        if (!tensor.shape)
            record["shape"] = {rows, width};
        return;
    }
    const size_t element = dtype == "F32" ? 4 : dtype == "F16" || dtype == "BF16" ? 2 : dtype == "F8_E4M3" ? 1 : 0;
    if (!element)
        return;
    uint32_t rank;
    source.read_range_into(tensor.name, 0, reinterpret_cast<std::byte*>(&rank), sizeof(rank));
    if (rank > 16)
        throw std::invalid_argument("Invalid tensor rank");
    std::vector<int64_t> shape(rank);
    if (rank)
        source.read_range_into(tensor.name, 4, reinterpret_cast<std::byte*>(shape.data()), 8 * rank);
    auto bytes = tensor.nbytes - 4 - 8 * rank;
    for (auto axis : shape) {
        if (axis <= 0 || bytes % axis)
            throw std::invalid_argument("Invalid dense tensor shape");
        bytes /= axis;
    }
    if (bytes != element)
        throw std::invalid_argument("Dense tensor shape differs from payload");
    record["shape"] = shape;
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
            stored_shape(source, tensor, tensors.at(tensor.name));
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
