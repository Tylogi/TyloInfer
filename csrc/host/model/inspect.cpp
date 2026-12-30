#include "inspect.h"
#include "engine/plan.h"

#include "engine/models/source/decision.h"
#include "engine/models/source/mfq_source.h"
#include "engine/models/source/model.h"
#include "engine/models/source/model_config.h"
#if TYLOINFER_CUDA_LAYOUT
#include "engine/models/source/runtime_layout.h"
#endif
#include "engine/models/source/tokenizer_inspect.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <string_view>
#include <utility>

namespace tyloi::host::model {
namespace {

using json = nlohmann::json;

std::string path_string(const std::filesystem::path& path) {
    const auto value = path.generic_u8string();
    return {value.begin(), value.end()};
}

std::string metadata_format(const ModelSource& source) {
    std::string value;
    for (const auto key : {"source.format", "source_format"}) {
        const auto found = source.metadata().find(key);
        if (found != source.metadata().end()) {
            value = found->second;
            break;
        }
    }
    if (value.size() >= 2 && value.front() == '"' && value.back() == '"')
        value = value.substr(1, value.size() - 2);
    if (value == "hf-safetensors")
        return "safetensors";
    if (value.empty())
        return "mfq";
    return value;
}

const json& text_config(const json& config) {
    const auto text = config.find("text_config");
    return text != config.end() && text->is_object() ? *text : config;
}

std::int64_t integer(const json& object, const char* name) {
    const auto found = object.find(name);
    if (found == object.end() || !found->is_number_integer())
        return 0;
    return found->get<std::int64_t>();
}

std::string graph_json(const ModelSource& source, const ModelGraph& graph) {
    if (source.has_asset(kModelGraphAsset)) {
        const auto asset = source.read_asset(kModelGraphAsset);
        const auto* begin = reinterpret_cast<const char*>(asset.data());
        // Validate the retained graph before handing it to a caller.
        (void)json::parse(begin, begin + asset.size());
        return {begin, asset.size()};
    }

    auto components = json::array();
    for (const auto& component : graph.components) {
        json item{{"kind", component.kind},
                  {"tensor_root", component.tensor_root},
                  {"implementation", component.implementation},
                  {"policy", component.policy}};
        if (!component.input_contract.empty())
            item["input_contract"] = component.input_contract;
        if (!component.position_policy.empty())
            item["position_policy"] = component.position_policy;
        if (!component.options.empty())
            item["options"] = component.options;
        components.push_back(std::move(item));
    }
    auto optional = json::object();
    for (const auto* kind : {"vision", "predictor", "audio_input", "audio_output", "duplex"})
        optional[kind] = graph.has_component(kind);
    return json{
        {"architecture", graph.architecture},
        {"graph", {{"kind", graph.graph_kind}, {"backbone", graph.backbone}}},
        {"topology",
         {{"text_layers", graph.topology.text_layers},
          {"vision_layers", graph.topology.vision_layers},
          {"predictor_layers", graph.topology.predictor_layers}}},
        {"components", std::move(components)},
        {"capabilities", graph.capabilities},
        {"optional_components", std::move(optional)},
        {"canonical_naming", {{"namespace", graph.tensor_namespace}, {"component_roots", graph.component_roots}}}}
        .dump();
}

void add_weight_bytes(Inspection& result, std::uint64_t bytes) {
    if (bytes > std::numeric_limits<std::uint64_t>::max() - result.total_weight_bytes)
        throw std::overflow_error("model weight byte count overflow");
    result.total_weight_bytes += bytes;
}

void fill_capabilities(Inspection& result, const ModelGraph& graph, const ModelSource& source, const json& config) {
    result.capabilities.vision =
        graph.has_component("vision") || graph.has_capability("vision") || config.contains("vision_config");
    result.capabilities.video = graph.has_capability("video") || config.contains("video_token_id");
    result.capabilities.audio_in =
        graph.has_component("audio_input") || graph.has_capability("audio_in") || config.contains("audio_config");
    result.capabilities.audio_duplex = graph.has_component("duplex") || graph.has_capability("audio_duplex");
    result.capabilities.mtp = graph.has_component("predictor") || graph.has_capability("speculative_prediction") ||
                              graph.has_capability("mtp");
    result.capabilities.prefix_cache = graph.has_component("text") || graph.has_capability("text");
    result.capabilities.tools = graph.has_capability("tools") || graph.has_capability("tool_calling");

    if (!source.has_asset(kTokenizerGgufAsset) && !models::has_embedded_hf_tokenizer(source))
        return;
    try {
        const auto tokenizer = models::inspect_tokenizer(source);
        if (!result.vocab_size)
            result.vocab_size = tokenizer.vocabulary_size;
        result.capabilities.chat = tokenizer.chat;
        result.capabilities.thinking = tokenizer.thinking;
        if (!result.capabilities.tools)
            result.capabilities.tools = tokenizer.tools;
    } catch (const std::exception& error) {
        result.warnings.push_back(std::string("Tokenizer: ") + error.what());
    }
}

Inspection inspect_header(const ModelSource& source, const InspectRequest& request) {
    Inspection result;
    result.architecture = std::string(source.architecture());
    result.format = metadata_format(source);
    for (const auto& path : source.source_paths())
        result.paths.push_back(path_string(path));
    for (const auto& [key, value] : source.metadata())
        result.metadata.emplace(key, value);

    result.config_json = models::config_json(source, request.config_path);
    const auto config = json::parse(result.config_json);
    const auto& text = text_config(config);
    result.vocab_size = integer(text, "vocab_size");
    result.hidden_size = integer(text, "hidden_size");
    result.num_layers = integer(text, "num_hidden_layers");
    const auto defaults = models::context_defaults(result.config_json);
    result.default_context_size = defaults.context_size;
    result.sparse_attention = defaults.sparse_attention;
    result.native_context_length = integer(text, "max_position_embeddings");
    if (result.native_context_length <= 0)
        result.native_context_length = result.default_context_size;

    if (const auto decision = models::decision_spec(source)) {
        result.capabilities.decision = true;
        result.decision_vocabulary_readout = decision->vocabulary_readout;
#if TYLOINFER_CUDA_LAYOUT
        result.vision_resident = cuda::options::vision_resident();
#endif
    }
    if (models::lfm3::d1::matches_model_config(result.config_json)) {
        result.capabilities.decision = true;
        result.decision_vocabulary_readout = true;
        result.vision_resident = true;
    }
#if TYLOINFER_CUDA_LAYOUT
    if (const auto model_type = text.find("model_type"); model_type != text.end() && model_type->is_string()) {
        const auto& kind = model_type->get_ref<const std::string&>();
        if (kind == "qwen4" || kind == "qwen4_text" || kind == "qwen4_moe" || kind == "qwen4_moe_text" ||
            kind.starts_with("qwen4_exp")) {
            const auto layout = cuda::qsa_cache_layout();
            result.qsa_cache_layout = {
                {"tokens_per_block", layout.tokens_per_block},
                {"quantize_tokens", layout.quantize_tokens},
                {"gpu_view_bytes", layout.gpu_view_bytes},
                {"host_block_metadata_bytes", layout.host_block_metadata_bytes},
                {"shared_vram_cache_bytes", layout.shared_vram_cache_bytes},
                {"dense_shared_vram_cache_bytes", layout.dense_shared_vram_cache_bytes},
                {"private_vram_cache_bytes_per_layer", layout.private_vram_cache_bytes_per_layer},
                {"graph_query_capacity", layout.graph_query_capacity}};
        }
    }
#endif

    return result;
}

planning::Model describe(const ModelSource& source, const Inspection& header) {
    planning::Model model;
    model.architecture = header.architecture;
    model.config_json = header.config_json;
    model.paths = header.paths;
    model.default_context_size = static_cast<int>(header.default_context_size);
    model.sparse_attention = header.sparse_attention;
    model.structured_decisions = header.capabilities.decision;
    model.decision_vocabulary_readout = header.decision_vocabulary_readout.value_or(false);
    model.vision_resident = header.vision_resident.value_or(false);
    model.qsa_cache_layout = header.qsa_cache_layout;
    model.tensors.reserve(source.tensors().size());
    for (const auto& tensor : source.tensors()) {
        if (!tensor.name.starts_with("__mfq_asset__/"))
            model.tensors.push_back(
                {tensor.name, tensor.nbytes, tensor.dtype, tensor.shape.value_or(std::vector<std::int64_t>{})});
    }
    return model;
}

} // namespace

planning::Model planning_metadata(const InspectRequest& request) {
    auto source = open_model_source(request.model_path, request.companion_paths);
    return describe(*source, inspect_header(*source, request));
}

Inspection inspect_source(const ModelSource& source, const InspectRequest& request) {
    auto result = inspect_header(source, request);
    if (request.limit && request.offset == 0) {
        const auto model = describe(source, result);
        result.cache_profile = planning::cache_profile(model, TYLOINFER_CUDA_LAYOUT);
        result.yarn = planning::yarn_limits(model);
    }
    try {
        const auto graph = models::graph(source);
        result.graph_json = graph_json(source, graph);
        fill_capabilities(result, graph, source, json::parse(result.config_json));
    } catch (const std::exception& error) {
        result.warnings.push_back(std::string("Graph: ") + error.what());
    }

    const bool analyze = request.analysis && dynamic_cast<const models::MfqSource*>(&source);
    for (const auto& tensor : source.tensors()) {
        if (tensor.name.starts_with("__mfq_asset__/"))
            continue;
        if (analyze && (tensor.dtype == "I32" || tensor.dtype == "I64" || tensor.dtype == "BLOB"))
            continue;
        add_weight_bytes(result, tensor.nbytes);
        const auto index = result.tensor_count++;
        if ((!request.include_tensors && !request.limit) || index < request.offset ||
            (request.limit && result.tensors.size() >= *request.limit))
            continue;
        TensorEntry entry{tensor.name,   tensor.dtype, tensor.shape.value_or(std::vector<std::int64_t>{}),
                          tensor.nbytes, {},           {}};
        if (analyze) {
            try {
                const auto stored = models::stored_shape(source, tensor);
                if (!stored.shape.empty())
                    entry.shape = stored.shape;
                if (!stored.expert_bytes.empty()) {
                    entry.expert_bytes = stored.expert_bytes;
                    entry.granularity = "row";
                }
            } catch (const std::exception& error) {
                entry.shape.clear();
                result.warnings.push_back(tensor.name + ": " + error.what());
            }
        }
        result.tensors.push_back(std::move(entry));
    }
    if (!result.tensors.empty() && request.offset + result.tensors.size() < result.tensor_count)
        result.next_offset = request.offset + result.tensors.size();
    return result;
}

Inspection inspect_model(const InspectRequest& request) {
    if (request.model_path.empty())
        throw std::invalid_argument("model path is required");
    return inspect_source(*open_model_source(request.model_path, request.companion_paths), request);
}

std::string decode_tokens(const DecodeRequest& request) {
    if (request.model_path.empty())
        throw std::invalid_argument("model path is required");
    if (request.token_ids.size() > (1u << 22))
        throw std::invalid_argument("Invalid cache token list");
    return models::decode_model_tokens(*open_model_source(request.model_path, request.companion_paths),
                                       request.token_ids);
}

} // namespace tyloi::host::model
