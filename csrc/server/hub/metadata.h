#pragma once

#include <nlohmann/json.hpp>
#include <set>
#include <string>
#include <utility>

namespace tyloi::server::hub {
inline void repository_metadata(nlohmann::json& target, const nlohmann::json& document, bool modelscope) {
    using Json = nlohmann::json;
    const auto& data = modelscope ? document.value("Data", Json::object()) : document;
    if (!data.is_object()) return;
    if (modelscope) {
        for (const auto& [source, destination] : {std::pair{"Downloads", "downloads"}, {"Stars", "likes"}})
            if (data.contains(source) && data[source].is_number()) target[destination] = data[source];
    }
    const auto& info = modelscope ? data.value("ModelInfos", Json::object()) : data;
    if (info.is_object() && info.contains("gguf") && info["gguf"].is_object()) {
        const auto& gguf = info["gguf"];
        if (gguf.contains("architecture") && gguf["architecture"].is_string()) target["architectures"] = Json::array({gguf["architecture"]});
        for (const auto* key : {"total", "model_size"})
            if (gguf.contains(key) && gguf[key].is_number()) target["parameter_count"] = gguf[key];
    }
    const auto card = data.value("cardData", Json::object());
    const auto base = modelscope ? data.value("BaseModel", Json()) : card.is_object() ? card.value("base_model", Json()) : Json();
    if (base.is_string()) target["base_model"] = base;
    else if (base.is_array() && base.size() == 1 && base[0].is_string()) target["base_model"] = base[0];
    std::string task;
    if (!modelscope && data.contains("pipeline_tag") && data["pipeline_tag"].is_string()) task = data["pipeline_tag"];
    if (modelscope && data.contains("Tasks") && data["Tasks"].is_array())
        for (const auto& item : data["Tasks"]) if (item.is_object() && item.value("Name", std::string()) == "image-text-to-text") task = "image-text-to-text";
    if (task == "image-text-to-text") target["modalities"] = Json::array({"text", "image"});
    else if (task == "text-generation") target["modalities"] = Json::array({"text"});
}

inline void config_metadata(nlohmann::json& target, const nlohmann::json& config) {
    using Json = nlohmann::json;
    if (!config.is_object()) return;
    const auto& text = config.contains("text_config") && config["text_config"].is_object() ? config["text_config"] : config;
    if (config.contains("architectures") && config["architectures"].is_array()) target["architectures"] = config["architectures"];
    const auto positive = [&](const char* key) { return text.contains(key) && text[key].is_number() && text[key].get<double>() > 0; };
    for (const auto* key : {"mtp_num_hidden_layers", "num_nextn_predict_layers", "num_mtp_layers"})
        if (text.contains(key) && text[key].is_number_integer()) target["mtp_supported"] = positive(key);
    std::set<std::string> layers;
    if (text.contains("layer_types") && text["layer_types"].is_array())
        for (const auto& layer : text["layer_types"]) if (layer.is_string()) layers.insert(layer.get<std::string>());
    target["attention_profile"] = {{"sparse", positive("index_topk") || positive("indexer_topk") || text.contains("indexer_config")},
        {"compressed", positive("kv_lora_rank")}, {"hybrid", layers.size() > 1 || positive("linear_num_key_heads")}};
    auto capabilities = Json::array();
    if (positive("num_experts") || positive("n_routed_experts") || positive("num_local_experts")) capabilities.push_back("MoE");
    if (config.contains("vision_config") && !config["vision_config"].is_null()) {
        target["modalities"] = Json::array({"text", "image"}); capabilities.push_back("Vision");
    } else if (!target.contains("modalities")) target["modalities"] = Json::array({"text"});
    target["capabilities"] = std::move(capabilities);
}
}
