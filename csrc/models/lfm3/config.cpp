#include "config.h"

#include "engine/weights/source/metadata.h"

#include <cmath>
#include <stdexcept>

namespace mfq::models::lfm3 {

Config Config::from_json(std::string_view payload) {
    using tyloi::Metadata;
    const auto root = Metadata::parse(payload);
    const auto require = [](bool ok, const char* message) {
        if (!ok)
            throw std::invalid_argument(message);
    };
    const auto* type = root.find("model_type");
    const auto* architectures = root.find("architectures");
    require(root.is_object() && type && *type == "lfm3_vl" && architectures && architectures->is_array() &&
                architectures->elements().size() == 1 && architectures->elements().front() == "D1Model",
            "native d1 requires a D1Model/LFM3-VL config");
    require(root.value("d1_attention", std::string{}) == "set", "native d1 requires set attention");
    require(root.value("tie_word_embeddings", false), "native d1 requires tied output weights");
    const auto& text = root.at("text_config");
    require(text.value("model_type", std::string{}) == "lfm3", "native d1 requires LFM3 text layers");
    Config result;
    const auto positive = [&](const char* key) {
        const auto& value = text.at(key);
        require(value.is_number_integer() && !value.is_boolean(), "LFM3 geometry must be integer");
        const auto number = value.get<std::int64_t>();
        require(number > 0 && number <= 0x7fffffff, "LFM3 geometry is out of range");
        return static_cast<int>(number);
    };
    result.hidden = positive("hidden_size");
    result.intermediate = positive("intermediate_size");
    result.heads = positive("num_attention_heads");
    result.kv_heads = positive("num_key_value_heads");
    result.head_dim = positive("head_dim");
    result.vocabulary = positive("vocab_size");
    result.context = positive("max_position_embeddings");
    result.convolution = positive("conv_L_cache");
    result.window = positive("sliding_window");
    result.epsilon = text.at("norm_eps").get<float>();
    require(std::isfinite(result.epsilon) && result.epsilon > 0, "invalid LFM3 norm epsilon");
    require(result.heads % result.kv_heads == 0 && result.head_dim % 2 == 0, "invalid LFM3 GQA geometry");
    require(!text.value("conv_bias", false), "native d1 currently requires unbiased convolution projections");
    require(text.value("tie_word_embeddings", false), "native d1 requires tied language embeddings");
    result.sandwich = text.value("use_sandwich_norm", true);
    result.layers = text.at("layer_types").get<std::vector<std::string>>();
    require(static_cast<int>(result.layers.size()) == positive("num_hidden_layers"), "LFM3 layer count mismatch");
    for (const auto& kind : result.layers)
        require(kind == "conv" || kind == "full_attention" || kind == "sliding_attention", "unknown LFM3 mixer");
    const auto rope = [&](const char* kind, double& theta, double& factor) {
        const auto& parameters = text.at("rope_parameters").at(kind);
        require(parameters.value("rope_type", std::string{}) == "default", "native d1 supports default RoPE only");
        theta = parameters.at("rope_theta").get<double>();
        factor = parameters.value("partial_rotary_factor", 1.0);
        require(std::isfinite(theta) && theta > 0 && std::isfinite(factor) && factor > 0 && factor <= 1,
                "invalid LFM3 RoPE parameters");
    };
    rope("full_attention", result.full_theta, result.full_factor);
    rope("sliding_attention", result.sliding_theta, result.sliding_factor);
    const auto& size = root.at("d1_set_size");
    require(size.is_number_integer() && size.get<std::int64_t>() >= 2 && size.get<std::int64_t>() <= 128,
            "invalid trained d1 set size");
    result.set_size = size.get<int>();
    return result;
}

} // namespace mfq::models::lfm3
