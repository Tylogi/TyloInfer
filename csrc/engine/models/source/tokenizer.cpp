#include "model.h"

#include "engine/requests/processor.h"
#include "engine/requests/hf_tokenizer.h"

#include <cstdint>
#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace tyloi::models {
namespace {

constexpr std::string_view kHfTokenizerDefinitionAsset = "__mfq_asset__/hf/tokenizer.json";
constexpr std::string_view kHfTokenizerSettingsAsset = "__mfq_asset__/hf/tokenizer_config.json";
constexpr std::string_view kHfTokenizerGenerationAsset = "__mfq_asset__/hf/generation_config.json";
constexpr std::string_view kHfTokenizerTemplateAsset = "__mfq_asset__/hf/chat_template.jinja";

} // namespace

bool has_embedded_hf_tokenizer(const ModelSource& source) noexcept {
    return source.has_asset(kModelConfigAsset) && source.has_asset(kHfTokenizerDefinitionAsset) &&
           source.has_asset(kHfTokenizerSettingsAsset);
}

static std::vector<std::uint8_t> hf_tokenizer_gguf(const ModelSource& source) {
    if (!has_embedded_hf_tokenizer(source))
        throw std::invalid_argument("incomplete embedded HF tokenizer");
    engine::HfTokenizerAssets assets{source.read_asset(kModelConfigAsset),
                                     source.read_asset(kHfTokenizerDefinitionAsset),
                                     source.read_asset(kHfTokenizerSettingsAsset), std::nullopt, std::nullopt};
    if (source.has_asset(kHfTokenizerGenerationAsset))
        assets.generation = source.read_asset(kHfTokenizerGenerationAsset);
    if (source.has_asset(kHfTokenizerTemplateAsset))
        assets.template_source = source.read_asset(kHfTokenizerTemplateAsset);
    return engine::hf_tokenizer_gguf(assets);
}

} // namespace tyloi::models

namespace tyloi::engine {

std::unique_ptr<TextProcessor> TextProcessor::load(const ModelSource& source, const std::string& tokenizer_path,
                                                   std::int32_t vocabulary, const std::string& model_type,
                                                   const models::DecisionSpec* decision) {
    std::unique_ptr<TextProcessor> result;
    if (source.has_asset(kTokenizerGgufAsset)) {
        const auto bytes = source.read_asset(kTokenizerGgufAsset);
        std::vector<std::uint8_t> tokenizer(bytes.size());
        if (!bytes.empty())
            std::memcpy(tokenizer.data(), bytes.data(), bytes.size());
        result = std::make_unique<TextProcessor>(tokenizer, vocabulary, model_type);
    } else if (!tokenizer_path.empty()) {
        result = std::make_unique<TextProcessor>(tokenizer_path, vocabulary, model_type);
    } else {
        result = std::make_unique<TextProcessor>(models::hf_tokenizer_gguf(source), vocabulary, model_type);
    }
    if (decision)
        result->configure_decision(*decision);
    return result;
}

} // namespace tyloi::engine
