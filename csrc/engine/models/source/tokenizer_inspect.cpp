#include "tokenizer_inspect.h"

#include "engine/requests/hf_tokenizer.h"
#include "engine/requests/tokenizer.h"
#include "model.h"

#include <cstring>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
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

std::vector<std::uint8_t> embedded_hf_tokenizer_gguf(const ModelSource& source) {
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

namespace {
std::unique_ptr<engine::MfqTokenizer> load_tokenizer(const ModelSource& source) {
    if (source.has_asset(kTokenizerGgufAsset)) {
        const auto bytes = source.read_asset(kTokenizerGgufAsset);
        std::vector<std::uint8_t> tokenizer(bytes.size());
        if (!bytes.empty())
            std::memcpy(tokenizer.data(), bytes.data(), bytes.size());
        return std::make_unique<engine::MfqTokenizer>(tokenizer);
    }
    return std::make_unique<engine::MfqTokenizer>(embedded_hf_tokenizer_gguf(source));
}

constexpr char kReplacement[] = "\xEF\xBF\xBD";

struct Utf8Step {
    std::size_t width;
    bool valid;
};

Utf8Step utf8_step(std::string_view value, std::size_t i) {
    const auto lead = static_cast<unsigned char>(value[i]);
    if (lead < 0x80u)
        return {1, true};
    std::size_t width = 0;
    unsigned char low = 0x80u;
    unsigned char high = 0xBFu;
    if (lead >= 0xC2u && lead <= 0xDFu) {
        width = 2;
    } else if (lead >= 0xE0u && lead <= 0xEFu) {
        width = 3;
        if (lead == 0xE0u)
            low = 0xA0u;
        if (lead == 0xEDu)
            high = 0x9Fu;
    } else if (lead >= 0xF0u && lead <= 0xF4u) {
        width = 4;
        if (lead == 0xF0u)
            low = 0x90u;
        if (lead == 0xF4u)
            high = 0x8Fu;
    } else {
        return {1, false};
    }
    for (std::size_t j = 1; j < width; ++j) {
        if (i + j >= value.size())
            return {j, false};
        const auto next = static_cast<unsigned char>(value[i + j]);
        if (next < (j == 1 ? low : 0x80u) || next > (j == 1 ? high : 0xBFu))
            return {j, false};
    }
    return {width, true};
}

std::string sanitize_utf8(std::string_view value) {
    std::string result;
    result.reserve(value.size());
    for (std::size_t i = 0; i < value.size();) {
        const auto step = utf8_step(value, i);
        if (step.valid)
            result.append(value, i, step.width);
        else
            result += kReplacement;
        i += step.width;
    }
    return result;
}

} // namespace

TokenizerInspection inspect_tokenizer(const ModelSource& source) {
    const auto tokenizer = load_tokenizer(source);
    const auto template_source = tokenizer->chat_template();
    TokenizerInspection result{tokenizer->vocab_size(), !template_source.empty(), false, false};
    result.thinking = template_source.find("enable_thinking") != std::string::npos ||
                      template_source.find("reasoning_effort") != std::string::npos;
    result.tools = template_source.find("tools") != std::string::npos;
    return result;
}

std::string decode_model_tokens(const ModelSource& source, const std::vector<std::int64_t>& token_ids) {
    if (token_ids.size() > (1u << 22))
        throw std::invalid_argument("Invalid cache token list");
    const auto tokenizer = load_tokenizer(source);
    const auto vocabulary = tokenizer->vocab_size();
    std::string result;
    for (const auto id : token_ids) {
        if (id < 0 || id >= vocabulary)
            throw std::invalid_argument("Cache token is outside the vocabulary");
        result += tokenizer->piece(id, true);
        if (result.size() > (8u << 20))
            throw std::length_error("Cache text exceeds 8 MiB");
    }
    result = sanitize_utf8(result);
    if (result.size() > (8u << 20))
        throw std::length_error("Cache text exceeds 8 MiB");
    return result;
}

} // namespace tyloi::models
