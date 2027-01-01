#include "processor.h"

#include "chat/templates.h"
#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace tyloi::text {

struct TextProcessor::Impl {
    Impl(std::unique_ptr<Tokenizer> input_tokenizer, std::int32_t expected_vocabulary,
         engine::ChatTemplateCapabilities capabilities)
        : tokenizer(std::move(input_tokenizer)), capabilities(std::move(capabilities)) {
        if (expected_vocabulary > 0 && tokenizer->vocab_size() != expected_vocabulary) {
            throw std::runtime_error(
                "tokenizer/model vocabulary mismatch: tokenizer=" + std::to_string(tokenizer->vocab_size()) +
                " model=" + std::to_string(expected_vocabulary));
        }
        if (!tokenizer->chat_template().empty())
            templates = chat::load_chat_templates(*tokenizer);
    }

    std::unique_ptr<Tokenizer> tokenizer;
    std::shared_ptr<chat::ChatTemplates> templates;
    engine::ChatTemplateCapabilities capabilities;
};

TextProcessor::TextProcessor(const std::string& tokenizer_path, std::int32_t expected_vocabulary,
                             engine::ChatTemplateCapabilities capabilities)
    : impl_(std::make_unique<Impl>(std::make_unique<Tokenizer>(tokenizer_path), expected_vocabulary,
                                   std::move(capabilities))) {}

TextProcessor::TextProcessor(const std::vector<std::uint8_t>& tokenizer_gguf, std::int32_t expected_vocabulary,
                             engine::ChatTemplateCapabilities capabilities)
    : impl_(std::make_unique<Impl>(std::make_unique<Tokenizer>(tokenizer_gguf), expected_vocabulary,
                                   std::move(capabilities))) {}

TextProcessor::~TextProcessor() = default;

std::int32_t TextProcessor::vocab_size() const { return impl_->tokenizer->vocab_size(); }

engine::ChatTemplateCapabilities TextProcessor::chat_template_capabilities() const { return impl_->capabilities; }

bool TextProcessor::has_chat_template() const noexcept { return bool(impl_->templates); }

engine::InferenceRequest TextProcessor::prepare(engine::InferenceInput input, std::int64_t max_context,
                                                std::string* rendered, bool capture_system) const {
    engine::InferenceRequest work;
    work.chat = input.chat;
    work.stream = input.stream;
    work.include_usage = input.include_usage;
    work.sampling = input.sampling;
    work.cache_plan = std::move(input.cache_plan);
    work.stops = std::move(input.stops);
    work.stop_token_ids = std::move(input.stop_token_ids);

    std::string prompt = std::move(input.prompt);
    std::vector<std::int64_t> system_prefix;
    bool parse_special = false;
    if (input.chat) {
        if (!input.chat_input) {
            throw engine::InferenceInputError(engine::InferenceInputErrorCode::Invalid, "chat input is missing",
                                              "messages");
        }
        auto& chat = *input.chat_input;
        auto& inputs = chat.template_inputs;
        auto& level = inputs.reasoning_effort;
        const auto& levels = impl_->capabilities.thinking_levels;
        const auto& default_level = impl_->capabilities.default_thinking_level;
        if (impl_->capabilities.disable_thinking_for_audio && input.media && !input.media->audio_features.empty())
            level = "none";
        if (level.empty())
            level = levels.empty() ? "none" : default_level;
        const bool toggle = levels.size() == 2 && levels.front() == "none" && levels.back() == "on";
        if (!levels.empty() && !toggle && level == "on") {
            if (default_level != "none")
                level = default_level;
            else {
                const auto first =
                    std::find_if(levels.begin(), levels.end(), [](const auto& value) { return value != "none"; });
                if (first != levels.end())
                    level = *first;
            }
        }
        if (toggle && (level == "minimal" || level == "low" || level == "medium" || level == "high" ||
                       level == "xhigh" || level == "max"))
            level = "on";
        if (levels.empty() ? level != "none" : std::find(levels.begin(), levels.end(), level) == levels.end()) {
            std::string allowed;
            for (const auto& value : levels)
                allowed += (allowed.empty() ? "" : ", ") + value;
            throw engine::InferenceInputError(engine::InferenceInputErrorCode::Invalid,
                                              "unsupported reasoning_effort: " + level +
                                                  " (allowed: " + (allowed.empty() ? "none" : allowed) + ")",
                                              "reasoning_effort");
        }
        inputs.enable_thinking = level != "none";
        work.sampling.enable_thinking = inputs.enable_thinking;
        if (inputs.enable_thinking && !impl_->capabilities.enabled_reasoning_effort.empty())
            level = impl_->capabilities.enabled_reasoning_effort;
        else if (!inputs.enable_thinking && !impl_->capabilities.disabled_reasoning_effort.empty())
            level = impl_->capabilities.disabled_reasoning_effort;
        else if (levels.empty() || toggle)
            level.clear();
        const bool capture =
            capture_system && input.prefix_cache_enabled && !input.media && !input.benchmark_prompt_tokens;
        prompt = chat::render_chat(impl_->templates.get(), *impl_->tokenizer, chat, work, capture, system_prefix);
        parse_special = true;
    }

    work.prompt = impl_->tokenizer->tokenize(prompt, parse_special);
    if (work.prompt.empty()) {
        throw engine::InferenceInputError(engine::InferenceInputErrorCode::Invalid,
                                          "prompt tokenized to an empty sequence", "prompt");
    }
    if (input.benchmark_prompt_tokens) {
        const auto count = *input.benchmark_prompt_tokens;
        if (count > static_cast<std::size_t>(max_context) ||
            (!input.default_output_limit && count + work.sampling.max_tokens > static_cast<std::size_t>(max_context))) {
            throw engine::InferenceInputError(engine::InferenceInputErrorCode::Invalid,
                                              "benchmark prompt and output exceed the loaded context capacity",
                                              "prompt");
        }
        const auto source = work.prompt;
        work.prompt.resize(count);
        for (std::size_t i = source.size(); i < count; ++i)
            work.prompt[i] = source[i % source.size()];
    }
    if (work.cache_plan.stable_prefix_tokens == 0)
        work.cache_plan.stable_prefix_tokens = work.prompt.size();
    if (!input.chat)
        work.cache_plan.cache_output_tokens = true;
    if (!system_prefix.empty()) {
        const auto mismatch =
            std::mismatch(system_prefix.begin(), system_prefix.end(), work.prompt.begin(), work.prompt.end());
        work.cache_plan.system_prefix_tokens = std::min(
            static_cast<std::size_t>(mismatch.first - system_prefix.begin()), work.cache_plan.stable_prefix_tokens);
    }

    if (!input.prefix_cache_enabled) {
        work.cache_plan.stable_prefix_tokens = 0;
        work.cache_plan.cache_output_tokens = false;
        work.cache_plan.system_prefix_tokens = 0;
    }
    if (input.media) {
        work.vision = std::move(input.media);
    } else {
        if (input.default_output_limit && max_context > 0 &&
            work.prompt.size() < static_cast<std::size_t>(max_context)) {
            work.sampling.max_tokens = static_cast<std::int32_t>(std::min<std::int64_t>(
                work.sampling.max_tokens, max_context - static_cast<std::int64_t>(work.prompt.size())));
        }
        if (max_context > 0 && static_cast<std::int64_t>(work.prompt.size()) + work.sampling.max_tokens > max_context) {
            throw engine::InferenceInputError(engine::InferenceInputErrorCode::ContextLength,
                                              "prompt tokens plus max_tokens exceed the model context window",
                                              "max_tokens");
        }
    }

    std::vector<std::string> unique_stops;
    unique_stops.reserve(work.stops.size());
    for (auto& stop : work.stops) {
        if (std::find(unique_stops.begin(), unique_stops.end(), stop) == unique_stops.end()) {
            unique_stops.push_back(std::move(stop));
        }
    }
    work.stops = std::move(unique_stops);
    if (rendered)
        *rendered = std::move(prompt);
    return work;
}

std::size_t TextProcessor::count_tokens(const std::string& prompt) const {
    if (prompt.empty() || prompt.size() > 262144)
        throw std::invalid_argument("token count requires a nonempty prompt of at most 262144 bytes");
    return impl_->tokenizer->tokenize(prompt, false, false).size();
}

const Tokenizer& TextProcessor::tokenizer() const { return *impl_->tokenizer; }

std::string TextProcessor::decode_token(std::int64_t token, bool special) const {
    return impl_->tokenizer->piece(token, special);
}

std::string TextProcessor::decode_tokens(const std::vector<std::int64_t>& tokens,
                                         const std::unordered_set<std::int64_t>& excluded) const {
    std::string result;
    for (const auto token : tokens) {
        if (excluded.count(token) == 0) {
            result += decode_token(token);
        }
    }
    return result;
}

} // namespace tyloi::text
