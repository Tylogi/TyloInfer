#include "processor.h"

#include "chat/templates.h"
#include "tokenizer/tokenizer.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

namespace tyloi::text {

struct TextProcessor::Impl {
    Impl(std::unique_ptr<Tokenizer> input_tokenizer, std::int32_t expected_vocabulary)
        : tokenizer(std::move(input_tokenizer)) {
        if (expected_vocabulary > 0 && tokenizer->vocab_size() != expected_vocabulary) {
            throw std::runtime_error(
                "tokenizer/model vocabulary mismatch: tokenizer=" + std::to_string(tokenizer->vocab_size()) +
                " model=" + std::to_string(expected_vocabulary));
        }
        const auto source = tokenizer->chat_template();
        if (!source.empty())
            templates = chat::load_chat_templates(*tokenizer);
        capabilities.thinking = source.find("enable_thinking") != std::string::npos;
        if (source.find("reasoning_effort") != std::string::npos) {
            const auto accepts = [&](const char* value) {
                return source.find(std::string("'") + value + "'") != std::string::npos ||
                       source.find(std::string("\"") + value + "\"") != std::string::npos;
            };
            // Some templates expose the off switch only as an effort value.
            if (!capabilities.thinking && accepts("no_think")) {
                disabled_effort = R"("no_think")";
                capabilities.thinking = true;
            }
            // An effort scale can be independent of a thinking on/off switch.
            // Only match "none" inside the scale, never in an unrelated tool choice.
            const auto scale = source.find("effort_map");
            if (scale != std::string::npos) {
                const auto definition = source.substr(scale, source.find("%}", scale) - scale);
                if (definition.find("\"none\"") != std::string::npos ||
                    definition.find("'none'") != std::string::npos) {
                    capabilities.reasoning_effort_values.emplace_back("none");
                    if (!capabilities.thinking)
                        disabled_effort = R"("none")";
                }
            }
            for (const char* value : {"minimal", "low", "medium", "high", "xhigh", "max"})
                if (accepts(value))
                    capabilities.reasoning_effort_values.emplace_back(value);
        }
    }

    std::unique_ptr<Tokenizer> tokenizer;
    std::shared_ptr<chat::ChatTemplates> templates;
    engine::ChatTemplateCapabilities capabilities;
    std::string disabled_effort;
};

TextProcessor::TextProcessor(const std::string& tokenizer_path, std::int32_t expected_vocabulary)
    : impl_(std::make_unique<Impl>(std::make_unique<Tokenizer>(tokenizer_path), expected_vocabulary)) {}

TextProcessor::TextProcessor(const std::vector<std::uint8_t>& tokenizer_gguf, std::int32_t expected_vocabulary)
    : impl_(std::make_unique<Impl>(std::make_unique<Tokenizer>(tokenizer_gguf), expected_vocabulary)) {}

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
        if (!impl_->disabled_effort.empty() && !chat.template_inputs.enable_thinking)
            chat.template_inputs.chat_template_kwargs.try_emplace("reasoning_effort", impl_->disabled_effort);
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
