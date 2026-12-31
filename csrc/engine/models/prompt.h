#pragma once

#include "engine/control.h"
#include "engine/models/source/decision.h"
#include "engine/requests/request.h"

#include <cstdint>
#include <string>
#include <string_view>

namespace tyloi::engine {
class TextProcessor;
class Tokenizer;
} // namespace tyloi::engine

namespace tyloi::models {

bool captures_system_prefix(std::string_view model_type) noexcept;

void prepare_prompt(std::string_view model_type, const engine::Tokenizer& tokenizer, std::int32_t vocabulary,
                    std::int64_t max_context, bool chat, bool add_generation_prompt, bool default_output_limit,
                    engine::InferenceRequest& work);

DecisionSpec configure_decision(const engine::TextProcessor& text, const DecisionSpec& spec);
engine::DecisionTokens prepare_decisions(const engine::TextProcessor& text, const DecisionSpec* spec,
                                         const engine::DecisionText& input, std::int64_t max_context,
                                         std::string_view media_prompt = {});

namespace deepseek {
void prepare_prefix(std::string_view model_type, const engine::Tokenizer& tokenizer, bool chat,
                    bool add_generation_prompt, engine::InferenceRequest& work);
void prepare_media(const engine::Tokenizer& tokenizer, std::int32_t vocabulary, std::vector<std::int64_t>& prompt,
                   engine::MultimodalInput& media, bool v41);
} // namespace deepseek

namespace minicpm {
void prepare_media(const engine::Tokenizer& tokenizer, const std::vector<std::int64_t>& prompt,
                   engine::MultimodalInput& media);
void prepare_duplex_session(const engine::Tokenizer& tokenizer, const std::string& system_prompt,
                            engine::DuplexSessionParams& parameters);
void prepare_duplex_step(const engine::Tokenizer& tokenizer, const std::string& text, engine::DuplexStepInput& step);
} // namespace minicpm

} // namespace tyloi::models
