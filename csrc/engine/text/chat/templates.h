#pragma once

#include "engine/requests/chat.h"
#include "engine/requests/sampling.h"

#include <cstdint>
#include <memory>

struct common_chat_params;
struct common_chat_parser_params;

namespace tyloi::engine {

class Tokenizer;
struct InferenceRequest;
struct InferenceResult;
struct TokenOutput;

struct ChatTemplates;
std::shared_ptr<ChatTemplates> load_chat_templates(const Tokenizer& tokenizer);
std::string render_chat(ChatTemplates* templates, const Tokenizer& tokenizer, ChatInput& chat, InferenceRequest& work,
                        bool capture_system, std::vector<std::int64_t>& system_prefix);

std::shared_ptr<const ParserPlan> make_chat_parser(common_chat_parser_params params);
bool parser_needs_stream(const ParserPlan& plan);
bool parser_grouped(const ParserPlan& plan);
void parser_init_continuation(const ParserPlan& plan, Message& previous);
void parser_step(const ParserPlan& plan, const std::string& generated, bool partial, const std::string& request_id,
                 Message& previous, InferenceResult& result, TokenOutput& output);

} // namespace tyloi::engine
