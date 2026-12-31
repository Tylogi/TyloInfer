#pragma once

#include "engine/requests/chat.h"
#include "engine/requests/sampling.h"

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tyloi::engine {

class Tokenizer;
struct InferenceRequest;

struct ChatTemplates;
std::shared_ptr<ChatTemplates> load_chat_templates(const Tokenizer& tokenizer);
std::string render_chat(ChatTemplates* templates, const Tokenizer& tokenizer, ChatInput& chat, InferenceRequest& work,
                        bool capture_system, std::vector<std::int64_t>& system_prefix);

} // namespace tyloi::engine
