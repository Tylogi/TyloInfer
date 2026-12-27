#pragma once

#include "../chat.h"

#include <cstdint>
#include <memory>

namespace tyloi::engine {

class MfqTokenizer;
struct InferenceRequest;
struct InferenceResult;
struct TokenOutput;

struct ChatTemplates;
std::shared_ptr<ChatTemplates> load_chat_templates(const MfqTokenizer& tokenizer);
std::string render_chat(ChatTemplates* templates, const MfqTokenizer& tokenizer, ChatInput& chat,
                        InferenceRequest& work, bool capture_system, std::vector<std::int64_t>& system_prefix);

bool needs_chat_parser(const ChatParserPlan& plan);

class ChatStream {
  public:
    explicit ChatStream(std::shared_ptr<const ChatParserPlan> plan);
    bool grouped() const;
    void parse(const std::string& generated, bool partial, const std::string& request_id, InferenceResult& result,
               TokenOutput& output);

  private:
    std::shared_ptr<const ChatParserPlan> plan_;
    ChatMessage previous_;
    std::vector<std::string> tool_ids_;
};

} // namespace tyloi::engine
