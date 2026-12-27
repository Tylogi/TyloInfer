#pragma once

#include <chrono>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace tyloi::engine {

struct ChatToolCall {
    std::string name;
    std::string arguments;
    std::string id;
};

struct ChatContentPart {
    std::string type;
    std::string text;
};

struct ChatMessage {
    std::string role;
    std::string content;
    std::vector<ChatContentPart> content_parts;
    std::vector<ChatToolCall> tool_calls;
    std::string reasoning_content;
    std::string tool_name;
    std::string tool_call_id;
    // Template-specific values are encoded individually to preserve their JSON types.
    std::map<std::string, std::string> extra_fields;
};

struct ChatMessageDiff {
    std::string reasoning_content_delta;
    std::string content_delta;
    std::size_t tool_call_index = std::string::npos;
    ChatToolCall tool_call_delta;
};

struct ChatTool {
    std::string name;
    std::string description;
    std::string parameters;
};

enum class ChatToolChoice { Auto, Required, None };
enum class ReasoningFormat { None, Auto, DeepSeek, DeepSeekLegacy };
enum class ChatContinuation { None, Auto, Reasoning, Content };

struct ChatTemplateInputs {
    std::vector<ChatMessage> messages;
    std::string grammar;
    std::string json_schema;
    bool add_generation_prompt = true;
    ChatContinuation continue_final_message = ChatContinuation::None;
    bool use_jinja = true;
    std::vector<ChatTool> tools;
    ChatToolChoice tool_choice = ChatToolChoice::Auto;
    bool parallel_tool_calls = false;
    ReasoningFormat reasoning_format = ReasoningFormat::None;
    bool enable_thinking = true;
    std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
    std::map<std::string, std::string> chat_template_kwargs;
    bool add_bos = false;
    bool add_eos = false;
    bool force_pure_content = false;
};

struct ChatInput {
    ChatTemplateInputs template_inputs;
    std::optional<std::string> preformatted_prompt;
    std::optional<bool> parallel_tool_calls;
    ReasoningFormat reasoning_format = ReasoningFormat::Auto;
};

struct ChatParserPlan;

} // namespace tyloi::engine
