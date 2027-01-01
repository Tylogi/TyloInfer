#pragma once

#include <chrono>
#include <cstddef>
#include <map>
#include <optional>
#include <string>
#include <vector>

namespace tyloi::engine {

struct ToolCall {
    std::string name;
    std::string arguments;
    std::string id;
};

struct ContentPart {
    std::string type;
    std::string text;
};

struct Message {
    std::string role;
    std::string content;
    std::vector<ContentPart> content_parts;
    std::vector<ToolCall> tool_calls;
    std::string reasoning_content;
    std::string tool_name;
    std::string tool_call_id;
    // Template-specific values are encoded individually to preserve their JSON types.
    std::map<std::string, std::string> extra_fields;
};

struct MessageDiff {
    std::string reasoning_content_delta;
    std::string content_delta;
    std::size_t tool_call_index = std::string::npos;
    ToolCall tool_call_delta;
};

struct Tool {
    std::string name;
    std::string description;
    std::string parameters;
};

enum class ToolChoice { Auto, Required, None };
enum class ReasoningFormat { None, Auto, DeepSeek, DeepSeekLegacy };
enum class Continuation { None, Auto, Reasoning, Content };

struct TemplateInputs {
    std::vector<Message> messages;
    std::string grammar;
    std::string json_schema;
    bool add_generation_prompt = true;
    Continuation continue_final_message = Continuation::None;
    std::vector<Tool> tools;
    ToolChoice tool_choice = ToolChoice::Auto;
    bool parallel_tool_calls = false;
    ReasoningFormat reasoning_format = ReasoningFormat::None;
    bool enable_thinking = true;
    std::chrono::system_clock::time_point now = std::chrono::system_clock::now();
    std::string reasoning_effort;
    bool add_bos = false;
    bool add_eos = false;
    bool force_pure_content = false;
};

struct ChatInput {
    TemplateInputs template_inputs = [] {
        TemplateInputs inputs;
        inputs.reasoning_format = ReasoningFormat::Auto;
        return inputs;
    }();
    std::optional<std::string> preformatted_prompt;
    std::optional<bool> parallel_tool_calls;
};

struct ChatTemplateCapabilities {
    std::vector<std::string> thinking_levels;
    std::string default_thinking_level;
    std::string enabled_reasoning_effort{};
    std::string disabled_reasoning_effort{};
    bool disable_thinking_for_audio = false;
};

} // namespace tyloi::engine

namespace tyloi::text::chat {
struct ParserPlan;
}
