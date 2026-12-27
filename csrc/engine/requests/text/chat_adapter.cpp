#include "chat_adapter.h"

#include "../result.h"
#include "../tokenizer.h"
#include "chat/chat.h"
#include "chat/json-schema-to-grammar.h"
#include "parser.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <mutex>
#include <utility>

namespace tyloi::engine {
namespace {

using json = nlohmann::ordered_json;

common_reasoning_format reasoning_format(ReasoningFormat format) {
    switch (format) {
    case ReasoningFormat::None:
        return COMMON_REASONING_FORMAT_NONE;
    case ReasoningFormat::Auto:
        return COMMON_REASONING_FORMAT_AUTO;
    case ReasoningFormat::DeepSeek:
        return COMMON_REASONING_FORMAT_DEEPSEEK;
    case ReasoningFormat::DeepSeekLegacy:
        return COMMON_REASONING_FORMAT_DEEPSEEK_LEGACY;
    }
    throw InferenceInputError(InferenceInputErrorCode::Invalid, "invalid reasoning format", "reasoning_format");
}

common_chat_tool_choice tool_choice(ChatToolChoice choice) {
    switch (choice) {
    case ChatToolChoice::Auto:
        return COMMON_CHAT_TOOL_CHOICE_AUTO;
    case ChatToolChoice::Required:
        return COMMON_CHAT_TOOL_CHOICE_REQUIRED;
    case ChatToolChoice::None:
        return COMMON_CHAT_TOOL_CHOICE_NONE;
    }
    throw InferenceInputError(InferenceInputErrorCode::Invalid, "invalid tool choice", "tool_choice");
}

common_chat_continuation continuation(ChatContinuation mode) {
    switch (mode) {
    case ChatContinuation::None:
        return COMMON_CHAT_CONTINUATION_NONE;
    case ChatContinuation::Auto:
        return COMMON_CHAT_CONTINUATION_AUTO;
    case ChatContinuation::Reasoning:
        return COMMON_CHAT_CONTINUATION_REASONING;
    case ChatContinuation::Content:
        return COMMON_CHAT_CONTINUATION_CONTENT;
    }
    throw InferenceInputError(InferenceInputErrorCode::Invalid, "invalid continuation", "continue_final_message");
}

template <class To, class From> To convert_message(From&& source) {
    To message;
    message.role = std::move(source.role);
    message.content = std::move(source.content);
    message.content_parts.reserve(source.content_parts.size());
    for (auto& part : source.content_parts)
        message.content_parts.push_back({std::move(part.type), std::move(part.text)});
    message.tool_calls.reserve(source.tool_calls.size());
    for (auto& call : source.tool_calls)
        message.tool_calls.push_back({std::move(call.name), std::move(call.arguments), std::move(call.id)});
    message.reasoning_content = std::move(source.reasoning_content);
    message.tool_name = std::move(source.tool_name);
    message.tool_call_id = std::move(source.tool_call_id);
    message.extra_fields = std::move(source.extra_fields);
    return message;
}

common_chat_templates_inputs template_inputs(ChatTemplateInputs&& source) {
    common_chat_templates_inputs inputs;
    inputs.messages.reserve(source.messages.size());
    for (auto& message : source.messages)
        inputs.messages.push_back(convert_message<common_chat_msg>(std::move(message)));
    inputs.grammar = std::move(source.grammar);
    inputs.json_schema = std::move(source.json_schema);
    inputs.add_generation_prompt = source.add_generation_prompt;
    inputs.continue_final_message = continuation(source.continue_final_message);
    inputs.use_jinja = source.use_jinja;
    inputs.tools.reserve(source.tools.size());
    for (auto& tool : source.tools)
        inputs.tools.push_back({std::move(tool.name), std::move(tool.description), std::move(tool.parameters)});
    inputs.tool_choice = tool_choice(source.tool_choice);
    inputs.parallel_tool_calls = source.parallel_tool_calls;
    inputs.reasoning_format = reasoning_format(source.reasoning_format);
    inputs.enable_thinking = source.enable_thinking;
    inputs.now = source.now;
    inputs.chat_template_kwargs = std::move(source.chat_template_kwargs);
    inputs.add_bos = source.add_bos;
    inputs.add_eos = source.add_eos;
    inputs.force_pure_content = source.force_pure_content;
    return inputs;
}

} // namespace

struct ChatParserPlan {
    common_chat_parser_params params;
};

std::shared_ptr<const ChatParserPlan> make_chat_parser(common_chat_parser_params params) {
    return std::make_shared<const ChatParserPlan>(std::move(params));
}

struct ChatTemplates {
    common_chat_templates_ptr handle;
    std::map<std::string, std::pair<std::string, bool>> prefix_policies;
    std::mutex prefix_policy_mutex;

    std::pair<std::string, bool> prefix_policy(const common_chat_templates_inputs& inputs) {
        std::lock_guard<std::mutex> lock(prefix_policy_mutex);
        json key{{"kwargs", inputs.chat_template_kwargs},
                 {"thinking", inputs.enable_thinking},
                 {"tool_choice", inputs.tool_choice},
                 {"parallel", inputs.parallel_tool_calls}};
        for (const auto& tool : inputs.tools)
            key["tools"].push_back({tool.name, tool.description, tool.parameters});
        const auto signature = key.dump();
        if (const auto found = prefix_policies.find(signature); found != prefix_policies.end())
            return found->second;
        std::pair<std::string, bool> policy;
        try {
            auto probe = inputs;
            probe.messages.clear();
            probe.messages.emplace_back("user", "probe");
            probe.continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
            probe.add_generation_prompt = true;
            const auto with = common_chat_templates_apply(handle.get(), probe).prompt;
            probe.add_generation_prompt = false;
            const auto without = common_chat_templates_apply(handle.get(), probe).prompt;
            if (with.starts_with(without)) {
                policy.first = with.substr(without.size());
                probe.messages.emplace_back("assistant", "reply");
                probe.messages.emplace_back("user", "next");
                policy.second = common_chat_templates_apply(handle.get(), probe).prompt.starts_with(with);
            }
        } catch (const std::exception&) {
        }
        if (prefix_policies.size() >= 16)
            prefix_policies.clear();
        prefix_policies.emplace(signature, policy);
        return policy;
    }
};

std::shared_ptr<ChatTemplates> load_chat_templates(const MfqTokenizer& tokenizer) {
    auto result = std::make_shared<ChatTemplates>();
    result->handle = common_chat_templates_init(tokenizer.context(), "");
    if (!result->handle)
        throw std::runtime_error("cannot initialize tokenizer.chat_template");
    return result;
}

std::string render_chat(ChatTemplates* templates, const MfqTokenizer& tokenizer, ChatInput& chat,
                        InferenceRequest& work, bool capture_system, std::vector<std::int64_t>& system_prefix) {
    std::string prompt;
    common_chat_parser_params parser;
    parser.reasoning_format = reasoning_format(chat.reasoning_format);
    parser.reasoning_in_content = work.stream && chat.reasoning_format == ReasoningFormat::DeepSeekLegacy;
    if (chat.preformatted_prompt) {
        prompt = std::move(*chat.preformatted_prompt);
        work.cache_plan.cache_output_tokens = true;
        parser.parse_tool_calls = false;
        if (!chat.template_inputs.json_schema.empty()) {
            try {
                work.token_constraint = make_grammar_constraint(
                    tokenizer, json_schema_to_grammar(json::parse(chat.template_inputs.json_schema)));
            } catch (const std::exception& error) {
                throw InferenceInputError(InferenceInputErrorCode::Invalid, error.what(), "json_schema");
            }
        }
    } else {
        if (!templates) {
            throw InferenceInputError(InferenceInputErrorCode::Unsupported,
                                      "the tokenizer has no chat template; provide input.preformatted_prompt",
                                      "messages");
        }
        auto inputs = template_inputs(std::move(chat.template_inputs));
        if (chat.parallel_tool_calls) {
            inputs.parallel_tool_calls = *chat.parallel_tool_calls;
        } else {
            inputs.parallel_tool_calls =
                common_chat_templates_get_caps(templates->handle.get()).at("supports_parallel_tool_calls");
        }
        common_chat_params params;
        try {
            params = common_chat_templates_apply(templates->handle.get(), inputs);
            work.token_constraint = make_chat_token_constraint(tokenizer, params);
            if (!params.parser.empty())
                parser.parser.load(params.parser);
        } catch (const std::exception& error) {
            throw InferenceInputError(InferenceInputErrorCode::Invalid,
                                      std::string("chat template application failed: ") + error.what(), "messages");
        }
        prompt = std::move(params.prompt);
        if (inputs.continue_final_message == COMMON_CHAT_CONTINUATION_NONE && inputs.add_generation_prompt) {
            const auto policy = templates->prefix_policy(inputs);
            const bool open_think =
                !params.thinking_start_tag.empty() &&
                policy.first.find(params.thinking_start_tag) != std::string::npos &&
                (params.thinking_end_tag.empty() || policy.first.find(params.thinking_end_tag) == std::string::npos);
            work.cache_plan.cache_output_tokens = policy.second && !open_think;
            if (!work.cache_plan.cache_output_tokens && !policy.first.empty() && prompt.ends_with(policy.first))
                work.cache_plan.stable_prefix_tokens =
                    tokenizer.tokenize(prompt.substr(0, prompt.size() - policy.first.size()), true).size();
        }
        if (capture_system) {
            const auto end = std::find_if(inputs.messages.begin(), inputs.messages.end(),
                                          [](const auto& message) { return message.role != "system"; });
            if (end != inputs.messages.begin() && end != inputs.messages.end()) {
                // Recurrent state can only be restored at a captured boundary.
                // Re-render the system messages with the same tools and options.
                inputs.messages.erase(end, inputs.messages.end());
                const auto continuation = inputs.continue_final_message;
                inputs.continue_final_message = COMMON_CHAT_CONTINUATION_NONE;
                inputs.add_generation_prompt = false;
                inputs.grammar.clear();
                inputs.json_schema.clear();
                try {
                    const auto prefix = common_chat_templates_apply(templates->handle.get(), inputs).prompt;
                    if (!prefix.empty() && prompt.starts_with(prefix))
                        system_prefix = tokenizer.tokenize(prefix, true);
                } catch (const std::exception&) {
                    // Some templates require a user message.
                }
                inputs.continue_final_message = continuation;
            }
        }
        parser.format = params.format;
        parser.generation_prompt = std::move(params.generation_prompt);
        parser.parse_tool_calls = true;
        parser.is_continuation = inputs.continue_final_message != COMMON_CHAT_CONTINUATION_NONE;
        for (const auto& text : params.preserved_tokens) {
            const auto tokens = tokenizer.tokenize(text, true);
            work.preserved_tokens.insert(tokens.begin(), tokens.end());
        }
        work.stops.insert(work.stops.end(), params.additional_stops.begin(), params.additional_stops.end());
    }
    work.chat_parser = make_chat_parser(std::move(parser));
    return prompt;
}

bool needs_chat_parser(const ChatParserPlan& plan) {
    const auto& parser = plan.params;
    return !parser.parser.empty() || !parser.generation_prompt.empty() ||
           parser.format != COMMON_CHAT_FORMAT_CONTENT_ONLY || parser.is_continuation || parser.debug;
}

ChatStream::ChatStream(std::shared_ptr<const ChatParserPlan> plan) : plan_(std::move(plan)) {
    if (plan_->params.is_continuation && !plan_->params.echo)
        previous_ = convert_message<ChatMessage>(common_chat_parse("", true, plan_->params));
}

bool ChatStream::grouped() const { return !plan_->params.parser.empty(); }

void ChatStream::parse(const std::string& generated, bool partial, const std::string& request_id,
                       InferenceResult& result, TokenOutput& output) {
    auto parsed = common_chat_parse(generated, partial, plan_->params);
    if (parsed.empty())
        return;
    if (partial)
        parsed.tool_calls.clear();
    parsed.set_tool_call_ids(tool_ids_, [&] { return "call_" + request_id + "_" + std::to_string(tool_ids_.size()); });
    const auto previous = convert_message<common_chat_msg>(std::move(previous_));
    for (auto& diff : common_chat_msg_diff::compute_diffs(previous, parsed)) {
        auto& call = diff.tool_call_delta;
        output.diffs.push_back({std::move(diff.reasoning_content_delta),
                                std::move(diff.content_delta),
                                diff.tool_call_index,
                                {std::move(call.name), std::move(call.arguments), std::move(call.id)}});
    }
    previous_ = convert_message<ChatMessage>(std::move(parsed));
    result.text = previous_.content;
    result.reasoning_text = previous_.reasoning_content;
    result.tool_calls = previous_.tool_calls;
}

} // namespace tyloi::engine
