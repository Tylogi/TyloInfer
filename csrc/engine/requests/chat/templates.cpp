#include "templates.h"

#include "format.h"
#include "engine/requests/grammar/constraint.h"
#include "engine/requests/grammar/schema.h"
#include "engine/requests/result.h"
#include "engine/requests/tokenizer/tokenizer.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <iterator>
#include <mutex>
#include <stdexcept>
#include <utility>

namespace tyloi::engine {
namespace {

using json = nlohmann::ordered_json;

bool valid_reasoning_format(ReasoningFormat format) {
    switch (format) {
    case ReasoningFormat::None:
    case ReasoningFormat::Auto:
    case ReasoningFormat::DeepSeek:
    case ReasoningFormat::DeepSeekLegacy:
        return true;
    }
    return false;
}

bool valid_tool_choice(ToolChoice choice) {
    switch (choice) {
    case ToolChoice::Auto:
    case ToolChoice::Required:
    case ToolChoice::None:
        return true;
    }
    return false;
}

bool valid_continuation(Continuation mode) {
    switch (mode) {
    case Continuation::None:
    case Continuation::Auto:
    case Continuation::Reasoning:
    case Continuation::Content:
        return true;
    }
    return false;
}

} // namespace

struct ParserPlan {
    common_chat_parser_params params;
};

std::shared_ptr<const ParserPlan> make_chat_parser(common_chat_parser_params params) {
    return std::make_shared<const ParserPlan>(std::move(params));
}

struct ChatTemplates {
    common_chat_templates_ptr handle;
    std::map<std::string, std::pair<std::string, bool>> prefix_policies;
    std::mutex prefix_policy_mutex;

    std::pair<std::string, bool> prefix_policy(const TemplateInputs& inputs) {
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
            probe.continue_final_message = Continuation::None;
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

std::shared_ptr<ChatTemplates> load_chat_templates(const Tokenizer& tokenizer) {
    auto result = std::make_shared<ChatTemplates>();
    result->handle = common_chat_templates_init(tokenizer.context(), "");
    if (!result->handle)
        throw std::runtime_error("cannot initialize tokenizer.chat_template");
    return result;
}

std::string render_chat(ChatTemplates* templates, const Tokenizer& tokenizer, ChatInput& chat, InferenceRequest& work,
                        bool capture_system, std::vector<std::int64_t>& system_prefix) {
    std::string prompt;
    common_chat_parser_params parser;
    auto& inputs = chat.template_inputs;
    if (!valid_reasoning_format(inputs.reasoning_format))
        throw InferenceInputError(InferenceInputErrorCode::Invalid, "invalid reasoning format", "reasoning_format");
    parser.reasoning_format = inputs.reasoning_format;
    parser.reasoning_in_content = work.stream && inputs.reasoning_format == ReasoningFormat::DeepSeekLegacy;
    if (chat.preformatted_prompt) {
        prompt = std::move(*chat.preformatted_prompt);
        work.cache_plan.cache_output_tokens = true;
        parser.parse_tool_calls = false;
        if (!inputs.json_schema.empty()) {
            try {
                work.token_constraint =
                    make_grammar_constraint(tokenizer, json_schema_to_grammar(json::parse(inputs.json_schema)));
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
        if (!valid_tool_choice(inputs.tool_choice))
            throw InferenceInputError(InferenceInputErrorCode::Invalid, "invalid tool choice", "tool_choice");
        if (!valid_continuation(inputs.continue_final_message))
            throw InferenceInputError(InferenceInputErrorCode::Invalid, "invalid continuation",
                                      "continue_final_message");
        if (chat.parallel_tool_calls) {
            inputs.parallel_tool_calls = *chat.parallel_tool_calls;
        } else {
            inputs.parallel_tool_calls =
                common_chat_templates_get_caps(templates->handle.get()).at("supports_parallel_tool_calls");
        }
        common_chat_params params;
        try {
            params = common_chat_templates_apply(templates->handle.get(), inputs);
            if (!params.parser.empty())
                parser.parser.load(params.parser);
        } catch (const std::exception& error) {
            throw InferenceInputError(InferenceInputErrorCode::Invalid,
                                      std::string("chat template application failed: ") + error.what(), "messages");
        }
        try {
            if (!params.grammar.empty()) {
                std::vector<GrammarTrigger> triggers;
                triggers.reserve(params.grammar_triggers.size());
                for (const auto& trigger : params.grammar_triggers) {
                    GrammarTrigger item;
                    switch (trigger.type) {
                    case COMMON_GRAMMAR_TRIGGER_TYPE_TOKEN:
                        item.kind = GrammarTriggerKind::token;
                        item.token = trigger.token;
                        break;
                    case COMMON_GRAMMAR_TRIGGER_TYPE_WORD:
                        item.kind = GrammarTriggerKind::word;
                        item.value = trigger.value;
                        break;
                    case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN:
                        item.kind = GrammarTriggerKind::pattern;
                        item.value = trigger.value;
                        break;
                    case COMMON_GRAMMAR_TRIGGER_TYPE_PATTERN_FULL:
                        item.kind = GrammarTriggerKind::pattern_full;
                        item.value = trigger.value;
                        break;
                    default:
                        throw std::runtime_error("unknown chat-template grammar trigger type");
                    }
                    triggers.push_back(std::move(item));
                }
                work.token_constraint = make_token_constraint(tokenizer, params.grammar, params.grammar_lazy, triggers,
                                                              params.generation_prompt);
            }
        } catch (const std::exception& error) {
            throw InferenceInputError(InferenceInputErrorCode::Invalid,
                                      std::string("chat template application failed: ") + error.what(),
                                      inputs.json_schema.empty() ? "messages" : "json_schema");
        }
        prompt = std::move(params.prompt);
        if (inputs.continue_final_message == Continuation::None && inputs.add_generation_prompt) {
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
                // Re-render only the leading system messages with the same tools and options, without mutating inputs.
                TemplateInputs system_inputs;
                system_inputs.messages.assign(inputs.messages.begin(), end);
                system_inputs.add_generation_prompt = false;
                system_inputs.continue_final_message = Continuation::None;
                system_inputs.tools = inputs.tools;
                system_inputs.tool_choice = inputs.tool_choice;
                system_inputs.parallel_tool_calls = inputs.parallel_tool_calls;
                system_inputs.reasoning_format = inputs.reasoning_format;
                system_inputs.enable_thinking = inputs.enable_thinking;
                system_inputs.now = inputs.now;
                system_inputs.chat_template_kwargs = inputs.chat_template_kwargs;
                system_inputs.add_bos = inputs.add_bos;
                system_inputs.add_eos = inputs.add_eos;
                system_inputs.force_pure_content = inputs.force_pure_content;
                try {
                    const auto prefix = common_chat_templates_apply(templates->handle.get(), system_inputs).prompt;
                    if (!prefix.empty() && prompt.starts_with(prefix))
                        system_prefix = tokenizer.tokenize(prefix, true);
                } catch (const std::exception&) {
                    // Some templates require a user message.
                }
            }
        }
        parser.format = params.format;
        parser.generation_prompt = std::move(params.generation_prompt);
        parser.parse_tool_calls = true;
        parser.is_continuation = inputs.continue_final_message != Continuation::None;
        for (const auto& text : params.preserved_tokens) {
            const auto tokens = tokenizer.tokenize(text, true);
            work.preserved_tokens.insert(tokens.begin(), tokens.end());
        }
        work.stops.insert(work.stops.end(), params.additional_stops.begin(), params.additional_stops.end());
    }
    work.chat_parser = make_chat_parser(std::move(parser));
    return prompt;
}

bool needs_chat_parser(const ParserPlan& plan) {
    const auto& parser = plan.params;
    return !parser.parser.empty() || !parser.generation_prompt.empty() ||
           parser.format != COMMON_CHAT_FORMAT_CONTENT_ONLY || parser.is_continuation || parser.debug;
}

ChatStream::ChatStream(std::shared_ptr<const ParserPlan> plan) : plan_(std::move(plan)) {
    if (!plan_)
        throw std::invalid_argument("chat stream requires a parser plan");
    if (plan_->params.is_continuation && !plan_->params.echo)
        previous_ = common_chat_parse("", true, plan_->params);
}

bool ChatStream::grouped() const { return !plan_->params.parser.empty(); }

void ChatStream::parse(const std::string& generated, bool partial, const std::string& request_id,
                       InferenceResult& result, TokenOutput& output) {
    auto parsed = common_chat_parse(generated, partial, plan_->params);
    if (message_empty(parsed))
        return;
    if (partial)
        parsed.tool_calls.clear();
    set_tool_call_ids(parsed, previous_, request_id);
    auto diffs = compute_diffs(previous_, parsed);
    if (output.diffs.empty())
        output.diffs = std::move(diffs);
    else
        output.diffs.insert(output.diffs.end(), std::make_move_iterator(diffs.begin()),
                            std::make_move_iterator(diffs.end()));
    previous_ = std::move(parsed);
    result.text = previous_.content;
    result.reasoning_text = previous_.reasoning_content;
    result.tool_calls = previous_.tool_calls;
}

} // namespace tyloi::engine
