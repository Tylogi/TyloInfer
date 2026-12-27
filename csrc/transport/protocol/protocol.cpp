#include "protocol.h"
#include "decision.h"
#include "multimodal.h"
#include "runtime.h"
#include "engine/engine.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <array>
#include <atomic>
#include <cctype>
#include <chrono>
#include <iterator>
#include <limits>
#include <random>
#include <type_traits>
#include <variant>

namespace tyloi::protocol {
using json = nlohmann::ordered_json;

int64_t unix_time_seconds() {
    return std::chrono::duration_cast<std::chrono::seconds>(std::chrono::system_clock::now().time_since_epoch())
        .count();
}

std::string request_id(const char* prefix) {
    static std::atomic<uint64_t> sequence{0};
    const uint64_t n = sequence.fetch_add(1, std::memory_order_relaxed);
    return std::string(prefix) + std::to_string(unix_time_seconds()) + "-" + std::to_string(n);
}

static bool request_enable_thinking(const json& body, bool fallback) {
    if (body.contains("enable_thinking") && !body["enable_thinking"].is_null()) {
        if (!body["enable_thinking"].is_boolean()) {
            throw ApiError(400, "invalid_request_error", "enable_thinking must be boolean", "enable_thinking");
        }
        return body["enable_thinking"].get<bool>();
    }
    if (body.contains("chat_template_kwargs") && !body["chat_template_kwargs"].is_null()) {
        const auto& kwargs = body["chat_template_kwargs"];
        if (!kwargs.is_object()) {
            throw ApiError(400, "invalid_request_error", "chat_template_kwargs must be an object",
                           "chat_template_kwargs");
        }
        if (kwargs.contains("enable_thinking")) {
            if (!kwargs["enable_thinking"].is_boolean()) {
                throw ApiError(400, "invalid_request_error", "enable_thinking must be boolean",
                               "chat_template_kwargs.enable_thinking");
            }
            return kwargs["enable_thinking"].get<bool>();
        }
    }
    return fallback;
}

static tyloi::engine::ReasoningFormat reasoning_format_from_name(const std::string& format) {
    if (format == "none") {
        return tyloi::engine::ReasoningFormat::None;
    }
    if (format == "auto") {
        return tyloi::engine::ReasoningFormat::Auto;
    }
    if (format == "deepseek") {
        return tyloi::engine::ReasoningFormat::DeepSeek;
    }
    if (format == "deepseek-legacy") {
        return tyloi::engine::ReasoningFormat::DeepSeekLegacy;
    }
    throw std::runtime_error("Unknown reasoning format: " + format);
}

static tyloi::engine::ChatToolChoice chat_tool_choice_parse(const std::string& tool_choice) {
    if (tool_choice == "auto") {
        return tyloi::engine::ChatToolChoice::Auto;
    }
    if (tool_choice == "none") {
        return tyloi::engine::ChatToolChoice::None;
    }
    if (tool_choice == "required") {
        return tyloi::engine::ChatToolChoice::Required;
    }
    throw std::invalid_argument("Invalid tool_choice: " + tool_choice);
}

static std::vector<tyloi::engine::ChatMessage> chat_messages_parse(const json& messages) {
    std::vector<tyloi::engine::ChatMessage> msgs;

    try {
        if (!messages.is_array()) {
            throw std::invalid_argument("Expected 'messages' to be an array, got " + messages.dump());
        }

        for (const auto& message : messages) {
            if (!message.is_object()) {
                throw std::invalid_argument("Expected 'message' to be an object, got " + message.dump());
            }

            tyloi::engine::ChatMessage msg;
            if (!message.contains("role")) {
                throw std::invalid_argument("Missing 'role' in message: " + message.dump());
            }
            msg.role = message.at("role");

            const auto has_content = message.contains("content");
            const auto has_tool_calls = message.contains("tool_calls");
            if (has_content) {
                const auto& content = message.at("content");
                if (content.is_string()) {
                    msg.content = content;
                } else if (content.is_array()) {
                    for (const auto& part : content) {
                        if (!part.contains("type")) {
                            throw std::invalid_argument("Missing content part type: " + part.dump());
                        }
                        const auto& type = part.at("type");
                        if (type != "text" && type != "media_marker") {
                            throw std::invalid_argument("Unsupported content part type: " + type.dump());
                        }
                        tyloi::engine::ChatContentPart msg_part;
                        msg_part.type = type;
                        msg_part.text = part.at("text");
                        msg.content_parts.push_back(std::move(msg_part));
                    }
                } else if (!content.is_null()) {
                    throw std::invalid_argument("Invalid 'content' type: expected string or array, got " +
                                                content.dump() +
                                                " (ref: https://github.com/ggml-org/llama.cpp/issues/8367)");
                }
            }
            if (has_tool_calls) {
                for (const auto& tool_call : message.at("tool_calls")) {
                    tyloi::engine::ChatToolCall tc;
                    if (!tool_call.contains("type")) {
                        throw std::invalid_argument("Missing tool call type: " + tool_call.dump());
                    }
                    const auto& type = tool_call.at("type");
                    if (type != "function") {
                        throw std::invalid_argument("Unsupported tool call type: " + tool_call.dump());
                    }
                    if (!tool_call.contains("function")) {
                        throw std::invalid_argument("Missing tool call function: " + tool_call.dump());
                    }
                    const auto& function = tool_call.at("function");
                    if (!function.contains("name")) {
                        throw std::invalid_argument("Missing tool call name: " + tool_call.dump());
                    }
                    tc.name = function.at("name");
                    const auto& arguments = function.at("arguments");
                    if (arguments.is_string()) {
                        tc.arguments = arguments;
                    } else {
                        tc.arguments = arguments.dump();
                    }
                    if (tool_call.contains("id")) {
                        tc.id = tool_call.at("id");
                    }
                    msg.tool_calls.push_back(std::move(tc));
                }
            }
            if (!has_content && !has_tool_calls) {
                throw std::invalid_argument(
                    "Expected 'content' or 'tool_calls' (ref: https://github.com/ggml-org/llama.cpp/issues/8367 & "
                    "https://github.com/ggml-org/llama.cpp/issues/12279)");
            }
            if (message.contains("reasoning_content")) {
                msg.reasoning_content = message.at("reasoning_content");
            }
            if (message.contains("name")) {
                msg.tool_name = message.at("name");
            }
            if (message.contains("tool_call_id")) {
                msg.tool_call_id = message.at("tool_call_id");
            }
            for (const char* key : {"task", "tools", "response_format"}) {
                if (message.contains(key)) {
                    msg.extra_fields[key] = message.at(key).dump();
                }
            }

            msgs.push_back(std::move(msg));
        }
    } catch (const std::exception& error) {
        throw std::runtime_error("Failed to parse messages: " + std::string(error.what()));
    }

    return msgs;
}

static std::vector<tyloi::engine::ChatTool> chat_tools_parse(const json& tools) {
    std::vector<tyloi::engine::ChatTool> result;

    try {
        if (!tools.is_null()) {
            if (!tools.is_array()) {
                throw std::invalid_argument("Expected 'tools' to be an array, got " + tools.dump());
            }
            for (const auto& tool : tools) {
                if (!tool.contains("type")) {
                    throw std::invalid_argument("Missing tool type: " + tool.dump());
                }
                const auto& type = tool.at("type");
                if (!type.is_string() || type != "function") {
                    throw std::invalid_argument("Unsupported tool type: " + tool.dump());
                }
                if (!tool.contains("function")) {
                    throw std::invalid_argument("Missing tool function: " + tool.dump());
                }

                const auto& function = tool.at("function");
                result.push_back({
                    /* .name = */ function.at("name"),
                    /* .description = */ function.value("description", ""),
                    /* .parameters = */ function.value("parameters", json::object()).dump(),
                });
            }
        }
    } catch (const std::exception& error) {
        throw std::runtime_error("Failed to parse tools: " + std::string(error.what()) + "; tools = " + tools.dump(2));
    }

    return result;
}

static tyloi::engine::ChatContinuation chat_continuation_parse(const json& value) {
    if (value.is_boolean() && value.get<bool>()) {
        return tyloi::engine::ChatContinuation::Auto;
    }
    if (value.is_string()) {
        const auto value_str = value.get<std::string>();
        if (value_str == "reasoning_content") {
            return tyloi::engine::ChatContinuation::Reasoning;
        }
        if (value_str == "content") {
            return tyloi::engine::ChatContinuation::Content;
        }
    }
    return tyloi::engine::ChatContinuation::None;
}

static tyloi::engine::ReasoningFormat request_reasoning_format(const json& body) {
    if (!body.contains("reasoning_format") || body["reasoning_format"].is_null()) {
        return tyloi::engine::ReasoningFormat::Auto;
    }
    if (!body["reasoning_format"].is_string()) {
        throw ApiError(400, "invalid_request_error", "reasoning_format must be a string", "reasoning_format");
    }
    try {
        return reasoning_format_from_name(body["reasoning_format"].get<std::string>());
    } catch (const std::exception& error) {
        throw ApiError(400, "invalid_request_error", error.what(), "reasoning_format");
    }
}

static bool boolean_field(const json& body, const char* name, bool fallback) {
    if (!body.contains(name) || body[name].is_null())
        return fallback;
    if (!body[name].is_boolean()) {
        throw ApiError(400, "invalid_request_error", std::string(name) + " must be boolean", name);
    }
    return body[name].get<bool>();
}

static std::string request_json_schema(const json& body) {
    const bool has_direct = body.contains("json_schema") && !body["json_schema"].is_null();
    const bool has_response_format = body.contains("response_format") && !body["response_format"].is_null();
    if (has_direct && has_response_format) {
        throw ApiError(400, "invalid_request_error", "json_schema and response_format cannot both be specified",
                       "response_format");
    }

    json schema;
    if (has_direct) {
        schema = body["json_schema"];
        if (schema.is_string()) {
            try {
                schema = json::parse(schema.get<std::string>());
            } catch (const std::exception&) {
                throw ApiError(400, "invalid_request_error", "json_schema string must contain valid JSON",
                               "json_schema");
            }
        }
    } else if (has_response_format) {
        const auto& response_format = body["response_format"];
        if (!response_format.is_object() || !response_format.contains("type") || !response_format["type"].is_string()) {
            throw ApiError(400, "invalid_request_error", "response_format must contain a string type",
                           "response_format");
        }
        const std::string type = response_format["type"];
        if (type == "text")
            return {};
        if (type == "json_object") {
            schema = {{"type", "object"}};
        } else if (type == "json_schema") {
            if (!response_format.contains("json_schema") || !response_format["json_schema"].is_object()) {
                throw ApiError(400, "invalid_request_error", "response_format.json_schema must be an object",
                               "response_format.json_schema");
            }
            const auto& envelope = response_format["json_schema"];
            schema = envelope.contains("schema") ? envelope["schema"] : envelope;
        } else {
            throw ApiError(400, "invalid_request_error",
                           "response_format.type must be text, json_object, or json_schema", "response_format.type");
        }
    } else {
        return {};
    }

    if (!schema.is_object()) {
        throw ApiError(400, "invalid_request_error", "structured output JSON schema must be an object",
                       has_direct ? "json_schema" : "response_format.json_schema.schema");
    }
    return schema.dump();
}

static std::optional<std::string> request_preformatted_prompt(const json& body);

static tyloi::engine::ChatInput parse_chat_input(const json& body, bool enable_thinking_default) {
    if (!body.contains("messages") || !body["messages"].is_array() || body["messages"].empty()) {
        throw ApiError(400, "invalid_request_error", "messages must be a non-empty array", "messages");
    }

    tyloi::engine::ChatInput result;
    auto& inputs = result.template_inputs;
    result.preformatted_prompt = request_preformatted_prompt(body);
    result.reasoning_format = request_reasoning_format(body);
    inputs.json_schema = request_json_schema(body);
    inputs.reasoning_format = result.reasoning_format;
    inputs.enable_thinking = request_enable_thinking(body, enable_thinking_default);
    inputs.use_jinja = true;
    inputs.add_generation_prompt = boolean_field(body, "add_generation_prompt", true);
    if (result.preformatted_prompt)
        return result;

    try {
        inputs.messages = chat_messages_parse(body["messages"]);
        if (body.contains("continue_final_message") && !body["continue_final_message"].is_null()) {
            inputs.continue_final_message = chat_continuation_parse(body["continue_final_message"]);
        }
        if (inputs.continue_final_message != tyloi::engine::ChatContinuation::None && inputs.add_generation_prompt) {
            throw ApiError(400, "invalid_request_error",
                           "add_generation_prompt and continue_final_message "
                           "cannot both be enabled",
                           "continue_final_message");
        }
        if (body.contains("parallel_tool_calls") && !body["parallel_tool_calls"].is_null()) {
            result.parallel_tool_calls = boolean_field(body, "parallel_tool_calls", false);
        }
        if (body.contains("tools") && !body["tools"].is_null()) {
            inputs.tools = chat_tools_parse(body["tools"]);
        }
        const json tool_choice =
            body.contains("tool_choice") && !body["tool_choice"].is_null() ? body["tool_choice"] : json("auto");
        if (tool_choice.is_string()) {
            inputs.tool_choice = chat_tool_choice_parse(tool_choice.get<std::string>());
        } else if (tool_choice.is_object()) {
            if (!tool_choice.contains("type") || tool_choice["type"] != "function" ||
                !tool_choice.contains("function") || !tool_choice["function"].is_object() ||
                !tool_choice["function"].contains("name") || !tool_choice["function"]["name"].is_string()) {
                throw ApiError(400, "invalid_request_error", "named tool_choice must select a function name",
                               "tool_choice");
            }
            const std::string selected_name = tool_choice["function"]["name"];
            const auto selected =
                std::find_if(inputs.tools.begin(), inputs.tools.end(),
                             [&](const tyloi::engine::ChatTool& tool) { return tool.name == selected_name; });
            if (selected == inputs.tools.end()) {
                throw ApiError(400, "invalid_request_error", "named tool_choice does not match any supplied tool",
                               "tool_choice");
            }
            inputs.tools = {*selected};
            inputs.tool_choice = tyloi::engine::ChatToolChoice::Required;
        } else {
            throw ApiError(400, "invalid_request_error", "tool_choice must be a string or function selector object",
                           "tool_choice");
        }
        if (inputs.tool_choice == tyloi::engine::ChatToolChoice::Required && inputs.tools.empty()) {
            throw ApiError(400, "invalid_request_error", "tool_choice required needs at least one tool", "tool_choice");
        }
        if (body.contains("chat_template_kwargs") && !body["chat_template_kwargs"].is_null()) {
            if (!body["chat_template_kwargs"].is_object()) {
                throw ApiError(400, "invalid_request_error", "chat_template_kwargs must be an object",
                               "chat_template_kwargs");
            }
            for (const auto& item : body["chat_template_kwargs"].items()) {
                inputs.chat_template_kwargs[item.key()] = item.value().dump();
            }
        }
    } catch (const ApiError&) {
        throw;
    } catch (const std::exception& error) {
        throw ApiError(400, "invalid_request_error", error.what(), "messages");
    }
    return result;
}

static std::optional<std::string> request_preformatted_prompt(const json& body) {
    if (!body.contains("mfq_preformatted_prompt") || body["mfq_preformatted_prompt"].is_null()) {
        return std::nullopt;
    }
    if (!body["mfq_preformatted_prompt"].is_string() ||
        body["mfq_preformatted_prompt"].get_ref<const std::string&>().empty()) {
        throw ApiError(400, "invalid_request_error", "mfq_preformatted_prompt must be a non-empty string",
                       "mfq_preformatted_prompt");
    }
    return body["mfq_preformatted_prompt"].get<std::string>();
}

static int64_t integer_field(const json& body, const char* name, int64_t fallback) {
    if (!body.contains(name) || body[name].is_null())
        return fallback;
    if (!body[name].is_number_integer()) {
        throw ApiError(400, "invalid_request_error", std::string(name) + " must be an integer", name);
    }
    if (body[name].is_number_unsigned() && body[name].get<uint64_t>() > std::numeric_limits<int64_t>::max())
        throw ApiError(400, "invalid_request_error", std::string(name) + " is out of range", name);
    return body[name].get<int64_t>();
}

static double number_field(const json& body, const char* name, double fallback) {
    if (!body.contains(name) || body[name].is_null())
        return fallback;
    if (!body[name].is_number()) {
        throw ApiError(400, "invalid_request_error", std::string(name) + " must be a number", name);
    }
    return body[name].get<double>();
}

static std::vector<std::string> parse_stops(const json& body) {
    std::vector<std::string> stops;
    if (!body.contains("stop") || body["stop"].is_null())
        return stops;
    if (body["stop"].is_string()) {
        stops.push_back(body["stop"].get<std::string>());
    } else if (body["stop"].is_array()) {
        if (body["stop"].size() > 16) {
            throw ApiError(400, "invalid_request_error", "stop accepts at most 16 strings", "stop");
        }
        for (const auto& stop : body["stop"]) {
            if (!stop.is_string()) {
                throw ApiError(400, "invalid_request_error", "stop entries must be strings", "stop");
            }
            stops.push_back(stop.get<std::string>());
        }
    } else {
        throw ApiError(400, "invalid_request_error", "stop must be a string or an array of strings", "stop");
    }
    for (const auto& stop : stops) {
        if (stop.empty())
            throw ApiError(400, "invalid_request_error", "stop strings cannot be empty", "stop");
    }
    return stops;
}

bool valid_mfq_session_id(const std::string& session_id) {
    return !session_id.empty() && session_id.size() <= 128 &&
           std::all_of(session_id.begin(), session_id.end(), [](unsigned char value) {
               return std::isalnum(value) != 0 || value == '-' || value == '_' || value == '.' || value == ':';
           });
}

tyloi::engine::CountTokens parse_token_count_request(std::string_view encoded) {
    const auto body = json::parse(encoded);
    if (!body.is_object() || body.size() != 1 || !body.contains("prompt") || !body["prompt"].is_string() ||
        body["prompt"].get_ref<const std::string&>().empty() ||
        body["prompt"].get_ref<const std::string&>().size() > 262144)
        throw ApiError(400, "invalid_request_error", "token count requires a nonempty prompt of at most 262144 bytes");
    return {body["prompt"].get<std::string>()};
}

std::string token_count_json(const tyloi::engine::TokenCount& result) {
    return json{{"prompt_tokens", result.prompt_tokens},
                {"context_size", result.context_size},
                {"tokenization", "raw-no-special-tokens"}}
        .dump();
}

tyloi::engine::ScoreText parse_score_request(std::string_view encoded) {
    const auto body = json::parse(encoded);
    if (!body.is_object() || !body.contains("prompt") || !body["prompt"].is_string() ||
        body["prompt"].get_ref<const std::string&>().empty() ||
        body["prompt"].get_ref<const std::string&>().size() > 262144 || !body.contains("continuations") ||
        !body["continuations"].is_array() || body["continuations"].empty() || body["continuations"].size() > 64)
        throw ApiError(400, "invalid_request_error", "score requires a prompt and 1 to 64 continuations");
    if (body.contains("mode") && !body["mode"].is_string())
        throw ApiError(400, "invalid_request_error", "score mode must be a string", "mode");
    for (const auto& item : body.items())
        if (item.key() != "prompt" && item.key() != "continuations" && item.key() != "mode")
            throw ApiError(400, "invalid_request_error", "unknown score parameter", item.key());
    const auto mode = body.value("mode", std::string("continuation"));
    if (mode != "continuation" && mode != "next_token")
        throw ApiError(400, "invalid_request_error", "score mode must be continuation or next_token", "mode");
    tyloi::engine::ScoreText request;
    request.prompt = body["prompt"].get<std::string>();
    request.next_token = mode == "next_token";
    for (const auto& item : body["continuations"]) {
        if (!item.is_string() || item.get_ref<const std::string&>().empty() ||
            item.get_ref<const std::string&>().size() > 65536)
            throw ApiError(400, "invalid_request_error", "score continuations must be nonempty bounded strings",
                           "continuations");
        request.continuations.push_back(item.get<std::string>());
    }
    return request;
}

std::string likelihood_result_json(const tyloi::engine::LikelihoodResult& result) {
    json scores = json::array();
    for (const auto& score : result.scores)
        scores.push_back({{"token_ids", score.token_ids},
                          {"token_logprobs", score.token_logprobs},
                          {"log_likelihood", score.log_likelihood}});
    return json{{"prompt_tokens", result.prompt_tokens},
                {"scores", scores},
                {"log_base", "e"},
                {"tokenization", "raw-no-special-tokens"}}
        .dump();
}

static json generation_body(const json& params, const std::string& model_type) {
    if (!params.is_object()) {
        throw ApiError(400, "invalid_request_error", "runtime generation parameters must be a JSON object");
    }
    if (!params.contains("input") || !params["input"].is_object()) {
        throw ApiError(400, "invalid_request_error", "runtime generation requires an input object", "input");
    }
    const auto& input = params["input"];
    json body = json::object();
    if (params.contains("model"))
        body["model"] = params["model"];
    if (input.contains("messages"))
        body["messages"] = input["messages"];
    if (input.contains("preformatted_prompt")) {
        body["mfq_preformatted_prompt"] = input["preformatted_prompt"];
    }
    if (!input.contains("preformatted_prompt") && input.contains("messages") &&
        (model_type.rfind("deepseek_v4", 0) == 0 || model_type.rfind("deepseekv4", 0) == 0)) {
        json options = json::object();
        if (params.contains("template"))
            options["template"] = params["template"];
        if (params.contains("tools"))
            options["tools"] = params["tools"];
        if (params.contains("tool_choice"))
            options["toolChoice"] = params["tool_choice"];
        if (params.contains("parallel_tool_calls") && !params["parallel_tool_calls"].is_null())
            options["parallelToolCalls"] = boolean_field(params, "parallel_tool_calls", false);
        if (params.contains("response_format"))
            options["responseFormat"] = params["response_format"];
        body["mfq_preformatted_prompt"] = engine::render_dsml(model_type, input["messages"].dump(), options.dump());
    }
    if (input.contains("benchmark_prompt_tokens")) {
        body["mfq_benchmark_prompt_tokens"] = input["benchmark_prompt_tokens"];
    }
    if (params.contains("cache")) {
        if (!params["cache"].is_object()) {
            throw ApiError(400, "invalid_request_error", "cache must be an object", "cache");
        }
        if (params["cache"].contains("enabled"))
            body["mfq_prefix_cache_enabled"] = params["cache"]["enabled"];
        if (params["cache"].contains("minimum_cached_tokens"))
            body["mfq_min_cached_tokens"] = params["cache"]["minimum_cached_tokens"];
    }
    if (params.contains("sampling")) {
        if (!params["sampling"].is_object()) {
            throw ApiError(400, "invalid_request_error", "sampling must be an object", "sampling");
        }
        const auto& sampling = params["sampling"];
        if (sampling.contains("max_new_tokens")) {
            body["max_tokens"] = sampling["max_new_tokens"];
        }
        constexpr std::array<const char*, 10> fields{
            "temperature",        "top_k",         "top_p",      "presence_penalty",     "frequency_penalty",
            "repetition_penalty", "enable_vision", "enable_mtp", "mtp_max_draft_tokens", "seed",
        };
        for (const char* field : fields) {
            if (sampling.contains(field))
                body[field] = sampling[field];
        }
    }
    if (params.contains("stream"))
        body["stream"] = params["stream"];
    if (params.contains("include_usage")) {
        body["stream_options"] = {
            {"include_usage", params["include_usage"]},
        };
    }
    if (params.contains("template")) {
        body["chat_template_kwargs"] = params["template"];
    }
    if (params.contains("output")) {
        if (!params["output"].is_object()) {
            throw ApiError(400, "invalid_request_error", "output must be an object", "output");
        }
        if (params["output"].contains("reasoning_format")) {
            body["reasoning_format"] = params["output"]["reasoning_format"];
        }
    }
    constexpr std::array<const char*, 4> constraint_fields{
        "tools",
        "tool_choice",
        "parallel_tool_calls",
        "response_format",
    };
    for (const char* field : constraint_fields) {
        if (params.contains(field))
            body[field] = params[field];
    }
    if (params.contains("session_id")) {
        body["mfq_session_id"] = params["session_id"];
    }
    if (params.contains("media"))
        body["mfq_multimodal"] = params["media"];
    return body;
}

static uint64_t read_seed(const json& body) {
    if (body.contains("seed") && !body["seed"].is_null()) {
        const auto& seed = body.at("seed");
        if (!seed.is_number_integer() || (!seed.is_number_unsigned() && seed.get<int64_t>() < 0)) {
            throw ApiError(400, "invalid_request_error", "seed must be a non-negative integer", "seed");
        }
        return seed.get<uint64_t>();
    } else {
        std::random_device device;
        return (static_cast<uint64_t>(device()) << 32) ^ device();
    }
}

static RequestInput decode_input(const json& body, bool chat, const MfqSamplingParams& defaults) {
    if (!body.is_object())
        throw ApiError(400, "invalid_request_error", "request body must be a JSON object");
    if (integer_field(body, "n", 1) != 1) {
        throw ApiError(400, "unsupported_parameter", "only n=1 is supported", "n");
    }
    if (body.contains("logprobs") && !body["logprobs"].is_null()) {
        if (!body["logprobs"].is_boolean()) {
            throw ApiError(400, "invalid_request_error", "logprobs must be boolean", "logprobs");
        }
        if (body["logprobs"].get<bool>()) {
            throw ApiError(400, "unsupported_parameter", "logprobs are not implemented", "logprobs");
        }
    }
    if (number_field(body, "min_p", 0.0) != 0.0) {
        throw ApiError(400, "unsupported_parameter", "min_p is not implemented", "min_p");
    }

    RequestInput work;
    work.chat = chat;
    if (body.contains("stream") && !body["stream"].is_null() && !body["stream"].is_boolean()) {
        throw ApiError(400, "invalid_request_error", "stream must be boolean", "stream");
    }
    work.stream = body.contains("stream") && !body["stream"].is_null() ? body["stream"].get<bool>() : false;
    if (body.contains("stream_options") && !body["stream_options"].is_null()) {
        if (!body["stream_options"].is_object()) {
            throw ApiError(400, "invalid_request_error", "stream_options must be an object", "stream_options");
        }
        const auto& stream_options = body["stream_options"];
        if (stream_options.contains("include_usage") && !stream_options["include_usage"].is_null() &&
            !stream_options["include_usage"].is_boolean()) {
            throw ApiError(400, "invalid_request_error", "include_usage must be boolean",
                           "stream_options.include_usage");
        }
        work.include_usage = stream_options.contains("include_usage") && !stream_options["include_usage"].is_null()
                                 ? stream_options["include_usage"].get<bool>()
                                 : false;
    }

    const int64_t max_tokens = body.contains("max_completion_tokens")
                                   ? integer_field(body, "max_completion_tokens", defaults.max_tokens)
                                   : integer_field(body, "max_tokens", defaults.max_tokens);
    if (max_tokens < 1 || max_tokens > std::numeric_limits<int32_t>::max()) {
        throw ApiError(400, "invalid_request_error", "max_tokens must be positive", "max_tokens");
    }
    work.sampling.max_tokens = static_cast<int32_t>(max_tokens);
    work.default_output_limit = body.contains("max_completion_tokens")
                                    ? body["max_completion_tokens"].is_null()
                                    : !body.contains("max_tokens") || body["max_tokens"].is_null();
    work.sampling.temperature = number_field(body, "temperature", defaults.temperature);
    work.sampling.top_p = number_field(body, "top_p", defaults.top_p);
    const int64_t top_k = integer_field(body, "top_k", defaults.top_k);
    work.sampling.presence_penalty = number_field(body, "presence_penalty", defaults.presence_penalty);
    work.sampling.frequency_penalty = number_field(body, "frequency_penalty", defaults.frequency_penalty);
    work.sampling.repetition_penalty = number_field(body, "repetition_penalty", defaults.repetition_penalty);
    work.sampling.enable_thinking = request_enable_thinking(body, defaults.enable_thinking);
    work.sampling.enable_vision = boolean_field(body, "enable_vision", defaults.enable_vision);
    work.sampling.enable_mtp = boolean_field(body, "enable_mtp", defaults.enable_mtp);
    const int64_t mtp_max_draft_tokens = integer_field(body, "mtp_max_draft_tokens", defaults.mtp_max_draft_tokens);
    if (work.sampling.temperature < 0.0 || work.sampling.temperature > 10.0) {
        throw ApiError(400, "invalid_request_error", "temperature must be in [0, 10]", "temperature");
    }
    if (work.sampling.top_p <= 0.0 || work.sampling.top_p > 1.0) {
        throw ApiError(400, "invalid_request_error", "top_p must be in (0, 1]", "top_p");
    }
    if (top_k < 0 || top_k > 1024) {
        throw ApiError(400, "invalid_request_error", "top_k must be in [0, 1024]", "top_k");
    }
    if (mtp_max_draft_tokens < 1 || mtp_max_draft_tokens > 7) {
        throw ApiError(400, "invalid_request_error", "mtp_max_draft_tokens must be in [1, 7]", "mtp_max_draft_tokens");
    }
    work.sampling.top_k = static_cast<int32_t>(top_k);
    work.sampling.mtp_max_draft_tokens = static_cast<int32_t>(mtp_max_draft_tokens);
    if (work.sampling.temperature > 0.0 && work.sampling.top_k == 0 && work.sampling.top_p < 1.0) {
        throw ApiError(400, "invalid_request_error", "top_p below 1 requires top_k above 0 in this sampler", "top_p");
    }
    if (work.sampling.presence_penalty < -2.0 || work.sampling.presence_penalty > 2.0) {
        throw ApiError(400, "invalid_request_error", "presence_penalty must be in [-2, 2]", "presence_penalty");
    }
    if (work.sampling.frequency_penalty < -2.0 || work.sampling.frequency_penalty > 2.0) {
        throw ApiError(400, "invalid_request_error", "frequency_penalty must be in [-2, 2]", "frequency_penalty");
    }
    if (work.sampling.repetition_penalty <= 0.0 || work.sampling.repetition_penalty > 10.0) {
        throw ApiError(400, "invalid_request_error", "repetition_penalty must be in (0, 10]", "repetition_penalty");
    }
    work.sampling.seed = read_seed(body);

    if (chat) {
        work.chat_input = parse_chat_input(body, work.sampling.enable_thinking);
    } else {
        if (!body.contains("prompt") || !body["prompt"].is_string()) {
            throw ApiError(400, "invalid_request_error", "prompt must be a string", "prompt");
        }
        work.prompt = body["prompt"].get<std::string>();
    }
    if (body.contains("mfq_session_id") && !body["mfq_session_id"].is_null()) {
        if (!body["mfq_session_id"].is_string()) {
            throw ApiError(400, "invalid_request_error", "mfq_session_id must be a string", "mfq_session_id");
        }
        work.cache_plan.session_id = body["mfq_session_id"].get<std::string>();
        if (!valid_mfq_session_id(work.cache_plan.session_id)) {
            throw ApiError(400, "invalid_request_error", "mfq_session_id must contain 1 to 128 safe identifier bytes",
                           "mfq_session_id");
        }
    }
    work.stops = parse_stops(body);
    work.prefix_cache_enabled = boolean_field(body, "mfq_prefix_cache_enabled", true);
    if (body.contains("mfq_min_cached_tokens")) {
        const auto minimum = integer_field(body, "mfq_min_cached_tokens", 0);
        if (minimum <= 0 || !std::in_range<std::size_t>(minimum))
            throw ApiError(400, "invalid_request_error", "minimum cached tokens must be a positive integer",
                           "mfq_min_cached_tokens");
        if (!work.prefix_cache_enabled || body.contains("mfq_multimodal"))
            throw ApiError(400, "invalid_request_error",
                           "minimum cached tokens requires enabled prefix cache and text-only input",
                           "mfq_min_cached_tokens");
        work.cache_plan.minimum_cached_tokens = static_cast<std::size_t>(minimum);
    }
    if (body.contains("mfq_benchmark_prompt_tokens")) {
        const auto count = integer_field(body, "mfq_benchmark_prompt_tokens", 0);
        if (count < 1 || count > 1048576) {
            throw ApiError(400, "invalid_request_error", "benchmark prompt tokens must be in [1, 1048576]",
                           "mfq_benchmark_prompt_tokens");
        }
        if (work.prefix_cache_enabled || !work.chat_input || !work.chat_input->preformatted_prompt) {
            throw ApiError(400, "invalid_request_error",
                           "benchmark token sizing requires a preformatted prompt and disabled prefix cache");
        }
        work.benchmark_prompt_tokens = static_cast<std::size_t>(count);
    }
    return work;
}

static json chat_tool_calls_json(const std::vector<tyloi::engine::ChatToolCall>& tool_calls);

static json runtime_generation_event(const std::string& event, const std::string& request_id, int64_t created,
                                     const std::string& model) {
    return {
        {"event", event},
        {"request_id", request_id},
        {"created", created},
        {"model", model},
    };
}

static json runtime_generation_result(const std::string& request_id, int64_t created, const std::string& model,
                                      const CompletionResult& result, json usage, json metrics) {
    json output = {{"text", result.text}};
    if (!result.reasoning_text.empty()) {
        output["reasoning"] = result.reasoning_text;
    }
    if (!result.tool_calls.empty()) {
        output["tool_calls"] = chat_tool_calls_json(result.tool_calls);
    }
    return {
        {"request_id", request_id},
        {"created", created},
        {"model", model},
        {"output", std::move(output)},
        {"finish_reason", result.finish_reason},
        {"usage", std::move(usage)},
        {"metrics", std::move(metrics)},
    };
}

static json chat_diff_json(const tyloi::engine::ChatMessageDiff& diff) {
    json delta = json::object();
    if (!diff.reasoning_content_delta.empty()) {
        delta["reasoning_content"] = diff.reasoning_content_delta;
    }
    if (!diff.content_delta.empty()) {
        delta["content"] = diff.content_delta;
    }
    if (diff.tool_call_index != std::string::npos) {
        json tool_call = {{"index", diff.tool_call_index}};
        if (!diff.tool_call_delta.id.empty()) {
            tool_call["id"] = diff.tool_call_delta.id;
            tool_call["type"] = "function";
        }
        if (!diff.tool_call_delta.name.empty() || !diff.tool_call_delta.arguments.empty()) {
            json function = json::object();
            if (!diff.tool_call_delta.name.empty()) {
                function["name"] = diff.tool_call_delta.name;
            }
            if (!diff.tool_call_delta.arguments.empty()) {
                function["arguments"] = diff.tool_call_delta.arguments;
            }
            tool_call["function"] = std::move(function);
        }
        delta["tool_calls"] = json::array({std::move(tool_call)});
    }
    return delta;
}

static void apply_tool_call_delta(std::vector<tyloi::engine::ChatToolCall>& calls,
                                  const tyloi::engine::ChatMessageDiff& diff) {
    if (calls.size() <= diff.tool_call_index)
        calls.resize(diff.tool_call_index + 1);
    auto& call = calls[diff.tool_call_index];
    if (!diff.tool_call_delta.id.empty())
        call.id = diff.tool_call_delta.id;
    if (!diff.tool_call_delta.name.empty())
        call.name = diff.tool_call_delta.name;
    call.arguments += diff.tool_call_delta.arguments;
}

static json chat_tool_calls_json(const std::vector<tyloi::engine::ChatToolCall>& tool_calls) {
    json out = json::array();
    for (const auto& tool_call : tool_calls) {
        out.push_back({
            {"id", tool_call.id},
            {"type", "function"},
            {"function",
             {
                 {"name", tool_call.name},
                 {"arguments", tool_call.arguments},
             }},
        });
    }
    return out;
}

} // namespace tyloi::protocol

MfqSamplingParams default_sampling_params(const MfqRuntimeProfile& runtime_profile) {
    MfqSamplingParams defaults;
    defaults.max_tokens = 65536;
    const auto& profile = runtime_profile.chat;
    if (profile.max_tokens)
        defaults.max_tokens = *profile.max_tokens;
    if (profile.temperature)
        defaults.temperature = *profile.temperature;
    if (profile.top_k)
        defaults.top_k = *profile.top_k;
    if (profile.top_p)
        defaults.top_p = *profile.top_p;
    if (profile.presence_penalty) {
        defaults.presence_penalty = *profile.presence_penalty;
    }
    if (profile.frequency_penalty) {
        defaults.frequency_penalty = *profile.frequency_penalty;
    }
    if (profile.repetition_penalty) {
        defaults.repetition_penalty = *profile.repetition_penalty;
    }
    if (profile.enable_thinking) {
        defaults.enable_thinking = *profile.enable_thinking;
    }
    if (profile.enable_vision)
        defaults.enable_vision = *profile.enable_vision;
    if (profile.enable_mtp)
        defaults.enable_mtp = *profile.enable_mtp;
    if (profile.mtp_max_draft_tokens) {
        defaults.mtp_max_draft_tokens = *profile.mtp_max_draft_tokens;
    }
    return defaults;
}

namespace tyloi::protocol {

std::shared_ptr<engine::Output> submit_request(const engine::ScheduledEngine& engine, engine::EngineRequest request) {
    try {
        return engine.submit(std::move(request));
    } catch (const engine::AdmissionError& error) {
        if (error.reason == engine::AdmissionError::Reason::too_large)
            throw ApiError(413, "request_too_large", error.what());
        throw ApiError(429, "scheduler_busy", error.what());
    } catch (const tyloi::ResourceExhausted& error) {
        throw ApiError(503, "resource_exhausted", error.what());
    }
}

CompletionStream::CompletionStream(const engine::ScheduledEngine& engine, RequestWork work, std::string id)
    : include_usage(work.include_usage), sampling(work.sampling), cancel_([&engine, id] { engine.cancel(id); }),
      streaming_(work.stream), request_(submit_request(engine, engine::EngineRequest{std::move(id), std::move(work)})) {
}
CompletionStream::CompletionStream(std::shared_ptr<engine::Output> request, bool streaming,
                                   std::function<void()> cancel)
    : cancel_(std::move(cancel)), streaming_(streaming), request_(std::move(request)) {}
CompletionStream::~CompletionStream() {
    if (!terminal_)
        try {
            cancel();
        } catch (...) {
        }
}
void CompletionStream::cancel() {
    cancel_();
    result.client_connected = false;
}
void throw_request_failure(const engine::Failed& failure) {
    if (failure.code == "invalid_request")
        throw ApiError(400, "invalid_request_error", failure.message);
    if (failure.code == "unsupported_input")
        throw ApiError(501, "unsupported_parameter", failure.message);
    if (failure.code == "prefix_cache_miss")
        throw ApiError(409, "prefix_cache_miss", failure.message, "mfq_min_cached_tokens");
    if (failure.code == "resource_exhausted")
        throw ApiError(503, "resource_exhausted", failure.message);
    ApiError error(500, failure.code, failure.message);
    error.retryable = failure.retryable;
    throw error;
}

std::optional<std::vector<tyloi::engine::ChatMessageDiff>> CompletionStream::next() {
    if (terminal_)
        return {};
    std::vector<tyloi::engine::ChatMessageDiff> diffs;
    for (auto& event : request_->wait_for(std::chrono::milliseconds(100))) {
        std::visit(
            [&](auto& data) {
                using T = std::decay_t<decltype(data)>;
                if constexpr (std::is_same_v<T, tyloi::engine::OutputDelta>) {
                    if (!data.token_ids.empty()) {
                        if (!generated_tokens_) {
                            first_token_ = std::chrono::steady_clock::now();
                            first_step_tokens_ = data.token_ids.size();
                        }
                        generated_tokens_ += data.token_ids.size();
                    }
                    for (const auto& diff : data.diffs) {
                        if (streaming_)
                            continue;
                        result_bytes_ += diff.content_delta.size() + diff.reasoning_content_delta.size() +
                                         diff.tool_call_delta.id.size() + diff.tool_call_delta.name.size() +
                                         diff.tool_call_delta.arguments.size();
                        if (result_bytes_ > 16 * 1024 * 1024) {
                            cancel();
                            throw ApiError(413, "output_limit", "collected output exceeds 16 MiB; use streaming");
                        }
                        result.text += diff.content_delta;
                        result.reasoning_text += diff.reasoning_content_delta;
                        if (diff.tool_call_index != std::string::npos)
                            apply_tool_call_delta(result.tool_calls, diff);
                    }
                    diffs.insert(diffs.end(), std::make_move_iterator(data.diffs.begin()),
                                 std::make_move_iterator(data.diffs.end()));
                } else if constexpr (std::is_same_v<T, tyloi::engine::PrefillProgress>) {
                    const auto& timing = data.timing;
                    const double interval = timing.llm_ms - prefill_ms_;
                    if (interval > 0 && timing.prompt_tokens >= processed_tokens_)
                        prefill_tps_ = 1000.0 * (timing.prompt_tokens - processed_tokens_) / interval;
                    processed_tokens_ = timing.prompt_tokens;
                    prefill_ms_ = timing.llm_ms;
                } else if constexpr (std::is_same_v<T, tyloi::engine::Completed> ||
                                     std::is_same_v<T, tyloi::engine::Cancelled>) {
                    result.completion_tokens = static_cast<std::int32_t>(data.usage.completion_tokens);
                    prompt_tokens = data.usage.prompt_tokens;
                    result.cancelled = std::is_same_v<T, tyloi::engine::Cancelled>;
                    if constexpr (std::is_same_v<T, tyloi::engine::Completed>)
                        result.finish_reason = std::move(data.finish_reason);
                    else
                        result.finish_reason = "cancelled";
                    metrics = data.metrics;
                    terminal_ = true;
                } else if constexpr (std::is_same_v<T, tyloi::engine::Failed>) {
                    terminal_ = true;
                    throw_request_failure(data);
                }
            },
            event.data);
    }
    return diffs;
}

std::string CompletionStream::progress() const {
    const auto now = std::chrono::steady_clock::now();
    const double elapsed = std::chrono::duration<double>(now - started_).count();
    const double decode = generated_tokens_ ? std::chrono::duration<double>(now - first_token_).count() : 0;
    return json{{"phase", generated_tokens_ ? "generating" : "prefilling"},
                {"processed_tokens", processed_tokens_},
                {"generated_tokens", generated_tokens_},
                {"prefill_tps", prefill_tps_},
                {"elapsed_seconds", elapsed},
                {"decode_tps", decode > 0 ? (generated_tokens_ - first_step_tokens_) / decode : 0},
                {"updated_at", unix_time_seconds()}}
        .dump();
}

static json usage_value(size_t prompt_tokens, int32_t completion_tokens, size_t cached_tokens) {
    return {
        {"prompt_tokens", prompt_tokens},
        {"completion_tokens", completion_tokens},
        {"total_tokens", prompt_tokens + static_cast<size_t>(completion_tokens)},
        {"prompt_tokens_details", {{"cached_tokens", std::min(cached_tokens, prompt_tokens)}}},
    };
}

std::string usage_json(size_t prompt_tokens, int32_t completion_tokens, size_t cached_tokens) {
    return usage_value(prompt_tokens, completion_tokens, cached_tokens).dump();
}

uint64_t parse_seed(std::string_view body) { return read_seed(json::parse(body)); }

std::string runtime_generate_body(std::string_view params, const std::string& model_type) {
    return generation_body(json::parse(params), model_type).dump();
}

RequestInput parse_input(std::string_view body, bool chat, const MfqSamplingParams& defaults) {
    return decode_input(json::parse(body), chat, defaults);
}

ApiError request_error(std::exception_ptr failure) {
    try {
        if (failure)
            std::rethrow_exception(failure);
    } catch (const ApiError& error) {
        return error;
    } catch (const engine::InferenceInputError& error) {
        using Code = engine::InferenceInputErrorCode;
        switch (error.code) {
        case Code::Unsupported:
            return {501, "unsupported_parameter", error.what(), error.field};
        case Code::ContextLength:
            return {400, "context_length_exceeded", error.what(), error.field};
        case Code::PrefixCacheMiss:
            return {409, "prefix_cache_miss", error.what(), error.field};
        case Code::Invalid:
            return {400, "invalid_request_error", error.what(), error.field};
        }
    } catch (const ResourceExhausted& error) {
        return {413, "resident_budget_exhausted", error.what()};
    } catch (const nlohmann::json::exception& error) {
        return {400, "invalid_request_error", error.what()};
    } catch (const std::invalid_argument& error) {
        return {400, "invalid_request_error", error.what()};
    } catch (const std::exception& error) {
        return {500, "server_error", error.what()};
    } catch (...) {
    }
    return {500, "server_error", "Unhandled runtime exception"};
}

std::string error_json(const ApiError& error) {
    return json{{"code", error.type},          {"message", error.what()},
                {"status_code", error.status}, {"retryable", error.retryable},
                {"type", error.type},          {"param", error.param.empty() ? json(nullptr) : json(error.param)}}
        .dump(-1, ' ', false, json::error_handler_t::replace);
}

std::string decide(Runtime& runtime, std::string_view params, const std::string& id,
                   const std::function<bool()>& cancelled) {
    const auto info = runtime.decisions.info();
    if (!info.decisions)
        throw ApiError(501, "decisions_unavailable", "decision reads are unavailable for this model");
    engine::EngineRequest work;
    auto decision = parse_runtime_decision(work, params, runtime.decision_inputs, info.model_type == "lfm3_d1");
    if (!decision.model.empty() && decision.model != runtime.config.model_name)
        throw ApiError(404, "model_not_found", "the requested decision model is not served", "model");
    work.id = id;
    work.decision = std::move(decision.input);
    if (cancelled && cancelled())
        throw ApiError(499, "cancelled", "Cancelled before submission");
    auto output = submit_request(runtime.decisions, std::move(work));
    auto reads = collect_decisions(*output, cancelled, [&] { runtime.decisions.cancel(id); });
    return decision_result_json(decision, reads, runtime.config.model_name);
}

static RequestInput generation_input(const Runtime& runtime, std::string_view params,
                                     const std::function<bool()>& cancelled) {
    const auto body = generation_body(json::parse(params), runtime.config.model_type);
    auto input = decode_input(body, true, runtime.sampling_defaults);
    if (body.contains("mfq_multimodal"))
        input.media = parse_media(body.at("mfq_multimodal").dump(), input.sampling.enable_vision, runtime.capabilities);
    if (cancelled && cancelled())
        throw ApiError(499, "cancelled", "Cancelled before submission");
    return input;
}

Generation::Generation(Runtime& runtime, std::string_view params, const std::string& id,
                       const std::function<bool()>& cancelled)
    : Generation(runtime, generation_input(runtime, params, cancelled), id) {
    if (cancelled && cancelled())
        cancel();
}

Generation::Generation(Runtime& runtime, RequestInput input, const std::string& id)
    : id_(request_id("run-")), model_(runtime.config.model_name), created_(unix_time_seconds()),
      active_(runtime.metrics), completion_(runtime.engine, std::move(input), id.empty() ? id_ : id) {}

void Generation::cancel() { completion_.cancel(); }

bool Generation::run(const std::function<bool(std::string)>& emit, const std::function<bool()>& disconnected) {
    auto next_progress = std::chrono::steady_clock::time_point{};
    bool connected = true;
    while (auto diffs = completion_.next()) {
        // Drain through the terminal event even after a failed write. It owns the cleanup acknowledgement.
        if (!connected)
            continue;
        if (disconnected && disconnected()) {
            connected = false;
            cancel();
            continue;
        }
        const auto now = std::chrono::steady_clock::now();
        if (now >= next_progress) {
            active_.progress(id_, completion_.progress());
            next_progress = now + std::chrono::milliseconds(250);
        }
        if (!streaming())
            continue;
        for (const auto& diff : *diffs) {
            auto delta = chat_diff_json(diff);
            if (delta.empty())
                continue;
            auto event = runtime_generation_event("delta", id_, created_, model_);
            event["delta"] = std::move(delta);
            if (!emit(event.dump())) {
                connected = false;
                cancel();
                break;
            }
        }
    }
    const auto& result = completion_.result;
    const auto& metrics = completion_.metrics;
    const auto& sampling = completion_.sampling;
    const auto tokens = completion_.prompt_tokens;
    const auto values = request_metric_values(result, metrics);
    log_request_metrics(id_, true, streaming(), tokens, sampling, result, values);
    active_.complete(id_, true, streaming(), tokens, result, values);
    if (!connected)
        return false;
    auto performance = json::parse(request_metrics_json(values, sampling, metrics));
    if (!streaming())
        return emit(runtime_generation_result(id_, created_, model_, result,
                                              usage_value(tokens, result.completion_tokens, metrics.cached_tokens),
                                              std::move(performance))
                        .dump());
    auto complete = runtime_generation_event("complete", id_, created_, model_);
    complete["finish_reason"] = result.finish_reason;
    complete["metrics"] = std::move(performance);
    if (!emit(complete.dump()))
        return false;
    if (completion_.include_usage) {
        auto usage = runtime_generation_event("usage", id_, created_, model_);
        usage["usage"] = usage_value(tokens, result.completion_tokens, metrics.cached_tokens);
        return emit(usage.dump());
    }
    return true;
}

} // namespace tyloi::protocol
