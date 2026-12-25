#include "engine/requests/dsml.h"

#include <algorithm>
#include <cctype>
#include <charconv>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <map>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::engine {
namespace {

using json = nlohmann::ordered_json;

// ============================================================
// Special tokens (verbatim from the released DeepSeek encodings)
// ============================================================

constexpr const char* BOS_TOKEN = "<｜begin▁of▁sentence｜>";
constexpr const char* EOS_TOKEN = "<｜end▁of▁sentence｜>";
constexpr const char* THINKING_START = "<think>";
constexpr const char* THINKING_END = "</think>";
constexpr const char* DSML_TOKEN = "｜DSML｜";
constexpr const char* USER_SP = "<｜User｜>";
constexpr const char* ASSISTANT_SP = "<｜Assistant｜>";
constexpr const char* SYSTEM_SP = "<｜System｜>";
constexpr const char* LATEST_REMINDER_SP = "<｜latest_reminder｜>";
constexpr const char* IMAGE_SP = "<｜deepseek_image｜>";

constexpr const char* REASONING_EFFORT_MAX =
    "Reasoning Effort: Absolute maximum with no shortcuts permitted.\n"
    "You MUST be very thorough in your thinking and comprehensively "
    "decompose the problem to resolve the root cause, rigorously "
    "stress-testing your logic against all potential paths, edge cases, "
    "and adversarial scenarios.\n"
    "Explicitly write out your entire deliberation process, documenting "
    "every intermediate step, considered alternative, and rejected "
    "hypothesis to ensure absolutely no assumption is left unchecked.\n\n";

constexpr const char* REQUIRED_TOOL_INSTRUCTION =
    "You MUST call at least one available tool before giving your response.";
constexpr const char* SERIAL_TOOL_INSTRUCTION = "You MUST produce at most one tool call.";

// ============================================================
// Python-compatible JSON serialization (json.dumps ensure_ascii=False)
// ============================================================

void dump_escaped(std::string& out, const std::string& text) {
    out += '"';
    for (const char raw : text) {
        const auto c = static_cast<unsigned char>(raw);
        switch (c) {
        case '"':
            out += "\\\"";
            break;
        case '\\':
            out += "\\\\";
            break;
        case '\b':
            out += "\\b";
            break;
        case '\f':
            out += "\\f";
            break;
        case '\n':
            out += "\\n";
            break;
        case '\r':
            out += "\\r";
            break;
        case '\t':
            out += "\\t";
            break;
        default:
            if (c < 0x20) {
                char buf[8];
                std::snprintf(buf, sizeof buf, "\\u%04x", c);
                out += buf;
            } else {
                out += raw;
            }
        }
    }
    out += '"';
}

// Python repr() for floats: shortest round-trip digits, positional while the
// decimal point sits in [-4, 16], otherwise scientific with a 2-digit exponent.
std::string py_float(double value) {
    if (std::isnan(value))
        return "NaN";
    if (std::isinf(value))
        return value > 0 ? "Infinity" : "-Infinity";
    char buffer[40];
    const auto [end, error] = std::to_chars(buffer, buffer + sizeof buffer, value);
    if (error != std::errc())
        throw std::runtime_error("float format failed");
    std::string s(buffer, end);
    const auto exp_pos = s.find('e');
    if (exp_pos == std::string::npos) {
        if (s.find('.') == std::string::npos)
            s += ".0";
        return s;
    }
    const int exponent = std::atoi(s.c_str() + exp_pos + 1);
    if (exponent < -4 || exponent > 15)
        return s;
    std::string digits;
    for (std::size_t i = 0; i < exp_pos; ++i)
        if (s[i] != '.' && s[i] != '-')
            digits += s[i];
    std::string out;
    if (exponent >= 0) {
        const auto int_len = static_cast<std::size_t>(exponent) + 1;
        if (digits.size() > int_len)
            out = digits.substr(0, int_len) + "." + digits.substr(int_len);
        else
            out = digits + std::string(int_len - digits.size(), '0') + ".0";
    } else {
        out = "0." + std::string(-exponent - 1, '0') + digits;
    }
    return out;
}

void py_dump(const json& value, std::string& out) {
    switch (value.type()) {
    case json::value_t::null:
        out += "null";
        break;
    case json::value_t::boolean:
        out += value.get<bool>() ? "true" : "false";
        break;
    case json::value_t::number_integer:
        out += std::to_string(value.get<std::int64_t>());
        break;
    case json::value_t::number_unsigned:
        out += std::to_string(value.get<std::uint64_t>());
        break;
    case json::value_t::number_float:
        out += py_float(value.get<double>());
        break;
    case json::value_t::string:
        dump_escaped(out, value.get_ref<const std::string&>());
        break;
    case json::value_t::array: {
        out += '[';
        for (std::size_t i = 0; i < value.size(); ++i) {
            if (i)
                out += ", ";
            py_dump(value[i], out);
        }
        out += ']';
        break;
    }
    case json::value_t::object: {
        out += '{';
        bool first = true;
        for (const auto& [key, item] : value.items()) {
            if (!first)
                out += ", ";
            first = false;
            dump_escaped(out, key);
            out += ": ";
            py_dump(item, out);
        }
        out += '}';
        break;
    }
    default:
        throw std::runtime_error("cannot serialize binary JSON value");
    }
}

std::string py_dumps(const json& value) {
    std::string out;
    py_dump(value, out);
    return out;
}

// Python str() of a parsed JSON value.  shortcut: containers stringify as
// JSON instead of Python repr; TS never sends non-scalar text-block values.
std::string py_str(const json& value) {
    if (value.is_string())
        return value.get<std::string>();
    if (value.is_null())
        return "None";
    if (value.is_boolean())
        return value.get<bool>() ? "True" : "False";
    if (value.is_number_integer())
        return std::to_string(value.get<std::int64_t>());
    if (value.is_number_unsigned())
        return std::to_string(value.get<std::uint64_t>());
    if (value.is_number_float())
        return py_float(value.get<double>());
    return py_dumps(value);
}

bool py_truthy(const json& value) {
    switch (value.type()) {
    case json::value_t::null:
        return false;
    case json::value_t::boolean:
        return value.get<bool>();
    case json::value_t::number_integer:
        return value.get<std::int64_t>() != 0;
    case json::value_t::number_unsigned:
        return value.get<std::uint64_t>() != 0;
    case json::value_t::number_float:
        return value.get<double>() != 0.0;
    case json::value_t::string:
        return !value.get_ref<const std::string&>().empty();
    default:
        return value.size() > 0;
    }
}

std::string py_truthy_str(const json& value) { return py_truthy(value) ? py_str(value) : std::string(); }

std::string join(const std::vector<std::string>& pieces, const std::string& separator) {
    std::string out;
    for (std::size_t i = 0; i < pieces.size(); ++i) {
        if (i)
            out += separator;
        out += pieces[i];
    }
    return out;
}

std::string join_nonempty(const std::vector<std::string>& pieces, const std::string& separator) {
    std::vector<std::string> kept;
    for (const auto& piece : pieces)
        if (!piece.empty())
            kept.push_back(piece);
    return join(kept, separator);
}

// ============================================================
// Message helpers
// ============================================================

std::string role_of(const json& message) {
    if (message.is_object() && message.contains("role") && message["role"].is_string())
        return message["role"].get<std::string>();
    return "";
}

const json& field(const json& object, const char* key) {
    static const json null_value;
    if (object.is_object()) {
        const auto it = object.find(key);
        if (it != object.end())
            return *it;
    }
    return null_value;
}

std::string block_type(const json& block) {
    return field(block, "type").is_string() ? field(block, "type").get<std::string>() : std::string();
}

// block.get("text", block.get("content", "")) with the same key precedence.
const json& text_or_content(const json& block) {
    if (block.contains("text"))
        return field(block, "text");
    if (block.contains("content"))
        return field(block, "content");
    static const json empty;
    return empty;
}

// V4 _text_content: non-list content passes through untouched (Any).
json v4_text_content(const json& content) {
    if (!content.is_array())
        return content;
    std::vector<std::string> pieces;
    for (const auto& block : content) {
        if (!block.is_object()) {
            pieces.push_back(py_str(block));
            continue;
        }
        const auto type = block_type(block);
        if (type == "text" || type == "input_text") {
            pieces.push_back(py_str(text_or_content(block)));
        } else if (type == "image" || type == "image_url" || type == "input_image") {
            // Media is decoded before this renderer in production; the
            // placeholder keeps direct renders deterministic.
            pieces.push_back(IMAGE_SP);
        } else {
            pieces.push_back(py_str(field(block, "content")));
        }
    }
    return join_nonempty(pieces, "\n\n");
}

// V4.1 _text_content: always a string; null becomes "".
std::string v41_text_content(const json& content) {
    if (!content.is_array()) {
        if (content.is_null())
            return "";
        return py_str(content);
    }
    std::vector<std::string> pieces;
    for (const auto& block : content) {
        if (!block.is_object()) {
            pieces.push_back(py_str(block));
            continue;
        }
        const auto type = block_type(block);
        if (type == "text" || type == "input_text") {
            pieces.push_back(py_str(text_or_content(block)));
        } else if (type == "image" || type == "image_url" || type == "input_image") {
            pieces.push_back(IMAGE_SP);
        } else {
            pieces.push_back(py_str(field(block, "content")));
        }
    }
    return join_nonempty(pieces, "\n\n");
}

// ============================================================
// Tool / response-format selection (shared by V4 and V4.1)
// ============================================================

// Mirrors ToolDefinition.model_dump(mode="json", by_alias=True): fixed key
// order with pydantic defaults filled in.
json dump_tool(const json& tool) {
    const auto& function = field(tool, "function");
    if (!field(function, "name").is_string())
        throw std::invalid_argument("tool requires a function name");
    json dumped = json::object();
    dumped["name"] = function.at("name");
    dumped["description"] = function.contains("description") ? field(function, "description") : json(nullptr);
    if (function.contains("parameters")) {
        dumped["parameters"] = field(function, "parameters");
    } else {
        dumped["parameters"] = json::object();
        dumped["parameters"]["type"] = "object";
    }
    dumped["strict"] = function.contains("strict") ? field(function, "strict") : json(false);
    json wrapper = json::object();
    wrapper["type"] = "function";
    wrapper["function"] = std::move(dumped);
    return wrapper;
}

struct SelectedTools {
    std::vector<json> tools;
    std::vector<std::string> instructions;
};

SelectedTools select_tools(const json& options, const std::string& label) {
    SelectedTools selected;
    const auto& parallel = field(options, "parallelToolCalls");
    if (!parallel.is_null() && !parallel.is_boolean())
        throw std::invalid_argument("parallelToolCalls must be a boolean");
    if (!field(options, "tools").is_null() && !options["tools"].is_array())
        throw std::invalid_argument("tools must be an array");
    if (options.contains("tools") && options["tools"].is_array())
        for (const auto& tool : options["tools"])
            selected.tools.push_back(dump_tool(tool));

    enum class Kind { Auto, Required, Named } kind = Kind::Auto;
    std::string named;
    if (options.contains("toolChoice")) {
        const auto& choice = options["toolChoice"];
        if (choice.is_string()) {
            const auto value = choice.get<std::string>();
            if (value == "auto")
                kind = Kind::Auto;
            else if (value == "none")
                return {};
            else if (value == "required")
                kind = Kind::Required;
            else
                throw std::invalid_argument("unsupported " + label + " tool choice '" + value + "'");
        } else if (choice.is_object()) {
            kind = Kind::Named;
            const auto& name = field(field(choice, "function"), "name");
            if (!name.is_string()) throw std::invalid_argument("tool choice requires a function name");
            named = name.get<std::string>();
        } else {
            throw std::invalid_argument("unsupported " + label + " tool choice");
        }
    }

    if (kind == Kind::Named) {
        std::vector<json> filtered;
        for (const auto& tool : selected.tools)
            if (field(tool, "function")["name"] == named)
                filtered.push_back(tool);
        if (filtered.empty())
            throw std::invalid_argument("unknown " + label + " tool '" + named + "'");
        selected.tools = std::move(filtered);
        selected.instructions.push_back("You MUST call the function \"" + named +
                                        "\" before giving your response.");
    } else if (kind == Kind::Required) {
        if (selected.tools.empty())
            throw std::invalid_argument("tool_choice='required' requires at least one tool");
        selected.instructions.push_back(REQUIRED_TOOL_INSTRUCTION);
    }
    if (!selected.tools.empty() && parallel.is_boolean() && !parallel.get<bool>())
        selected.instructions.emplace_back("Call at most one tool in this response.");
    return selected;
}

bool response_schema(const json& options, json& schema) {
    if (!options.contains("responseFormat"))
        return false;
    const auto& format = options["responseFormat"];
    if (format.is_null())
        return false;
    const auto type =
        field(format, "type").is_string() ? field(format, "type").get<std::string>() : std::string();
    if (type == "text")
        return false;
    if (type == "json_object") {
        schema = json::object();
        schema["type"] = "object";
        return true;
    }
    if (type == "json_schema") {
        schema = field(field(format, "json_schema"), "schema");
        if (!schema.is_object()) throw std::invalid_argument("json_schema requires a schema object");
        return true;
    }
    throw std::invalid_argument("unsupported response format: " + type);
}

bool thinking_enabled(const json& options) {
    const json& template_options = field(options, "template");
    if (template_options.contains("enable_thinking"))
        return py_truthy(field(template_options, "enable_thinking"));
    return true;
}

std::optional<std::string> reasoning_effort_field(const json& options) {
    const json& effort = field(field(options, "template"), "reasoning_effort");
    if (effort.is_null())
        return std::nullopt;
    if (!effort.is_string())
        throw std::invalid_argument("reasoning_effort must be a string");
    return effort.get<std::string>();
}

// ============================================================
// DeepSeek-V4 encoding (deepseek_v4_encoding.py)
// ============================================================

int find_last_user_index(const std::vector<json>& messages) {
    for (auto it = messages.rbegin(); it != messages.rend(); ++it) {
        const auto role = role_of(*it);
        if (role == "user" || role == "developer")
            return static_cast<int>(it.base() - messages.begin() - 1);
    }
    return -1;
}

// TOOLS_TEMPLATE from deepseek_v4_encoding.py.
std::string render_tools_v4(const std::vector<json>& functions) {
    std::vector<std::string> schemas;
    for (const auto& function : functions)
        schemas.push_back(py_dumps(function));
    return "## Tools\n\n"
           "You have access to a set of tools to help answer the user's "
           "question. You can invoke tools by writing a \"<｜DSML｜tool_calls>\" "
           "block like the following:\n\n"
           "<｜DSML｜tool_calls>\n"
           "<｜DSML｜invoke name=\"$TOOL_NAME\">\n"
           "<｜DSML｜parameter name=\"$PARAMETER_NAME\" "
           "string=\"true|false\">$PARAMETER_VALUE</｜DSML｜parameter>\n"
           "...\n"
           "</｜DSML｜invoke>\n"
           "<｜DSML｜invoke name=\"$TOOL_NAME2\">\n"
           "...\n"
           "</｜DSML｜invoke>\n"
           "</｜DSML｜tool_calls>\n\n"
           "String parameters should be specified as is and set "
           "`string=\"true\"`. For all other types (numbers, booleans, "
           "arrays, objects), pass the value in JSON format and set "
           "`string=\"false\"`.\n\n"
           "If thinking_mode is enabled (triggered by <think>), you MUST "
           "output your complete reasoning inside <think>...</think> BEFORE "
           "any tool calls or final response.\n\n"
           "Otherwise, output directly after </think> with tool calls or "
           "final response.\n\n"
           "### Available Tool Schemas\n\n" +
           join(schemas, "\n") +
           "\n\nYou MUST strictly follow the above defined tool name and "
           "parameter schemas to invoke tool calls.\n";
}

// encode_arguments_to_dsml: tool-call arguments JSON string to DSML params.
std::string encode_arguments_dsml(const json& raw_arguments) {
    json arguments;
    if (!raw_arguments.is_string()) {
        // json.loads TypeError path: wrap the raw value.
        arguments = json::object();
        arguments["arguments"] = raw_arguments;
    } else {
        try {
            arguments = json::parse(raw_arguments.get<std::string>());
        } catch (const json::exception&) {
            arguments = json::object();
            arguments["arguments"] = raw_arguments;
        }
    }
    if (!arguments.is_object())
        throw std::invalid_argument("tool call arguments must decode to an object");
    std::vector<std::string> params;
    for (const auto& [key, value] : arguments.items()) {
        const bool is_string = value.is_string();
        params.push_back("<｜DSML｜parameter name=\"" + key + "\" string=\"" +
                         (is_string ? "true" : "false") + "\">" +
                         (is_string ? value.get<std::string>() : py_dumps(value)) + "</｜DSML｜parameter>");
    }
    return join(params, "\n");
}

// merge_tool_messages: fold OpenAI tool-role messages into user content_blocks.
std::vector<json> merge_tool_messages(const std::vector<json>& messages) {
    std::vector<json> merged;
    for (json message : messages) {
        const auto role = role_of(message);
        if (role == "tool") {
            json block = json::object();
            block["type"] = "tool_result";
            block["tool_use_id"] = field(message, "tool_call_id");
            block["content"] = field(message, "content");
            if (!merged.empty() && role_of(merged.back()) == "user" &&
                merged.back().contains("content_blocks")) {
                merged.back()["content_blocks"].push_back(std::move(block));
            } else {
                json user = json::object();
                user["role"] = "user";
                user["content_blocks"] = json::array({std::move(block)});
                merged.push_back(std::move(user));
            }
        } else if (role == "user") {
            json text_block = json::object();
            text_block["type"] = "text";
            text_block["text"] = field(message, "content");
            const bool mergeable = !merged.empty() && role_of(merged.back()) == "user" &&
                                   merged.back().contains("content_blocks") &&
                                   field(merged.back(), "task").is_null();
            if (mergeable) {
                merged.back()["content_blocks"].push_back(std::move(text_block));
            } else {
                json user = json::object();
                user["role"] = "user";
                user["content"] = field(message, "content");
                user["content_blocks"] = json::array({std::move(text_block)});
                for (const char* key : {"task", "wo_eos", "mask"})
                    if (message.contains(key))
                        user[key] = message[key];
                merged.push_back(std::move(user));
            }
        } else {
            merged.push_back(std::move(message));
        }
    }
    return merged;
}

// sort_tool_results_by_call_order with empty context.
void sort_tool_results(std::vector<json>& messages) {
    std::map<std::string, int> call_order;
    for (auto& message : messages) {
        const auto role = role_of(message);
        if (role == "assistant" && message.contains("tool_calls") &&
            py_truthy(field(message, "tool_calls"))) {
            call_order.clear();
            const auto& calls = message["tool_calls"];
            for (std::size_t i = 0; i < calls.size(); ++i) {
                std::string id;
                if (py_truthy(field(calls[i], "id")))
                    id = py_str(field(calls[i], "id"));
                else if (py_truthy(field(field(calls[i], "function"), "id")))
                    id = py_str(field(field(calls[i], "function"), "id"));
                if (!id.empty())
                    call_order[id] = static_cast<int>(i);
            }
        } else if (role == "user" && message.contains("content_blocks") &&
                   py_truthy(field(message, "content_blocks"))) {
            std::vector<json> tool_blocks;
            for (const auto& block : message["content_blocks"])
                if (block_type(block) == "tool_result")
                    tool_blocks.push_back(block);
            if (tool_blocks.size() > 1 && !call_order.empty()) {
                std::stable_sort(tool_blocks.begin(), tool_blocks.end(),
                                 [&call_order](const json& a, const json& b) {
                                     auto rank = [&call_order](const json& block) {
                                         const auto id = field(block, "tool_use_id");
                                         if (!id.is_string())
                                             return 0;
                                         const auto it = call_order.find(id.get<std::string>());
                                         return it == call_order.end() ? 0 : it->second;
                                     };
                                     return rank(a) < rank(b);
                                 });
                std::size_t next = 0;
                for (auto& block : message["content_blocks"])
                    if (block_type(block) == "tool_result")
                        block = tool_blocks[next++];
            }
        }
    }
}

// _drop_thinking_messages.
std::vector<json> drop_thinking_messages(const std::vector<json>& messages) {
    const int last_user = find_last_user_index(messages);
    std::vector<json> result;
    for (std::size_t i = 0; i < messages.size(); ++i) {
        const auto& message = messages[i];
        const auto role = role_of(message);
        const bool keep_role = role == "user" || role == "system" || role == "tool" ||
                               role == "latest_reminder" || role == "direct_search_results";
        if (keep_role || static_cast<int>(i) >= last_user) {
            result.push_back(message);
        } else if (role == "assistant") {
            json copy = message;
            copy.erase("reasoning_content");
            result.push_back(std::move(copy));
        }
        // developer and other roles before the last user are dropped.
    }
    return result;
}

std::string render_message_v4(std::size_t index, const std::vector<json>& messages, bool thinking_mode,
                              bool drop_thinking, const std::optional<std::string>& effort) {
    const json& message = messages[index];
    const int last_user = find_last_user_index(messages);
    std::string prompt;
    const auto role = role_of(message);

    std::vector<json> tool_functions;
    if (message.contains("tools") && py_truthy(field(message, "tools")))
        for (const auto& tool : message["tools"]) {
            const auto& function = field(tool, "function");
            if (!field(function, "name").is_string()) throw std::invalid_argument("tool requires a function name");
            tool_functions.push_back(function);
        }
    std::vector<const json*> tool_calls;
    if (message.contains("tool_calls") && py_truthy(field(message, "tool_calls")))
        for (const auto& call : message["tool_calls"]) {
            const auto& function = field(call, "function");
            if (!field(function, "name").is_string() || !function.contains("arguments"))
                throw std::invalid_argument("DeepSeek-V4 assistant tool call is malformed");
            tool_calls.push_back(&call);
        }

    if (index == 0 && thinking_mode && effort.value_or("") == "max")
        prompt += REASONING_EFFORT_MAX;

    if (role == "system") {
        prompt += py_truthy_str(field(message, "content"));
        if (!tool_functions.empty())
            prompt += "\n\n" + render_tools_v4(tool_functions);
        if (py_truthy(field(message, "response_format")))
            prompt += "\n\n## Response Format:\n\nYou MUST strictly adhere to "
                      "the following schema to reply:\n" +
                      py_dumps(field(message, "response_format"));
    } else if (role == "developer") {
        const json& content = field(message, "content");
        if (!py_truthy(content))
            throw std::invalid_argument("Invalid message for role `developer`");
        std::string text = std::string(USER_SP) + py_str(content);
        if (!tool_functions.empty())
            text += "\n\n" + render_tools_v4(tool_functions);
        if (py_truthy(field(message, "response_format")))
            text += "\n\n## Response Format:\n\nYou MUST strictly adhere to "
                    "the following schema to reply:\n" +
                    py_dumps(field(message, "response_format"));
        prompt += text;
    } else if (role == "user") {
        prompt += USER_SP;
        if (message.contains("content_blocks") && py_truthy(field(message, "content_blocks"))) {
            std::vector<std::string> parts;
            for (const auto& block : message["content_blocks"]) {
                const auto type = block_type(block);
                if (type == "text") {
                    parts.push_back(py_str(field(block, "text")));
                } else if (type == "tool_result") {
                    json content = field(block, "content");
                    if (content.is_array()) {
                        std::vector<std::string> text_parts;
                        for (const auto& item : content) {
                            if (block_type(item) == "text")
                                text_parts.push_back(py_str(field(item, "text")));
                            else
                                text_parts.push_back("[Unsupported " + block_type(item) + "]");
                        }
                        content = join(text_parts, "\n\n");
                    }
                    parts.push_back("<tool_result>" + py_str(content) + "</tool_result>");
                } else {
                    parts.push_back("[Unsupported " + type + "]");
                }
            }
            prompt += join(parts, "\n\n");
        } else {
            prompt += py_truthy_str(field(message, "content"));
        }
    } else if (role == "latest_reminder") {
        prompt += LATEST_REMINDER_SP + py_str(field(message, "content"));
    } else if (role == "assistant") {
        std::string thinking_part;
        std::string tool_call_text;
        if (!tool_calls.empty()) {
            std::vector<std::string> calls;
            for (const auto* call : tool_calls) {
                const json& function = (*call)["function"];
                calls.push_back("<｜DSML｜invoke name=\"" + py_str(function.at("name")) + "\">\n" +
                                encode_arguments_dsml(function.at("arguments")) + "\n</｜DSML｜invoke>");
            }
            tool_call_text = "\n\n<｜DSML｜tool_calls>\n" + join(calls, "\n") + "\n</｜DSML｜tool_calls>";
        }
        const bool prev_has_task = index > 0 && !field(messages[index - 1], "task").is_null();
        if (thinking_mode && !prev_has_task && (!drop_thinking || static_cast<int>(index) > last_user)) {
            thinking_part = py_truthy_str(field(message, "reasoning_content")) + THINKING_END;
        }
        const bool wo_eos = py_truthy(field(message, "wo_eos"));
        prompt += thinking_part + py_truthy_str(field(message, "content")) + tool_call_text +
                  (wo_eos ? "" : EOS_TOKEN);
    } else {
        throw std::invalid_argument("Unknown role: " + role);
    }

    const bool has_next = index + 1 < messages.size();
    if (has_next) {
        const auto next_role = role_of(messages[index + 1]);
        if (next_role != "assistant" && next_role != "latest_reminder")
            return prompt;
    }

    if (!field(message, "task").is_null()) {
        static const std::map<std::string, std::string> task_tokens = {
            {"action", "<｜action｜>"}, {"query", "<｜query｜>"}, {"authority", "<｜authority｜>"},
            {"domain", "<｜domain｜>"}, {"title", "<｜title｜>"}, {"read_url", "<｜read_url｜>"},
        };
        const auto task = py_str(field(message, "task"));
        const auto token = task_tokens.find(task);
        if (token == task_tokens.end())
            throw std::invalid_argument("Invalid task: '" + task + "'");
        if (task != "action") {
            prompt += token->second;
        } else {
            prompt += ASSISTANT_SP;
            prompt += thinking_mode ? THINKING_START : THINKING_END;
            prompt += token->second;
        }
    } else if (role == "user" || role == "developer") {
        prompt += ASSISTANT_SP;
        if (!drop_thinking && thinking_mode) {
            prompt += THINKING_START;
        } else if (drop_thinking && thinking_mode && static_cast<int>(index) >= last_user) {
            prompt += THINKING_START;
        } else {
            prompt += THINKING_END;
        }
    }
    return prompt;
}

std::string render_deepseek_v4(std::vector<json> messages, const json& options) {
    for (auto& message : messages)
        if (message.contains("content"))
            message["content"] = v4_text_content(message["content"]);

    auto [prompt_tools, instructions] = select_tools(options, "DeepSeek-V4");
    json schema;
    const bool has_schema = response_schema(options, schema);
    if (!prompt_tools.empty() || !instructions.empty() || has_schema) {
        if (messages.empty() || role_of(messages[0]) != "system")
            messages.insert(messages.begin(), json({{"role", "system"}, {"content", ""}}));
        json& system = messages[0];
        if (!instructions.empty()) {
            const std::string content = py_truthy_str(field(system, "content"));
            const std::string suffix = join(instructions, "\n");
            system["content"] = content.empty() ? suffix : content + "\n\n" + suffix;
        }
        if (!prompt_tools.empty())
            system["tools"] = prompt_tools;
        if (has_schema)
            system["response_format"] = schema;
    }

    std::optional<std::string> effort;
    if (const auto raw = reasoning_effort_field(options)) {
        if (*raw == "low" || *raw == "medium") {
            effort = std::nullopt;
        } else if (*raw == "xhigh" || *raw == "maximum") {
            effort = "max";
        } else if (*raw == "high" || *raw == "max") {
            effort = raw;
        } else {
            throw std::invalid_argument("DeepSeek-V4 reasoning_effort must be low, high, or max");
        }
    }

    const bool thinking_mode = thinking_enabled(options);
    std::string prompt = BOS_TOKEN;
    auto encoded = merge_tool_messages(messages);
    sort_tool_results(encoded);

    bool drop_thinking = true;
    for (const auto& message : encoded)
        if (message.contains("tools") && py_truthy(field(message, "tools"))) {
            drop_thinking = false;
            break;
        }
    if (thinking_mode && drop_thinking)
        encoded = drop_thinking_messages(encoded);

    for (std::size_t i = 0; i < encoded.size(); ++i)
        prompt += render_message_v4(i, encoded, thinking_mode, drop_thinking, effort);
    return prompt;
}

// ============================================================
// DeepSeek-V4.1 protocol (deepseek_v41_prompt.py)
// ============================================================

// _render_tools: note the released V4.1 template uses "｜DSML｜ calls" with a
// space, unlike V4's "｜DSML｜tool_calls".
std::string render_tools_v41(const std::vector<json>& tools) {
    std::vector<std::string> schemas;
    for (const auto& tool : tools)
        schemas.push_back(py_dumps(field(tool, "function")));
    return "## Tools\n\n"
           "You have access to a set of tools to help answer the user's "
           "question. You can invoke tools by writing a \"<｜DSML｜ calls>\" "
           "block like the following:\n\n"
           "<｜DSML｜ calls>\n"
           "<｜DSML｜ invoke name=\"$TOOL_NAME\">\n"
           "<｜DSML｜ parameter name=\"$PARAMETER_NAME\" "
           "string=\"true|false\">$PARAMETER_VALUE</｜DSML｜ parameter>\n"
           "...\n"
           "</｜DSML｜ invoke>\n"
           "<｜DSML｜ invoke name=\"$TOOL_NAME2\">\n"
           "...\n"
           "</｜DSML｜ invoke>\n"
           "</｜DSML｜ calls>\n\n"
           "String parameters should be specified as is and set "
           "`string=\"true\"`. For all other types (numbers, booleans, "
           "arrays, objects), pass the value in JSON format and set "
           "`string=\"false\"`.\n\n"
           "If thinking_mode is enabled (triggered by <think>), you MUST "
           "output your complete reasoning inside <think>...</think> BEFORE "
           "any tool calls or final response.\n\n"
           "Otherwise, output directly after </think> with tool calls or "
           "final response.\n\n"
           "### Available Tool Schemas\n\n" +
           join(schemas, "\n") +
           "\n\nYou MUST strictly follow the above defined tool name and "
           "parameter schemas to invoke tool calls.\n";
}

std::string render_arguments_v41(const json& raw_arguments) {
    json arguments = raw_arguments;
    for (int round = 0; round < 2; ++round) {
        if (!arguments.is_string())
            break;
        try {
            arguments = json::parse(arguments.get<std::string>());
        } catch (const json::exception&) {
            break;
        }
    }
    if (!arguments.is_object()) {
        arguments = json::object();
        arguments["arguments"] = raw_arguments;
    }
    std::vector<std::string> values;
    for (const auto& [name, value] : arguments.items()) {
        const bool is_string = value.is_string();
        values.push_back("<｜DSML｜ parameter name=\"" + name + "\" string=\"" +
                         (is_string ? "true" : "false") + "\">" +
                         (is_string ? value.get<std::string>() : py_dumps(value)) + "</｜DSML｜ parameter>");
    }
    return join(values, "\n");
}

std::string render_tool_calls_v41(const json& calls) {
    std::vector<std::string> rendered;
    for (const auto& call : calls) {
        if (!call.is_object() || !call.contains("function") || !call["function"].is_object())
            throw std::invalid_argument("DeepSeek-V4.1 assistant tool call is malformed");
        const json& function = call["function"];
        if (!function.contains("name") || !py_truthy(function["name"]))
            throw std::invalid_argument("DeepSeek-V4.1 assistant tool call is malformed");
        const json& arguments = function.contains("arguments") ? function["arguments"] : json::object();
        rendered.push_back("<｜DSML｜ invoke name=\"" + py_str(function["name"]) + "\">\n" +
                           render_arguments_v41(arguments) + "\n</｜DSML｜ invoke>");
    }
    return "\n\n<｜DSML｜ calls>\n" + join(rendered, "\n") + "\n</｜DSML｜ calls>";
}

int v41_reasoning_budget(const json& options) {
    const auto effort = reasoning_effort_field(options);
    if (!effort)
        return 75;
    std::string value = *effort;
    for (auto& c : value)
        c = static_cast<char>(std::tolower(static_cast<unsigned char>(c)));
    if (value == "low")
        return 50;
    if (value == "medium" || value == "high")
        return 75;
    if (value == "xhigh" || value == "max" || value == "maximum")
        return 100;
    throw std::invalid_argument("DeepSeek-V4.1 reasoning_effort must be low, medium, high, or max");
}

std::string render_deepseek_v41(std::vector<json> messages, const json& options) {
    auto [prompt_tools, instructions] = select_tools(options, "DeepSeek-V4.1");
    json schema;
    const bool has_schema = response_schema(options, schema);
    if (!prompt_tools.empty() || !instructions.empty() || has_schema) {
        if (messages.empty() || role_of(messages[0]) != "system")
            messages.insert(messages.begin(), json({{"role", "system"}, {"content", ""}}));
        json& system = messages[0];
        if (!instructions.empty()) {
            const std::string content = v41_text_content(field(system, "content"));
            const std::string suffix = join(instructions, "\n");
            system["content"] = content.empty() ? suffix : content + "\n\n" + suffix;
        }
        if (!prompt_tools.empty())
            system["tools"] = prompt_tools;
        if (has_schema)
            system["response_format"] = schema;
    }

    // _prepare_messages: developer->system, tool results folded into user,
    // adjacent user messages merged.
    std::vector<json> prepared;
    for (json source : messages) {
        auto role = role_of(source);
        if (role == "developer") {
            role = "system";
            source["role"] = role;
        }
        if (role == "tool") {
            const std::string content =
                "<tool_result>" + v41_text_content(field(source, "content")) + "</tool_result>";
            if (!prepared.empty() && role_of(prepared.back()) == "user") {
                prepared.back()["content"] =
                    join_nonempty({v41_text_content(field(prepared.back(), "content")), content}, "\n\n");
            } else {
                prepared.push_back(json({{"role", "user"}, {"content", content}}));
            }
            continue;
        }
        if (source.contains("content"))
            source["content"] = v41_text_content(source["content"]);
        if (role == "user" && !prepared.empty() && role_of(prepared.back()) == "user") {
            prepared.back()["content"] = join_nonempty({v41_text_content(field(prepared.back(), "content")),
                                                        py_truthy_str(field(source, "content"))},
                                                       "\n\n");
            continue;
        }
        prepared.push_back(std::move(source));
    }
    if (prepared.empty())
        throw std::invalid_argument("DeepSeek-V4.1 prompt requires at least one message");

    int last_user = -1;
    for (std::size_t i = 0; i < prepared.size(); ++i) {
        const auto role = role_of(prepared[i]);
        if (role == "user" || (role == "system" && i > 0))
            last_user = static_cast<int>(i);
    }
    bool keep_thinking = false;
    for (const auto& message : prepared)
        if (message.contains("tools") && py_truthy(field(message, "tools")))
            keep_thinking = true;

    const bool thinking = thinking_enabled(options);
    const int budget = v41_reasoning_budget(options);
    std::string prompt = BOS_TOKEN;

    for (std::size_t i = 0; i < prepared.size(); ++i) {
        const json& message = prepared[i];
        const auto role = role_of(message);
        if (i == 0 && (thinking || role == "system"))
            prompt += SYSTEM_SP;
        if (i == 0 && thinking)
            prompt += "Reasoning Effort: " + std::to_string(budget) +
                      " (range 1-100, the higher the value, the more thorough "
                      "the reasoning)\n\n";

        const std::string content = v41_text_content(field(message, "content"));
        if (role == "system") {
            if (i > 0)
                prompt += SYSTEM_SP;
            prompt += content;
            if (message.contains("tools") && py_truthy(field(message, "tools")))
                prompt += "\n\n" + render_tools_v41(message["tools"]);
            if (!field(message, "response_format").is_null())
                prompt += "\n\n## Response Format:\n\nYou MUST strictly "
                          "adhere to the following schema to reply:\n" +
                          py_dumps(field(message, "response_format"));
        } else if (role == "user") {
            prompt += USER_SP + content;
        } else if (role == "latest_reminder") {
            prompt += LATEST_REMINDER_SP + content;
        } else if (role == "assistant") {
            const json& reasoning = field(message, "reasoning_content");
            if (thinking && reasoning.is_string() && !reasoning.get_ref<const std::string&>().empty() &&
                (keep_thinking || static_cast<int>(i) > last_user))
                prompt += reasoning.get<std::string>() + THINKING_END;
            prompt += content;
            if (message.contains("tool_calls") && message["tool_calls"].is_array() &&
                !message["tool_calls"].empty())
                prompt += render_tool_calls_v41(message["tool_calls"]);
            const bool wo_eos =
                message.contains("wo_eos") && message["wo_eos"].is_boolean() && message["wo_eos"].get<bool>();
            if (!wo_eos)
                prompt += EOS_TOKEN;
        } else {
            throw std::invalid_argument("unsupported DeepSeek-V4.1 message role '" + role + "'");
        }

        const bool has_next = i + 1 < prepared.size();
        if (has_next) {
            const auto next_role = role_of(prepared[i + 1]);
            if (next_role != "assistant" && next_role != "latest_reminder")
                continue;
        }
        if (role == "user" || (role == "system" && i > 0)) {
            prompt += ASSISTANT_SP;
            prompt += thinking ? THINKING_START : THINKING_END;
        }
    }
    return prompt;
}

std::string normalize_architecture(const std::string& value) {
    std::string normalized;
    bool pending = false;
    for (const char raw : value) {
        const auto c = static_cast<unsigned char>(raw);
        if (std::isalnum(c)) {
            if (pending && !normalized.empty())
                normalized += '_';
            pending = false;
            normalized += static_cast<char>(std::tolower(c));
        } else {
            pending = true;
        }
    }
    return normalized.empty() ? "unknown" : normalized;
}

} // namespace

std::string render_dsml(const std::string& architecture, const nlohmann::ordered_json& messages,
                        const nlohmann::ordered_json& options) {
    if (!messages.is_array())
        throw std::invalid_argument("messages must be a JSON array");
    std::vector<json> message_list;
    for (const auto& message : messages) {
        if (!field(message, "role").is_string()) throw std::invalid_argument("message requires a role");
        for (const auto key : {"tool_calls", "tools"})
            if (!field(message, key).is_null() && !message.at(key).is_array())
                throw std::invalid_argument(std::string(key) + " must be an array");
        message_list.push_back(message);
    }

    const std::string identity = normalize_architecture(architecture);
    const bool v41 = identity.rfind("deepseek_v41", 0) == 0 || identity.rfind("deepseekv41", 0) == 0;
    const bool v4 = identity.rfind("deepseek_v4", 0) == 0 || identity.rfind("deepseekv4", 0) == 0;
    if (!v41 && !v4)
        throw std::runtime_error("unsupported architecture for DSML rendering: " + architecture);

    if (!field(options, "template").is_null() && !options["template"].is_object())
        throw std::invalid_argument("template must be an object");
    const json option_object = options.is_object() ? options : json::object();
    return v41 ? render_deepseek_v41(std::move(message_list), option_object)
               : render_deepseek_v4(std::move(message_list), option_object);
}

} // namespace tyloi::engine
