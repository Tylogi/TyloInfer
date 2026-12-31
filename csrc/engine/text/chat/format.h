// Chat support (incl. tool call grammar constraining & output parsing) w/ generic & custom template handlers.

#pragma once

#include "engine/requests/chat.h"
#include "engine/text/grammar/constraint.h"
#include "engine/text/jinja/caps.h"
#include "engine/text/jinja/runtime.h"
#include "peg.h"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using chat_template_caps = jinja::caps;

namespace autoparser {
template <class Value> struct generation_params;
} // namespace autoparser

namespace tyloi::engine {

class Tokenizer;

bool message_empty(const Message& message);
std::string render_content(const Message& message);
void set_tool_call_ids(Message& message, const Message& previous, const std::string& request_id);
std::vector<MessageDiff> compute_diffs(const Message& msg_prv, const Message& msg_new);

} // namespace tyloi::engine

struct common_chat_template {
    jinja::program prog;
    std::string bos_tok;
    std::string eos_tok;
    std::string src;
    chat_template_caps caps;

    common_chat_template(const std::string& source, const std::string& bos_token, const std::string& eos_token);

    const std::string& source() const { return src; }
    const std::string& bos_token() const { return bos_tok; }
    const std::string& eos_token() const { return eos_tok; }

    chat_template_caps original_caps() const { return caps; }
};

struct common_chat_templates {
    bool add_bos = false;
    bool add_eos = false;
    std::unique_ptr<common_chat_template> template_default; // always set (defaults to chatml)
    std::unique_ptr<common_chat_template> template_tool_use;
};

enum common_chat_format {
    COMMON_CHAT_FORMAT_CONTENT_ONLY,

    // These are intended to be parsed by the PEG parser
    COMMON_CHAT_FORMAT_PEG_NATIVE,
    COMMON_CHAT_FORMAT_PEG_GEMMA4,

    COMMON_CHAT_FORMAT_COUNT, // Not a format, just the # formats
};

struct common_chat_params {
    common_chat_format format = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    std::string prompt;
    std::string grammar;
    bool grammar_lazy = false;
    std::string generation_prompt;
    bool supports_thinking = false;
    std::string thinking_start_tag; // e.g., "<think>"
    std::string thinking_end_tag;   // e.g., "</think>"
    std::vector<tyloi::engine::GrammarTrigger> grammar_triggers;
    std::vector<std::string> preserved_tokens;
    std::vector<std::string> additional_stops;
    std::string parser;
};

// per-message parsing syntax
// should be derived from common_chat_params
struct common_chat_parser_params {
    common_chat_format format = COMMON_CHAT_FORMAT_CONTENT_ONLY;
    tyloi::engine::ReasoningFormat reasoning_format = tyloi::engine::ReasoningFormat::None;
    // Whether reasoning_content should be inlined in the content (e.g. for reasoning_format=deepseek in stream mode)
    bool reasoning_in_content = false;
    std::string generation_prompt;
    bool parse_tool_calls = true;
    bool is_continuation = false;
    bool echo = false;  // Include assistant prefilled msg in output
    bool debug = false; // Enable debug output for PEG parser
    common_peg_arena parser = {};
    common_chat_parser_params() = default;
    common_chat_parser_params(const common_chat_params& chat_params) {
        format = chat_params.format;
        generation_prompt = chat_params.generation_prompt;
    }
};

namespace tyloi::engine {

struct ParserPlan {
    common_chat_parser_params params;
};

} // namespace tyloi::engine

std::unique_ptr<common_chat_templates> common_chat_templates_init(const tyloi::engine::Tokenizer& tokenizer,
                                                                  const std::string& chat_template_override = "");

common_chat_params common_chat_templates_apply(const common_chat_templates* tmpls,
                                               const tyloi::engine::TemplateInputs& inputs);

tyloi::engine::Message common_chat_parse(const std::string& input, bool is_partial,
                                         const common_chat_parser_params& params);

std::map<std::string, bool> common_chat_templates_get_caps(const common_chat_templates* chat_templates);

template <class Value>
std::string common_chat_template_direct_apply(const common_chat_template& tmpl,
                                              const autoparser::generation_params<Value>& inputs);

template <class Value>
std::string common_chat_template_generation_prompt(const common_chat_template& tmpl,
                                                   const autoparser::generation_params<Value>& inputs);

template <class Value>
std::optional<common_chat_params> common_chat_try_specialized_template(const common_chat_template& tmpl,
                                                                       const std::string& src,
                                                                       autoparser::generation_params<Value>& params);
