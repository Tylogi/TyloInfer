// Chat support (incl. tool call grammar constraining & output parsing) w/ generic & custom template handlers.

#pragma once

#include "engine/requests/chat.h"
#include "common.h"
#include "peg-parser.h"
#include "jinja/runtime.h"
#include "jinja/caps.h"

#include <map>
#include <memory>
#include <optional>
#include <string>
#include <vector>

using chat_template_caps = jinja::caps;
struct common_chat_templates;

namespace autoparser {
template <class Value> struct generation_params;
} // namespace autoparser

namespace tyloi::engine {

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

enum common_chat_role {
    COMMON_CHAT_ROLE_UNKNOWN,
    COMMON_CHAT_ROLE_SYSTEM,
    COMMON_CHAT_ROLE_ASSISTANT,
    COMMON_CHAT_ROLE_USER,
    COMMON_CHAT_ROLE_TOOL
};

common_chat_role common_chat_role_from_string(const std::string& role);
const char* common_chat_role_to_string(common_chat_role role);

struct MessageSpan {
    common_chat_role role = COMMON_CHAT_ROLE_UNKNOWN;
    std::size_t pos = 0;
    std::size_t len = 0;

    bool valid() const { return role != COMMON_CHAT_ROLE_UNKNOWN; }
};

struct MessageSpans {
    std::vector<MessageSpan> spans;

    void add(common_chat_role role, size_t pos, size_t len) { spans.push_back({role, pos, len}); }

    bool is_user_start(int32_t pos) const;
    int32_t last_user_message_pos() const;
};

struct MessageDelimiter {
    common_chat_role role = COMMON_CHAT_ROLE_UNKNOWN;
    std::string delimiter;
    mfq_text_tokens tokens = {};
};

struct MessageDelimiters {
    std::vector<MessageDelimiter> delimiters;

    MessageDelimiters() = default;
    MessageDelimiters(std::initializer_list<MessageDelimiter> delims) : delimiters(delims) {}

    void add(common_chat_role role, const std::string& delimiter) { delimiters.push_back({role, delimiter}); }

    void tokenize(const mfq_text_vocab* vocab);

    // split tokens into message spans. skips maps a start index to a length of a region to jump over without matching
    MessageSpans split(const mfq_text_tokens& tokens, const std::map<size_t, size_t>& skips = {}) const;
};

enum common_chat_format {
    COMMON_CHAT_FORMAT_CONTENT_ONLY,

    // These are intended to be parsed by the PEG parser
    COMMON_CHAT_FORMAT_PEG_SIMPLE,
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
    std::vector<common_grammar_trigger> grammar_triggers;
    std::vector<std::string> preserved_tokens;
    std::vector<std::string> additional_stops;
    std::string parser;
    MessageDelimiters message_delimiters;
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

// Check if the template supplied via "--chat-template" is supported or not. Returns true if it's valid
bool common_chat_verify_template(const std::string& tmpl, bool use_jinja);

void common_chat_templates_free(struct common_chat_templates* tmpls);

struct common_chat_templates_deleter {
    void operator()(common_chat_templates* tmpls) { common_chat_templates_free(tmpls); }
};

typedef std::unique_ptr<struct common_chat_templates, common_chat_templates_deleter> common_chat_templates_ptr;

common_chat_templates_ptr common_chat_templates_init(const struct mfq_text_context* context,
                                                     const std::string& chat_template_override,
                                                     const std::string& bos_token_override = "",
                                                     const std::string& eos_token_override = "");

bool common_chat_templates_was_explicit(const struct common_chat_templates* tmpls);
std::string common_chat_templates_source(const struct common_chat_templates* tmpls, const std::string& variant = "");

struct common_chat_params common_chat_templates_apply(const struct common_chat_templates* tmpls,
                                                      const tyloi::engine::TemplateInputs& inputs);

// Format single message, while taking into account the position of that message in chat history
std::string common_chat_format_single(const struct common_chat_templates* tmpls,
                                      const std::vector<tyloi::engine::Message>& past_msg,
                                      const tyloi::engine::Message& new_msg, bool add_ass, bool use_jinja);

// Returns an example of formatted chat
std::string common_chat_format_example(const struct common_chat_templates* tmpls, bool use_jinja,
                                       const std::map<std::string, std::string>& chat_template_kwargs);

const char* common_chat_format_name(common_chat_format format);
tyloi::engine::Message common_chat_parse(const std::string& input, bool is_partial,
                                         const common_chat_parser_params& params);
tyloi::engine::Message common_chat_peg_parse(const common_peg_arena& src_parser, const std::string& input,
                                             bool is_partial, const common_chat_parser_params& params);

bool common_chat_templates_support_enable_thinking(const common_chat_templates* chat_templates);

// get template caps, useful for reporting to server /props endpoint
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

// specialized per-task preset
struct common_chat_prompt_preset {
    std::string system;
    std::string user;
};

common_chat_prompt_preset common_chat_get_asr_prompt(const common_chat_templates* chat_templates);
