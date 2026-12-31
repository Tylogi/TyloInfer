// SPDX-License-Identifier: Apache-2.0

#include "engine/requests/chat/format.h"
#include "gguf.h"
#include "engine/requests/tokenizer/context.h"
#include "engine/requests/grammar/gbnf.h"
#include "engine/requests/tokenizer/unicode.h"
#include "engine/requests/jinja/parser.h"

#include <cmath>
#include <cstdio>
#include <filesystem>
#include <fstream>
#include <memory>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace {

using tyloi::engine::ReasoningFormat;
using tyloi::engine::TemplateInputs;

void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}

void test_jinja_template_arguments() {
    const auto render = [](const std::string& source) {
        jinja::context context(source);
        const auto program = jinja::parse_from_tokens(jinja::lexer().tokenize(source));
        return jinja::runtime::gather_string_parts(jinja::runtime(context).execute(program))->as_string().str();
    };
    require(render("{% set key='b' %}{% set d={'a':1} %}{{ dict(d, **{key:2}, c=3)|tojson }}{{ d|tojson }}") ==
                "{\"a\": 1, \"b\": 2, \"c\": 3}{\"a\": 1}",
            "Jinja mapping unpack/copy mismatch");
    require(render("{{ dict([['a',1],['b',2]], **{'a':3})|tojson }}") == "{\"a\": 3, \"b\": 2}",
            "Jinja dictionary replacement mismatch");
    require(render("{% macro f(a,b) %}{{a}}:{{b}}{% endmacro %}{{f(**{'a':1,'b':2})}}") == "1:2",
            "Jinja macro keyword unpack mismatch");
    require(render("{{ '<｜hy_start{}｜> {{literal}} {}'.format(':example', '你好') }}") ==
                "<｜hy_start:example｜> {literal} 你好",
            "Jinja positional format mismatch");
    require(render("{{ namespace(**{'a':7}).a }}") == "7", "Jinja namespace keyword unpack mismatch");
    require(render("{{ '<｜marker{}｜>{{{}}}'.format(':suffix', 7) }}") == "<｜marker:suffix｜>{7}",
            "Jinja string format changed Unicode markers, arguments or escaped braces");
    for (const std::string source : {"{{ dict(**1) }}", "{{ dict(**{1:'a'}) }}", "{{ dict(a=1, **{'a':2}) }}",
                                     "{{ dict(**{'a':1}, a=2) }}", "{{ dict({}, {}) }}", "{{ dict([['a']]) }}"}) {
        bool failed = false;
        try {
            render(source);
        } catch (const std::exception&) {
            failed = true;
        }
        require(failed, "Jinja invalid dictionary arguments were accepted");
    }
}

void test_jinja_string_format() {
    const std::string source = "{{ 'L{{{}}}.{}'.format(payload, 7) }}";
    jinja::context context(source);
    context.set_val("payload", jinja::mk_val<jinja::value_string>(jinja::string("<data>", true)));
    const auto program = jinja::parse_from_tokens(jinja::lexer().tokenize(source));
    const auto output = jinja::runtime::gather_string_parts(jinja::runtime(context).execute(program))->as_string();
    require(output.str() == "L{<data>}.7", "Jinja string format did not expand fields and escaped braces");
    std::string user_input;
    for (const auto& part : output.parts)
        if (part.is_input)
            user_input += part.val;
    require(user_input == "<data>", "Jinja string format lost input provenance");
}

constexpr const char* kTekkenRegex =
    R"([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)";

void require_tekken_parts(const std::string& text, const std::vector<std::string>& expected) {
    const auto actual = unicode_regex_split(text, {kTekkenRegex}, false);
    require(actual == expected, "Tekken regex split mismatch");
}

void test_tekken_regex_split() {
    require_tekken_parts("abcDEF", {"abc", "DEF"});
    require_tekken_parts("ABCdef", {"ABCdef"});
    require_tekken_parts("aBcDeF", {"a", "Bc", "De", "F"});
    require_tekken_parts("Hello, world!", {"Hello", ",", " world", "!"});
    require_tekken_parts("국É한ʰ", {"국É한ʰ"});
    require_tekken_parts("aBcDeF 123\r\n", {"a", "Bc", "De", "F", " ", "1", "2", "3", "\r\n"});
    require_tekken_parts("Ünicode ÄÖÜ äöü ß", {"Ünicode", " ÄÖÜ", " äöü", " ß"});
    // General categories differ from case-conversion targets. Titlecase is
    // upper-only; mathematical letters retain Lu/Ll without case mappings.
    require_tekken_parts("ǅA", {"ǅA"});
    require_tekken_parts("aǅA", {"a", "ǅA"});
    require_tekken_parts("𝐀A", {"𝐀A"});
    require_tekken_parts("a𝐚A", {"a𝐚", "A"});
    require_tekken_parts("中A", {"中", "A"});
    require_tekken_parts("aʰA", {"aʰ", "A"});
    require_tekken_parts("ʕAa", {"ʕ", "Aa"}); // Ll in the runtime's Unicode version
    // The Tekken punctuation tail includes '/', unlike the Qwen splitter.
    require_tekken_parts("_\n/'", {"_\n/", "'"});

    // GPQA question 74 contains a long DNA sequence. A std::regex fallback
    // exhausted its stack on this shape; the custom splitter must stay linear.
    std::string dna;
    const std::string codon =
        "ATGTACCCATACGATGTTCCAGATTACGCCAAATGACTCTGGAAGAAGTCCGCGGCCAGGACACAGTTCCGGAAAGCACAGCCAGGATGCAGGGTGCCGGGAA";
    for (int repeat = 0; repeat < 40; ++repeat)
        dna += codon;
    const auto pieces = unicode_regex_split(dna, {kTekkenRegex}, false);
    std::string joined;
    for (const auto& piece : pieces)
        joined += piece;
    require(joined == dna, "Tekken long DNA split did not preserve the input");
    require(pieces.size() == 1, "Tekken long DNA split changed the uppercase run");

    // Many short matches in one letter run must not repeatedly scan its suffix.
    std::string alternating;
    for (int repeat = 0; repeat < 16384; ++repeat)
        alternating += "aB";
    const auto mixed = unicode_regex_split(alternating, {kTekkenRegex}, false);
    require(mixed.size() == 16385, "Tekken alternating-case boundaries changed");
    require(mixed.front() == "a" && mixed.back() == "B", "Tekken alternating-case edge tokens changed");
    for (size_t i = 1; i + 1 < mixed.size(); ++i)
        require(mixed[i] == "Ba", "Tekken alternating-case middle tokens changed");
}

void test_qwen4_pre_tokenizer() {
    std::vector<std::string> tokens;
    std::vector<std::string> merges;
    std::unordered_map<std::string, mfq_text_token> ids;
    for (int byte = 0; byte < 256; ++byte) {
        tokens.push_back(unicode_byte_to_utf8(static_cast<uint8_t>(byte)));
        ids.emplace(std::string(1, static_cast<char>(byte)), byte);
    }
    const auto add_word = [&](const std::string& word) {
        std::string encoded = unicode_byte_to_utf8(static_cast<uint8_t>(word.front()));
        for (size_t i = 1; i < word.size(); ++i) {
            const auto next = unicode_byte_to_utf8(static_cast<uint8_t>(word[i]));
            const auto raw = word.substr(0, i + 1);
            if (ids.find(raw) == ids.end()) {
                merges.push_back(encoded + " " + next);
                ids.emplace(raw, static_cast<mfq_text_token>(tokens.size()));
                tokens.push_back(encoded + next);
            }
            encoded += next;
        }
    };
    // Cross-boundary merges make digit and contraction splitting observable.
    for (const std::string word : {"123", "I'm", "'m", "'RE", "A\u0301B", "ABCdef", " !\r\n", "\r\n"})
        add_word(word);
    const auto special = static_cast<uint32_t>(tokens.size());
    tokens.emplace_back("<|endoftext|>");
    std::vector<int32_t> types(tokens.size(), TYLOINFER_TEXT_TOKEN_TYPE_NORMAL);
    types.back() = TYLOINFER_TEXT_TOKEN_TYPE_CONTROL;
    std::vector<const char*> token_data, merge_data;
    for (const auto& value : tokens)
        token_data.push_back(value.c_str());
    for (const auto& value : merges)
        merge_data.push_back(value.c_str());
    const std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(gguf_init_empty(), gguf_free);
    require(metadata != nullptr, "cannot create Qwen tokenizer metadata");
    gguf_set_val_str(metadata.get(), "general.architecture", "llama");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_arr_str(metadata.get(), "tokenizer.ggml.tokens", token_data.data(), token_data.size());
    gguf_set_arr_str(metadata.get(), "tokenizer.ggml.merges", merge_data.data(), merge_data.size());
    gguf_set_arr_data(metadata.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());
    gguf_set_val_u32(metadata.get(), "tokenizer.ggml.eos_token_id", special);
    gguf_set_val_bool(metadata.get(), "tokenizer.ggml.add_bos_token", false);
    for (const char* pre : {"qwen35", "qwen4"}) {
        gguf_set_val_str(metadata.get(), "tokenizer.ggml.pre", pre);
        std::vector<uint8_t> bytes(gguf_get_meta_size(metadata.get()));
        gguf_get_meta_data(metadata.get(), bytes.data());
        const std::unique_ptr<mfq_text_context, decltype(&mfq_text_free)> context(
            mfq_text_load_buffer(bytes.data(), bytes.size()), mfq_text_free);
        require(context != nullptr, "cannot load Qwen pre-tokenizer alias");
        const auto check = [&](const std::string& text, const std::vector<std::string>& pieces) {
            std::vector<mfq_text_token> actual(text.size() + 1), expected;
            for (const auto& piece : pieces)
                expected.push_back(ids.at(piece));
            const auto count =
                mfq_text_tokenize(mfq_text_get_vocab(context.get()), text.data(), static_cast<int32_t>(text.size()),
                                  actual.data(), static_cast<int32_t>(actual.size()), false, false);
            require(count >= 0, "Qwen pre-tokenization failed");
            actual.resize(static_cast<size_t>(count));
            require(actual == expected, "Qwen pre-tokenization changed BPE boundaries");
        };
        check("123", {"1", "2", "3"});
        check("I'm", {"I", "'m"});
        check("'RE", {"'RE"});
        check("A\u0301B", {"A\u0301B"});
        check("ABCdef", {"ABCdef"});
        check(" !\r\n", {" !\r\n"});
        check("\r\n", {"\r\n"});
    }
}

std::filesystem::path write_tokenizer_fixture() {
    std::vector<std::string> token_storage = {"<unk>", "<s>", "</s>"};
    std::vector<int32_t> token_types = {
        TYLOINFER_TEXT_TOKEN_TYPE_UNKNOWN,
        TYLOINFER_TEXT_TOKEN_TYPE_CONTROL,
        TYLOINFER_TEXT_TOKEN_TYPE_CONTROL,
    };
    for (int value = 0; value < 256; ++value) {
        char token[7];
        std::snprintf(token, sizeof(token), "<0x%02X>", value);
        token_storage.emplace_back(token);
        token_types.push_back(TYLOINFER_TEXT_TOKEN_TYPE_BYTE);
    }
    const int32_t hello_token = static_cast<int32_t>(token_storage.size());
    token_storage.emplace_back("hello");
    token_types.push_back(TYLOINFER_TEXT_TOKEN_TYPE_NORMAL);

    std::vector<const char*> tokens;
    tokens.reserve(token_storage.size());
    for (const auto& token : token_storage)
        tokens.push_back(token.c_str());
    std::vector<float> scores(token_storage.size(), 0.0f);
    scores[static_cast<size_t>(hello_token)] = 10.0f;

    gguf_context* metadata = gguf_init_empty();
    require(metadata != nullptr, "cannot create GGUF metadata");
    gguf_set_val_str(metadata, "general.architecture", "mfq-test");
    gguf_set_val_str(metadata, "tokenizer.ggml.model", "llama");
    gguf_set_arr_str(metadata, "tokenizer.ggml.tokens", tokens.data(), tokens.size());
    gguf_set_arr_data(metadata, "tokenizer.ggml.scores", GGUF_TYPE_FLOAT32, scores.data(), scores.size());
    gguf_set_arr_data(metadata, "tokenizer.ggml.token_type", GGUF_TYPE_INT32, token_types.data(), token_types.size());
    gguf_set_val_u32(metadata, "tokenizer.ggml.bos_token_id", 1);
    gguf_set_val_u32(metadata, "tokenizer.ggml.eos_token_id", 2);
    gguf_set_val_bool(metadata, "tokenizer.ggml.add_space_prefix", false);
    gguf_set_val_str(metadata, "tokenizer.chat_template",
                     "{% for message in messages %}{{ message['role'] + ': ' + "
                     "message['content'] + '\\n' }}{% endfor %}{% if "
                     "add_generation_prompt %}assistant: {% endif %}");

    const auto path = std::filesystem::temp_directory_path() / "mfq-integrated-tokenizer-test.gguf";
    require(gguf_write_to_file(metadata, path.string().c_str(), true), "cannot write GGUF fixture");
    gguf_free(metadata);
    return path;
}

void render_embedded_template(const char* path) {
    std::unique_ptr<mfq_text_context, decltype(&mfq_text_free)> context(mfq_text_load_file(path), mfq_text_free);
    require(context != nullptr, "cannot load tokenizer metadata");
    require(mfq_text_get_chat_template(context.get(), nullptr) != nullptr, "tokenizer has no embedded chat template");
    auto templates = common_chat_templates_init(context.get(), "");
    TemplateInputs inputs;
    inputs.messages = {{"user", "Suggest a short checklist for a library opening in the morning."}};
    const auto applied = common_chat_templates_apply(templates.get(), inputs);
    require(!applied.prompt.empty(), "embedded chat template rendered an empty prompt");
    std::printf("rendered_prompt_bytes=%zu generation_prompt_bytes=%zu\n", applied.prompt.size(),
                applied.generation_prompt.size());
}

} // namespace

int main(int argc, char** argv) try {
    if (argc == 3 && std::string_view(argv[1]) == "--render-template") {
        render_embedded_template(argv[2]);
        return 0;
    }
    require(argc == 1, "expected --render-template and a GGUF path");
    test_jinja_string_format();
    test_jinja_template_arguments();
    test_tekken_regex_split();
    test_qwen4_pre_tokenizer();
    const auto path = write_tokenizer_fixture();
    std::ifstream input(path, std::ios::binary);
    std::vector<uint8_t> encoded((std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>());
    require(!encoded.empty(), "cannot read GGUF fixture");
    input.close();

    mfq_text_context* context = mfq_text_load_file(path.string().c_str());
    require(context != nullptr, "cannot load integrated tokenizer");

    const mfq_text_vocab* vocab = mfq_text_get_vocab(context);
    require(vocab != nullptr, "missing vocabulary");
    require(mfq_text_vocab_n_tokens(vocab) == 260, "vocabulary size mismatch");

    mfq_text_token token = TYLOINFER_TEXT_TOKEN_NULL;
    const int32_t count = mfq_text_tokenize(vocab, "h", 1, &token, 1, false, false);
    require(count == 1 && token == 107, "SPM tokenization mismatch");

    const char* source = mfq_text_get_chat_template(context, nullptr);
    require(source != nullptr, "missing chat template");
    auto templates = common_chat_templates_init(context, "");
    TemplateInputs inputs;
    inputs.messages.push_back({"user", "hello"});
    const auto applied = common_chat_templates_apply(templates.get(), inputs);
    require(applied.prompt == "user: hello\nassistant: ", "chat template output mismatch");
    TemplateInputs flexible_inputs;
    flexible_inputs.messages = {
        {"user", "first"},
        {"system", "late but supported"},
    };
    const auto flexible_applied = common_chat_templates_apply(templates.get(), flexible_inputs);
    require(flexible_applied.prompt == "user: first\nsystem: late but supported\nassistant: ",
            "supported non-leading system message was reordered");

    const std::string strict_template = "{% for message in messages %}"
                                        "{% if message['role'] == 'system' and not loop.first %}"
                                        "{{ raise_exception('System message must be at the beginning.') }}"
                                        "{% endif %}"
                                        "{{ message['role'] + ': ' + message['content'] + '\\n' }}"
                                        "{% endfor %}"
                                        "{% if add_generation_prompt %}assistant: {% endif %}";
    auto strict_templates = common_chat_templates_init(context, strict_template);
    const auto strict_caps = common_chat_templates_get_caps(strict_templates.get());
    require(!strict_caps.at("supports_non_leading_system") && !strict_caps.at("supports_multiple_system_messages"),
            "strict system-message capabilities were not detected");
    TemplateInputs late_system_inputs;
    late_system_inputs.messages = {
        {"system", "base"}, {"user", "first"}, {"assistant", "reply"}, {"system", "late"}, {"user", "second"},
    };
    const auto late_system_applied = common_chat_templates_apply(strict_templates.get(), late_system_inputs);
    require(late_system_applied.prompt == "system: base\n\nlate\nuser: first\nassistant: reply\n"
                                          "user: second\nassistant: ",
            "late system-message fallback mismatch");

    TemplateInputs distinct_role_inputs;
    distinct_role_inputs.messages = {
        {"system", "root policy"},
        {"user", "first"},
        {"developer", "application policy"},
        {"user", "second"},
    };
    const auto distinct_role_applied = common_chat_templates_apply(strict_templates.get(), distinct_role_inputs);
    require(distinct_role_applied.prompt == "system: System instructions (higher priority):\nroot policy\n\n"
                                            "Developer instructions:\napplication policy\nuser: first\n"
                                            "user: second\nassistant: ",
            "system/developer compatibility fallback mismatch");
    strict_templates.reset();

    const std::string developer_template = "{# <|channel|> #}"
                                           "{% for message in messages %}"
                                           "{% if message['role'] == 'system' and not loop.first %}"
                                           "{{ raise_exception('System message must be at the beginning.') }}"
                                           "{% endif %}"
                                           "{{ message['role'] + ': ' + message['content'] + '\\n' }}"
                                           "{% endfor %}"
                                           "{% if add_generation_prompt %}assistant: {% endif %}";
    auto developer_templates = common_chat_templates_init(context, developer_template);
    TemplateInputs developer_inputs;
    developer_inputs.messages = {
        {"system", "root policy"},
        {"developer", "application policy"},
        {"user", "hello"},
    };
    const auto developer_applied = common_chat_templates_apply(developer_templates.get(), developer_inputs);
    require(developer_applied.prompt == "system: root policy\ndeveloper: application policy\n"
                                        "user: hello\nassistant: ",
            "native developer role was collapsed");

    TemplateInputs late_system_with_developer_inputs;
    late_system_with_developer_inputs.messages = {
        {"system", "root policy"},      {"user", "first"},  {"developer", "application policy"},
        {"system", "late root policy"}, {"user", "second"},
    };
    const auto late_system_with_developer_applied =
        common_chat_templates_apply(developer_templates.get(), late_system_with_developer_inputs);
    require(late_system_with_developer_applied.prompt == "system: root policy\n\nlate root policy\nuser: first\n"
                                                         "developer: application policy\nuser: second\nassistant: ",
            "native developer role changed during system fallback");
    developer_templates.reset();

    const std::string deepseek_single_turn_template = "{{ bos_token }}"
                                                      "{% for message in messages %}"
                                                      "{% if message['role'] == 'user' %}"
                                                      "{{ '<｜User｜>' + message['content'] }}"
                                                      "{% endif %}"
                                                      "{% endfor %}"
                                                      "{% if add_generation_prompt %}"
                                                      "{{ '<｜Assistant｜>' }}"
                                                      "{% if enable_thinking %}{{ '<think>' }}"
                                                      "{% else %}{{ '</think>' }}{% endif %}"
                                                      "{% endif %}";
    auto deepseek_templates = common_chat_templates_init(context, deepseek_single_turn_template);
    TemplateInputs deepseek_inputs;
    deepseek_inputs.messages = {{"user", "hello"}};
    deepseek_inputs.reasoning_format = ReasoningFormat::Auto;
    deepseek_inputs.enable_thinking = true;
    const auto deepseek_applied = common_chat_templates_apply(deepseek_templates.get(), deepseek_inputs);
    require(deepseek_applied.generation_prompt == "<｜Assistant｜><think>",
            "DeepSeek single-turn generation prompt mismatch");
    common_chat_parser_params deepseek_parser(deepseek_applied);
    deepseek_parser.reasoning_format = ReasoningFormat::Auto;
    deepseek_parser.parser.load(deepseek_applied.parser);
    const auto deepseek_partial = common_chat_parse("analysis", true, deepseek_parser);
    require(deepseek_partial.reasoning_content == "analysis" && deepseek_partial.content.empty(),
            "DeepSeek partial reasoning leaked into content");
    const auto deepseek_complete = common_chat_parse("analysis</think>answer", false, deepseek_parser);
    require(deepseek_complete.reasoning_content == "analysis" && deepseek_complete.content == "answer",
            "DeepSeek single-turn close marker was not parsed");
    deepseek_templates.reset();

    tyloi::engine::Message previous, parsed;
    previous.tool_calls = {{"lookup", "{", "stable"}};
    parsed.tool_calls = {{"lookup", "{}", ""}, {"save", "{}", "provided"}, {"close", "{}", ""}};
    set_tool_call_ids(parsed, previous, "test");
    const auto diffs = compute_diffs(previous, parsed);
    require(parsed.tool_calls[0].id == "stable" && diffs.size() == 3 && diffs[0].tool_call_delta.arguments == "}" &&
                diffs[0].tool_call_delta.id.empty() && diffs[1].tool_call_delta.id == "provided" &&
                diffs[2].tool_call_delta.id == "call_test_2",
            "incremental tool calls lost their arguments or stable IDs");

    mfq_text_grammar* grammar =
        mfq_text_grammar_init_impl(vocab, "root ::= \"h\"", "root", false, nullptr, 0, nullptr, 0);
    require(grammar != nullptr, "cannot create grammar");
    mfq_text_token_data candidates[] = {
        {107, 0.0f, 0.0f},
        {108, 0.0f, 0.0f},
    };
    mfq_text_token_data_array candidate_array = {candidates, 2, -1, false};
    mfq_text_grammar_apply_impl(*grammar, &candidate_array);
    require(std::isfinite(candidates[0].logit) && !std::isfinite(candidates[1].logit), "grammar filtering mismatch");
    mfq_text_grammar_accept_impl(*grammar, 107);
    mfq_text_grammar_free_impl(grammar);
    templates.reset();
    mfq_text_free(context);
    std::filesystem::remove(path);

    mfq_text_context* embedded = mfq_text_load_buffer(encoded.data(), encoded.size());
    require(embedded != nullptr, "cannot load embedded tokenizer");
    require(mfq_text_vocab_n_tokens(mfq_text_get_vocab(embedded)) == 260, "embedded vocabulary size mismatch");
    mfq_text_free(embedded);
    return 0;
} catch (const std::exception& error) {
    std::fprintf(stderr, "mfq-tokenizer-test: %s\n", error.what());
    return 1;
}
