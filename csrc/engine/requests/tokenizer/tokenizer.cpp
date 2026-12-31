#include "tokenizer.h"

#include "context.h"

#include "engine/tensor/encoding/ggml/include/gguf.h"
#include "ggml.h"
#include <nlohmann/json.hpp>

static_assert(tyloi::engine::TokenType::undefined == TYLOINFER_TEXT_TOKEN_TYPE_UNDEFINED);
static_assert(tyloi::engine::TokenType::normal == TYLOINFER_TEXT_TOKEN_TYPE_NORMAL);
static_assert(tyloi::engine::TokenType::unknown == TYLOINFER_TEXT_TOKEN_TYPE_UNKNOWN);
static_assert(tyloi::engine::TokenType::control == TYLOINFER_TEXT_TOKEN_TYPE_CONTROL);
static_assert(tyloi::engine::TokenType::user_defined == TYLOINFER_TEXT_TOKEN_TYPE_USER_DEFINED);
static_assert(tyloi::engine::TokenType::unused == TYLOINFER_TEXT_TOKEN_TYPE_UNUSED);
static_assert(tyloi::engine::TokenType::byte == TYLOINFER_TEXT_TOKEN_TYPE_BYTE);

#include <algorithm>
#include <cstring>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <string_view>
#include <unordered_map>

namespace tyloi::engine {
namespace {

using Json = nlohmann::json;
constexpr int maximum_vocabulary = 1 << 20;

void quiet_text_log(ggml_log_level level, const char* text, void*) {
    if (level == GGML_LOG_LEVEL_WARN || level == GGML_LOG_LEVEL_ERROR) {
        std::cerr << "mfq-text: " << text;
    }
}

Json read_json(const std::vector<std::byte>& bytes) {
    const auto* first = reinterpret_cast<const char*>(bytes.data());
    if (bytes.empty())
        throw std::invalid_argument("empty HF tokenizer asset");
    auto value = Json::parse(first, first + bytes.size());
    if (!value.is_object())
        throw std::invalid_argument("invalid HF tokenizer asset");
    return value;
}

const Json& field(const Json& value, const char* name) {
    static const Json missing;
    const auto found = value.find(name);
    return found == value.end() ? missing : *found;
}

constexpr auto tekken =
    R"re([^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]*[\p{Ll}\p{Lm}\p{Lo}\p{M}]+|[^\r\n\p{L}\p{N}]?[\p{Lu}\p{Lt}\p{Lm}\p{Lo}\p{M}]+[\p{Ll}\p{Lm}\p{Lo}\p{M}]*|\p{N}| ?[^\s\p{L}\p{N}]+[\r\n/]*|\s*[\r\n]+|\s+(?!\S)|\s+)re";

bool has_tekken_split(const Json& step) {
    const auto& type = field(step, "type");
    if (type == "Split")
        return field(field(step, "pattern"), "Regex") == tekken;
    const auto& children = field(step, "pretokenizers");
    return type == "Sequence" && children.is_array() && std::any_of(children.begin(), children.end(), has_tekken_split);
}

const char* tokenizer_pre(std::string_view type, const Json& definition) {
    for (const auto prefix : {"qwen3_5", "qwen3_6", "qwen3_8", "qwen4_exp", "qwen4_moe"})
        if (type.starts_with(prefix))
            return "qwen35";
    if (type == "qwen4" || type == "qwen4_text")
        return "qwen35";
    if (type.starts_with("glm5_next") || type.starts_with("glm_moe_dsa"))
        return "glm4";
    if (type.starts_with("gemma4"))
        return "gemma4";
    if (type.starts_with("minicpmo"))
        return "qwen2";
    if (type.starts_with("deepseek_v4"))
        return "joyai-llm";
    if (has_tekken_split(field(definition, "pre_tokenizer")))
        return "tekken";
    throw std::invalid_argument("unsupported native HF tokenizer family");
}

int checked_id(const Json& value, int limit) {
    if (value.is_number_unsigned()) {
        const auto id = value.get<std::uint64_t>();
        if (id < std::uint64_t(limit))
            return int(id);
    } else if (value.is_number_integer()) {
        const auto id = value.get<std::int64_t>();
        if (id >= 0 && id < limit)
            return int(id);
    }
    throw std::invalid_argument("HF tokenizer token ID is outside its vocabulary");
}

const Json* first_integer(const Json& value) {
    if (value.is_number_integer())
        return &value;
    if (value.is_array())
        for (const auto& entry : value)
            if (entry.is_number_integer())
                return &entry;
    return nullptr;
}

std::string token_content(const Json& value) {
    const auto& content = value.is_object() ? field(value, "content") : value;
    return content.is_string() ? content.get<std::string>() : std::string{};
}

bool adds_bos(const Json& processor, const std::string& token) {
    const auto& type = field(processor, "type");
    if (type == "Sequence") {
        const auto& children = field(processor, "processors");
        return children.is_array() &&
               std::any_of(children.begin(), children.end(), [&](const auto& child) { return adds_bos(child, token); });
    }
    const auto& single = field(processor, "single");
    return type == "TemplateProcessing" && single.is_array() && !single.empty() && !token.empty() &&
           field(field(single[0], "SpecialToken"), "id") == token;
}

bool has_template(const Json& value) {
    return value.is_string() && value.get_ref<const std::string&>().find_first_not_of(" \t\r\n") != std::string::npos;
}

void set_templates(gguf_context* metadata, const std::optional<std::vector<std::byte>>& template_source,
                   const Json& settings) {
    const auto& configured = field(settings, "chat_template");
    if (has_template(configured)) {
        gguf_set_val_str(metadata, "tokenizer.chat_template", configured.get_ref<const std::string&>().c_str());
    } else if (configured.is_array() && !configured.empty()) {
        for (const auto& entry : configured) {
            const auto key = entry.at("name").get<std::string>();
            const auto value = entry.at("template").get<std::string>();
            const auto name =
                key == "default" ? std::string("tokenizer.chat_template") : "tokenizer.chat_template." + key;
            gguf_set_val_str(metadata, name.c_str(), value.c_str());
        }
    } else if (template_source) {
        if (template_source->empty())
            throw std::invalid_argument("empty HF chat template");
        const std::string value(reinterpret_cast<const char*>(template_source->data()), template_source->size());
        if (value.find_first_not_of(" \t\r\n") == std::string::npos)
            throw std::invalid_argument("empty HF chat template");
        gguf_set_val_str(metadata, "tokenizer.chat_template", value.c_str());
    }
}

void set_strings(gguf_context* metadata, const char* key, const std::vector<std::string>& strings) {
    std::vector<const char*> pointers;
    pointers.reserve(strings.size());
    for (const auto& value : strings)
        pointers.push_back(value.c_str());
    gguf_set_arr_str(metadata, key, pointers.data(), pointers.size());
}

} // namespace

std::vector<std::uint8_t> hf_tokenizer_gguf(const HfTokenizerAssets& assets) {
    const auto config = read_json(assets.config);
    const auto definition = read_json(assets.definition);
    const auto settings = read_json(assets.settings);
    const auto generation = assets.generation ? read_json(*assets.generation) : Json::object();
    const auto& text = field(config, "text_config");
    const auto& model = definition.at("model");
    const auto& vocab = model.at("vocab");
    const auto& raw_merges = model.at("merges");
    const auto& added = field(definition, "added_tokens");
    if (model.at("type") != "BPE" || !vocab.is_object() || !raw_merges.is_array() ||
        !(added.is_array() || added.is_null()))
        throw std::invalid_argument("invalid HF BPE tokenizer");

    auto* configured = first_integer(field(config, "vocab_size"));
    if (!configured)
        configured = first_integer(field(text, "vocab_size"));
    const auto vocabulary = configured ? checked_id(*configured, maximum_vocabulary + 1) : 0;
    std::vector<std::string> tokens(vocabulary);
    std::vector<std::int32_t> types(vocabulary, TokenType::unused);
    std::unordered_map<std::string, int> ids;
    ids.reserve(vocab.size() + added.size());
    const auto put = [&](const Json& value, std::string token, std::int32_t type) {
        if (token.empty())
            throw std::invalid_argument("empty HF vocabulary entry");
        const int id = checked_id(value, maximum_vocabulary);
        if (std::size_t(id) >= tokens.size()) {
            tokens.resize(id + 1);
            types.resize(id + 1, TokenType::unused);
        }
        ids.insert_or_assign(token, id);
        tokens[id] = std::move(token);
        types[id] = type;
    };
    for (const auto& entry : vocab.items())
        put(entry.value(), entry.key(), TokenType::normal);
    for (const auto& entry : added) {
        const auto token = entry.at("content").get<std::string>();
        const auto control = field(entry, "special") == true || token.starts_with("<|fim_") ||
                             token == "<|repo_name|>" || token == "<|file_sep|>" || token == "</s>";
        put(entry.at("id"), token, control ? TokenType::control : TokenType::user_defined);
    }
    if (tokens.empty())
        throw std::invalid_argument("empty HF vocabulary");
    for (std::size_t id = 0; id < tokens.size(); ++id)
        if (tokens[id].empty())
            tokens[id] = "[PAD" + std::to_string(id) + "]";

    std::vector<std::string> merges;
    merges.reserve(raw_merges.size());
    for (const auto& raw : raw_merges) {
        if (raw.is_string())
            merges.push_back(raw.get<std::string>());
        else if (raw.is_array() && raw.size() == 2)
            merges.push_back(raw[0].get<std::string>() + " " + raw[1].get<std::string>());
        else
            throw std::invalid_argument("invalid HF BPE merge");
    }

    const std::unique_ptr<gguf_context, decltype(&gguf_free)> metadata(gguf_init_empty(), gguf_free);
    if (!metadata)
        throw std::bad_alloc();
    gguf_set_val_str(metadata.get(), "general.architecture", "llama");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.model", "gpt2");
    gguf_set_val_str(metadata.get(), "tokenizer.ggml.pre", tokenizer_pre(config.value("model_type", ""), definition));
    set_strings(metadata.get(), "tokenizer.ggml.tokens", tokens);
    set_strings(metadata.get(), "tokenizer.ggml.merges", merges);
    gguf_set_arr_data(metadata.get(), "tokenizer.ggml.token_type", GGUF_TYPE_INT32, types.data(), types.size());

    int eos = -1;
    for (const auto role : {"bos", "eos", "unk", "pad"}) {
        const auto key = std::string(role) + "_token";
        const auto setting = ids.find(token_content(field(settings, key.c_str())));
        const auto id_key = key + "_id";
        int id = setting != ids.end() ? setting->second : -1;
        for (const auto* candidate : {&config, &text, &generation}) {
            if (id >= 0)
                break;
            if (const auto* value = first_integer(field(*candidate, id_key.c_str())))
                id = checked_id(*value, static_cast<int>(tokens.size()));
        }
        if (id < 0)
            continue;
        const auto gguf_key = "tokenizer.ggml." + (key == "pad_token"   ? std::string("padding_token_id")
                                                   : key == "unk_token" ? std::string("unknown_token_id")
                                                                        : id_key);
        gguf_set_val_u32(metadata.get(), gguf_key.c_str(), static_cast<std::uint32_t>(id));
        if (key == "eos_token")
            eos = id;
    }

    std::vector<std::uint32_t> ends;
    const auto add_end = [&](const Json& value) {
        if (!value.is_number_integer())
            return;
        const auto id = std::uint32_t(checked_id(value, static_cast<int>(tokens.size())));
        if (std::find(ends.begin(), ends.end(), id) == ends.end())
            ends.push_back(id);
    };
    for (const auto* candidate : {&generation, &config, &text, &settings}) {
        const auto& value = field(*candidate, "eos_token_id");
        if (value.is_array())
            for (const auto& end : value)
                add_end(end);
        else
            add_end(value);
    }
    if (eos >= 0)
        add_end(eos);
    if (ends.size() > 1 || (!ends.empty() && eos < 0))
        gguf_set_arr_data(metadata.get(), "tokenizer.ggml.eog_token_ids", GGUF_TYPE_UINT32, ends.data(), ends.size());

    const auto& bos_setting = field(settings, "add_bos_token");
    if (bos_setting.is_boolean() || definition.contains("post_processor"))
        gguf_set_val_bool(metadata.get(), "tokenizer.ggml.add_bos_token",
                          bos_setting.is_boolean() ? bos_setting.get<bool>()
                                                   : adds_bos(field(definition, "post_processor"),
                                                              token_content(field(settings, "bos_token"))));
    const auto& eos_setting = field(settings, "add_eos_token");
    if (eos_setting.is_boolean())
        gguf_set_val_bool(metadata.get(), "tokenizer.ggml.add_eos_token", eos_setting.get<bool>());
    set_templates(metadata.get(), assets.template_source, settings);

    std::vector<std::uint8_t> result(gguf_get_meta_size(metadata.get()));
    gguf_get_meta_data(metadata.get(), result.data());
    return result;
}

Tokenizer::Tokenizer(const std::string& path) {
    load_from_file(path);
    finish_init();
}

Tokenizer::Tokenizer(const std::vector<uint8_t>& gguf) {
    if (gguf.empty()) {
        throw std::runtime_error("embedded tokenizer GGUF is empty");
    }
    ggml_log_set(quiet_text_log, nullptr);
    context_ = mfq_text_load_buffer(gguf.data(), gguf.size());
    if (context_ == nullptr) {
        throw std::runtime_error("cannot initialize tokenizer from embedded GGUF metadata");
    }
    finish_init();
}

Tokenizer::~Tokenizer() { mfq_text_free(context_); }

int32_t Tokenizer::vocab_size() const { return mfq_text_vocab_n_tokens(vocab_); }

std::string Tokenizer::chat_template() const {
    const char* value = mfq_text_get_chat_template(context_, nullptr);
    return value == nullptr ? std::string() : std::string(value);
}

const mfq_text_context* Tokenizer::context() const { return context_; }

int32_t Tokenizer::bos_token() const { return mfq_text_vocab_bos(vocab_); }

int32_t Tokenizer::eos_token() const { return mfq_text_vocab_eos(vocab_); }

int32_t Tokenizer::eot_token() const { return mfq_text_vocab_eot(vocab_); }

int32_t Tokenizer::pad_token() const { return mfq_text_vocab_pad(vocab_); }

bool Tokenizer::add_bos() const { return mfq_text_vocab_get_add_bos(vocab_); }

bool Tokenizer::add_eos() const { return mfq_text_vocab_get_add_eos(vocab_); }

std::vector<int64_t> Tokenizer::tokenize(const std::string& text, bool parse_special, bool add_special) const {
    int32_t n = mfq_text_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()), nullptr, 0, add_special,
                                  parse_special);
    if (n == std::numeric_limits<int32_t>::min()) {
        throw std::runtime_error("tokenized prompt exceeds the tokenizer limit");
    }
    if (n == 0)
        return {};
    if (n > 0) {
        throw std::runtime_error("tokenizer returned an invalid sizing result");
    }
    std::vector<mfq_text_token> tokens(static_cast<size_t>(-n));
    n = mfq_text_tokenize(vocab_, text.data(), static_cast<int32_t>(text.size()), tokens.data(),
                          static_cast<int32_t>(tokens.size()), add_special, parse_special);
    if (n < 0) {
        throw std::runtime_error("tokenizer buffer sizing changed unexpectedly");
    }
    std::vector<int64_t> out;
    out.reserve(static_cast<size_t>(n));
    for (int32_t i = 0; i < n; ++i) {
        out.push_back(tokens[static_cast<size_t>(i)]);
    }
    return out;
}

int64_t Tokenizer::special_token_id(const std::string& text) const {
    const auto tokens = tokenize(text, true, false);
    if (tokens.size() != 1) {
        throw std::runtime_error("tokenizer does not map the required special token to one ID: " + text);
    }
    return tokens.front();
}

bool Tokenizer::is_eog(int64_t token) const {
    return mfq_text_vocab_is_eog(vocab_, static_cast<mfq_text_token>(token));
}

std::string Tokenizer::piece(int64_t token, bool special) const {
    char local[128];
    int32_t n = mfq_text_token_to_piece(vocab_, static_cast<mfq_text_token>(token), local,
                                        static_cast<int32_t>(sizeof(local)), 0, special);
    if (n >= 0)
        return std::string(local, local + n);
    std::string out(static_cast<size_t>(-n), '\0');
    n = mfq_text_token_to_piece(vocab_, static_cast<mfq_text_token>(token), out.data(),
                                static_cast<int32_t>(out.size()), 0, special);
    if (n < 0) {
        throw std::runtime_error("token piece buffer sizing changed unexpectedly");
    }
    out.resize(static_cast<size_t>(n));
    return out;
}

void Tokenizer::load_from_file(const std::string& path) {
    ggml_log_set(quiet_text_log, nullptr);
    context_ = mfq_text_load_file(path.c_str());
    if (context_ == nullptr) {
        throw std::runtime_error("cannot load tokenizer metadata from GGUF: " + path);
    }
}

void Tokenizer::finish_init() {
    vocab_ = mfq_text_get_vocab(context_);
    if (vocab_ == nullptr) {
        mfq_text_free(context_);
        context_ = nullptr;
        throw std::runtime_error("GGUF does not contain a tokenizer vocabulary");
    }
}

} // namespace tyloi::engine
