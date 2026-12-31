#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

namespace tyloi::engine {

using TokenId = std::int32_t;
inline constexpr TokenId kNullToken = -1;

enum class VocabType {
    none = 0,
    spm = 1,
    bpe = 2,
    wpm = 3,
    ugm = 4,
    rwkv = 5,
    plamo2 = 6,
};

enum TokenAttr : std::uint32_t {
    kTokenAttrUndefined = 0,
    kTokenAttrUnknown = 1u << 0,
    kTokenAttrUnused = 1u << 1,
    kTokenAttrNormal = 1u << 2,
    kTokenAttrControl = 1u << 3,
    kTokenAttrUserDefined = 1u << 4,
    kTokenAttrByte = 1u << 5,
    kTokenAttrNormalized = 1u << 6,
    kTokenAttrLstrip = 1u << 7,
    kTokenAttrRstrip = 1u << 8,
    kTokenAttrSingleWord = 1u << 9,
};

enum class VocabPreType {
    default_pre = 0,
    meta_3 = 1,
    deepseek_llm = 2,
    deepseek_coder = 3,
    falcon = 4,
    mpt = 5,
    starcoder = 6,
    gpt2 = 7,
    refact = 8,
    command_r = 9,
    stablelm2 = 10,
    qwen2 = 11,
    olmo = 12,
    dbrx = 13,
    smaug = 14,
    poro = 15,
    chatglm3 = 16,
    chatglm4 = 17,
    viking = 18,
    jais = 19,
    tekken = 20,
    smollm = 21,
    codeshell = 22,
    bloom = 23,
    gpt3_finnish = 24,
    exaone = 25,
    chameleon = 26,
    minerva = 27,
    deepseek3_llm = 28,
    gpt4o = 29,
    superbpe = 30,
    trillion = 31,
    bailingmoe = 32,
    meta_4 = 33,
    pixtral = 34,
    seed_coder = 35,
    hunyuan = 36,
    kimi_k2 = 37,
    hunyuan_dense = 38,
    grok_2 = 39,
    granite_docling = 40,
    minimax_m2 = 41,
    afmoe = 42,
    solar_open = 43,
    youtu = 44,
    exaone_moe = 45,
    qwen35 = 46,
    tiny_aya = 47,
    joyai_llm = 48,
    jais2 = 49,
    gemma4 = 50,
    sarvam_moe = 51,
    minicpm5 = 52,
    whitespace = 53,
    granite_emb_multi = 54,
    mellum2 = 55,
};

struct GgufKeys;
struct GgufLoader;

class Vocab {
  public:
    struct TokenData {
        std::string text;
        float score;
        std::uint32_t attr;
    };

    struct NormalizerOptions {
        bool lowercase = true;
        bool strip_accents = true;
    };

    Vocab();
    ~Vocab();

    Vocab(const Vocab&) = delete;
    Vocab& operator=(const Vocab&) = delete;

    void load(GgufLoader& ml, const GgufKeys& kv);

    VocabType get_type() const;
    VocabPreType get_pre_type() const;

    std::uint32_t n_tokens() const;
    std::string type_name() const;

    bool is_normal(TokenId id) const;
    bool is_unknown(TokenId id) const;
    bool is_control(TokenId id) const;
    bool is_byte(TokenId id) const;
    bool is_user_defined(TokenId id) const;
    bool is_unused(TokenId id) const;
    bool is_eog(TokenId id) const;

    std::uint8_t token_to_byte(TokenId id) const;
    TokenId byte_to_token(std::uint8_t ch) const;
    TokenId text_to_token(const std::string& text) const;
    const TokenData& get_token_data(TokenId id) const;
    std::uint32_t token_get_attr(TokenId id) const;

    TokenId token_bos() const;
    TokenId token_eos() const;
    TokenId token_eot() const;
    TokenId token_unk() const;
    TokenId token_pad() const;

    bool get_add_space_prefix() const;
    bool get_add_bos() const;
    bool get_add_eos() const;
    bool get_ignore_merges() const;
    bool get_remove_extra_whitespaces() const;
    bool get_escape_whitespaces() const;
    bool get_treat_whitespace_as_suffix() const;
    const NormalizerOptions& get_normalizer_opts() const;

    int max_token_len() const;
    int find_bpe_rank(const std::string& token_left, const std::string& token_right) const;
    std::vector<char> get_precompiled_charsmap() const;

    std::vector<TokenId> tokenize(const std::string& raw_text, bool add_special, bool parse_special = false) const;
    std::string token_to_piece(TokenId token, bool special) const;
    const std::string& cached_piece(TokenId token) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::engine
