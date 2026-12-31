#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <vector>

struct mfq_text_context;
struct mfq_text_vocab;

namespace tyloi::engine {

// GGUF tokenizer.ggml.token_type values.
struct TokenType {
    static constexpr std::int32_t undefined = 0;
    static constexpr std::int32_t normal = 1;
    static constexpr std::int32_t unknown = 2;
    static constexpr std::int32_t control = 3;
    static constexpr std::int32_t user_defined = 4;
    static constexpr std::int32_t unused = 5;
    static constexpr std::int32_t byte = 6;
};

struct HfTokenizerAssets {
    std::vector<std::byte> config;
    std::vector<std::byte> definition;
    std::vector<std::byte> settings;
    std::optional<std::vector<std::byte>> generation;
    std::optional<std::vector<std::byte>> template_source;
};

std::vector<std::uint8_t> hf_tokenizer_gguf(const HfTokenizerAssets& assets);

class Tokenizer {
  public:
    explicit Tokenizer(const std::string& path);
    explicit Tokenizer(const std::vector<uint8_t>& gguf);
    ~Tokenizer();

    Tokenizer(const Tokenizer&) = delete;
    Tokenizer& operator=(const Tokenizer&) = delete;

    int32_t vocab_size() const;
    std::string chat_template() const;
    const mfq_text_context* context() const;
    int32_t bos_token() const;
    int32_t eos_token() const;
    int32_t eot_token() const;
    int32_t pad_token() const;
    bool add_bos() const;
    bool add_eos() const;
    std::vector<int64_t> tokenize(const std::string& text, bool parse_special, bool add_special = false) const;
    int64_t special_token_id(const std::string& text) const;
    bool is_eog(int64_t token) const;
    std::string piece(int64_t token, bool special = false) const;

  private:
    void load_from_file(const std::string& path);
    void finish_init();

    mfq_text_context* context_ = nullptr;
    const mfq_text_vocab* vocab_ = nullptr;
};

} // namespace tyloi::engine
