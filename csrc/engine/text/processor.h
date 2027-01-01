#pragma once

#include "engine/requests/request.h"
#include "engine/requests/result.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <unordered_set>
#include <vector>

namespace tyloi {
class ModelSource;
}

namespace tyloi::text {

class Tokenizer;

// Engine-owned input preparation: template application, tokenization, and constraints.
class TextProcessor {
  public:
    static std::unique_ptr<TextProcessor> load(const ModelSource& source, const std::string& tokenizer_path,
                                               std::int32_t vocabulary);
    TextProcessor(const std::string& tokenizer_path, std::int32_t expected_vocabulary,
                  engine::ChatTemplateCapabilities capabilities = {});
    TextProcessor(const std::vector<std::uint8_t>& tokenizer_gguf, std::int32_t expected_vocabulary,
                  engine::ChatTemplateCapabilities capabilities = {});
    ~TextProcessor();

    TextProcessor(const TextProcessor&) = delete;
    TextProcessor& operator=(const TextProcessor&) = delete;

    std::int32_t vocab_size() const;
    engine::ChatTemplateCapabilities chat_template_capabilities() const;
    bool has_chat_template() const noexcept;
    engine::InferenceRequest prepare(engine::InferenceInput input, std::int64_t max_context,
                                     std::string* rendered = nullptr, bool capture_system = false) const;
    const Tokenizer& tokenizer() const;
    std::size_t count_tokens(const std::string& prompt) const;

    std::string decode_token(std::int64_t token, bool special = false) const;
    std::string decode_tokens(const std::vector<std::int64_t>& tokens,
                              const std::unordered_set<std::int64_t>& excluded = {}) const;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::text
