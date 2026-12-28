#pragma once

#include "capabilities.h"
#include "request.h"

#include <cstdint>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_set>
#include <vector>

namespace tyloi {
class ModelSource;
}
namespace tyloi::models {
struct DecisionSpec;
}

namespace tyloi::engine {

class MfqTokenizer;

// Engine-owned input preparation: template application, tokenization, and constraints.
class TextProcessor {
  public:
    static std::unique_ptr<TextProcessor> load(const ModelSource& source, const std::string& tokenizer_path,
                                               std::int32_t vocabulary, const std::string& model_type,
                                               const models::DecisionSpec* decision = nullptr);
    TextProcessor(const std::string& tokenizer_path, std::int32_t expected_vocabulary, std::string model_type);
    TextProcessor(const std::vector<std::uint8_t>& tokenizer_gguf, std::int32_t expected_vocabulary,
                  std::string model_type);
    ~TextProcessor();

    TextProcessor(const TextProcessor&) = delete;
    TextProcessor& operator=(const TextProcessor&) = delete;

    std::int32_t vocab_size() const;
    ChatTemplateCapabilities chat_template_capabilities() const;
    InferenceRequest prepare(InferenceInput input, std::int64_t max_context, std::string* rendered = nullptr) const;
    DecisionTokens prepare_decisions(const DecisionText&, std::int64_t max_context,
                                     std::string_view media_prompt = {}) const;
    bool supports_decisions() const noexcept;
    const MfqTokenizer& tokenizer() const;
    std::size_t count_tokens(const std::string& prompt) const;

    void prepare_duplex_session(const std::string& system_prompt, MfqDuplexSessionParams& parameters) const;
    void prepare_duplex_step(const std::string& text, MfqDuplexStepInput& step) const;
    std::string decode_token(std::int64_t token, bool special = false) const;
    std::string decode_tokens(const std::vector<std::int64_t>& tokens,
                              const std::unordered_set<std::int64_t>& excluded = {}) const;

  private:
    void configure_decision(const models::DecisionSpec& decision);
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::engine
