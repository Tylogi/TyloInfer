#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>

namespace tyloi::text {
class Tokenizer;
}
namespace tyloi::text::grammar {
class Grammar;
}

namespace tyloi::engine {

struct SamplingParams {
    int32_t max_tokens = 4096;
    double temperature = 1.0;
    int32_t top_k = 100;
    double top_p = 0.95;
    double presence_penalty = 0.0;
    double frequency_penalty = 0.0;
    double repetition_penalty = 1.0;
    bool enable_thinking = true;
    bool enable_vision = true;
    bool enable_mtp = true;
    int32_t mtp_max_draft_tokens = 3;
    uint64_t seed = 0;
};

// Concrete, engine-owned grammar cursor; no caller-provided behavior.
class TokenConstraint {
  public:
    explicit TokenConstraint(std::unique_ptr<text::grammar::Grammar> grammar);
    ~TokenConstraint();

    TokenConstraint(const TokenConstraint&) = delete;
    TokenConstraint& operator=(const TokenConstraint&) = delete;

    bool allows(std::int64_t token);
    void apply(float* logits, std::size_t count);
    void accept(std::int64_t token);
    std::shared_ptr<TokenConstraint> clone() const;

  private:
    std::unique_ptr<text::grammar::Grammar> grammar_;
};

using TokenConstraintPtr = std::shared_ptr<TokenConstraint>;

TokenConstraintPtr make_grammar_constraint(const text::Tokenizer& tokenizer, const std::string& grammar);

} // namespace tyloi::engine
