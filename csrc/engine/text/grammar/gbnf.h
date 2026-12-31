#pragma once

#include "engine/text/tokenizer/vocab.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <string>
#include <string_view>

namespace tyloi::text::grammar {

class Grammar {
  public:
    static std::unique_ptr<Grammar> create(const Vocab& vocab, std::string_view grammar_str,
                                           std::string_view root = "root", bool lazy = false,
                                           std::span<const std::string> trigger_patterns = {},
                                           std::span<const TokenId> trigger_tokens = {});

    ~Grammar();

    Grammar(const Grammar&) = delete;
    Grammar& operator=(const Grammar&) = delete;

    std::int32_t vocab_size() const;
    std::unique_ptr<Grammar> clone() const;
    bool allows(TokenId token) const;
    void apply(float* logits, std::size_t count) const;
    void accept(TokenId token);

  private:
    struct Impl;
    explicit Grammar(std::unique_ptr<Impl> impl);

    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::text::grammar
