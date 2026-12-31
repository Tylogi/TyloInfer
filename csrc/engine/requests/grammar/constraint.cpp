#include "constraint.h"

#include "gbnf.h"
#include "engine/requests/strings.h"
#include "engine/requests/tokenizer/tokenizer.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::engine {

class GrammarConstraint {
  public:
    GrammarConstraint(const Tokenizer& tokenizer, std::string_view grammar, bool lazy,
                      std::span<const GrammarTrigger> triggers, std::string_view generation_prompt)
        : vocab_(mfq_text_get_vocab(tokenizer.context())), vocab_size_(tokenizer.vocab_size()) {
        if (vocab_ == nullptr || grammar.empty()) {
            throw std::invalid_argument("cannot create an empty grammar constraint");
        }

        std::vector<std::string> trigger_patterns;
        std::vector<mfq_text_token> trigger_tokens;
        trigger_patterns.reserve(triggers.size());
        trigger_tokens.reserve(triggers.size());
        for (const auto& trigger : triggers) {
            switch (trigger.kind) {
            case GrammarTriggerKind::word:
                trigger_patterns.push_back(strings::regex_escape(trigger.value));
                break;
            case GrammarTriggerKind::pattern:
                trigger_patterns.push_back(trigger.value);
                break;
            case GrammarTriggerKind::pattern_full: {
                const auto& pattern = trigger.value;
                trigger_patterns.push_back(pattern.empty() ? "^$"
                                                           : (pattern.front() == '^' ? "" : "^") + pattern +
                                                                 (pattern.back() == '$' ? "" : "$"));
                break;
            }
            case GrammarTriggerKind::token:
                trigger_tokens.push_back(trigger.token);
                break;
            }
        }

        std::vector<const char*> trigger_pattern_ptrs;
        trigger_pattern_ptrs.reserve(trigger_patterns.size());
        for (const auto& pattern : trigger_patterns) {
            trigger_pattern_ptrs.push_back(pattern.c_str());
        }
        const std::string grammar_str(grammar);
        grammar_ =
            mfq_text_grammar_init_impl(vocab_, grammar_str.c_str(), "root", lazy, trigger_pattern_ptrs.data(),
                                       trigger_pattern_ptrs.size(), trigger_tokens.data(), trigger_tokens.size());
        if (grammar_ == nullptr) {
            throw std::invalid_argument("failed to initialize grammar constraint");
        }
        if (!lazy && !generation_prompt.empty()) {
            for (const auto token : tokenizer.tokenize(std::string(generation_prompt), true)) {
                mfq_text_grammar_accept_impl(*grammar_, static_cast<mfq_text_token>(token));
            }
        }
    }

    ~GrammarConstraint() {
        if (grammar_ != nullptr)
            mfq_text_grammar_free_impl(grammar_);
    }

    GrammarConstraint(const GrammarConstraint&) = delete;
    GrammarConstraint& operator=(const GrammarConstraint&) = delete;

    std::shared_ptr<GrammarConstraint> clone() const {
        if (grammar_ == nullptr) {
            throw std::logic_error("cannot clone an uninitialized grammar constraint");
        }
        return std::shared_ptr<GrammarConstraint>(
            new GrammarConstraint(vocab_, vocab_size_, mfq_text_grammar_clone_impl(*grammar_)));
    }

    bool allows(std::int64_t token) {
        if (token < 0 || token >= vocab_size_)
            return false;
        mfq_text_token_data candidate{static_cast<mfq_text_token>(token), 0.0f, 0.0f};
        mfq_text_token_data_array candidates{&candidate, 1, -1, false};
        mfq_text_grammar_apply_impl(*grammar_, &candidates);
        return std::isfinite(candidate.logit);
    }

    void apply(float* logits, std::size_t count) {
        if (logits == nullptr || count != static_cast<std::size_t>(vocab_size_)) {
            throw std::invalid_argument("grammar logits do not match tokenizer vocabulary");
        }
        candidates_.resize(count);
        for (std::size_t index = 0; index < count; ++index) {
            candidates_[index] = {static_cast<mfq_text_token>(index), logits[index], 0.0f};
        }
        mfq_text_token_data_array candidates{candidates_.data(), candidates_.size(), -1, false};
        mfq_text_grammar_apply_impl(*grammar_, &candidates);
        bool has_candidate = false;
        for (std::size_t index = 0; index < count; ++index) {
            logits[index] = candidates_[index].logit;
            has_candidate = has_candidate || std::isfinite(logits[index]);
        }
        if (!has_candidate) {
            throw std::runtime_error("chat-template grammar rejected every token");
        }
    }

    void accept(std::int64_t token) {
        if (token < 0 || token >= vocab_size_) {
            throw std::out_of_range("grammar accepted token is out of range");
        }
        mfq_text_grammar_accept_impl(*grammar_, static_cast<mfq_text_token>(token));
    }

  private:
    GrammarConstraint(const mfq_text_vocab* vocab, std::int32_t vocab_size, mfq_text_grammar* grammar)
        : vocab_(vocab), vocab_size_(vocab_size), grammar_(grammar) {
        if (vocab_ == nullptr || vocab_size_ <= 0 || grammar_ == nullptr) {
            if (grammar_ != nullptr)
                mfq_text_grammar_free_impl(grammar_);
            throw std::invalid_argument("cannot clone an invalid grammar constraint");
        }
    }

    const mfq_text_vocab* vocab_ = nullptr;
    std::int32_t vocab_size_ = 0;
    mfq_text_grammar* grammar_ = nullptr;
    std::vector<mfq_text_token_data> candidates_;
};

TokenConstraintPtr make_token_constraint(const Tokenizer& tokenizer, std::string_view grammar, bool lazy,
                                         std::span<const GrammarTrigger> triggers, std::string_view generation_prompt) {
    if (grammar.empty())
        return {};
    return std::make_shared<TokenConstraint>(
        std::make_shared<GrammarConstraint>(tokenizer, grammar, lazy, triggers, generation_prompt));
}

TokenConstraintPtr make_grammar_constraint(const Tokenizer& tokenizer, const std::string& grammar) {
    return make_token_constraint(tokenizer, grammar);
}

TokenConstraint::TokenConstraint(std::shared_ptr<GrammarConstraint> implementation)
    : implementation_(std::move(implementation)) {
    if (!implementation_)
        throw std::invalid_argument("grammar cursor is empty");
}
bool TokenConstraint::allows(std::int64_t token) { return implementation_->allows(token); }
void TokenConstraint::apply(float* logits, std::size_t count) { implementation_->apply(logits, count); }
void TokenConstraint::accept(std::int64_t token) { implementation_->accept(token); }
std::shared_ptr<TokenConstraint> TokenConstraint::clone() const {
    return std::make_shared<TokenConstraint>(implementation_->clone());
}

} // namespace tyloi::engine
