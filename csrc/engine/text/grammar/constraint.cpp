#include "constraint.h"

#include "gbnf.h"
#include "engine/text/tokenizer/tokenizer.h"
#include "engine/util/strings.h"

#include <cmath>
#include <cstdint>
#include <memory>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::text::grammar {

engine::TokenConstraintPtr make_token_constraint(const Tokenizer& tokenizer, std::string_view grammar, bool lazy,
                                                 std::span<const GrammarTrigger> triggers,
                                                 std::string_view generation_prompt) {
    if (grammar.empty())
        return {};

    std::vector<std::string> trigger_patterns;
    std::vector<TokenId> trigger_tokens;
    trigger_patterns.reserve(triggers.size());
    trigger_tokens.reserve(triggers.size());
    for (const auto& trigger : triggers) {
        switch (trigger.kind) {
        case GrammarTriggerKind::word:
            trigger_patterns.push_back(util::regex_escape(trigger.value));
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

    auto compiled = Grammar::create(tokenizer.vocab(), grammar, "root", lazy, trigger_patterns, trigger_tokens);
    if (!compiled) {
        throw std::invalid_argument("failed to initialize grammar constraint");
    }
    if (!lazy && !generation_prompt.empty()) {
        for (const auto token : tokenizer.tokenize(std::string(generation_prompt), true)) {
            compiled->accept(static_cast<TokenId>(token));
        }
    }
    return std::make_shared<engine::TokenConstraint>(std::move(compiled));
}

} // namespace tyloi::text::grammar

namespace tyloi::engine {

TokenConstraintPtr make_grammar_constraint(const text::Tokenizer& tokenizer, const std::string& grammar) {
    return text::grammar::make_token_constraint(tokenizer, grammar);
}

TokenConstraint::TokenConstraint(std::unique_ptr<text::grammar::Grammar> grammar) : grammar_(std::move(grammar)) {
    if (!grammar_)
        throw std::invalid_argument("grammar cursor is empty");
}

TokenConstraint::~TokenConstraint() = default;

bool TokenConstraint::allows(std::int64_t token) {
    if (token < 0 || token >= grammar_->vocab_size())
        return false;
    return grammar_->allows(static_cast<text::TokenId>(token));
}

void TokenConstraint::apply(float* logits, std::size_t count) {
    if (logits == nullptr || count != static_cast<std::size_t>(grammar_->vocab_size())) {
        throw std::invalid_argument("grammar logits do not match tokenizer vocabulary");
    }
    grammar_->apply(logits, count);
    bool has_candidate = false;
    for (std::size_t index = 0; index < count; ++index) {
        if (std::isfinite(logits[index])) {
            has_candidate = true;
            break;
        }
    }
    if (!has_candidate) {
        throw std::runtime_error("chat-template grammar rejected every token");
    }
}

void TokenConstraint::accept(std::int64_t token) {
    if (token < 0 || token >= grammar_->vocab_size()) {
        throw std::out_of_range("grammar accepted token is out of range");
    }
    grammar_->accept(static_cast<text::TokenId>(token));
}

std::shared_ptr<TokenConstraint> TokenConstraint::clone() const {
    return std::make_shared<TokenConstraint>(grammar_->clone());
}

} // namespace tyloi::engine
