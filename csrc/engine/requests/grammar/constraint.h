#pragma once

#include "engine/requests/sampling.h"

#include <cstdint>
#include <span>
#include <string>
#include <string_view>

namespace tyloi::engine {

class Tokenizer;

enum class GrammarTriggerKind {
    token,
    word,
    pattern,
    pattern_full,
};

struct GrammarTrigger {
    GrammarTriggerKind kind = GrammarTriggerKind::word;
    std::string value;
    std::int32_t token = -1;
};

TokenConstraintPtr make_token_constraint(const Tokenizer& tokenizer, std::string_view grammar, bool lazy = false,
                                         std::span<const GrammarTrigger> triggers = {},
                                         std::string_view generation_prompt = {});

} // namespace tyloi::engine
