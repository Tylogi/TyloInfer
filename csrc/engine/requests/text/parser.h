#pragma once

#include "../constraint.h"

struct common_chat_params;
struct common_chat_parser_params;

namespace tyloi::engine {

class MfqTokenizer;
struct ChatParserPlan;

std::shared_ptr<const ChatParserPlan> make_chat_parser(common_chat_parser_params params);
MfqTokenConstraintPtr make_chat_token_constraint(const MfqTokenizer& tokenizer, const common_chat_params& params);

} // namespace tyloi::engine
