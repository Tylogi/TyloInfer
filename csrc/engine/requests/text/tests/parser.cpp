#include "parser.h"

#include "../parser.h"
#include "../chat/chat-peg-parser.h"

#include <utility>

namespace tyloi::test {

std::shared_ptr<const engine::ChatParserPlan> content_parser() {
    common_chat_parser_params params;
    params.parser = build_chat_peg_parser(
        [](common_chat_peg_builder& parser) { return parser.content(parser.rest()) + parser.end(); });
    return engine::make_chat_parser(std::move(params));
}

std::shared_ptr<const engine::ChatParserPlan> reasoning_parser() {
    common_chat_parser_params params;
    params.parser = build_chat_peg_parser([](common_chat_peg_builder& parser) {
        return parser.reasoning(parser.literal("a")) + parser.content(parser.rest()) + parser.end();
    });
    return engine::make_chat_parser(std::move(params));
}

std::shared_ptr<const engine::ChatParserPlan> tool_parser() {
    common_chat_parser_params params;
    params.parser = build_chat_peg_parser([](common_chat_peg_builder& parser) {
        return parser.tool_open(parser.tool_name(parser.literal("record")) + "[ARGS]") +
               parser.tool_args(parser.rest()) + parser.end();
    });
    return engine::make_chat_parser(std::move(params));
}

} // namespace tyloi::test
