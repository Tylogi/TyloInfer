#include "chat_fixture.h"

#include "engine/text/chat/templates.h"
#include "engine/text/chat/syntax.h"

#include <utility>

namespace tyloi::test {

std::shared_ptr<const engine::ParserPlan> content_parser() {
    common_chat_parser_params params;
    params.parser = build_chat_peg_parser(
        [](common_chat_peg_builder& parser) { return parser.content(parser.rest()) + parser.end(); });
    return engine::make_chat_parser(std::move(params));
}

std::shared_ptr<const engine::ParserPlan> reasoning_parser() {
    common_chat_parser_params params;
    params.parser = build_chat_peg_parser([](common_chat_peg_builder& parser) {
        return parser.reasoning(parser.literal("a")) + parser.content(parser.rest()) + parser.end();
    });
    return engine::make_chat_parser(std::move(params));
}

std::shared_ptr<const engine::ParserPlan> tool_parser() {
    common_chat_parser_params params;
    params.parser = build_chat_peg_parser([](common_chat_peg_builder& parser) {
        return parser.tool_open(parser.tool_name(parser.literal("record")) + "[ARGS]") +
               parser.tool_args(parser.rest()) + parser.end();
    });
    return engine::make_chat_parser(std::move(params));
}

} // namespace tyloi::test
