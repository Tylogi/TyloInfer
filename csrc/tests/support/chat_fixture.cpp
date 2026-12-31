#include "chat_fixture.h"

#include "engine/text/chat/syntax.h"

#include <utility>

namespace tyloi::test {

std::shared_ptr<const text::chat::ParserPlan> content_parser() {
    text::chat::common_chat_parser_params params;
    params.parser = text::chat::build_chat_peg_parser(
        [](text::chat::common_chat_peg_builder& parser) { return parser.content(parser.rest()) + parser.end(); });
    return std::make_shared<const text::chat::ParserPlan>(text::chat::ParserPlan{std::move(params)});
}

std::shared_ptr<const text::chat::ParserPlan> reasoning_parser() {
    text::chat::common_chat_parser_params params;
    params.parser = text::chat::build_chat_peg_parser([](text::chat::common_chat_peg_builder& parser) {
        return parser.reasoning(parser.literal("a")) + parser.content(parser.rest()) + parser.end();
    });
    return std::make_shared<const text::chat::ParserPlan>(text::chat::ParserPlan{std::move(params)});
}

std::shared_ptr<const text::chat::ParserPlan> tool_parser() {
    text::chat::common_chat_parser_params params;
    params.parser = text::chat::build_chat_peg_parser([](text::chat::common_chat_peg_builder& parser) {
        return parser.tool_open(parser.tool_name(parser.literal("record")) + "[ARGS]") +
               parser.tool_args(parser.rest()) + parser.end();
    });
    return std::make_shared<const text::chat::ParserPlan>(text::chat::ParserPlan{std::move(params)});
}

} // namespace tyloi::test
