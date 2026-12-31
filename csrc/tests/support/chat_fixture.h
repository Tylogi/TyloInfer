#pragma once

#include "engine/requests/chat.h"
#include <memory>

namespace tyloi::test {

std::shared_ptr<const text::chat::ParserPlan> content_parser();
std::shared_ptr<const text::chat::ParserPlan> reasoning_parser();
std::shared_ptr<const text::chat::ParserPlan> tool_parser();

} // namespace tyloi::test
