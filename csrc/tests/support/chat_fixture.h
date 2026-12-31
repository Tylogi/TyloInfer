#pragma once

#include "engine/requests/chat.h"
#include <memory>

namespace tyloi::test {

std::shared_ptr<const engine::ParserPlan> content_parser();
std::shared_ptr<const engine::ParserPlan> reasoning_parser();
std::shared_ptr<const engine::ParserPlan> tool_parser();

} // namespace tyloi::test
