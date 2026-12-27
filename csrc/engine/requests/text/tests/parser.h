#pragma once

#include "../../chat.h"
#include <memory>

namespace tyloi::test {

std::shared_ptr<const engine::ChatParserPlan> content_parser();
std::shared_ptr<const engine::ChatParserPlan> reasoning_parser();
std::shared_ptr<const engine::ChatParserPlan> tool_parser();

} // namespace tyloi::test
