#pragma once

#include <cstdint>
#include <string_view>
#include <unordered_set>

namespace tyloi::models {

std::unordered_set<std::int64_t> stop_token_ids(std::string_view config, std::int64_t vocabulary);

} // namespace tyloi::models
