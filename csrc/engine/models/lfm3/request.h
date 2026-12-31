#pragma once

#include "config.h"
#include <string_view>

namespace tyloi::models::lfm3::d1 {

struct Request {
    std::vector<int> tokens;
    std::vector<int> groups;
    std::vector<int> slots;
    std::vector<int> candidates;
    int state_tokens;
    int iterations = 1;
    int warmup = 0;

    static Request parse(std::string_view payload);
    void validate(const Config& config) const;
};

} // namespace tyloi::models::lfm3::d1
