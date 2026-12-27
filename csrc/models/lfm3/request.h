#pragma once

#include "config.h"
#include <string_view>

namespace mfq::models::lfm3::d1 {

struct Request {
    std::vector<int> tokens;
    std::vector<int> groups;
    std::vector<int> slots;
    std::vector<int> candidates;
    int state_tokens;
    int iterations;
    int warmup;

    static Request parse(std::string_view payload, const Config& config);
};

} // namespace mfq::models::lfm3::d1
