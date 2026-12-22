#pragma once
#include <cstdint>

namespace tyloi::cuda {
struct RouteGroup {
    std::int64_t expert;
    std::int32_t slots[8];
    int count;
};
} // namespace tyloi::cuda
