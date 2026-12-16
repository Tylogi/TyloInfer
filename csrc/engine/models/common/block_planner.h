#pragma once

#include <cstdint>
#include <span>

namespace tyloi::models {

// Optional policy for greedy block predictors.
struct BlockPlanner {
    virtual ~BlockPlanner() = default;
    virtual int initial_width(int maximum, int lanes) const noexcept = 0;
    virtual int verification_width(std::span<const std::int64_t> walk, int remaining,
                                   double short_ms, double full_ms,
                                   std::uint64_t prefix_hits, std::uint64_t prefix_trials) const noexcept = 0;
};

} // namespace tyloi::models
