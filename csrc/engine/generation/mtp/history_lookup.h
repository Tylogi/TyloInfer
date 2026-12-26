#pragma once

#include <algorithm>
#include <bit>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace tyloi::engine::mtp {

// One index per request. The caller owns the append-only committed history.
// Keep only offsets so a reallocation of the token vector is harmless.
class HistoryLookup {
  public:
    static bool eligible(bool greedy, bool penalties, bool constrained) noexcept {
        return greedy && !penalties && !constrained;
    }

    std::span<const std::int64_t> propose(std::span<const std::int64_t> history, std::size_t width,
                                          std::int64_t vocabulary) {
        if (!width || history.size() > std::numeric_limits<std::uint32_t>::max() || match > history.size() ||
            width > history.size() - match)
            return {};
        if (slots_.empty()) {
            // Bound memory even for a million-token prompt. Hash collisions
            // can only miss a proposal since the full suffix is checked below.
            slots_.assign(std::bit_ceil(std::min(history.size(), std::size_t{65536})), 0);
        }
        const auto slot = [&](std::size_t end) {
            std::uint64_t hash = 0;
            for (auto id : history.subspan(end - match, match))
                hash = (hash ^ std::uint64_t(id)) * 0x9e3779b97f4a7c15ULL;
            return (hash ^ (hash >> 32)) & (slots_.size() - 1);
        };
        const auto limit = history.size() - width;
        while (indexed_ < limit) {
            ++indexed_;
            slots_[slot(indexed_)] = static_cast<std::uint32_t>(indexed_);
        }
        const std::size_t end = slots_[slot(history.size())];
        if (end < match || end > limit || !std::ranges::equal(history.last(match), history.subspan(end - match, match)))
            return {};
        const auto proposal = history.subspan(end, width);
        if (std::ranges::any_of(proposal, [=](auto id) { return id < 0 || id >= vocabulary; }))
            return {};
        return proposal;
    }

  private:
    static constexpr std::size_t match = 6;
    std::size_t indexed_ = match - 1;
    std::vector<std::uint32_t> slots_;
};
} // namespace tyloi::engine::mtp
