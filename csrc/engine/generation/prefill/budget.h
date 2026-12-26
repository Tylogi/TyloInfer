#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <stdexcept>

namespace tyloi::engine {

inline constexpr int64_t max_prefill_compute_chunk = 8192;

struct PrefillWorkspaceBytes {
    std::size_t ordinary = 0;
    std::size_t loanable = 0;
    std::size_t contiguous_scratch = 0;
};

inline std::size_t prefill_budget_add(std::size_t a, std::size_t b) {
    return a > std::numeric_limits<std::size_t>::max() - b ? std::numeric_limits<std::size_t>::max() : a + b;
}

inline std::size_t prefill_budget_mul(std::size_t a, std::size_t b) {
    return b && a > std::numeric_limits<std::size_t>::max() / b ? std::numeric_limits<std::size_t>::max() : a * b;
}

// Select before allocating or borrowing. Transfer rings and persistent state
// have first claim on memory; only the remaining budget can grow the tile.
// A zero result means even the minimum tile cannot fit, never an OOM retry.
inline int64_t select_prefill_chunk(int64_t tokens, int64_t limit, std::size_t available, std::size_t fixed_bytes,
                                    std::size_t row_bytes) {
    if (tokens <= 0 || limit <= 0 || row_bytes == 0)
        throw std::invalid_argument("invalid prefill workspace geometry");
    const auto wanted = std::min({tokens, limit, max_prefill_compute_chunk});
    const auto rows = available > fixed_bytes ? (available - fixed_bytes) / row_bytes : 0;
    auto selected = static_cast<int64_t>(std::min<std::size_t>(wanted, rows));
    if (selected == wanted)
        return selected;
    const auto minimum = std::min<int64_t>(wanted, 256);
    if (selected < minimum)
        return 0;
    return selected / 256 * 256;
}

// Cache allocation can grow in steps as a chunk crosses a boundary. Check
// the demand for each candidate, including candidates below the full span.
template <class Fits> std::int64_t select_prefill_chunk(std::int64_t wanted, Fits fits) {
    if (wanted <= 0)
        throw std::invalid_argument("invalid prefill workspace geometry");
    wanted = std::min(wanted, max_prefill_compute_chunk);
    if (fits(wanted))
        return wanted;
    constexpr std::int64_t alignment = 256;
    for (auto rows = (wanted - 1) / alignment * alignment; rows > 0; rows -= alignment)
        if (fits(rows))
            return rows;
    return 0;
}

} // namespace tyloi::engine
