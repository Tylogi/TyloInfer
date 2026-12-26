#pragma once

#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>

namespace tyloi::engine::mtp {

// A conditional block has already paid for its whole draft. Compare the
// expected committed tokens across all lanes for two reusable graph widths.
inline int greedy_block_width(std::span<const std::int64_t> walks, int depth, std::optional<double> short_ms,
                              std::optional<double> full_ms, int available = -1, double tail_weight = 1.) {
    if (!(tail_weight >= 0. && tail_weight <= 1.))
        throw std::invalid_argument("invalid draft tail weight");
    if (depth <= 0 || walks.empty() || walks.size() % depth)
        throw std::invalid_argument("invalid greedy block dimensions");
    if (available == -1)
        available = depth;
    if (available < 1 || available > depth)
        throw std::invalid_argument("invalid remaining draft count");
    const int prefix = depth / 2;
    if (prefix == 0)
        return depth;
    double first = 0., extra = 0.;
    for (std::size_t start = 0; start < walks.size(); start += depth) {
        double reach = 1.;
        first += 1.;
        for (int i = 0; i < available; ++i) {
            const auto word = std::uint64_t(walks[start + i]);
            const auto probability = std::bit_cast<float>(std::uint32_t(word >> 32));
            if (!(probability > 0 && probability <= 1))
                throw std::runtime_error("invalid greedy draft probability");
            reach *= probability;
            (i < prefix ? first : extra) += reach;
        }
    }
    // Until both widths have run, interpolate between bandwidth-bound
    // (constant cost) and compute-bound (linear in rows) verification.
    const auto cost_ratio = short_ms && full_ms && *short_ms > 0. && *full_ms > 0.
                                ? *full_ms / *short_ms
                                : std::sqrt(double(depth + 1) / (prefix + 1));
    return first + extra * tail_weight >= first * cost_ratio ? depth : prefix;
}

} // namespace tyloi::engine::mtp
