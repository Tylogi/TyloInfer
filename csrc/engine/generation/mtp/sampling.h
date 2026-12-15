#pragma once

#include "engine/generation/mtp/policy.h"
#include "engine/requests/sampling.h"
#include "engine/tensor/tensor.h"

#include <bit>
#include <cmath>
#include <cstdint>
#include <optional>
#include <span>
#include <stdexcept>
#include <functional>
#include <vector>

namespace tyloi::engine::mtp {

bool compact_sampling(const MfqSamplingParams& parameters, Device device) noexcept;

// A conditional block has already paid for its whole draft. Compare the
// expected committed tokens across all lanes for two reusable graph widths.
inline int greedy_block_width(std::span<const std::int64_t> walks, int depth,
        std::optional<double> short_ms, std::optional<double> full_ms) {
    if (depth <= 0 || walks.empty() || walks.size() % depth)
        throw std::invalid_argument("invalid greedy block dimensions");
    const int prefix = depth / 2;
    if (prefix == 0) return depth;
    double first = 0., extra = 0.;
    for (std::size_t start = 0; start < walks.size(); start += depth) {
        double reach = 1.;
        first += 1.;
        for (int i = 0; i < depth; ++i) {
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
        ? *full_ms / *short_ms : std::sqrt(double(depth + 1) / (prefix + 1));
    return first + extra >= first * cost_ratio ? depth : prefix;
}

inline void take_greedy_block(std::span<const std::int64_t> walk, std::int64_t vocabulary,
        std::vector<std::int32_t>& tokens, bool adapt_depth) {
    if (walk.empty()) throw std::invalid_argument("empty greedy draft block");
    double confidence = 1.0;
    for (std::size_t step = 0; step < walk.size(); ++step) {
        const auto word = std::uint64_t(walk[step]);
        const auto probability = std::bit_cast<float>(std::uint32_t(word >> 32));
        const auto token = std::uint32_t(word);
        if (token >= vocabulary || !(probability > 0 && probability <= 1))
            throw std::runtime_error("invalid greedy draft candidate");
        confidence *= probability;
        if (adapt_depth && ((step == 1 && confidence < 0.24) || (step == 3 && confidence < 0.40))) break;
        tokens.push_back(static_cast<std::int32_t>(token));
    }
}

void draw_conditional_block(const Tensor& edges, int depth, std::int64_t vocabulary,
    const MfqSamplingParams& parameters, const std::function<double()>& uniform,
    std::vector<std::int32_t>& tokens, std::vector<CompactDistribution>& proposals, bool adapt_depth = false);
std::vector<float> probabilities(const Tensor& logits, const MfqSamplingParams& parameters);
std::vector<CompactDistribution> compact_rows(
    const Tensor& logits, const MfqSamplingParams& parameters, bool force_compact = false);
// One parameter set per row. Read all rankings in one transfer.
std::vector<CompactDistribution> compact_rows(
    const Tensor& logits, std::span<const MfqSamplingParams> parameters);
std::vector<CompactDistribution> compact_rows_from_packed(
    const Tensor& packed, const MfqSamplingParams& parameters);

} // namespace tyloi::engine::mtp
