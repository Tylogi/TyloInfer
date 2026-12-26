#pragma once

#include "plugins/mtp/block_width.h"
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

inline void take_greedy_block(std::span<const std::int64_t> walk, std::int64_t vocabulary,
                              std::vector<std::int32_t>& tokens, bool adapt_depth) {
    if (walk.empty())
        throw std::invalid_argument("empty greedy draft block");
    double confidence = 1.0;
    for (std::size_t step = 0; step < walk.size(); ++step) {
        const auto word = std::uint64_t(walk[step]);
        const auto probability = std::bit_cast<float>(std::uint32_t(word >> 32));
        const auto token = std::uint32_t(word);
        if (token >= vocabulary || !(probability > 0 && probability <= 1))
            throw std::runtime_error("invalid greedy draft candidate");
        confidence *= probability;
        if (adapt_depth && ((step == 1 && confidence < 0.24) || (step == 3 && confidence < 0.40)))
            break;
        tokens.push_back(static_cast<std::int32_t>(token));
    }
}

void draw_conditional_block(const Tensor& edges, int depth, std::int64_t vocabulary,
                            const MfqSamplingParams& parameters, const std::function<double()>& uniform,
                            std::vector<std::int32_t>& tokens, std::vector<CompactDistribution>& proposals,
                            bool adapt_depth = false);
std::vector<float> probabilities(const Tensor& logits, const MfqSamplingParams& parameters);
std::vector<CompactDistribution> compact_rows(const Tensor& logits, const MfqSamplingParams& parameters,
                                              bool force_compact = false);
// One parameter set per row. Read all rankings in one transfer.
std::vector<CompactDistribution> compact_rows(const Tensor& logits, std::span<const MfqSamplingParams> parameters);
std::vector<CompactDistribution> compact_rows_from_packed(const Tensor& packed, const MfqSamplingParams& parameters);

} // namespace tyloi::engine::mtp
