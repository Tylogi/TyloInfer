#pragma once

#include "engine/generation/mtp/policy.h"
#include "engine/requests/sampling.h"
#include "engine/tensor/tensor.h"

#include <span>
#include <functional>
#include <vector>

namespace tyloi::engine::mtp {

bool compact_sampling(const MfqSamplingParams& parameters, Device device) noexcept;
void take_greedy_block(const Tensor& packed, int depth, std::int64_t vocabulary, std::vector<std::int32_t>& tokens);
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
