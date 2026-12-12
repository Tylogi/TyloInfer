#include "engine/generation/mtp/sampling.h"
#include "engine/ops/ops.h"

#include <algorithm>
#include <cstdint>
#include <stdexcept>
#include <utility>

namespace tyloi::engine::mtp {
namespace {

std::vector<CompactDistribution> distributions(
        const std::pair<std::vector<float>, std::vector<std::int64_t>>& topk,
        const MfqSamplingParams& parameters) {
    const auto count = static_cast<std::size_t>(parameters.top_k);
    std::vector<CompactDistribution> result;
    result.reserve(topk.first.size() / count);
    for (std::size_t offset = 0; offset < topk.first.size(); offset += count) {
        result.push_back(compact_distribution_from_topk(
            topk.first.data() + offset, topk.second.data() + offset,
            parameters.top_k, parameters.temperature, parameters.top_p));
    }
    return result;
}

} // namespace

bool compact_sampling(const MfqSamplingParams& parameters, Device device) noexcept {
    return parameters.temperature > 0 && parameters.top_k > 1 &&
        parameters.top_k <= ops::compact_topk_limit(device);
}

std::vector<float> probabilities(const Tensor& logits, const MfqSamplingParams& parameters) {
    return distribution(ops::read_floats(logits), parameters.temperature,
                        parameters.top_k, parameters.top_p);
}

std::vector<CompactDistribution> compact_rows(
        const Tensor& logits, const MfqSamplingParams& parameters, bool force_compact) {
    return distributions(ops::read_topk(logits, parameters.top_k, force_compact), parameters);
}

std::vector<CompactDistribution> compact_rows(
        const Tensor& logits, std::span<const MfqSamplingParams> parameters) {
    if (parameters.empty() || logits.dim() != 2 || std::size_t(logits.size(0)) != parameters.size())
        throw std::invalid_argument("compact sampling rows differ from request parameters");
    const auto count = std::ranges::max(parameters, {}, &MfqSamplingParams::top_k).top_k;
    if (std::ranges::any_of(parameters, [](const auto& value) { return value.top_k < 1; }))
        throw std::invalid_argument("compact sampling rows require a positive top-k");
    const auto [values, tokens] = ops::read_topk(logits, count, true);
    std::vector<CompactDistribution> result;
    result.reserve(parameters.size());
    for (std::size_t i = 0; i < parameters.size(); ++i) {
        const auto offset = i * count;
        result.push_back(compact_distribution_from_topk(values.data() + offset, tokens.data() + offset,
            parameters[i].top_k, parameters[i].temperature, parameters[i].top_p));
    }
    return result;
}

std::vector<CompactDistribution> compact_rows_from_packed(
        const Tensor& packed, const MfqSamplingParams& parameters) {
    return distributions(ops::unpack_topk(packed, parameters.top_k), parameters);
}

} // namespace tyloi::engine::mtp
