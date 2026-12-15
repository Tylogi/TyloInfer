#include "engine/generation/mtp/sampling.h"
#include "engine/ops/ops.h"

#include <algorithm>
#include <bit>
#include <cmath>
#include <numeric>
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

void take_greedy_block(const Tensor& packed, int depth, std::int64_t vocabulary, std::vector<std::int32_t>& tokens) {
    const auto walk = ops::read_integers(packed);
    if (depth < 1 || walk.size() != std::size_t(depth))
        throw std::invalid_argument("invalid greedy draft dimensions");
    double confidence = 1.0;
    for (int step = 0; step < depth; ++step) {
        const auto word = std::uint64_t(walk[step]);
        const auto probability = std::bit_cast<float>(std::uint32_t(word >> 32));
        const auto token = std::uint32_t(word);
        if (token >= vocabulary || !(probability > 0 && probability <= 1))
            throw std::runtime_error("invalid greedy draft candidate");
        confidence *= probability;
        if ((step == 1 && confidence < 0.24) || (step == 3 && confidence < 0.40)) break;
        tokens.push_back(static_cast<std::int32_t>(token));
    }
}

void draw_conditional_block(const Tensor& edges, int depth, std::int64_t vocabulary,
        const MfqSamplingParams& parameters, const std::function<double()>& uniform,
        std::vector<std::int32_t>& tokens, std::vector<CompactDistribution>& proposals, bool adapt_depth) {
    if (depth <= 0 || edges.dim() != 2 || edges.size(1) <= 0 || edges.size(1) > vocabulary ||
        edges.size(0) != 1 + (depth - 1) * edges.size(1) || parameters.top_k <= 0)
        throw std::invalid_argument("invalid conditional draft dimensions");
    // Each entry packs a float score and a vocabulary id. Keep the original
    // candidate index for the next transition even after ranking by score.
    const auto packed = ops::read_integers(edges);
    const int count = int(edges.size(1));
    const auto keep = std::min<int>(parameters.top_k, count);
    std::vector<float> scores(count), ranked(keep);
    std::vector<std::int64_t> ids(count), selected(keep);
    std::vector<int> order(count);
    double confidence = 1.0;
    std::size_t row = 0;
    for (int step = 0; step < depth; ++step) {
        for (int i = 0; i < count; ++i) {
            const auto word = std::uint64_t(packed[row * count + i]);
            scores[i] = std::bit_cast<float>(std::uint32_t(word >> 32));
            ids[i] = std::uint32_t(word);
            if (ids[i] >= vocabulary || !std::isfinite(scores[i]))
                throw std::runtime_error("invalid conditional draft candidate");
        }
        std::iota(order.begin(), order.end(), 0);
        std::partial_sort(order.begin(), order.begin() + keep, order.end(), [&](int a, int b) {
            return scores[a] == scores[b] ? ids[a] < ids[b] : scores[a] > scores[b];
        });
        for (int i = 0; i < keep; ++i) {
            ranked[i] = scores[order[i]];
            selected[i] = ids[order[i]];
        }
        if (adapt_depth) {
            // Decide before drawing. Reuse verification graphs at widths 2, 3 and the full window.
            double mass = 0;
            for (float score : scores) mass += std::exp(double(score - ranked.front()));
            confidence /= mass;
            if ((step == 1 && confidence < 0.34) || (step == 2 && confidence < 0.66)) break;
        }
        auto proposal = compact_distribution_from_topk(ranked.data(), selected.data(), keep,
            parameters.temperature, parameters.top_p);
        const auto token = sample_compact(proposal, uniform());
        tokens.push_back(token);
        proposals.push_back(std::move(proposal));
        row = 1 + std::size_t(step) * count + (std::find(ids.begin(), ids.end(), token) - ids.begin());
    }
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
