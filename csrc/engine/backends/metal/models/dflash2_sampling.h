#pragma once

#include "engine/models/common/mtp.h"
#include <algorithm>
#include <array>
#include <cmath>
#include <numeric>

namespace tyloi::metal::dflash2 {

using Distribution = engine::mtp::CompactDistribution;

// A lane's previous tree predicts the value of the next verification rows.
// Decisions on how many draws to keep must not see those draws themselves.
struct SampleHistory {
    std::array<float, 16> curve{};
    std::array<double, 7> hits{}, trials{};
    int rows = 0;

    double acceptance(int position, double peak) const {
        // Start with a confidence prior. Track reach-conditional outcomes
        // even when the policy changes the number of rows between cycles.
        constexpr double offsets[]{0., -.35, -.8, -.75, -.75, -.85, -.45};
        const double q = std::clamp(peak, .001, .999);
        const double prior = 1. / (1. + std::exp(-.7 * std::log(q / (1. - q)) - offsets[position]));
        return (hits[position] + 8 * prior) / (trials[position] + 8);
    }
    void record(int position, bool hit) {
        hits[position] = .94 * hits[position] + hit;
        trials[position] = .94 * trials[position] + 1;
    }
};

struct Draw {
    int parent, position, token;
    Distribution proposal;
};

// Each sibling uses the draft distribution conditioned on all earlier draws
// having been removed. A rejection also changes the target for its siblings.
inline int select_child(Distribution target, std::span<const Draw> draws, int parent,
                        const std::function<double()>& uniform, SampleHistory& history) {
    bool first = true;
    for (const auto& draw : draws) {
        if (draw.parent != parent)
            continue;
        const double p = target.probability(draw.token);
        const double q = draw.proposal.probability(draw.token);
        if (!(q > 0))
            throw std::logic_error("DFlash2 sampled an empty proposal");
        const bool accepted = uniform() * q < p;
        if (first)
            history.record(draw.position, accepted);
        first = false;
        if (accepted)
            return draw.token;
        target = engine::mtp::positive_residual(target, draw.proposal);
    }
    return engine::mtp::sample_compact(target, uniform());
}

inline models::MtpTree sampled_tree(int anchor, const models::MtpTreeInput& input, std::span<const std::uint32_t> ids,
                                    std::span<const float> scores, const std::shared_ptr<SampleHistory>& history) {
    constexpr int choices = 16;
    if (!history || !input.uniform || !(input.temperature > 0.) || input.depth < 1 || input.depth > 7 ||
        input.rows < 2 || input.rows > input.depth + 1 || ids.size() != choices * input.depth ||
        scores.size() != ids.size() * choices)
        throw std::invalid_argument("invalid sampled DFlash2 tree");
    models::MtpTree result{{anchor}, {-1}, {1.f}};
    struct Frontier {
        int position, slot;
        double remaining;
        std::array<bool, choices> used{};
    };
    std::array<Frontier, 16> nodes{};
    nodes[0] = {0, 0, 1.};
    std::vector<Draw> draws;
    draws.reserve(input.rows - 1);
    std::array<float, 16> curve{1.f};
    for (int row = 1; row < input.rows; ++row) {
        // Choose a parent before sampling its next child. Selection is
        // predictable given the earlier draws, including any older siblings.
        int parent = -1;
        double best = -1.;
        for (int i = 0; i < row; ++i) {
            const auto& node = nodes[i];
            if (node.position >= input.depth)
                continue;
            const auto edge = scores.subspan((node.position * choices + node.slot) * choices, choices);
            double peak = -INFINITY;
            for (int j = 0; j < choices; ++j)
                if (!node.used[j])
                    peak = std::max(peak, double(edge[j]));
            if (!std::isfinite(peak))
                continue;
            double total = 0.;
            for (int j = 0; j < choices; ++j)
                if (!node.used[j])
                    total += std::exp((edge[j] - peak) / input.temperature);
            const auto value = node.remaining * history->acceptance(node.position, 1. / total);
            if (value > best) {
                best = value;
                parent = i;
            }
        }
        if (parent < 0)
            throw std::runtime_error("DFlash2 candidate tree is empty");
        auto& node = nodes[parent];
        const auto edge = scores.subspan((node.position * choices + node.slot) * choices, choices);
        const auto tokens = ids.subspan(node.position * choices, choices);
        std::array<int, choices> order{};
        std::iota(order.begin(), order.end(), 0);
        std::sort(order.begin(), order.end(), [&](int i, int j) { return tokens[i] < tokens[j]; });
        double peak = -INFINITY;
        for (int j : order)
            if (!node.used[j])
                peak = std::max(peak, double(edge[j]));
        Distribution q;
        double total = 0.;
        for (int j : order)
            if (!node.used[j]) {
                const float mass = float(std::exp((edge[j] - peak) / input.temperature));
                if (mass > 0) {
                    q.tokens.push_back(int(tokens[j]));
                    q.probabilities.push_back(mass);
                    total += mass;
                }
            }
        for (auto& prob : q.probabilities)
            prob = float(prob / total);
        const int token = engine::mtp::sample_compact(q, input.uniform());
        const int slot = int(std::find(tokens.begin(), tokens.end(), token) - tokens.begin());
        node.used[slot] = true;
        node.remaining -= best;
        nodes[row] = {node.position + 1, slot, best};
        curve[row] = float(best);
        draws.push_back({parent, node.position, token, std::move(q)});
        result.tokens.push_back(token);
        result.parents.push_back(parent);
        result.reach.push_back(row < history->rows ? history->curve[row] : 1.f);
    }
    history->curve = curve;
    history->rows = input.rows;
    result.sample = [draws = std::move(draws), history](std::span<const Distribution> target,
                                                        const std::function<double()>& uniform) {
        if (target.empty() || target.size() > draws.size() + 1)
            throw std::logic_error("invalid sampled verification width");
        const auto kept = std::span(draws).first(target.size() - 1);
        std::vector<std::int32_t> selected(target.size(), -1);
        int node = 0;
        for (;;) {
            selected[node] = select_child(target[node], kept, node, uniform, *history);
            const auto child = std::find_if(
                kept.begin(), kept.end(), [&](const auto& d) { return d.parent == node && d.token == selected[node]; });
            if (child == kept.end())
                break;
            node = 1 + int(child - kept.begin());
        }
        return selected;
    };
    return result;
}

} // namespace tyloi::metal::dflash2
