#pragma once

#include "engine/models/common/mtp.h"
#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <map>
#include <span>
#include <vector>

namespace tyloi::engine::mtp {
class TreeLookup {
public:
    void append(std::span<const std::int64_t> tokens) {
        for (auto token : tokens) {
            tokens_.push_back(static_cast<std::int32_t>(token));
            if (tokens_.size() >= 3) endings_[suffix()].push_back(tokens_.size());
        }
    }

    models::MtpTreeInput propose(int depth, int rows) const {
        models::MtpTreeInput result{depth, rows, {}, {}};
        if (tokens_.size() < 4) return result;
        const auto& ends = endings_.at(suffix());
        std::size_t best = 2, end = 0;
        const auto limit = std::min<std::size_t>(tokens_.size() - 1, 64);
        for (auto it = std::next(ends.rbegin()); it != ends.rend(); ++it) {
            const auto candidate = *it;
            std::size_t length = 3;
            while (length < std::min(limit, candidate) &&
                tokens_[candidate - length - 1] == tokens_[tokens_.size() - length - 1]) ++length;
            if (length > best) { best = length; end = candidate; }
            if (best == limit) break;
        }
        if (!end) return result;
        const auto count = std::min<std::size_t>(depth, tokens_.size() - end);
        result.lookup.assign(tokens_.begin() + end, tokens_.begin() + end + count);
        // Splash LookupAcceptance's greedy prior, through DFlash2's seven positions.
        static constexpr std::array<float, 4> rates[6][4] = {
            {{0.966F, 0.214F, 0.125F, 0.648F}, {0.973F, 0.307F, 0.232F, 0.709F}, {0.980F, 0.516F, 0.559F, 0.787F}, {0.979F, 0.652F, 0.732F, 0.830F}},
            {{0.975F, 0.249F, 0.153F, 0.749F}, {0.980F, 0.349F, 0.276F, 0.798F}, {0.985F, 0.564F, 0.614F, 0.857F}, {0.984F, 0.694F, 0.775F, 0.888F}},
            {{0.981F, 0.307F, 0.163F, 0.812F}, {0.985F, 0.419F, 0.292F, 0.851F}, {0.989F, 0.634F, 0.633F, 0.897F}, {0.988F, 0.753F, 0.789F, 0.920F}},
            {{0.987F, 0.327F, 0.220F, 0.867F}, {0.990F, 0.441F, 0.374F, 0.896F}, {0.992F, 0.655F, 0.714F, 0.929F}, {0.992F, 0.770F, 0.844F, 0.946F}},
            {{0.995F, 0.648F, 0.439F, 0.935F}, {0.996F, 0.750F, 0.624F, 0.950F}, {0.997F, 0.878F, 0.874F, 0.967F}, {0.997F, 0.927F, 0.937F, 0.975F}},
            {{0.999F, 0.955F, 0.859F, 0.993F}, {1.000F, 0.972F, 0.928F, 0.995F}, {1.000F, 0.988F, 0.982F, 0.997F}, {1.000F, 0.993F, 0.992F, 0.997F}}};
        const auto length_bucket = std::bit_width(best) - 2;
        for (std::size_t row = 0; row < count; ++row)
            result.lookup_rates.push_back(rates[length_bucket][std::bit_width(row)]);
        return result;
    }

private:
    std::array<std::int32_t, 3> suffix() const {
        const auto end = tokens_.size();
        return {tokens_[end - 3], tokens_[end - 2], tokens_[end - 1]};
    }
    std::vector<std::int32_t> tokens_;
    std::map<std::array<std::int32_t, 3>, std::vector<std::size_t>> endings_;
};

class TreeBudget {
public:
    void choose(std::span<models::MtpTree> trees, bool calibrated = false, bool price_wide_rows = false,
        std::span<const double> weights = {}) const {
        const int lanes = static_cast<int>(trees.size());
        if (lanes == 0 || lanes > static_cast<int>(costs_.size())) return;
        const auto& cost = costs_[lanes - 1];
        const bool probe = !calibrated && (cost.samples < 4 || cost.samples % 16 == 15);
        if (probe && !price_wide_rows) return;
        const auto step_cost = [&](int rows) {
            if (calibrated) return row_bucket_price(lanes, rows);
            return price(cost, lanes, rows) * wide_row_factor(price_wide_rows, rows);
        };
        // Splash StepCosts pools the next row of every lane by path reach,
        // then chooses the prefix with the most expected tokens per cost.
        std::array<std::size_t, 8> kept{}, best{};
        kept.fill(1);
        best = kept;
        double tokens = lanes;
        if (!weights.empty()) {
            tokens = 0.;
            for (double weight : weights) tokens += weight;
        }
        double rate = tokens / step_cost(lanes);
        for (int rows = lanes + 1;; ++rows) {
            int next = -1;
            double best_value = 0.;
            for (int lane = 0; lane < lanes; ++lane) {
                if (kept[lane] >= trees[lane].reach.size()) continue;
                const double value = trees[lane].reach[kept[lane]] * (weights.empty() ? 1. : weights[lane]);
                if (next < 0 || value > best_value || (value == best_value && kept[lane] < kept[next])) {
                    next = lane;
                    best_value = value;
                }
            }
            if (next < 0) break;
            ++kept[next];
            tokens += best_value;
            const double candidate = tokens / step_cost(rows);
            if (candidate > rate) { rate = candidate; best = kept; }
        }
        for (int lane = 0; lane < lanes; ++lane) {
            trees[lane].tokens.resize(best[lane]);
            trees[lane].parents.resize(best[lane]);
            trees[lane].reach.resize(best[lane]);
        }
    }

    void observe(int lanes, int rows, double ms, bool price_wide_rows = false) {
        if (lanes < 1 || lanes > static_cast<int>(costs_.size()) || ms <= 0.0) return;
        auto& c = costs_[lanes - 1];
        const double normalized_ms = ms / wide_row_factor(price_wide_rows, rows);
        const double wall = c.samples ? std::min(normalized_ms, 2.0 * price(c, lanes, rows)) : normalized_ms;
        constexpr double decay = .95;
        ++c.samples;
        c.weight = c.weight * decay + 1.0;
        c.rows = c.rows * decay + rows;
        c.rows_squared = c.rows_squared * decay + double(rows) * rows;
        c.wall = c.wall * decay + wall;
        c.rows_wall = c.rows_wall * decay + rows * wall;
    }

private:
    struct Cost {
        int samples = 0;
        double weight = 0.0, rows = 0.0, rows_squared = 0.0, wall = 0.0, rows_wall = 0.0;
    };

    static double wide_row_factor(bool enabled, int rows) {
        // Flash-Next's native GGUF projections switch plans above 32 rows.
        // The factor includes the draft time in the measured decode step.
        return enabled && rows > 32 ? 1.30 : 1.0;
    }

    static double row_bucket_price(int lanes, int rows) {
        // Splash's measured step costs on resident Flash-Next
        // and M5 Max. Use the cost of the padded row group, including jumps
        // at tile boundaries.
        if (lanes == 3 && rows > 32) return rows == 33 ? 54.22 : 63.67;
        const std::array last_rows{lanes, 8, 9, 15, 16, 17, 24, 25, 32};
        constexpr std::array three_lane_ms{25.75, 27.58, 30.00, 32.93, 33.39, 37.07, 40.95, 43.12, 45.76};
        constexpr std::array four_lane_ms{26.86, 28.39, 30.75, 34.37, 34.50, 38.33, 41.92, 46.62, 50.07};
        const auto bucket = std::lower_bound(last_rows.begin(), last_rows.end() - 1, rows);
        return (lanes == 3 ? three_lane_ms : four_lane_ms)[static_cast<std::size_t>(bucket - last_rows.begin())];
    }

    static double price(const Cost& c, int lanes, int rows) {
        // Use Splash's per-width cost shape until the local observations
        // establish how much the target runtime pays for additional rows.
        constexpr double anchor_cost[] = {.60, .50, .45, .40};
        const double anchor = anchor_cost[std::min(lanes, 4) - 1];
        const double prior = (1.0 - anchor) / (7.0 * lanes);
        if (c.weight == 0.0) return anchor + prior * (rows - lanes);
        const double mean = c.wall / c.weight, pivot = c.rows / c.weight;
        const double spread = std::max(0.0, c.rows_squared - c.rows * pivot);
        const double covariance = c.rows_wall - c.rows * mean;
        const double scale = mean / (anchor + prior * (pivot - lanes));
        const double ridge = 6.0 * lanes * lanes;
        const double slope = std::clamp((covariance + ridge * scale * prior) / (spread + ridge),
            0.0, mean / pivot);
        return mean + slope * (rows - pivot);
    }

    std::array<Cost, 8> costs_{};
};

} // namespace tyloi::engine::mtp
