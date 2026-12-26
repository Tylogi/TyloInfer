#pragma once

#include "engine/models/common/mtp.h"
#include <algorithm>
#include <array>
#include <cmath>

namespace tyloi::metal {

class DFlash2TreePolicy final : public models::MtpTreePolicy {
  public:
    explicit DFlash2TreePolicy(bool compact_draft = false) : compact_draft_(compact_draft) {}
    void choose(std::span<models::MtpTree> trees, bool calibrated = false, bool price_wide_rows = false,
                std::span<const double> weights = {}) override {
        const int lanes = static_cast<int>(trees.size());
        if (lanes == 0 || lanes > static_cast<int>(costs_.size()))
            return;
        sampling_ = bool(trees.front().sample);
        auto& cost = (sampling_ ? sampled_costs_ : costs_)[lanes - 1];
        cost.initializing = std::any_of(trees.begin(), trees.end(), [](const auto& tree) { return tree.initialized; });
        // Decisions continue when every tree is trimmed to its anchor. Sample
        // counts do not: those rounds use ordinary decode and send no feedback.
        const bool compact_greedy = compact_draft_ && !sampling_ && !calibrated && lanes == 3;
        const bool compact_batch = compact_width(lanes) || compact_greedy;
        const bool probe =
            !calibrated && !compact_batch && (cost.samples < (sampling_ ? 1 : 4) || ++cost.decisions % 16 == 0);
        // Probe the 32-row projection boundary before paying for wider
        // trees. Measured steps can still select a larger tree by reach.
        const bool probe_tile = probe && !price_wide_rows && compact_draft_ && !sampling_ && lanes >= 5;
        if (probe && !price_wide_rows && !probe_tile)
            return;
        const auto step_cost = [&](int rows) {
            if (calibrated)
                return row_bucket_price(lanes, rows);
            // Like Splash StepCosts, charge for crossing a verification tile
            // as well as the extra rows. These millisecond estimates come from
            // fixed-row replays of the M5 Max compact GGUF path.
            if (compact_greedy)
                return 18.4 + .48 * rows + (rows > 16 ? 1.2 : 0.);
            return price(cost, lanes, rows) * wide_row_factor(price_wide_rows, lanes, rows);
        };
        // Splash StepCosts pools the next row of every lane by path reach,
        // then chooses the prefix with the most expected tokens per cost.
        std::array<std::size_t, 8> kept{}, best{};
        kept.fill(1);
        best = kept;
        double tokens = lanes;
        if (!weights.empty()) {
            tokens = 0.;
            for (double weight : weights)
                tokens += weight;
        }
        double rate = tokens / step_cost(lanes);
        for (int rows = lanes + 1; !probe_tile || rows <= 32; ++rows) {
            int next = -1;
            double best_value = 0.;
            for (int lane = 0; lane < lanes; ++lane) {
                if (kept[lane] >= trees[lane].reach.size())
                    continue;
                const double value = trees[lane].reach[kept[lane]] * (weights.empty() ? 1. : weights[lane]);
                if (next < 0 || value > best_value || (value == best_value && kept[lane] < kept[next])) {
                    next = lane;
                    best_value = value;
                }
            }
            if (next < 0)
                break;
            ++kept[next];
            tokens += best_value;
            const double candidate = tokens / step_cost(rows);
            if (probe_tile || candidate > rate) {
                rate = candidate;
                best = kept;
            }
        }
        // Retry a full block after repeated anchor-only rounds, which
        // cannot contribute observations to the running estimate.
        if (compact_batch && !sampling_) {
            const bool anchors = std::all_of(best.begin(), best.end(), [](auto n) { return n == 1; });
            cost.anchor_rounds = anchors ? cost.anchor_rounds + 1 : 0;
            if (cost.anchor_rounds == 16) {
                cost.anchor_rounds = 0;
                return;
            }
        }
        for (int lane = 0; lane < lanes; ++lane) {
            // With a sampled tree the draft is already paid for. Keep its
            // first child so we also get a cost and acceptance observation.
            if (sampling_)
                best[lane] = std::max<std::size_t>(2, best[lane]);
            trees[lane].tokens.resize(best[lane]);
            trees[lane].parents.resize(best[lane]);
            trees[lane].reach.resize(best[lane]);
        }
    }

    void observe(int lanes, int rows, double ms, bool price_wide_rows = false) override {
        if (lanes < 1 || lanes > static_cast<int>(costs_.size()) || ms <= 0.0)
            return;
        auto& c = (sampling_ ? sampled_costs_ : costs_)[lanes - 1];
        // Kernel initialization belongs to Metal and is not a steady-state
        // estimate of the additional verification rows.
        if (c.initializing || !std::isfinite(ms))
            return;
        const double normalized_ms = ms / wide_row_factor(price_wide_rows, lanes, rows);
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
        int samples = 0, anchor_rounds = 0;
        std::uint64_t decisions = 0;
        bool initializing = false;
        double weight = 0.0, rows = 0.0, rows_squared = 0.0, wall = 0.0, rows_wall = 0.0;
    };

    // At eight lanes the first full tree needs 64 verification rows.
    // Smaller batches still benefit from the original probing schedule.
    bool compact_width(int lanes) const { return compact_draft_ && lanes == 8; }

    double wide_row_factor(bool enabled, int lanes, int rows) const {
        // The 2048-wide GGUF target switches projection plans above 32
        // packed rows on M5 Max. Price this step separately so it does
        // not steepen the fitted slope below the boundary.
        if (compact_width(lanes) && rows > 32)
            return 1.17;
        // Flash-Next's native GGUF projections switch plans above 32 rows.
        // The factor includes the draft time in the measured decode step.
        return enabled && rows > 32 ? 1.30 : 1.0;
    }

    static double row_bucket_price(int lanes, int rows) {
        // Splash's measured step costs on resident Flash-Next
        // and M5 Max. Use the cost of the padded row group, including jumps
        // at tile boundaries.
        if (lanes == 3 && rows > 32)
            return rows == 33 ? 54.22 : 63.67;
        const std::array last_rows{lanes, 8, 9, 15, 16, 17, 24, 25, 32};
        constexpr std::array three_lane_ms{25.75, 27.58, 30.00, 32.93, 33.39, 37.07, 40.95, 43.12, 45.76};
        constexpr std::array four_lane_ms{26.86, 28.39, 30.75, 34.37, 34.50, 38.33, 41.92, 46.62, 50.07};
        const auto bucket = std::lower_bound(last_rows.begin(), last_rows.end() - 1, rows);
        return (lanes == 3 ? three_lane_ms : four_lane_ms)[static_cast<std::size_t>(bucket - last_rows.begin())];
    }

    double price(const Cost& c, int lanes, int rows) const {
        // Use Splash's per-width cost shape until the local observations
        // establish how much the target runtime pays for additional rows.
        constexpr double anchor_cost[] = {.60, .50, .45, .40};
        const double anchor = anchor_cost[std::min(lanes, 4) - 1];
        const double prior = (1.0 - anchor) / (7.0 * lanes);
        if (c.weight == 0.0)
            return anchor + prior * (rows - lanes);
        const double mean = c.wall / c.weight, pivot = c.rows / c.weight;
        const double spread = std::max(0.0, c.rows_squared - c.rows * pivot);
        const double covariance = c.rows_wall - c.rows * mean;
        const double scale = mean / (anchor + prior * (pivot - lanes));
        const double ridge = 6.0 * lanes * lanes;
        // With few observations, a slow wide step can drive the fitted
        // intercept to zero. Then even a near-certain child is discarded,
        // and anchor-only rounds cannot correct the fit. Keep the fixed
        // share of the draft and target cost at least as large as the prior.
        const double limit = compact_width(lanes) ? scale * prior : mean / pivot;
        const double slope = std::clamp((covariance + ridge * scale * prior) / (spread + ridge), 0.0, limit);
        return mean + slope * (rows - pivot);
    }

    bool compact_draft_ = false;
    bool sampling_ = false;
    std::array<Cost, 8> costs_{}, sampled_costs_{};
};

} // namespace tyloi::metal
