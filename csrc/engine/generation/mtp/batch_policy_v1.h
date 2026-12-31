#pragma once
#include "engine/memory/policy.h"

// CUDA retains v1 exploration and parking. Each width learns its own actual
// committed-token yield and complete cycle cost. Ordinary timing is refreshed
// after cache warmup so drafts are compared with current ordinary execution.

#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <deque>
#include <map>
#include <numeric>
#include <optional>
#include <span>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tyloi::engine::mtp::v1 {

class BatchDepthPolicy {
  public:
    using Clock = std::chrono::steady_clock;
    BatchDepthPolicy(std::vector<std::string> requests, int maximum, std::size_t ordinary_requests = 0,
                     bool refresh_yields = true)
        : requests_(std::move(requests)), ordinary_requests_(ordinary_requests),
          maximum_(std::clamp(maximum, 1, memory::kMaximumReportedDraftDepth)), current_(maximum_),
          refresh_yields_(refresh_yields) {
        committed_mean_.fill(1.);
    }
    const auto& requests() const noexcept { return requests_; }
    std::size_t ordinary_requests() const noexcept { return ordinary_requests_; }
    int maximum() const noexcept { return maximum_; }
    bool refresh_yields() const noexcept { return refresh_yields_; }
    // Graph setup is already excluded from stable measurements. If the
    // expert cache stays unchanged, the first three stable samples also
    // price ordinary execution after the shallow draft probe.
    void begin_graph_calibration(std::uint64_t transferred) noexcept {
        if (horizon_ || ordinary_requests_ || maximum_ <= 1)
            return;
        initial_transfer_bytes_ = transferred;
        standard_warmup_ = 0;
    }
    bool tracking_transfers() const noexcept { return initial_transfer_bytes_.has_value(); }
    void check_transfers(std::uint64_t transferred) {
        if (!initial_transfer_bytes_ || *initial_transfer_bytes_ == transferred)
            return;
        initial_transfer_bytes_.reset();
        if (standard_.size() < 3) {
            standard_.clear();
            standard_warmup_ = 2;
        }
    }
    void set_probe_horizon(std::int64_t tokens, int first_depth = 1, bool resident_block = false,
                           bool estimate_cost = false) noexcept {
        if (!horizon_) {
            current_ = first_depth_ = std::clamp(first_depth, 1, maximum_);
            // A block proposal pays for all positions at once. A planner may
            // start with a shorter width and calibrate on observed yield.
            estimate_cost_ = estimate_cost && resident_block;
            defer_standard_ =
                resident_block && (estimate_cost_ || first_depth_ > 1) && !ordinary_requests_ && !remaining_;
            if (defer_standard_)
                standard_warmup_ = 0;
        }
        horizon_ = std::max<std::int64_t>(0, tokens);
    }
    void interrupt() noexcept {
        finished_.reset();
        last_depth_ = -1;
    }
    int depth(int limit = memory::kMaximumReportedDraftDepth) const noexcept {
        if (defer_standard_)
            return std::clamp(limit, 0, current_);
        if (standard_warmup_ || standard_.size() < 3 || remaining_)
            return 0;
        if (current_ <= limit)
            return current_;
        int best = 0;
        for (int candidate = 1; candidate <= limit; ++candidate)
            if (score(candidate) > score(best))
                best = candidate;
        return best;
    }
    std::optional<double> cost(int depth) const {
        const auto& values = depth ? costs_.at(depth) : standard_;
        if (values.empty())
            return std::nullopt;
        // Cache exchange and CPU/DMA scheduling can make every few windows
        // expensive. Those windows still consume generation time; a median
        // would price a depth using only its inexpensive windows. Keep the
        // bounded recent history, including every eligible complete cycle.
        return std::accumulate(values.begin(), values.end(), 0.) / values.size();
    }
    double committed_tokens(int depth) const {
        if (depth < 0 || depth > maximum_)
            throw std::out_of_range("MTP committed-token depth is out of range");
        return depth ? committed_mean_[depth] : 1.;
    }
    void observe(int depth, std::span<const int> accepted, Clock::time_point started, Clock::time_point finished,
                 bool stable, bool interrupted) {
        if (interrupted) {
            interrupt();
            return;
        }
        if (defer_standard_ &&
            (!depth || accepted.empty() ||
             (!estimate_cost_ && std::ranges::any_of(accepted, [depth](int n) { return n < depth; }))))
            defer_standard_ = false;
        ++yield_epoch_;
        // A completed window still supplies valid accepted tokens when its
        // timing includes graph initialization or cache maintenance. Exclude
        // that cost without discarding the observed yield of this width.
        if (depth && !accepted.empty()) {
            const double committed = 1. + std::accumulate(accepted.begin(), accepted.end(), 0.) / accepted.size();
            auto& weight = committed_weight_[depth];
            // A dormant width must not retain the confidence of its early
            // samples while the response moves on. Consecutive observations
            // preserve the original EMA; missing cycles decay only its mass.
            const auto previous = last_yield_epoch_[depth];
            if (refresh_yields_ && previous && yield_epoch_ > previous + 1)
                weight *= std::pow(.92, double(yield_epoch_ - previous - 1));
            last_yield_epoch_[depth] = yield_epoch_;
            weight += .08 * (1. - weight);
            committed_mean_[depth] += .08 / weight * (committed - committed_mean_[depth]);
            // Compare with the same bandwidth/compute prior used for
            // unmeasured graph widths. Calibrate periodically on long runs.
            if (defer_standard_ && estimate_cost_ &&
                (committed_mean_[depth] < std::sqrt(1. + depth) || elapsed_ms_ >= next_baseline_refresh_ms_))
                defer_standard_ = false;
            if (first_depth_ > 1 && depth == first_depth_) {
                for (int shorter = 1; shorter < depth; ++shorter) {
                    const auto prefix =
                        std::accumulate(accepted.begin(), accepted.end(), 0., [shorter](double total, int count) {
                            return total + std::min(count, shorter);
                        });
                    auto& mean = prefix_accepted_[shorter];
                    mean += .08 / weight * (prefix / accepted.size() - mean);
                }
            }
        }
        if (!stable) {
            if (horizon_ && depth && costs_[depth].empty())
                cold_cycles_[depth] = std::chrono::duration<double, std::milli>(finished - started).count();
            interrupt();
            return;
        }
        const auto begin = last_depth_ == depth && finished_ ? *finished_ : started;
        finished_ = finished;
        last_depth_ = depth;
        const auto ms = std::max(1e-6, std::chrono::duration<double, std::milli>(finished - begin).count());
        if (!depth) {
            if (standard_warmup_)
                --standard_warmup_;
            else
                append(standard_, ms);
            if (recheck_without_workspace_ && standard_.size() >= 3) {
                recheck_without_workspace_ = false;
                const bool single_probe = current_ == first_depth_ && costs_[current_].size() == 1;
                const bool losing = single_probe ? score(current_, true) < score(0) : score(current_) < .9 * score(0);
                const bool reinstall = std::exchange(verification_retired_, false);
                if (losing || (reinstall && !can_reinstall(single_probe))) {
                    park_after_loss();
                    return;
                }
                if (single_probe)
                    confirm_loss_ = false;
            }
            if (remaining_ && !--remaining_) {
                costs_ = {};
                last_seen_ = {};
                committed_mean_.fill(1.);
                committed_weight_.fill(0.);
                prefix_accepted_.fill(0.);
                cold_cycles_.fill(0.);
                current_ = horizon_ ? first_depth_ : maximum_;
                saved_ms_ = 0;
                losing_ = clear_losing_ = 0;
            }
            return;
        }
        elapsed_ms_ += ms;
        // started/finished delimit a complete stable cycle even immediately
        // after switching widths. No additional warmup cycle is needed after
        // the caller has already excluded initialization. Consecutive cycles
        // retain their existing inter-window host work in the measured cost.
        auto& samples = costs_[depth];
        if (horizon_ && samples.empty() && cold_cycles_[depth] > ms) {
            const auto install = cold_cycles_[depth] - ms;
            setup_ms_ = std::max(setup_ms_, install);
            if (depth != first_depth_)
                saved_ms_ = std::max(0., saved_ms_ - install);
        }
        append(samples, ms);
        last_seen_[depth] = elapsed_ms_;
        if (standard_.size() < 3)
            return;
        if (horizon_) {
            if (const auto plain = cost(0))
                saved_ms_ = std::max(0., saved_ms_ + *plain * yield(depth) - ms);
            if (first_depth_ > 1) {
                // At full acceptance this is the fastest the observed width
                // can go. A losing bound does not need a second wide trial.
                const bool impossible = samples.size() == 1 && score(depth, true) < score(0);
                if (samples.size() < 2 && !impossible)
                    return;
                if (const auto candidate = shorter_probe()) {
                    current_ = candidate;
                    last_probe_ms_ = elapsed_ms_;
                    return;
                }
                if (impossible) {
                    refresh_standard();
                    confirm_loss_ = true;
                    recheck_without_workspace_ = true;
                    verification_release_checked_ = false;
                    return;
                }
            } else {
                for (int candidate = 1; candidate <= maximum_; ++candidate) {
                    if (costs_[candidate].size() >= 3)
                        continue;
                    // One stable sample is enough when even full acceptance
                    // cannot match ordinary execution. Wider alternatives can
                    // still earn their own probe; stale costs remain eligible
                    // for the periodic refresh below.
                    if (!costs_[candidate].empty() && score(candidate, true) <= score(0))
                        continue;
                    if (!can_probe(candidate, depth))
                        break;
                    // Draft execution warms the target cache after the first
                    // ordinary samples. Recheck that baseline before paying
                    // to install an unmeasured wider verification program.
                    if (candidate > first_depth_ && costs_[candidate].empty() && !previous_standard_ms_) {
                        if (!initial_transfer_bytes_) {
                            refresh_standard();
                            return;
                        }
                        previous_standard_ms_ = cost(0);
                        initial_transfer_bytes_.reset();
                    }
                    if (costs_[candidate].empty())
                        last_probe_ms_ = elapsed_ms_;
                    current_ = candidate;
                    return;
                }
            }
        } else {
            for (int candidate = maximum_; candidate > 0; --candidate)
                if (costs_[candidate].size() < 3) {
                    current_ = candidate;
                    return;
                }
        }
        int best = 1;
        for (int candidate = 2; candidate <= maximum_; ++candidate)
            if (score(candidate) > score(best))
                best = candidate;
        // Confirm a large measured loss against the warm ordinary baseline immediately.
        const auto clearly_losing = first_depth_ > 1 && score(best) * 1.5 < score(0);
        // The initial ordinary samples precede speculative cache warming.
        // Refresh once after a second of useful measurements, then sparsely
        // (the same five-second age used for stale draft alternatives). Keep
        // the measured draft costs and acceptance through this short probe.
        if (!clearly_losing && elapsed_ms_ >= next_baseline_refresh_ms_) {
            refresh_standard();
            return;
        }
        ++decisions_;
        if (score(best) > score(current_) * 1.03)
            current_ = best;
        if (score(best) > score(0) * 1.03)
            confirm_loss_ = false;
        losing_ = score(best) <= score(0) * 1.03 ? losing_ + 1 : 0;
        clear_losing_ = score(best) < score(0) * .9 ? clear_losing_ + 1 : 0;
        if (elapsed_ms_ - last_probe_ms_ >= 1000) {
            // Low early acceptance can recover within a short response.
            // Delay only widths whose measured cost cannot compete even at
            // full acceptance, retaining the existing stale-cost refresh.
            int rival = 0;
            for (int candidate = 1; candidate <= maximum_; ++candidate) {
                if (candidate == current_ || (first_depth_ > 1 && costs_[candidate].empty()) ||
                    !can_probe(candidate, best) ||
                    (score(candidate, refresh_yields_) * 1.15 < score(best) &&
                     elapsed_ms_ - last_seen_[candidate] < 5000))
                    continue;
                if (!rival || last_seen_[candidate] < last_seen_[rival])
                    rival = candidate;
            }
            if (rival) {
                current_ = rival;
                last_probe_ms_ = elapsed_ms_;
            }
        }
        if (clearly_losing || losing_ >= 16 || clear_losing_ >= 4) {
            // Cache and I/O pressure can change after the ordinary probe.
            // Recheck the current baseline before suspending speculation.
            if (!confirm_loss_) {
                refresh_standard();
                confirm_loss_ = true;
                recheck_without_workspace_ = clearly_losing;
                verification_release_checked_ = false;
                current_ = best;
                return;
            }
            park_after_loss();
        }
    }
    void start_parked(std::uint64_t remaining, std::uint64_t next = 0) {
        defer_standard_ = false;
        remaining_ = remaining;
        confirm_loss_ = false;
        recheck_without_workspace_ = false;
        verification_retired_ = false;
        verification_release_checked_ = false;
        cooldown_ = next ? next : std::min<std::uint64_t>(4096, remaining * 2);
        decisions_ = 0;
    }
    std::uint64_t remaining() const noexcept { return remaining_; }
    std::uint64_t cooldown() const noexcept { return cooldown_; }
    std::uint64_t parks() const noexcept { return parks_; }
    bool can_release_verification_workspace() const noexcept {
        if (verification_release_checked_)
            return false;
        if (recheck_without_workspace_)
            return true;
        // A temporary ordinary interval will retry the installed verification
        // program. Keep its allocations until that retry, unless the response
        // ends before the cooldown. Unknown horizons retain the prior policy.
        return remaining_ && (!horizon_ || remaining_ >= std::uint64_t(*horizon_));
    }
    void verification_workspace_checked(bool released) noexcept {
        verification_release_checked_ = true;
        verification_retired_ |= released && recheck_without_workspace_;
    }
    bool held_up() const noexcept { return decisions_ >= 32; }

  private:
    void park_after_loss() {
        start_parked(cooldown_);
        standard_warmup_ = 2;
        losing_ = clear_losing_ = 0;
        ++parks_;
    }
    double tokens_per_lane(double accepted) const {
        const double lanes = requests_.size() + ordinary_requests_;
        return lanes ? 1. + requests_.size() * accepted / lanes : 1.;
    }
    double yield(int depth) const { return tokens_per_lane(committed_mean_[depth] - 1.); }
    int shorter_probe() const {
        const auto plain = cost(0), wide = cost(first_depth_);
        if (!plain || !wide || !horizon_)
            return 0;
        double best_known = *plain;
        for (int depth = 1; depth <= first_depth_; ++depth)
            if (costs_[depth].size() >= 2)
                best_known = std::min(best_known, *cost(depth) / yield(depth));
        // Use the observed prefix yield and interpolate the per-draft cost
        // only for widths we have not learned on this cohort.
        double best_gain = 0;
        int best = 0;
        for (int depth = 1; depth < first_depth_ && depth < *horizon_; ++depth) {
            if (!costs_[depth].empty())
                continue;
            const auto cycle = *plain + std::max(0., *wide - *plain) * depth / first_depth_;
            const auto estimate = cycle / tokens_per_lane(prefix_accepted_[depth]);
            const auto gain = *horizon_ * (best_known - estimate) - setup_ms_;
            if (gain > best_gain) {
                best = depth;
                best_gain = gain;
            }
        }
        return best;
    }
    bool can_probe(int candidate, int reference) const {
        if (!horizon_ || candidate == 1 || !costs_[candidate].empty() || !setup_ms_)
            return true;
        const auto plain = cost(0);
        const auto draft = cost(reference);
        if (!plain || !draft)
            return false;
        const auto time_per_token = *draft / yield(reference);
        // Long requests can periodically explore even if the current width lost.
        if (*horizon_ * time_per_token >= 5000. && elapsed_ms_ - last_probe_ms_ >= 1000.)
            return true;
        if (saved_ms_ < setup_ms_ || *horizon_ * (*plain - time_per_token) < setup_ms_)
            return false;
        if (candidate <= reference)
            return true;
        // A wider graph must pay for itself over the already installed width.
        // Even free, always-accepted extra drafts can only extend a window
        // by one token per extra draft on each speculative lane.
        const auto extra = tokens_per_lane(candidate - reference) - 1.;
        const auto optimistic = *draft / (yield(reference) + extra);
        return *horizon_ * (time_per_token - optimistic) >= setup_ms_;
    }
    bool can_reinstall(bool single_probe) const {
        const auto plain = cost(0), verify = cost(current_);
        if (!horizon_ || !plain || !verify)
            return true;
        // Rebuilding ordinary execution can leave several slow windows during
        // residency recovery. A single wide sample also has a prior baseline
        // from the same cohort, before either workspace was retired.
        const auto reference = single_probe ? std::min(*plain, previous_standard_ms_.value_or(*plain)) : *plain;
        const auto install = std::max(0., cold_cycles_[current_] - *verify);
        return *horizon_ * (reference - *verify / yield(current_)) > install;
    }
    void refresh_standard() {
        initial_transfer_bytes_.reset();
        previous_standard_ms_ = cost(0);
        next_baseline_refresh_ms_ = elapsed_ms_ + 5000.;
        standard_.clear();
        standard_warmup_ = 2;
        losing_ = clear_losing_ = 0;
    }
    static void append(std::deque<double>& values, double value) {
        if (values.size() == 8)
            values.pop_front();
        values.push_back(value);
    }
    double score(int depth, bool optimistic = false) const {
        const auto milliseconds = cost(depth);
        if (!milliseconds)
            return 0;
        const double expected = depth ? (optimistic ? depth + 1. : committed_mean_[depth]) : 1.;
        return (ordinary_requests_ + requests_.size() * expected) / *milliseconds;
    }
    std::vector<std::string> requests_;
    std::size_t ordinary_requests_;
    int maximum_, current_, first_depth_ = 1, standard_warmup_ = 2, losing_ = 0, clear_losing_ = 0, last_depth_ = -1;
    bool refresh_yields_, confirm_loss_ = false, recheck_without_workspace_ = false, verification_retired_ = false;
    bool verification_release_checked_ = false, defer_standard_ = false, estimate_cost_ = false;
    std::optional<double> previous_standard_ms_;
    std::optional<std::uint64_t> initial_transfer_bytes_;
    std::array<double, memory::kMaximumReportedDraftDepth + 1> committed_mean_{};
    std::array<double, memory::kMaximumReportedDraftDepth + 1> committed_weight_{};
    std::array<double, memory::kMaximumReportedDraftDepth + 1> prefix_accepted_{};
    std::array<std::deque<double>, memory::kMaximumReportedDraftDepth + 1> costs_;
    std::deque<double> standard_;
    std::array<double, memory::kMaximumReportedDraftDepth + 1> last_seen_{};
    std::array<std::uint64_t, memory::kMaximumReportedDraftDepth + 1> last_yield_epoch_{};
    std::uint64_t yield_epoch_ = 0;
    double elapsed_ms_ = 0, last_probe_ms_ = 0, next_baseline_refresh_ms_ = 1000;
    std::optional<Clock::time_point> finished_;
    std::optional<std::int64_t> horizon_;
    std::array<double, memory::kMaximumReportedDraftDepth + 1> cold_cycles_{};
    double setup_ms_ = 0, saved_ms_ = 0;
    std::uint64_t remaining_ = 0, cooldown_ = 128, decisions_ = 0, parks_ = 0;
};

class BatchParkMemory {
  public:
    void tick() noexcept { ++clock_; }
    void seed(BatchDepthPolicy& policy) const {
        const auto found = verdicts_.find(key(policy));
        if (found != verdicts_.end() && found->second.until > clock_)
            policy.start_parked(found->second.until - clock_, found->second.cooldown);
    }
    void parked(const BatchDepthPolicy& policy) {
        verdicts_[key(policy)] = {clock_ + policy.remaining(), policy.cooldown()};
    }
    void retired(const BatchDepthPolicy& policy) {
        if (policy.held_up())
            verdicts_.erase(key(policy));
    }

  private:
    using Key = std::tuple<std::size_t, std::size_t, int>;
    static Key key(const BatchDepthPolicy& policy) {
        return {policy.requests().size(), policy.ordinary_requests(), policy.maximum()};
    }
    struct Verdict {
        std::uint64_t until, cooldown;
    };
    std::uint64_t clock_ = 0;
    std::map<Key, Verdict> verdicts_;
};

} // namespace tyloi::engine::mtp::v1
