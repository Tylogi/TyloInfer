#pragma once

#include "batch_policy.h"
#include "batch_policy_v1.h"

#include <variant>

namespace tyloi::engine::mtp {

// Keep backend cost models behind the same scheduler contract. Resident Metal
// execution must not amortize CUDA graph installation or expert exchange.
class CohortPolicy {
  public:
    using Clock = BatchDepthPolicy::Clock;
    CohortPolicy(std::vector<std::string> requests, int maximum, std::size_t ordinary, bool resident)
        : policy_(resident ? Policy(std::in_place_type<BatchDepthPolicy>, std::move(requests), maximum, ordinary)
                           : Policy(std::in_place_type<v1::BatchDepthPolicy>, std::move(requests), maximum, ordinary)) {
    }
    const std::vector<std::string>& requests() const {
        return std::visit([](const auto& policy) -> const auto& { return policy.requests(); }, policy_);
    }
    std::size_t ordinary_requests() const {
        return std::visit([](const auto& policy) { return policy.ordinary_requests(); }, policy_);
    }
    int maximum() const {
        return std::visit([](const auto& policy) { return policy.maximum(); }, policy_);
    }
    int depth(int limit = memory::kMaximumReportedDraftDepth) const {
        if (const auto* policy = std::get_if<BatchDepthPolicy>(&policy_))
            return std::min(policy->depth(), std::max(0, limit));
        return std::get<v1::BatchDepthPolicy>(policy_).depth(limit);
    }
    void begin_graph_calibration(std::uint64_t transferred) {
        if (auto* policy = std::get_if<v1::BatchDepthPolicy>(&policy_))
            policy->begin_graph_calibration(transferred);
    }
    template <class Counter> void check_transfers(Counter transferred) {
        if (auto* policy = std::get_if<v1::BatchDepthPolicy>(&policy_); policy && policy->tracking_transfers())
            policy->check_transfers(transferred());
    }
    void set_probe_horizon(std::int64_t tokens, int first, bool resident_block = false, bool estimate_cost = false) {
        if (auto* policy = std::get_if<v1::BatchDepthPolicy>(&policy_))
            policy->set_probe_horizon(tokens, first, resident_block, estimate_cost);
    }
    void interrupt() {
        std::visit([](auto& policy) { policy.interrupt(); }, policy_);
    }
    std::optional<double> cost(int depth) const {
        return std::visit([&](const auto& policy) { return policy.cost(depth); }, policy_);
    }
    std::uint64_t parks() const {
        return std::visit([](const auto& policy) { return policy.parks(); }, policy_);
    }
    std::uint64_t remaining() const {
        return std::visit([](const auto& policy) { return policy.remaining(); }, policy_);
    }
    bool can_release_verification_workspace() const {
        const auto* policy = std::get_if<v1::BatchDepthPolicy>(&policy_);
        return policy && policy->can_release_verification_workspace();
    }
    void verification_workspace_checked(bool released) {
        if (auto* policy = std::get_if<v1::BatchDepthPolicy>(&policy_))
            policy->verification_workspace_checked(released);
    }
    void observe(int depth, std::span<const BatchAcceptance> samples, Clock::time_point started,
                 Clock::time_point finished, bool stable, bool interrupted) {
        if (auto* policy = std::get_if<BatchDepthPolicy>(&policy_)) {
            policy->observe(samples, started, finished, stable, interrupted, depth);
        } else {
            std::vector<int> accepted;
            if (depth)
                for (const auto& sample : samples)
                    accepted.push_back(sample.accepted);
            std::get<v1::BatchDepthPolicy>(policy_).observe(depth, accepted, started, finished, stable, interrupted);
        }
    }

  private:
    using Policy = std::variant<BatchDepthPolicy, v1::BatchDepthPolicy>;
    Policy policy_;
};

} // namespace tyloi::engine::mtp
