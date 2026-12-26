#pragma once
#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <optional>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi {
enum class MoeDispatchKind { Cpu = -1, GpuResident = 0, GpuTransfer = 1 };
struct MoeDispatchGroup {
    std::int32_t expert = -1;
    MoeDispatchKind kind = MoeDispatchKind::Cpu;
    std::vector<std::size_t> positions;
};
struct MoeDispatchPlan {
    std::vector<MoeDispatchGroup> groups;
    std::vector<MoeDispatchKind> kinds;
};
struct MoeDispatchCost {
    double cpu_ns = 0;
    std::uint64_t transfer_bytes = 0;
    bool cpu_eligible = true;
};
struct MoeDispatchRates {
    double pcie_gbps = 0, stage_ns_per_byte = 0, gpu_ns = 0;
    bool cpu_transfer_budget = false;
};
// Without a measured per-expert GPU saving, CPU work must repay its own
// avoided host staging and PCIe transfer time before using the GPU window.
inline bool moe_cpu_repays_transfer(const MoeDispatchCost& cost, MoeDispatchRates rates) {
    return cost.cpu_eligible && cost.cpu_ns > 0 && cost.transfer_bytes > 0 &&
           cost.cpu_ns < static_cast<double>(cost.transfer_bytes) * (rates.stage_ns_per_byte + 1.0 / rates.pcie_gbps);
}
inline std::vector<bool> select_moe_cpu_work(const std::vector<MoeDispatchCost>& costs, MoeDispatchRates rates) {
    if (!std::isfinite(rates.pcie_gbps) || rates.pcie_gbps <= 0 || !std::isfinite(rates.stage_ns_per_byte) ||
        rates.stage_ns_per_byte < 0 || !std::isfinite(rates.gpu_ns) || rates.gpu_ns < 0)
        throw std::invalid_argument("MoE dispatch needs finite measured rates");
    std::vector<std::size_t> order;
    double bytes = 0;
    for (std::size_t i = 0; i < costs.size(); ++i) {
        bytes += static_cast<double>(costs[i].transfer_bytes);
        if (costs[i].cpu_eligible) {
            if (!std::isfinite(costs[i].cpu_ns) || costs[i].cpu_ns <= 0)
                throw std::invalid_argument("MoE CPU work needs positive measured time");
            if (!rates.cpu_transfer_budget || moe_cpu_repays_transfer(costs[i], rates))
                order.push_back(i);
        }
    }
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) {
        return costs[a].transfer_bytes / costs[a].cpu_ns > costs[b].transfer_bytes / costs[b].cpu_ns;
    });
    const auto duration = [&](double cpu, double transfer) {
        return transfer * rates.stage_ns_per_byte + std::max(cpu, rates.gpu_ns + transfer / rates.pcie_gbps);
    };
    double best = duration(0, bytes), cpu = 0;
    std::size_t count = 0;
    for (std::size_t i = 0; i < order.size(); ++i) {
        const auto& work = costs[order[i]];
        cpu += work.cpu_ns;
        bytes -= work.transfer_bytes;
        const auto predicted = duration(cpu, std::max(bytes, 0.0));
        if (predicted < best) {
            best = predicted;
            count = i + 1;
        }
    }
    std::vector<bool> selected(costs.size(), false);
    for (std::size_t i = 0; i < count; ++i)
        selected[order[i]] = true;
    return selected;
}
inline double measured_pcie_share(double gbps) {
    if (!std::isfinite(gbps) || gbps <= 0)
        throw std::invalid_argument("PCIe split requires finite measured bandwidth");
    const double full_rate_share = 0.55;
    const double reference_gbps = 20.0;
    return full_rate_share * std::min(gbps / reference_gbps, 1.0);
}

// Balance CPU work against the GPU branch on real routed decode steps.
// Grow by at most one expert per eight successful observations.
struct MoeCpuWorkload {
    std::uint64_t bytes = 0;
    std::size_t rows = 0;
    bool operator==(const MoeCpuWorkload&) const = default;
    explicit operator bool() const noexcept { return bytes && rows; }
};

class MoeCpuSplit {
  public:
    std::size_t quota(std::size_t missing, bool learn = true, MoeCpuWorkload workload = {}) {
        probing_ = false;
        if (!missing)
            return 0;
        if (const auto* reference = gpu_reference(missing, workload);
            learn && reference && history_next_ - reference->reference_step >= history_.size())
            return 0;
        if (const auto best = measured_quota(missing, workload)) {
            const auto current = static_cast<std::size_t>(std::lround(quota_));
            const auto baseline = gpu_duration(missing, workload);
            const auto candidate = duration(missing, current, workload);
            const auto best_ns = *best ? duration(missing, *best, workload) : baseline;
            // A smaller miss set can reject CPU work without invalidating a
            // measured win for a larger transfer. Preserve bounded growth
            // when the next quota has not yet been measured.
            if (current < *best || (candidate && candidate > best_ns))
                quota_ = double(*best);
        }
        // Recording freezes observations. Each new window must therefore
        // test only one expert until an actual completed CPU lane establishes
        // its quota, regardless of how many misses the window contains.
        if (!measured_)
            return 1;
        const auto count = std::min(missing, static_cast<std::size_t>(std::lround(quota_)));
        if (count)
            return count;
        // Recheck changed load, while paying for the measured extra GPU wait
        // from completed GPU windows. A fixed interval alone makes an 8 ms
        // rejected lane expensive even when the GPU needs only 30 us.
        if (!learn || ++idle_steps_ % 64 || probe_credit_ns_ < probe_cost_ns_)
            return 0;
        probing_ = true;
        return 1;
    }

    void observe(std::size_t missing, std::size_t target, std::size_t assigned, bool gpu_waiting, double cpu_ns,
                 double gpu_ns, double extra_wait_ns, MoeCpuWorkload workload = {}) {
        if (!missing || target > missing || assigned > target || !std::isfinite(cpu_ns) || cpu_ns < 0 ||
            !std::isfinite(gpu_ns) || gpu_ns <= 0 || !std::isfinite(extra_wait_ns) || extra_wait_ns < 0 ||
            (assigned && cpu_ns <= 0))
            throw std::invalid_argument("CPU split observation requires completed measured lane times");
        const auto* reference = gpu_reference(missing, workload);
        const auto baseline = reference ? reference->reference_ns : 0;
        const auto reference_step = reference ? reference->reference_step : 0;
        const double total_ns = gpu_ns + extra_wait_ns;
        if (workload) {
            const auto step = history_next_++;
            history_[step % history_.size()] = {workload,
                                                missing,
                                                assigned,
                                                total_ns,
                                                assigned ? baseline : total_ns,
                                                assigned ? reference_step : step};
        }
        // Compare the complete routed stage, including the transfers avoided
        // by the CPU lane. A positive join wait can still be a net saving.
        const bool productive = assigned && baseline && total_ns < baseline;
        // 1/64 (1.5625%) leaves the old 1.6% exploration ceiling intact.
        // Charge actual wait, including an unexpected slowdown; negative
        // credit delays the next probe instead of forgetting that overrun.
        probe_credit_ns_ += gpu_ns / 64.;
        const bool probing = std::exchange(probing_, false);
        if (probing && assigned) {
            probe_credit_ns_ -= extra_wait_ns;
            // Recovery submits one expert. A normal multi-expert batch
            // does not measure the cost of that recovery request.
            probe_cost_ns_ = extra_wait_ns;
        }
        if (!assigned)
            return;
        if (!measured_) {
            // A partial assignment prices only the experts actually executed;
            // the existing assigned==target guard still forbids its growth.
            quota_ = double(assigned);
            measured_ = true;
        }
        // The GPU interval starts at route publication, before the CPU can
        // start its math. When CPU math exceeds the concurrent window, the
        // GPU's additional wait estimates how much of that math did not fit.
        // A wait that starts only during ready publication is not an overrun.
        if (gpu_waiting && !productive) {
            const auto overlap = std::min(gpu_ns, std::max(0.0, cpu_ns - extra_wait_ns));
            const auto fit = static_cast<std::size_t>(std::lround(assigned * (overlap / cpu_ns)));
            // A demand-limited batch cannot invalidate a larger measured
            // quota when every assigned expert fit. With the full quota,
            // discard fractional growth so handoff jitter cannot grow it.
            if (fit < assigned || target >= static_cast<std::size_t>(std::lround(quota_)))
                quota_ = std::min(quota_, double(fit));
        } else if (probing) {
            // The recovery step has already measured one affordable expert.
            quota_ = std::max(quota_, 1.0);
        } else if (assigned == target && quota_ < missing) {
            // No additional experts were tested when demand capped the batch.
            quota_ = std::min(double(missing), quota_ + 1.0 / 8.0);
        }
    }

  private:
    struct Observation {
        MoeCpuWorkload workload;
        std::size_t missing = 0, assigned = 0;
        double ns = 0, reference_ns = 0;
        std::size_t reference_step = 0;
    };
    // Keep only a bounded recent window. Transfer size and routed row count
    // distinguish heterogeneous experts and repeated-token work without
    // depending on a weight format or model identity.
    std::array<Observation, 64> history_{};
    std::size_t history_next_ = 0;
    double duration(std::size_t missing, std::size_t assigned, MoeCpuWorkload workload) const {
        if (!workload)
            return 0;
        for (std::size_t i = 0; i < std::min(history_next_, history_.size()); ++i) {
            const auto& value = history_[(history_next_ - i - 1) % history_.size()];
            if (value.missing == missing && value.assigned == assigned && value.workload == workload)
                return value.ns;
        }
        return 0;
    }
    double gpu_duration(std::size_t missing, MoeCpuWorkload workload) const {
        const auto* reference = gpu_reference(missing, workload);
        return reference ? reference->reference_ns : 0;
    }
    const Observation* gpu_reference(std::size_t missing, MoeCpuWorkload workload) const {
        if (!workload)
            return nullptr;
        for (std::size_t i = 0; i < std::min(history_next_, history_.size()); ++i) {
            const auto& value = history_[(history_next_ - i - 1) % history_.size()];
            if (value.missing == missing && value.workload == workload && value.reference_ns)
                return &value;
        }
        return nullptr;
    }
    std::optional<std::size_t> measured_quota(std::size_t missing, MoeCpuWorkload workload) const {
        auto best_ns = gpu_duration(missing, workload);
        if (!best_ns)
            return std::nullopt;
        std::size_t best = 0;
        bool measured = false;
        for (const auto& value : history_)
            if (value.assigned && value.missing == missing && value.workload == workload) {
                measured = true;
                const auto ns = duration(missing, value.assigned, workload);
                if (ns && ns < best_ns) {
                    best_ns = ns;
                    best = value.assigned;
                }
            }
        return measured ? std::optional{best} : std::nullopt;
    }
    double quota_ = 0;
    double probe_credit_ns_ = 0, probe_cost_ns_ = 0;
    bool probing_ = false, measured_ = false;
    unsigned idle_steps_ = 0;
};

// Placement can change each token without rebuilding the ordered groups.
// The caller has already classified residents and computed its cold quota.
template <class TransferEligible>
void assign_moe_transfer_quota(MoeDispatchPlan& plan, std::size_t quota, TransferEligible transfer_eligible) {
    for (auto at = plan.groups.rbegin(); at != plan.groups.rend() && quota; ++at) {
        if (at->kind != MoeDispatchKind::Cpu || !transfer_eligible(at->expert))
            continue;
        at->kind = MoeDispatchKind::GpuTransfer;
        --quota;
    }
    for (const auto& group : plan.groups)
        for (const auto position : group.positions)
            plan.kinds[position] = group.kind;
}

struct MoeDispatchWorkspace {
    std::vector<std::size_t> group_for;
};

// Reuse the per-group position buffers for the common fixed top-k decode.
// Group order, reverse cold quota and complete-input validation match the
// allocating planner below. No residency result survives a new invocation.
template <class Resident, class TransferEligible>
void plan_moe_dispatch_reuse(MoeDispatchPlan& plan, MoeDispatchWorkspace& workspace,
                             const std::vector<std::int32_t>& ids, int experts, std::size_t transfer_quota,
                             Resident resident, TransferEligible transfer_eligible) {
    if (experts < 1)
        throw std::invalid_argument("expert count must be positive");
    for (const auto id : ids)
        if (id < 0 || id >= experts)
            throw std::out_of_range("MoE expert ID is out of range");
    plan.kinds.resize(ids.size());
    workspace.group_for.assign(static_cast<std::size_t>(experts), ids.size());
    plan.groups.reserve(std::min(ids.size(), static_cast<std::size_t>(experts)));
    std::size_t count = 0;
    for (std::size_t position = 0; position < ids.size(); ++position) {
        auto& index = workspace.group_for[static_cast<std::size_t>(ids[position])];
        if (index == ids.size()) {
            index = count++;
            if (index == plan.groups.size())
                plan.groups.push_back({});
            auto& group = plan.groups[index];
            group.expert = ids[position];
            group.kind = MoeDispatchKind::Cpu;
            group.positions.clear();
        }
        plan.groups[index].positions.push_back(position);
    }
    plan.groups.resize(count);
    for (auto& group : plan.groups)
        if (resident(group.expert))
            group.kind = MoeDispatchKind::GpuResident;
    assign_moe_transfer_quota(plan, transfer_quota, transfer_eligible);
}

template <class Resident, class TransferEligible>
MoeDispatchPlan plan_moe_dispatch(const std::vector<std::int32_t>& ids, int experts, std::size_t transfer_quota,
                                  Resident resident, TransferEligible transfer_eligible) {
    if (experts < 1)
        throw std::invalid_argument("expert count must be positive");
    // Validate the complete input before invoking placement callbacks.
    for (const auto id : ids)
        if (id < 0 || id >= experts)
            throw std::out_of_range("MoE expert ID is out of range");
    MoeDispatchPlan plan;
    plan.kinds.resize(ids.size(), MoeDispatchKind::Cpu);
    std::vector<std::size_t> group_for(static_cast<std::size_t>(experts), ids.size());
    for (std::size_t position = 0; position < ids.size(); ++position) {
        auto& group = group_for[static_cast<std::size_t>(ids[position])];
        if (group == ids.size()) {
            group = plan.groups.size();
            plan.groups.push_back({ids[position], MoeDispatchKind::Cpu, {}});
        }
        plan.groups[group].positions.push_back(position);
    }
    for (auto& group : plan.groups)
        if (resident(group.expert))
            group.kind = MoeDispatchKind::GpuResident;
    for (auto at = plan.groups.rbegin(); at != plan.groups.rend() && transfer_quota; ++at) {
        if (at->kind != MoeDispatchKind::Cpu || !transfer_eligible(at->expert))
            continue;
        at->kind = MoeDispatchKind::GpuTransfer;
        --transfer_quota;
    }
    for (const auto& group : plan.groups)
        for (const auto position : group.positions)
            plan.kinds[position] = group.kind;
    return plan;
}
} // namespace tyloi
