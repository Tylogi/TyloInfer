#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <future>
#include <map>
#include <optional>
#include <stdexcept>
#include <vector>

namespace tyloi::weights {
class MoeCpuCostModel {
  public:
    // Three projection compatibility identities plus the repeated-row count.
    using Key = std::array<std::uintptr_t, 4>;

  private:
    struct History {
        std::array<double, 9> samples{};
        std::size_t count = 0, next = 0;
    };
    std::map<Key, History> history_;
    std::uint64_t samples_ = 0;
    mutable std::uint64_t queries_ = 0, ready_queries_ = 0;

  public:
    double estimate(const Key& key) const;
    void observe(const Key& key, double elapsed_ns, std::size_t groups);
    std::size_t observations(const Key& key) const;
    std::size_t keys() const noexcept { return history_.size(); }
    std::uint64_t samples() const noexcept { return samples_; }
    std::uint64_t queries() const noexcept { return queries_; }
    std::uint64_t ready_queries() const noexcept { return ready_queries_; }
};

// The pending measurement retains captured inputs until Executor collects it.
// Only Executor code updates routing costs or observation counters.
struct MoeCpuCalibrationState {
    std::future<double> pending;
    MoeCpuCostModel::Key key{};
    std::uint64_t jobs_total = 0;
    std::uint64_t observations_total = 0;
    double elapsed_ns = 0;

    bool busy() const noexcept { return pending.valid(); }
    void wait() {
        if (busy())
            pending.wait();
    }
    std::uint64_t jobs() const noexcept { return jobs_total; }
    std::uint64_t observations() const noexcept { return observations_total; }
    double work_ns() const noexcept { return elapsed_ns; }
};

void start_moe_cpu_calibration(MoeCpuCalibrationState& state, MoeCpuCostModel::Key key, std::function<void()> work,
                               double preparation_ns = 0);

// An unfinished measurement occupies the CPU; it cannot precede inference.
bool collect_moe_cpu_calibration(MoeCpuCalibrationState& state, MoeCpuCostModel& model, bool wait);

void reset_moe_cpu_calibration(MoeCpuCalibrationState& state, MoeCpuCostModel& model);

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
bool moe_cpu_repays_transfer(const MoeDispatchCost& cost, MoeDispatchRates rates);
std::vector<bool> select_moe_cpu_work(const std::vector<MoeDispatchCost>& costs, MoeDispatchRates rates);
double measured_pcie_share(double gbps);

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
    std::size_t quota(std::size_t missing, bool learn = true, MoeCpuWorkload workload = {});

    void observe(std::size_t missing, std::size_t target, std::size_t assigned, bool gpu_waiting, double cpu_ns,
                 double gpu_ns, double extra_wait_ns, MoeCpuWorkload workload = {});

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
    double duration(std::size_t missing, std::size_t assigned, MoeCpuWorkload workload) const;
    double gpu_duration(std::size_t missing, MoeCpuWorkload workload) const;
    const Observation* gpu_reference(std::size_t missing, MoeCpuWorkload workload) const;
    std::optional<std::size_t> measured_quota(std::size_t missing, MoeCpuWorkload workload) const;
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
} // namespace tyloi::weights
