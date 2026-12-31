#include "engine/weights/moe/cost.h"

#include <chrono>
#include <cmath>
#include <limits>
#include <stdexcept>
#include <utility>

namespace {

std::future<double> measure_work(std::function<void()> work, double preparation_ns) {
    if (!work || !std::isfinite(preparation_ns) || preparation_ns < 0) {
        throw std::invalid_argument("CPU measurement needs work and finite preparation time");
    }
    return std::async(std::launch::async, [work = std::move(work), preparation_ns] {
        const auto started = std::chrono::steady_clock::now();
        work();
        const auto elapsed =
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count();
        return preparation_ns + static_cast<double>(elapsed);
    });
}

} // namespace

namespace tyloi::weights {
double MoeCpuCostModel::estimate(const Key& key) const {
    ++queries_;
    const auto found = history_.find(key);
    if (found == history_.end() || found->second.count < 3)
        return 0;
    ++ready_queries_;
    const auto& h = found->second;
    auto sorted = h.samples;
    std::sort(sorted.begin(), sorted.begin() + h.count);
    return h.count % 2 ? sorted[h.count / 2] : (sorted[h.count / 2 - 1] + sorted[h.count / 2]) / 2;
}

void MoeCpuCostModel::observe(const Key& key, double elapsed_ns, std::size_t groups) {
    if (!groups || !std::isfinite(elapsed_ns) || elapsed_ns <= 0 || !key[3])
        throw std::invalid_argument("CPU dispatch observation needs measured positive work");
    auto& h = history_[key];
    h.samples[h.next] = elapsed_ns / groups;
    h.next = (h.next + 1) % h.samples.size();
    h.count = std::min(h.count + 1, h.samples.size());
    ++samples_;
}

std::size_t MoeCpuCostModel::observations(const Key& key) const {
    const auto found = history_.find(key);
    return found == history_.end() ? 0 : found->second.count;
}

void start_moe_cpu_calibration(MoeCpuCalibrationState& state, MoeCpuCostModel::Key key, std::function<void()> work,
                               double preparation_ns) {
    if (state.busy()) {
        throw std::logic_error("CPU calibration already has pending work");
    }
    state.pending = measure_work(std::move(work), preparation_ns);
    state.key = key;
    ++state.jobs_total;
}

bool collect_moe_cpu_calibration(MoeCpuCalibrationState& state, MoeCpuCostModel& model, bool wait) {
    if (!state.busy())
        return false;
    if (!wait && state.pending.wait_for(std::chrono::seconds(0)) != std::future_status::ready) {
        return true;
    }
    const auto elapsed = state.pending.get();
    model.observe(state.key, elapsed, 1);
    ++state.observations_total;
    state.elapsed_ns += elapsed;
    return false;
}

void reset_moe_cpu_calibration(MoeCpuCalibrationState& state, MoeCpuCostModel& model) {
    collect_moe_cpu_calibration(state, model, true);
    state.jobs_total = 0;
    state.observations_total = 0;
    state.elapsed_ns = 0;
}

std::size_t MoeCpuSplit::quota(std::size_t missing, bool learn, MoeCpuWorkload workload) {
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

void MoeCpuSplit::observe(std::size_t missing, std::size_t target, std::size_t assigned, bool gpu_waiting,
                          double cpu_ns, double gpu_ns, double extra_wait_ns, MoeCpuWorkload workload) {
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
        history_[step % history_.size()] = {
            workload, missing, assigned, total_ns, assigned ? baseline : total_ns, assigned ? reference_step : step};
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

double MoeCpuSplit::duration(std::size_t missing, std::size_t assigned, MoeCpuWorkload workload) const {
    if (!workload)
        return 0;
    for (std::size_t i = 0; i < std::min(history_next_, history_.size()); ++i) {
        const auto& value = history_[(history_next_ - i - 1) % history_.size()];
        if (value.missing == missing && value.assigned == assigned && value.workload == workload)
            return value.ns;
    }
    return 0;
}

double MoeCpuSplit::gpu_duration(std::size_t missing, MoeCpuWorkload workload) const {
    const auto* reference = gpu_reference(missing, workload);
    return reference ? reference->reference_ns : 0;
}

const MoeCpuSplit::Observation* MoeCpuSplit::gpu_reference(std::size_t missing, MoeCpuWorkload workload) const {
    if (!workload)
        return nullptr;
    for (std::size_t i = 0; i < std::min(history_next_, history_.size()); ++i) {
        const auto& value = history_[(history_next_ - i - 1) % history_.size()];
        if (value.missing == missing && value.workload == workload && value.reference_ns)
            return &value;
    }
    return nullptr;
}

std::optional<std::size_t> MoeCpuSplit::measured_quota(std::size_t missing, MoeCpuWorkload workload) const {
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

bool moe_cpu_repays_transfer(const MoeDispatchCost& cost, MoeDispatchRates rates) {
    return cost.cpu_eligible && cost.cpu_ns > 0 && cost.transfer_bytes > 0 &&
           cost.cpu_ns < static_cast<double>(cost.transfer_bytes) * (rates.stage_ns_per_byte + 1.0 / rates.pcie_gbps);
}

std::vector<bool> select_moe_cpu_work(const std::vector<MoeDispatchCost>& costs, MoeDispatchRates rates) {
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

double measured_pcie_share(double gbps) {
    if (!std::isfinite(gbps) || gbps <= 0)
        throw std::invalid_argument("PCIe split requires finite measured bandwidth");
    const double full_rate_share = 0.55;
    const double reference_gbps = 20.0;
    return full_rate_share * std::min(gbps / reference_gbps, 1.0);
}

} // namespace tyloi::weights
