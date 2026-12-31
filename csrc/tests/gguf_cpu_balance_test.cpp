#include "engine/weights/moe/cost.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/backends/cuda/ops/projection/host_experts.h"
#include <array>
#include <atomic>
#include <future>
#include <iostream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

namespace {
void require(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class Work> std::future<void> submit(Work work) {
    std::packaged_task<void()> job(std::move(work));
    auto result = job.get_future();
    tyloi::weights::submit_weight_prefetch(std::move(job));
    return result;
}
void check_shared_worker() {
    const auto caller = std::this_thread::get_id();
    // Cache admission serializes its own jobs with futures. The common worker
    // pool also serves independent readers; it promises no global FIFO lane.
    int completed = 0;
    for (int i = 0; i < 32; ++i) {
        submit([&, i] {
            require(std::this_thread::get_id() != caller, "admission ran on its submitting thread");
            require(completed++ == i, "future-ordered admission changed submission order");
        }).get();
    }
    auto failed = submit([] { throw std::runtime_error("admission failure"); });
    bool propagated = false;
    try {
        failed.get();
    } catch (const std::runtime_error& error) {
        propagated = std::string(error.what()) == "admission failure";
    }
    require(propagated, "shared worker swallowed an asynchronous failure");
    submit([&] { ++completed; }).get();
    require(completed == 33, "shared worker did not recover after a job failed");

    // An explicit public read group retains ordered tasks after its submitting
    // owner dies. Each task still reports its own result, including failures.
    std::atomic<int> drained = 0;
    std::promise<void> gate;
    const auto ready = gate.get_future().share();
    std::array<int, 33> readers{};
    std::thread::id identity;
    std::vector<std::future<void>> jobs;
    std::size_t accepted = 0, repeated = 0;
    {
        tyloi::weights::RowPrefetchGroup group;
        for (int i = 0; i < 33; ++i) {
            std::packaged_task<void()> job([&, i] {
                if (!i) {
                    ready.wait();
                    identity = std::this_thread::get_id();
                }
                require(identity == std::this_thread::get_id(), "one read group recreated its worker thread");
                require(drained.fetch_add(1) == i, "one read group changed task order");
                if (i == 16)
                    throw std::runtime_error("grouped read failure");
            });
            jobs.push_back(job.get_future());
            group.add(&readers[i], std::move(job));
        }
        accepted = group.submit();
        repeated = group.submit();
    }
    const bool gated = drained == 0;
    gate.set_value();
    int failures = 0;
    for (auto& job : jobs) {
        try {
            job.get();
        } catch (const std::runtime_error& error) {
            require(std::string(error.what()) == "grouped read failure", "read group changed its original error");
            ++failures;
        }
    }
    require(accepted == 33 && repeated == 0, "read group duplicated or omitted accepted jobs");
    require(gated, "gated read group executed before its producer completed");
    require(drained == 33 && failures == 1 && identity != caller,
            "submitted group lost work or stopped at a failed read after owner destruction");
}
void check_measured_selection() {
    using tyloi::weights::MoeDispatchCost;
    using tyloi::weights::select_moe_cpu_work;
    const tyloi::weights::MoeDispatchRates rates{1., 0., 0.};
    require(tyloi::weights::select_moe_cpu_work({}, rates).empty(), "empty routes scheduled CPU work");
    require(tyloi::weights::select_moe_cpu_work({{120., 60, true}}, rates) == std::vector<bool>{false},
            "CPU took a sole miss whose complete GPU cost is lower");
    const std::vector<tyloi::weights::MoeDispatchCost> costs(3, {120., 60, true});
    require(tyloi::weights::select_moe_cpu_work(costs, rates) == std::vector<bool>{true, false, false},
            "measured split did not hide CPU work behind remaining uploads");
    require(tyloi::weights::select_moe_cpu_work({{8000., 10, true}}, rates) == std::vector<bool>{false} &&
                tyloi::weights::select_moe_cpu_work({{1., 10, true}}, rates) == std::vector<bool>{true},
            "measured CPU selection did not recover after its cost fell");
    require(tyloi::weights::select_moe_cpu_work({{1., 10, false}}, rates) == std::vector<bool>{false},
            "unsupported host arithmetic entered the measured CPU lane");
    // This stateless cost selector does not replace the removed regression.
    // Automatic Graph uses the feedback controller tested below.
}
void check_feedback_and_reprobe() {
    tyloi::weights::MoeCpuSplit empty;
    require(empty.quota(0) == 0, "empty route set scheduled CPU work");
    tyloi::weights::MoeCpuSplit stalled;
    stalled.observe(1, 1, 1, true, 2000., 1000., 1800.);
    for (int i = 0; i < 63; ++i)
        require(stalled.quota(1) == 0, "slow CPU lane was probed before its bounded interval");
    for (int i = 0; i < 128; ++i)
        require(stalled.quota(1, false) == 0 && stalled.quota(0) == 0,
                "frozen or empty routes scheduled a CPU recovery probe");
    require(stalled.quota(1) == 1, "frozen or empty routes consumed the CPU recovery probe");
    stalled.observe(1, 1, 1, false, 1., 1000., 0.);
    require(stalled.quota(1, false) == 1, "successful CPU recovery did not restore measured work");

    tyloi::weights::MoeCpuSplit fast, slow, incomplete;
    fast.observe(8, 4, 4, true, 1., 1000., 0.);
    incomplete.observe(8, 4, 4, true, 1., 1000., 0.);
    for (int i = 0; i < 8; ++i) {
        const auto target = fast.quota(8, false);
        fast.observe(8, target, target, false, 1., 1000., 0.);
        incomplete.observe(8, 4, 3, false, 1., 1000., 0.);
        incomplete.observe(8, 4, 0, false, 0., 1000., 0.);
    }
    require(fast.quota(8, false) == 5, "CPU overlap feedback exceeded its one-expert-per-eight-observation growth");
    require(incomplete.quota(8, false) == 4, "missing or partial CPU assignments fabricated successful calibration");
    slow.observe(8, 4, 4, true, 8'000'000., 4'000'000., 7'900'000.);
    require(slow.quota(8, false) == 0, "one costly CPU batch did not release an unaffordable quota");
    for (int step = 0; step < 63; ++step)
        require(slow.quota(6) == 0, "a changed miss count skipped the CPU probe interval");
    require(slow.quota(6) == 1, "a changed route could not recover one CPU expert");
    slow.observe(6, 1, 1, false, 20'000., 300'000., 0.);
    require(slow.quota(6, false) == 1, "a successful probe did not retain its tested CPU quota");

    tyloi::weights::MoeCpuSplit balanced;
    balanced.observe(8, 4, 4, true, 1., 1000., 0.);
    for (int step = 0; step < 128; ++step) {
        const auto assigned = balanced.quota(8, false);
        require(assigned == 4, "sub-expert timing noise changed the CPU quota");
        balanced.observe(8, assigned, assigned, step % 2 != 0, 400'000., 420'000., step % 2 != 0 ? 20'000. : 0.);
    }
    tyloi::weights::MoeCpuSplit limited;
    limited.observe(8, 4, 4, true, 400'000., 990'000., 195'000.);
    require(limited.quota(8, false) == 2,
            "CPU quota used the route publication horizon instead of the concurrent math window");
}
void check_cold_start() {
    tyloi::weights::MoeCpuSplit frozen, unassigned;
    // A single stage can see different selected sets in discovery, validation
    // and replay. None of those unobserved calls can expand the initial test.
    for (int repeat = 0; repeat < 32; ++repeat)
        for (const std::size_t missing : {1u, 2u, 8u, 64u, 1024u}) {
            require(frozen.quota(missing, false) == 1 && frozen.quota(0, false) == 0 && frozen.quota(missing) == 1,
                    "unmeasured CPU cold start scaled with the miss count or frozen passes");
            require(unassigned.quota(missing) == 1, "unassigned CPU lane fabricated a measured share");
            unassigned.observe(missing, 1, 0, false, 0., 30'000., 0.);
        }
    tyloi::weights::MoeCpuSplit partial;
    partial.observe(8, 4, 1, false, 20'000., 30'000., 0.);
    require(partial.quota(8, false) == 1, "partial first CPU assignment calibrated its uncompleted target quota");

    tyloi::weights::MoeCpuSplit single;
    single.observe(1, 1, 1, false, 20'000., 30'000., 0.);
    for (const std::size_t missing : {8u, 64u, 1024u})
        require(single.quota(missing, false) == 1, "one measured CPU expert expanded with an increased miss count");
    for (int repeat = 0; repeat < 32; ++repeat)
        single.observe(1, single.quota(1), 1, false, 20'000., 30'000., 0.);
    require(single.quota(64, false) == 1, "demand-limited CPU observations grew an untested larger quota");

    tyloi::weights::MoeCpuSplit reduced;
    reduced.observe(8, 4, 4, true, 20'000., 30'000., 0.);
    for (int repeat = 0; repeat < 16; ++repeat)
        for (const std::size_t missing : {0u, 1u, 2u, 3u}) {
            const auto assigned = reduced.quota(missing, false);
            require(assigned == missing, "measured CPU quota exceeded the current miss count");
            if (assigned)
                reduced.observe(missing, assigned, assigned, repeat % 2 != 0, 20'000., 30'000., 0.);
        }
    require(reduced.quota(8, false) == 4 && reduced.quota(64, false) == 4,
            "lower miss counts lost or inflated the previously measured CPU quota");
    reduced.observe(1, 1, 1, true, 8'000'000., 30'000., 7'990'000.);
    require(reduced.quota(64, false) == 0, "an overrun in a smaller CPU batch retained an unaffordable larger quota");

    for (const std::size_t missing : {2u, 8u, 64u, 1024u}) {
        tyloi::weights::MoeCpuSplit productive, expensive;
        require(productive.quota(missing, false) == 1 && expensive.quota(missing, false) == 1,
                "fresh CPU lane did not start with one expert");
        // A valid first assignment establishes only its real one-expert share.
        productive.observe(missing, 1, 1, true, 20'000., 30'000., 0.);
        require(productive.quota(missing, false) == 1,
                "first CPU observation restored an unmeasured fifty-percent quota");
        for (int observation = 0; observation < 8; ++observation) {
            const auto target = productive.quota(missing);
            productive.observe(missing, target, target, false, 20'000., 30'000., 0.);
        }
        require(productive.quota(missing, false) == 2,
                "productive one-expert cold start did not grow at the existing measured rate");
        const auto target = productive.quota(missing);
        productive.observe(missing, target, target, true, 8'000'000., 30'000., 7'990'000.);
        require(productive.quota(missing, false) == 0,
                "measured cold-start growth did not retract an expensive CPU batch immediately");
        expensive.observe(missing, 1, 1, true, 8'000'000., 30'000., 7'990'000.);
        require(expensive.quota(missing, false) == 0, "one slow cold-start expert did not release the CPU quota");
    }
}
void check_packed_workspace_capacity() {
    tyloi::cuda::HostProjectionInput input;
    require(input.packed.empty() && input.offsets.empty(), "idle CPU lane acquired packed scratch");
    constexpr std::size_t row_bytes = 37, routes = 5;
    for (const std::size_t rows : {1u, 2u, 16u}) {
        input.reserve_packed(rows, row_bytes, rows * routes);
        require(input.packed.size() >= rows * row_bytes && input.offsets.size() >= rows * routes,
                "CPU lane did not materialize its declared operand capacity");
        std::fill(input.packed.begin(), input.packed.end(), std::byte{0x53});
        auto* packed = input.packed.data();
        auto* offsets = input.offsets.data();
        const auto bytes_capacity = input.packed.capacity(), offsets_capacity = input.offsets.capacity();
        // Real preparation shortens these views for a smaller assigned quota.
        input.packed.resize(row_bytes);
        input.offsets.resize(1);
        for (int repeat = 0; repeat < 4; ++repeat)
            input.reserve_packed(rows, row_bytes, rows * routes);
        require(input.packed.data() == packed && input.offsets.data() == offsets &&
                    input.packed.capacity() == bytes_capacity && input.offsets.capacity() == offsets_capacity &&
                    input.packed.size() == row_bytes && input.offsets.size() == 1 &&
                    input.packed.front() == std::byte{0x53},
                "same-capacity CPU preparation reallocated or rewrote a live operand");
    }
    bool rejected = false;
    try {
        input.reserve_packed(SIZE_MAX, 2, 0);
    } catch (const std::overflow_error&) {
        rejected = true;
    }
    require(rejected, "overflowing CPU workspace capacity was accepted");
}
void check_cpu_completion_feedback() {
    // CPU math has finished before the GPU wait marker is observed. Ready
    // publication can still lose a short race, producing a positive final
    // wait. Repeated handoff latency must not reject a productive CPU lane.
    for (const std::size_t missing : {1u, 3u, 8u}) {
        tyloi::weights::MoeCpuSplit completed, still_busy;
        const auto initial = completed.quota(missing, false);
        for (int step = 0; step < 256; ++step) {
            const auto assigned = completed.quota(missing, false);
            const auto late_assigned = still_busy.quota(missing, false);
            const double handoff_ns = step % 3 == 0 ? 1. : step % 3 == 1 ? 64. : 512.;
            require(assigned >= initial, "post-completion ready latency reduced productive CPU work");
            completed.observe(missing, assigned, assigned, false, 20'000., 30'000., handoff_ns);
            still_busy.observe(missing, late_assigned, late_assigned, bool(late_assigned), late_assigned ? 20'000. : 0.,
                               30'000., late_assigned ? 19'750. : 0.);
        }
        require(completed.quota(missing, false) == missing && still_busy.quota(missing, false) == 0,
                "CPU completion feedback was replaced by final GPU handoff duration");
    }
}
void check_probe_cost_isolation() {
    tyloi::weights::MoeCpuSplit large_batch, small_batch;
    large_batch.observe(8, 4, 4, true, 1., 30'000., 0.);
    small_batch.observe(8, 4, 4, true, 1., 30'000., 0.);
    // Equal overlap feedback must reach the same recovery point even when
    // ordinary batches had very different total costs. Recovery runs only
    // one expert, so neither batch measures its still-unknown cost.
    for (int step = 0; step < 32; ++step) {
        const auto large = large_batch.quota(8, false);
        const auto small = small_batch.quota(8, false);
        require(large == small, "ordinary batch cost changed CPU share feedback");
        if (!large)
            break;
        large_batch.observe(8, large, large, true, 8'010'000., 30'000., 7'980'000.);
        small_batch.observe(8, small, small, true, 8'010., 30'000., 7'980.);
    }
    require(large_batch.quota(8, false) == 0 && small_batch.quota(8, false) == 0,
            "batch isolation fixture did not reach CPU recovery");
    for (int step = 0; step < 63; ++step) {
        require(large_batch.quota(8) == 0 && small_batch.quota(8) == 0,
                "unknown CPU recovery probe ignored its minimum interval");
        large_batch.observe(8, 0, 0, false, 0., 30'000., 0.);
        small_batch.observe(8, 0, 0, false, 0., 30'000., 0.);
    }
    require(large_batch.quota(8) == 1 && small_batch.quota(8) == 1,
            "ordinary multi-expert cost blocked an unmeasured one-expert probe");
    large_batch.observe(8, 1, 1, true, 8'010'000., 30'000., 7'980'000.);
    for (int step = 0; step < 1024; ++step) {
        require(large_batch.quota(8) == 0, "measured expensive recovery probe lost its cost");
        large_batch.observe(8, 0, 0, false, 0., 30'000., 0.);
    }
}
void check_probe_cost_budget() {
    constexpr double gpu_ns = 30'000., slow_cpu_ns = 8'010'000., extra_ns = slow_cpu_ns - gpu_ns;
    tyloi::weights::MoeCpuSplit model;
    const auto measure_probe = [&](tyloi::weights::MoeCpuSplit& split) {
        // Reject ordinary work, then measure the first actual one-expert
        // recovery. Its unknown cost cannot be predicted in advance; its
        // full wait must become debt before any subsequent exploration.
        split.observe(1, 1, 1, true, slow_cpu_ns, gpu_ns, extra_ns);
        for (int i = 0; i < 63; ++i) {
            require(split.quota(1) == 0, "first recovery probe ignored its minimum interval");
            split.observe(1, 0, 0, false, 0., gpu_ns, 0.);
        }
        require(split.quota(1) == 1, "ordinary CPU cost prevented measuring recovery");
        split.observe(1, 1, 1, true, slow_cpu_ns, gpu_ns, extra_ns);
    };
    measure_probe(model);
    double spent = 0;
    int probes = 0;
    for (int i = 0; i < 40'000; ++i) {
        const auto assigned = model.quota(1);
        spent += assigned ? extra_ns : 0.;
        probes += int(assigned);
        model.observe(1, assigned, assigned, bool(assigned), assigned ? slow_cpu_ns : 0., gpu_ns,
                      assigned ? extra_ns : 0.);
        require(spent <= (i + 2) * gpu_ns * .016,
                "rejected CPU wake probes exceeded their measured exploration budget");
    }
    require(probes > 0, "cost protection permanently disabled CPU recovery");
    tyloi::weights::MoeCpuSplit frozen;
    measure_probe(frozen);
    for (int i = 0; i < 20'000; ++i)
        require(frozen.quota(1, false) == 0 && frozen.quota(0) == 0,
                "frozen or empty routing fabricated a probe budget");
    for (int i = 0; i < 64; ++i)
        require(frozen.quota(1) == 0, "unobserved frozen time funded an expensive CPU probe");
    bool recovered = false;
    for (int i = 0; i < 20'000; ++i) {
        const auto assigned = model.quota(1);
        model.observe(1, assigned, assigned, false, assigned ? 1000. : 0., gpu_ns, 0.);
        if (assigned && model.quota(1, false) == 1) {
            recovered = true;
            break;
        }
    }
    require(recovered, "a previously expensive CPU lane did not recover after load changed");

    tyloi::weights::MoeCpuSplit waiting, shared_delay, gpu_delay;
    waiting.observe(1, 1, 1, true, 2'000'000., 100'000., 1'900'000.);
    shared_delay.observe(1, 1, 1, false, 2'000'000., 3'000'000., 0.);
    gpu_delay.observe(1, 1, 1, false, 1000., 3'000'000., 0.);
    require(waiting.quota(1, false) == 0 && shared_delay.quota(1, false) == 1 && gpu_delay.quota(1, false) == 1,
            "GPU-only or shared delay was charged as CPU extra wait");

    // An unexpectedly more costly probe creates debt, which survives future
    // observations and blocks repeats until actual GPU time pays for it.
    tyloi::weights::MoeCpuSplit overrun;
    overrun.observe(1, 1, 1, true, 2000., 1000., 1800.);
    for (int i = 0; i < 63; ++i)
        require(overrun.quota(1) == 0, "probe interval shortened");
    require(overrun.quota(1) == 1, "cheap known probe was not admitted");
    overrun.observe(1, 1, 1, true, 1'000'000., 1000., 999'000.);
    for (int i = 0; i < 10'000; ++i) {
        require(overrun.quota(1) == 0, "unexpected probe cost was forgotten");
        overrun.observe(1, 0, 0, false, 0., 1000., 0.);
    }
}

void check_total_routed_cost() {
    const tyloi::weights::MoeCpuWorkload large{8'000'000, 4}, small{2'000'000, 1};
    tyloi::weights::MoeCpuSplit split;
    split.observe(4, 0, 0, false, 0., 300'000., 0., large);
    // The CPU misses the join deadline but avoids a more expensive upload.
    // Its complete 250 us stage beats the measured 300 us GPU-only stage.
    for (int i = 0; i < 8; ++i) {
        const auto assigned = split.quota(4, true, large);
        require(assigned > 0, "a measured net CPU saving was rejected for waiting at the join");
        split.observe(4, assigned, assigned, true, 100'000., 180'000., 70'000., large);
    }
    require(split.quota(4, false, large) == 2,
            "productive CPU work did not retain bounded growth with a positive join wait");
    split.observe(4, 2, 2, true, 140'000., 130'000., 100'000., large);
    split.observe(1, 1, 1, true, 100'000., 25'000., 90'000., small);
    require(split.quota(4, false, {8'000'000, 8}) == 0 && split.quota(4, false, {4'000'000, 4}) == 0,
            "CPU cost was reused across different routed row or payload sizes");
    require(split.quota(4, false, large) == 2, "a low-miss rejection discarded a measured higher-miss CPU saving");
    split.observe(4, 2, 2, true, 8'000'000., 130'000., 7'950'000., large);
    require(split.quota(4, false, large) == 1, "an expensive measured quota hid a still-productive smaller quota");
    split.observe(4, 1, 1, true, 8'000'000., 130'000., 7'950'000., large);
    require(split.quota(4, false, large) == 0, "stale fast observations prevented rejection after CPU load increased");

    tyloi::weights::MoeCpuSplit stale;
    stale.observe(4, 0, 0, false, 0., 300'000., 0., large);
    stale.observe(4, 1, 1, true, 100'000., 180'000., 70'000., large);
    stale.observe(1, 1, 1, true, 100'000., 25'000., 90'000., small);
    for (int i = 0; i < 64; ++i)
        stale.observe(1, 0, 0, false, 0., 30'000., 0., small);
    require(stale.quota(4, false, large) == 0, "expired workload costs bypassed the bounded CPU recovery policy");

    tyloi::weights::MoeCpuSplit overhead;
    overhead.observe(4, 0, 0, false, 0., 100'000., 0., large);
    overhead.observe(4, 1, 1, false, 20'000., 200'000., 0., large);
    require(overhead.quota(4, false, large) == 0,
            "CPU selection overhead was ignored when math itself needed no join wait");

    tyloi::weights::MoeCpuSplit sustained;
    sustained.observe(4, 0, 0, false, 0., 300'000., 0., large);
    int refreshed = 0, cpu_steps = 0;
    for (int i = 0; i < 256; ++i) {
        const auto target = sustained.quota(4, true, large);
        refreshed += target == 0;
        cpu_steps += target != 0;
        sustained.observe(4, target, target, bool(target), target ? 140'000. : 0., target ? 130'000. : 300'000.,
                          target ? 100'000. : 0., large);
    }
    require(refreshed >= 3 && refreshed <= 5 && cpu_steps >= 250,
            "sustained CPU wins lost their baseline instead of refreshing the GPU measurement");
}
} // namespace

int main() try {
    check_shared_worker();
    check_measured_selection();
    check_feedback_and_reprobe();
    check_cold_start();
    check_packed_workspace_capacity();
    check_cpu_completion_feedback();
    check_probe_cost_isolation();
    check_probe_cost_budget();
    check_total_routed_cost();
    std::cout << "Public CPU selection, overlap feedback, recovery probes and shared worker contracts PASS\n"
              << "NOT COVERED: removed relative-tail variance and joint CPU/PCIe regression fits; "
                 "measured extra-wait budgeting does not restore those fits.\n";
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
