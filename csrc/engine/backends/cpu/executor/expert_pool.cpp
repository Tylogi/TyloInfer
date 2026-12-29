#include "engine/ops/host_experts.h"

#include <cstdio>
#include <algorithm>
#include <cstdlib>
#include <stdexcept>

#ifdef _WIN32
#define NOMINMAX
#define WIN32_LEAN_AND_MEAN
#include <windows.h>
#endif

namespace tyloi::cpu {
namespace {
void pin_worker_thread(int core) {
#ifdef _WIN32
    GROUP_AFFINITY target{};
    target.Group = static_cast<WORD>(core / 64);
    target.Mask = KAFFINITY(1) << (core & 63);
    (void)SetThreadGroupAffinity(GetCurrentThread(), &target, nullptr);
#else
    (void)pin_current_thread(core);
#endif
}
} // namespace

ExpertPool::ExpertPool(int workers, bool pin)
    : topology_(detect_cpu_topology(true, PoolAffinity::All, host_core_setting())), pin_(pin) {
    if (workers < 0)
        throw std::invalid_argument("negative CPU worker count");
    if (!workers)
        workers = static_cast<int>(topology_.worker_cores.size());
    participants_ = workers + 1;
    const auto placements = topology_.worker_cores;
    // Gate/Up and Down are consecutive short jobs. Keep the workers ready
    // across that handoff without spinning through a whole decode layer.
    constexpr std::uint64_t handoff_spin_ns = 20'000;
    constexpr std::uint64_t completion_spin_ns = 200'000;
    pool_ = std::make_unique<tyloi::HostParallelPool>(
        [placements, pin](std::size_t index) {
            if (pin && index < placements.size()) {
                try {
                    pin_worker_thread(placements[index]);
                } catch (const std::bad_alloc&) {
                } // Optional worker placement.
            }
        },
        false, handoff_spin_ns, completion_spin_ns);
}
ExpertPool::~ExpertPool() = default;
void ExpertPool::rows(std::int64_t count, const std::function<void(std::int64_t, std::int64_t)>& callback,
                      tyloi::HostParallelProfile* profile, bool pin_caller) {
    if (count <= 0) {
        if (profile)
            *profile = {};
        return;
    }
    struct Restore {
        ThreadAffinity saved;
        ~Restore() { restore_thread_affinity(saved); }
    } placement{pin_ && pin_caller ? pin_current_thread(topology_.host_core) : ThreadAffinity{}};
    pool_->run(0, count, 1, participants_, callback, profile);
}
ExpertPool& expert_pool() {
    static const auto pool = [] {
        const auto* text = std::getenv("TYLOINFER_CPU_EXPERT_THREADS");
        auto pool = std::make_unique<ExpertPool>(text ? std::max(1, std::atoi(text)) - 1 : 0);
        const auto* trace = std::getenv("TYLOINFER_TRACE_KERNEL_DISPATCH");
        tyloi::HostParallelProfile profile;
        pool->rows(
            pool->participants(), [](std::int64_t, std::int64_t) {}, trace && trace[0] == '1' ? &profile : nullptr,
            false);
        if (trace && trace[0] == '1')
            std::fprintf(stderr, "native_cpu_expert_pool ready=1 participants=%d setup_ms=%.3f\n", pool->participants(),
                         profile.setup_ns / 1e6);
        return pool;
    }();
    return *pool;
}
} // namespace tyloi::cpu
