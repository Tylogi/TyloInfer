#include "engine/ops/host_experts.h"

#include <algorithm>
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
    (void)memory::pin_current_thread(core);
#endif
}
} // namespace

ExpertPool::ExpertPool(int workers, bool pin) : topology_(memory::detect_cpu_topology(true)), pin_(pin) {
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
    pool_ = std::make_unique<tyloi::memory::HostParallelPool>(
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
                      tyloi::memory::HostParallelProfile* profile, bool pin_caller) {
    if (count <= 0) {
        if (profile)
            *profile = {};
        return;
    }
    struct Restore {
        memory::ThreadAffinity saved;
        ~Restore() { memory::restore_thread_affinity(saved); }
    } placement{pin_ && pin_caller ? memory::pin_current_thread(topology_.host_core) : memory::ThreadAffinity{}};
    pool_->run(0, count, 1, participants_, callback, profile);
}
ExpertPool& expert_pool() {
    static const auto pool = [] {
        auto pool = std::make_unique<ExpertPool>(0);
        pool->rows(pool->participants(), [](std::int64_t, std::int64_t) {}, nullptr, false);
        return pool;
    }();
    return *pool;
}
} // namespace tyloi::cpu
