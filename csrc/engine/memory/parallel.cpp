#include "engine/memory/parallel.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <exception>
#include <fstream>
#include <limits>
#include <map>
#include <mutex>
#include <new>
#include <optional>
#include <string>
#include <stdexcept>
#include <thread>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <sched.h>
#include <sys/resource.h>
#include <time.h>
#include <unistd.h>
#elif defined(__APPLE__)
#include <sys/sysctl.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif
#if defined(TYLOINFER_CPU_PACKED_AVX2) && defined(_MSC_VER)
#include <intrin.h>
#endif

namespace tyloi {
namespace {

thread_local bool inside_host_work = false;
using ProfileClock = std::chrono::steady_clock;
std::uint64_t elapsed_ns(ProfileClock::time_point start) {
    return static_cast<std::uint64_t>(
        std::chrono::duration_cast<std::chrono::nanoseconds>(ProfileClock::now() - start).count());
}

class WorkerScope {
  public:
    WorkerScope() : previous_(inside_host_work) { inside_host_work = true; }
    ~WorkerScope() { inside_host_work = previous_; }

  private:
    bool previous_;
};

} // namespace

namespace cpu {
#if defined(_WIN32)
namespace detail {
bool thread_cpu_sets(std::vector<unsigned long>& ids) {
    ULONG count = 0;
    if (!GetThreadSelectedCpuSets(GetCurrentThread(), nullptr, 0, &count) &&
        GetLastError() != ERROR_INSUFFICIENT_BUFFER)
        return false;
    ids.resize(count);
    if (count && !GetThreadSelectedCpuSets(GetCurrentThread(), ids.data(), count, &count))
        return false;
    ids.resize(count);
    return true;
}
bool cpu_set_for_core(int core, ULONG& id) {
    ULONG bytes = 0;
    if (!GetSystemCpuSetInformation(nullptr, 0, &bytes, GetCurrentProcess(), 0) &&
        GetLastError() != ERROR_INSUFFICIENT_BUFFER)
        return false;
    std::vector<unsigned char> buffer(bytes);
    if (bytes && !GetSystemCpuSetInformation(reinterpret_cast<PSYSTEM_CPU_SET_INFORMATION>(buffer.data()), bytes,
                                             &bytes, GetCurrentProcess(), 0))
        return false;
    constexpr std::size_t header = offsetof(SYSTEM_CPU_SET_INFORMATION, CpuSet);
    for (std::size_t offset = 0; offset + header <= bytes;) {
        const auto* info = reinterpret_cast<const SYSTEM_CPU_SET_INFORMATION*>(buffer.data() + offset);
        if (info->Size < header || info->Size > bytes - offset)
            break;
        if (info->Type == CpuSetInformation && info->Size >= sizeof(SYSTEM_CPU_SET_INFORMATION) &&
            info->CpuSet.Group == core / 64 && info->CpuSet.LogicalProcessorIndex == (core & 63) &&
            (!info->CpuSet.Allocated || info->CpuSet.AllocatedToTargetProcess)) {
            id = info->CpuSet.Id;
            return true;
        }
        offset += info->Size;
    }
    return false;
}
} // namespace detail
#endif

bool has_avx2() {
    static const bool supported = [] {
#if defined(TYLOINFER_CPU_PACKED_AVX2) && defined(_MSC_VER)
        int leaf[4];
        __cpuid(leaf, 0);
        if (leaf[0] < 7)
            return false;
        __cpuidex(leaf, 1, 0);
        if ((leaf[2] & ((1 << 27) | (1 << 28))) != ((1 << 27) | (1 << 28)))
            return false;
        if ((_xgetbv(0) & 6) != 6)
            return false;
        __cpuidex(leaf, 7, 0);
        return (leaf[1] & (1 << 5)) != 0;
#elif defined(TYLOINFER_CPU_PACKED_AVX2) && (defined(__GNUC__) || defined(__clang__))
        __builtin_cpu_init();
        return static_cast<bool>(__builtin_cpu_supports("avx2"));
#else
        return false;
#endif
    }();
    return supported;
}

bool has_avx2_f16c() {
    static const bool supported = [] {
        if (!has_avx2())
            return false;
#if defined(TYLOINFER_CPU_PACKED_AVX2) && defined(_MSC_VER)
        int leaf[4];
        __cpuidex(leaf, 1, 0);
        return (leaf[2] & (1 << 29)) != 0;
#elif defined(TYLOINFER_CPU_PACKED_AVX2) && (defined(__GNUC__) || defined(__clang__))
        return static_cast<bool>(__builtin_cpu_supports("f16c"));
#else
        return false;
#endif
    }();
    return supported;
}

bool has_avx2_f16c_fma() {
    static const bool supported = [] {
        if (!has_avx2_f16c())
            return false;
#if defined(TYLOINFER_CPU_PACKED_AVX2) && defined(_MSC_VER)
        int leaf[4];
        __cpuidex(leaf, 1, 0);
        return (leaf[2] & (1 << 12)) != 0;
#elif defined(TYLOINFER_CPU_PACKED_AVX2) && (defined(__GNUC__) || defined(__clang__))
        return static_cast<bool>(__builtin_cpu_supports("fma"));
#else
        return false;
#endif
    }();
    return supported;
}

namespace detail {
void host_memory_copy_avx2(void*, const void*, std::size_t) noexcept;
void host_memory_copy_finish_avx2() noexcept;
} // namespace detail
namespace {
void copy_cached(void* destination, const void* source, std::size_t bytes) noexcept {
    if (bytes)
        std::memcpy(destination, source, bytes);
}
} // namespace

HostMemoryCopyBatch::HostMemoryCopyBatch(bool streaming) noexcept : copy_(copy_cached) {
#if defined(TYLOINFER_CPU_PACKED_AVX2)
    if (streaming && has_avx2()) {
        copy_ = detail::host_memory_copy_avx2;
        finish_ = detail::host_memory_copy_finish_avx2;
    }
#else
    (void)streaming;
#endif
}
} // namespace cpu

struct HostParallelPool::Impl {
  public:
    explicit Impl(std::function<void(std::size_t)> initialize, bool wait_idle, std::uint64_t idle_spin_ns,
                  std::uint64_t completion_spin_ns)
        : initialize_(std::move(initialize)), wait_idle_workers_(wait_idle), idle_spin_ns_(idle_spin_ns),
          completion_spin_ns_(completion_spin_ns ? completion_spin_ns : idle_spin_ns) {}
    ~Impl() {
        {
            std::lock_guard<std::mutex> lock(mutex_);
            stopping_ = true;
            published_epoch_.fetch_add(1, std::memory_order_release);
        }
        ready_.notify_all();
        for (auto& worker : workers_)
            worker.join();
    }

    void run(std::int64_t begin, std::int64_t end, std::int64_t grain, int threads,
             const std::function<void(std::int64_t, std::int64_t)>& function, HostParallelProfile* profile,
             std::int64_t ready_end = 0, const std::function<void()>* ready = nullptr) {
        // Own the callback until every participant has acknowledged completion.
        const auto started = profile ? ProfileClock::now() : ProfileClock::time_point{};
        std::unique_lock<std::mutex> dispatch(dispatch_mutex_);
        const auto setup_started = profile ? ProfileClock::now() : ProfileClock::time_point{};
        const int participants = static_cast<int>(std::min<std::int64_t>(threads, 1 + (end - begin - 1) / grain));
        // More row ranges let active CPU expert workers share the tail when
        // another worker arrives late. Pools waiting for every worker retain
        // their original balanced partitioning.
        const auto partitions = static_cast<std::int64_t>(participants) * (wait_idle_workers_ ? 1 : 4);
        const auto balanced = 1 + (end - begin - 1) / partitions;
        const auto chunk = ready ? 1 : std::max(grain, balanced);
        {
            std::unique_lock<std::mutex> lock(mutex_);
            // Each new worker starts before the current epoch is published.
            while (workers_.size() < static_cast<std::size_t>(participants - 1)) {
                const auto epoch = epoch_;
                const auto index = workers_.size();
                workers_.emplace_back([this, index, epoch] { worker_loop(index, epoch); });
            }
            if (!wait_idle_workers_) {
                initialized_.wait(lock, [&] { return initialized_workers_ == workers_.size(); });
                if (initialization_failure_)
                    std::rethrow_exception(initialization_failure_);
            }
            function_ = &function;
            next_.store(begin, std::memory_order_relaxed);
            end_ = end;
            chunk_ = chunk;
            stage_end_ = ready_end;
            stage_remaining_.store(ready ? ready_end - begin : 0, std::memory_order_relaxed);
            staged_ = ready != nullptr;
            active_workers_ = participants - 1;
            remaining_ = active_workers_;
            failure_ = nullptr;
            cancelled_.store(false, std::memory_order_relaxed);
            profiling_ = profile != nullptr;
            if (profile) {
                work_ns_ = 0;
                callbacks_ = 0;
                rows_ = 0;
                wake_sum_ns_ = 0;
                wake_max_ns_ = 0;
                worker_arrivals_ = 0;
                published_ = ProfileClock::now();
            }
            ++epoch_;
            if (idle_spin_ns_)
                published_epoch_.store(epoch_, std::memory_order_release);
        }
        const auto setup_ns = profile ? elapsed_ns(setup_started) : 0;
        ready_.notify_all();
        auto caller_work = drain(ready != nullptr); // The caller contributes compute.
        if (ready) {
            std::unique_lock<std::mutex> lock(mutex_);
            done_.wait(lock, [&] { return stage_remaining_.load(std::memory_order_acquire) == 0 || failure_; });
            if (!failure_) {
                lock.unlock();
                try {
                    WorkerScope scope;
                    (*ready)();
                } catch (...) {
                    cancelled_.store(true, std::memory_order_relaxed);
                    lock.lock();
                    if (!failure_)
                        failure_ = std::current_exception();
                    lock.unlock();
                }
            } else
                lock.unlock();
            caller_work += drain();
        }
        const auto wait_started = profile ? ProfileClock::now() : ProfileClock::time_point{};
        std::unique_lock<std::mutex> lock(mutex_);
        if (!wait_idle_workers_) {
            // Unclaimed chunks have been drained or cancelled. Retire workers
            // still asleep; only callbacks already running own the function.
            active_workers_ = 0;
            remaining_ = running_workers_;
        }
        if (completion_spin_ns_ && remaining_) {
            pending_workers_.store(remaining_, std::memory_order_release);
            lock.unlock();
            const auto spin_begin = ProfileClock::now();
            while (pending_workers_.load(std::memory_order_acquire) &&
                   std::uint64_t(elapsed_ns(spin_begin)) < completion_spin_ns_)
                cpu::spin_pause();
            lock.lock();
        }
        done_.wait(lock, [&] { return remaining_ == 0; });
        function_ = nullptr;
        if (profile) {
            *profile = {};
            profile->wall_ns = elapsed_ns(started);
            profile->dispatch_wait_ns = static_cast<std::uint64_t>(
                std::chrono::duration_cast<std::chrono::nanoseconds>(setup_started - started).count());
            profile->setup_ns = setup_ns;
            profile->work_ns = work_ns_.load();
            profile->caller_work_ns = caller_work;
            profile->caller_wait_ns = elapsed_ns(wait_started);
            profile->worker_wake_sum_ns = wake_sum_ns_.load();
            profile->worker_wake_max_ns = wake_max_ns_.load();
            profile->callbacks = callbacks_.load();
            profile->rows = rows_.load();
            profile->worker_arrivals = worker_arrivals_.load();
            profile->participants = participants;
            profile->failed = bool(failure_);
        }
        if (failure_)
            std::rethrow_exception(failure_);
    }

  private:
    std::uint64_t drain(bool prefix_only = false, std::optional<std::int64_t> first = {}) {
        WorkerScope scope;
        std::uint64_t work = 0, callbacks = 0, rows = 0;
        const auto claim = [&] {
            if (!prefix_only)
                return next_.fetch_add(chunk_, std::memory_order_relaxed);
            std::int64_t begin = next_.load(std::memory_order_relaxed);
            while (begin < stage_end_ && !next_.compare_exchange_weak(begin, begin + 1, std::memory_order_relaxed)) {
            }
            return begin < stage_end_ ? begin : end_;
        };
        try {
            auto begin = first ? *first : claim();
            while (begin < end_ && !cancelled_.load(std::memory_order_relaxed)) {
                const auto end = begin + std::min(chunk_, end_ - begin);
                if (profiling_) {
                    const auto started = ProfileClock::now();
                    ++callbacks;
                    try {
                        (*function_)(begin, end);
                    } catch (...) {
                        work += elapsed_ns(started);
                        throw;
                    }
                    work += elapsed_ns(started);
                    rows += end - begin;
                } else
                    (*function_)(begin, end);
                if (staged_ && begin < stage_end_ &&
                    stage_remaining_.fetch_sub(end - begin, std::memory_order_acq_rel) == end - begin) {
                    std::lock_guard<std::mutex> lock(mutex_);
                    done_.notify_all();
                }
                begin = claim();
            }
        } catch (...) {
            cancelled_.store(true, std::memory_order_relaxed);
            std::lock_guard<std::mutex> lock(mutex_);
            if (!failure_)
                failure_ = std::current_exception();
            done_.notify_all();
        }
        if (profiling_) {
            work_ns_.fetch_add(work, std::memory_order_relaxed);
            callbacks_.fetch_add(callbacks, std::memory_order_relaxed);
            rows_.fetch_add(rows, std::memory_order_relaxed);
        }
        return work;
    }

    void worker_loop(std::size_t index, std::uint64_t observed) {
        std::exception_ptr initialization_error;
        try {
            if (initialize_)
                initialize_(index);
        } catch (...) {
            initialization_error = std::current_exception();
        }
        std::unique_lock<std::mutex> lock(mutex_);
        if (initialization_error && !initialization_failure_)
            initialization_failure_ = initialization_error;
        ++initialized_workers_;
        initialized_.notify_one();
        for (;;) {
            if (idle_spin_ns_ && !stopping_ && observed == epoch_) {
                lock.unlock();
                const auto begin = ProfileClock::now();
                while (published_epoch_.load(std::memory_order_acquire) == observed &&
                       std::uint64_t(elapsed_ns(begin)) < idle_spin_ns_)
                    cpu::spin_pause();
                lock.lock();
            }
            ready_.wait(lock, [&] { return stopping_ || observed != epoch_; });
            if (stopping_)
                return;
            observed = epoch_;
            if (index >= static_cast<std::size_t>(active_workers_))
                continue;
            if (initialization_error) {
                if (!failure_)
                    failure_ = initialization_error;
                cancelled_.store(true, std::memory_order_relaxed);
            } else {
                // In an opportunistic pool, a worker owns the callback only
                // after it has claimed rows. A late wake with no rows must
                // not hold up the caller's completion.
                std::optional<std::int64_t> first;
                if (!wait_idle_workers_)
                    first = next_.fetch_add(chunk_, std::memory_order_relaxed);
                if (!first || *first < end_) {
                    ++running_workers_;
                    lock.unlock();
                    if (profiling_) {
                        const auto wake = elapsed_ns(published_);
                        wake_sum_ns_.fetch_add(wake, std::memory_order_relaxed);
                        worker_arrivals_.fetch_add(1, std::memory_order_relaxed);
                        auto maximum = wake_max_ns_.load(std::memory_order_relaxed);
                        while (maximum < wake &&
                               !wake_max_ns_.compare_exchange_weak(maximum, wake, std::memory_order_relaxed)) {
                        }
                    }
                    drain(false, first);
                    lock.lock();
                    --running_workers_;
                }
            }
            --remaining_;
            if (completion_spin_ns_)
                pending_workers_.store(remaining_, std::memory_order_release);
            if (remaining_ == 0)
                done_.notify_one();
        }
    }

    std::mutex dispatch_mutex_, mutex_;
    std::condition_variable ready_, done_, initialized_;
    std::vector<std::thread> workers_;
    const std::function<void(std::int64_t, std::int64_t)>* function_ = nullptr;
    std::atomic<std::int64_t> next_{0};
    std::atomic<bool> cancelled_{false};
    std::int64_t end_ = 0, chunk_ = 1;
    std::int64_t stage_end_ = 0;
    std::atomic<std::int64_t> stage_remaining_{0};
    bool staged_ = false;
    std::uint64_t epoch_ = 0;
    std::atomic<std::uint64_t> published_epoch_{0};
    std::atomic<int> pending_workers_{0};
    int active_workers_ = 0, remaining_ = 0;
    int running_workers_ = 0;
    std::size_t initialized_workers_ = 0;
    std::exception_ptr initialization_failure_;
    bool stopping_ = false;
    bool profiling_ = false;
    ProfileClock::time_point published_;
    std::atomic<std::uint64_t> work_ns_{0}, callbacks_{0}, rows_{0};
    std::atomic<std::uint64_t> wake_sum_ns_{0}, wake_max_ns_{0}, worker_arrivals_{0};
    std::exception_ptr failure_;
    std::function<void(std::size_t)> initialize_;
    bool wait_idle_workers_ = true;
    std::uint64_t idle_spin_ns_ = 0;
    std::uint64_t completion_spin_ns_ = 0;
};

HostParallelPool::HostParallelPool(std::function<void(std::size_t)> initialize, bool wait_idle,
                                   std::uint64_t idle_spin_ns, std::uint64_t completion_spin_ns)
    : impl_(std::make_unique<Impl>(std::move(initialize), wait_idle, idle_spin_ns, completion_spin_ns)) {}
HostParallelPool::~HostParallelPool() = default;

void HostParallelPool::run_staged(std::int64_t end, std::int64_t ready_end, int threads,
                                  const std::function<void(std::int64_t, std::int64_t)>& function,
                                  const std::function<void()>& ready) {
    if (ready_end < 0 || end < ready_end)
        throw std::invalid_argument("invalid staged host work range");
    if (threads <= 1 || inside_host_work || end <= 1) {
        WorkerScope scope;
        if (ready_end)
            function(0, ready_end);
        ready();
        if (ready_end < end)
            function(ready_end, end);
    } else
        impl_->run(0, end, 1, threads, function, nullptr, ready_end, &ready);
}

void HostParallelPool::run(std::int64_t begin, std::int64_t end, std::int64_t grain, int threads,
                           const std::function<void(std::int64_t, std::int64_t)>& function,
                           HostParallelProfile* profile) {
    if (profile)
        *profile = {};
    if (end <= begin)
        return;
    grain = std::max<std::int64_t>(grain, 1);
    if (threads <= 1 || inside_host_work || end - begin <= grain) {
        WorkerScope scope;
        if (!profile) {
            function(begin, end);
            return;
        }
        const auto started = ProfileClock::now();
        profile->participants = 1;
        profile->callbacks = 1;
        try {
            function(begin, end);
            profile->rows = end - begin;
        } catch (...) {
            profile->wall_ns = profile->work_ns = profile->caller_work_ns = elapsed_ns(started);
            profile->failed = true;
            throw;
        }
        profile->wall_ns = profile->work_ns = profile->caller_work_ns = elapsed_ns(started);
    } else
        impl_->run(begin, end, grain, threads, function, profile);
}

void host_parallel_for(std::int64_t begin, std::int64_t end, std::int64_t grain, int threads,
                       const std::function<void(std::int64_t, std::int64_t)>& function) {
    if (end <= begin)
        return;
    grain = std::max<std::int64_t>(grain, 1);
    if (threads <= 1 || inside_host_work || end - begin <= grain) {
        WorkerScope scope;
        function(begin, end);
        return;
    }
    static HostParallelPool pool;
    pool.run(begin, end, grain, threads, function);
}

} // namespace tyloi

namespace tyloi::cpu {
namespace {
struct Core {
    int first = -1, threads = 0, performance = 0;
};
std::vector<Core> os_cores() {
    std::vector<Core> result;
#ifdef _WIN32
    DWORD bytes = 0;
    GetLogicalProcessorInformationEx(RelationProcessorCore, nullptr, &bytes);
    if (!bytes)
        throw std::runtime_error("cannot query CPU cores");
    std::vector<unsigned char> data(bytes);
    if (!GetLogicalProcessorInformationEx(
            RelationProcessorCore, reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(data.data()), &bytes))
        throw std::runtime_error("cannot read CPU core topology");
    GROUP_AFFINITY current{};
    GetThreadGroupAffinity(GetCurrentThread(), &current);
    DWORD_PTR process_mask = 0, system_mask = 0;
    const bool restricted = GetProcessAffinityMask(GetCurrentProcess(), &process_mask, &system_mask) != 0;
    for (DWORD at = 0; at < bytes;) {
        auto* item = reinterpret_cast<PSYSTEM_LOGICAL_PROCESSOR_INFORMATION_EX>(data.data() + at);
        if (!item->Size || item->Size > bytes - at)
            throw std::runtime_error("invalid CPU topology record");
        Core core;
        core.performance = item->Processor.EfficiencyClass;
        for (WORD group = 0; group < item->Processor.GroupCount; ++group) {
            const auto& entry = item->Processor.GroupMask[group];
            auto mask = entry.Mask;
            if (restricted && entry.Group == current.Group)
                mask &= process_mask;
            for (int bit = 0; bit < int(sizeof(KAFFINITY) * 8); ++bit) {
                if (!(mask & (KAFFINITY(1) << bit)))
                    continue;
                if (core.first < 0)
                    core.first = entry.Group * 64 + bit;
                ++core.threads;
            }
        }
        if (core.first >= 0)
            result.push_back(core);
        at += item->Size;
    }
#elif defined(__linux__)
    const auto count = std::max<long>(1, sysconf(_SC_NPROCESSORS_CONF));
    const auto bytes = CPU_ALLOC_SIZE(count);
    cpu_set_t* allowed = CPU_ALLOC(count);
    if (!allowed)
        throw std::bad_alloc();
    CPU_ZERO_S(bytes, allowed);
    const bool known = sched_getaffinity(0, bytes, allowed) == 0;
    std::map<std::pair<int, int>, Core> grouped;
    for (int id = 0; id < count; ++id) {
        if (known && !CPU_ISSET_S(id, bytes, allowed))
            continue;
        int package = 0, physical = id;
        const auto base = "/sys/devices/system/cpu/cpu" + std::to_string(id) + "/topology/";
        std::ifstream(base + "physical_package_id") >> package;
        std::ifstream(base + "core_id") >> physical;
        auto& core = grouped[{package, physical}];
        if (core.first < 0)
            core.first = id;
        ++core.threads;
    }
    CPU_FREE(allowed);
    for (const auto& entry : grouped)
        result.push_back(entry.second);
#elif defined(__APPLE__)
    unsigned physical = 0;
    std::size_t bytes = sizeof(physical);
    if (sysctlbyname("hw.physicalcpu", &physical, &bytes, nullptr, 0) != 0 || !physical)
        throw std::runtime_error("cannot query physical CPU count");
    for (unsigned id = 0; id < physical; ++id)
        result.push_back({static_cast<int>(id), 1, 0});
#else
    const auto physical = std::max(1u, std::thread::hardware_concurrency());
    for (unsigned id = 0; id < physical; ++id)
        result.push_back({static_cast<int>(id), 1, 0});
#endif
    if (result.empty())
        throw std::runtime_error("CPU affinity contains no usable core");
    return result;
}
} // namespace

CpuTopology detect_cpu_topology(bool reserve_caller, PoolAffinity affinity, HostCore host) {
    const auto cores = os_cores();
    const auto maximum = std::max_element(cores.begin(), cores.end(), [](const Core& a, const Core& b) {
                             return a.performance < b.performance;
                         })->performance;
    CpuTopology result;
    for (const auto& core : cores) {
        const bool fast = core.performance == maximum;
        if (fast) {
            ++result.p_cores;
            result.p_threads += core.threads;
        } else
            ++result.e_cores;
        if (affinity == PoolAffinity::PCores && !fast)
            continue;
        result.worker_cores.push_back(core.first);
    }
    result.is_hybrid = result.e_cores != 0;
    if (reserve_caller && !result.worker_cores.empty()) {
        if (host == HostCore::Last && !result.is_hybrid) {
            result.host_core = result.worker_cores.back();
            result.worker_cores.pop_back();
        } else {
            result.host_core = result.worker_cores.front();
            result.worker_cores.erase(result.worker_cores.begin());
        }
    }
    return result;
}

HostCore host_core_setting() {
    const auto* value = std::getenv("TYLOINFER_CPU_HOST_CORE");
    if (!value || std::string(value) == "first")
        return HostCore::First;
    if (std::string(value) == "last")
        return HostCore::Last;
    throw std::invalid_argument("TYLOINFER_CPU_HOST_CORE must be first or last");
}

int planned_host_core() {
    const auto requested = host_core_setting();
    thread_local HostCore cached_setting = HostCore::First;
    thread_local int cached_core = -1;
    if (cached_core < 0 || requested != cached_setting) {
        cached_core = detect_cpu_topology(true, PoolAffinity::All, requested).host_core;
        cached_setting = requested;
    }
    return cached_core;
}

std::vector<int> physical_cores(bool reserve_caller, PoolAffinity affinity) {
    return detect_cpu_topology(reserve_caller, affinity).worker_cores;
}

ThreadAffinity pin_current_thread(int core) {
    ThreadAffinity previous;
    if (core < 0)
        return previous;
#ifdef _WIN32
    struct Selection {
        int core = -1;
        ULONG id = 0;
    };
    thread_local Selection selected;
    if (!detail::thread_cpu_sets(previous.cpu_sets))
        return {};
    if (selected.core != core) {
        ULONG id = 0;
        if (!detail::cpu_set_for_core(core, id))
            return {};
        selected = {core, id};
    }
    if (previous.cpu_sets.size() == 1 && previous.cpu_sets[0] == selected.id)
        return {};
    previous.valid = SetThreadSelectedCpuSets(GetCurrentThread(), &selected.id, 1) != 0;
    if (!previous.valid)
        selected.core = -1;
#elif defined(__linux__)
    const auto count = std::max<long>(sysconf(_SC_NPROCESSORS_CONF), core + 1);
    const auto bytes = CPU_ALLOC_SIZE(count);
    previous.native.resize((bytes + sizeof(std::uint64_t) - 1) / sizeof(std::uint64_t));
    auto* saved = reinterpret_cast<cpu_set_t*>(previous.native.data());
    auto* selected = CPU_ALLOC(count);
    if (!selected)
        throw std::bad_alloc();
    CPU_ZERO_S(bytes, selected);
    CPU_SET_S(core, bytes, selected);
    previous.valid = sched_getaffinity(0, bytes, saved) == 0 && sched_setaffinity(0, bytes, selected) == 0;
    CPU_FREE(selected);
#endif
    return previous;
}

void restore_thread_affinity(const ThreadAffinity& previous) {
    if (!previous.valid)
        return;
#ifdef _WIN32
    (void)SetThreadSelectedCpuSets(GetCurrentThread(), previous.cpu_sets.empty() ? nullptr : previous.cpu_sets.data(),
                                   static_cast<ULONG>(previous.cpu_sets.size()));
#elif defined(__linux__)
    sched_setaffinity(0, previous.native.size() * sizeof(std::uint64_t),
                      reinterpret_cast<const cpu_set_t*>(previous.native.data()));
#endif
}
} // namespace tyloi::cpu

namespace tyloi {
namespace {
void copy_upload(void* target, const void* origin, std::size_t bytes) {
#if defined(__x86_64__) || defined(_M_X64)
    // These buffers are consumed by DMA, so retaining a medium-sized upload
    // in the CPU cache only adds write-allocate traffic. Larger copies already
    // use the platform memcpy's bulk path; preserve its wider-vector loop.
    if (bytes >= (256u << 10) && bytes < (2u << 20)) {
        if (cpu::has_avx2()) {
            const cpu::HostMemoryCopyBatch copy(true);
            copy.copy(target, origin, bytes);
            return;
        }
        auto* dst = static_cast<unsigned char*>(target);
        auto* src = static_cast<const unsigned char*>(origin);
        const auto head = std::min(bytes, (64 - (reinterpret_cast<std::uintptr_t>(dst) & 63)) & 63);
        if (head)
            std::memcpy(dst, src, head);
        dst += head;
        src += head;
        auto remaining = bytes - head;
        while (remaining >= 128) {
            const auto a = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src));
            const auto b = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16));
            const auto c = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 32));
            const auto d = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 48));
            const auto e = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 64));
            const auto f = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 80));
            const auto g = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 96));
            const auto h = _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 112));
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst), a);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 16), b);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 32), c);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 48), d);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 64), e);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 80), f);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 96), g);
            _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 112), h);
            dst += 128;
            src += 128;
            remaining -= 128;
        }
        if (remaining >= 64) {
            for (int i = 0; i < 4; ++i)
                _mm_stream_si128(reinterpret_cast<__m128i*>(dst + 16 * i),
                                 _mm_loadu_si128(reinterpret_cast<const __m128i*>(src + 16 * i)));
            dst += 64;
            src += 64;
            remaining -= 64;
        }
        if (remaining)
            std::memcpy(dst, src, remaining);
        // Each participating worker must finish its own write-combining
        // stores before the caller can submit DMA from these destinations.
        _mm_sfence();
        static std::atomic<bool> reported{false};
        if (!reported.load(std::memory_order_relaxed) && !reported.exchange(true, std::memory_order_relaxed))
            std::fprintf(stderr, "host_streaming_copy scope=first_medium_upload enabled=1 bytes=%zu\n", bytes);
        return;
    }
#endif
    if (bytes)
        std::memcpy(target, origin, bytes);
}

using CopyClock = std::chrono::steady_clock;
std::uint64_t duration_ns(CopyClock::time_point begin, CopyClock::time_point end) noexcept {
    return static_cast<std::uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(end - begin).count());
}

struct ThreadCounters {
    std::uint64_t cpu_ns = 0, cycles = 0;
    bool cpu_valid = false, cycles_valid = false;
};
ThreadCounters thread_counters() noexcept {
    ThreadCounters result;
#if defined(_WIN32)
    FILETIME created{}, exited{}, kernel{}, user{};
    if (GetThreadTimes(GetCurrentThread(), &created, &exited, &kernel, &user)) {
        const auto ticks = [](const FILETIME& value) {
            return (std::uint64_t(value.dwHighDateTime) << 32) | value.dwLowDateTime;
        };
        result.cpu_ns = (ticks(kernel) + ticks(user)) * 100;
        result.cpu_valid = true;
    }
    ULONG64 cycles = 0;
    if (QueryThreadCycleTime(GetCurrentThread(), &cycles)) {
        result.cycles = cycles;
        result.cycles_valid = true;
    }
#elif defined(__linux__)
    timespec value{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &value) == 0) {
        result.cpu_ns = std::uint64_t(value.tv_sec) * 1000000000 + std::uint64_t(value.tv_nsec);
        result.cpu_valid = true;
    }
#endif
    return result;
}

struct ProcessFaults {
    std::uint64_t count = 0;
    bool valid = false;
};
ProcessFaults process_faults() noexcept {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS value{};
    value.cb = sizeof(value);
    if (K32GetProcessMemoryInfo(GetCurrentProcess(), &value, sizeof(value)))
        return {value.PageFaultCount, true};
#elif defined(__linux__)
    rusage value{};
    if (getrusage(RUSAGE_SELF, &value) == 0 && value.ru_minflt >= 0 && value.ru_majflt >= 0)
        return {std::uint64_t(value.ru_minflt) + std::uint64_t(value.ru_majflt), true};
#endif
    return {};
}

bool fault_delta(ProcessFaults before, ProcessFaults after, std::uint64_t& value) noexcept {
    if (!before.valid || !after.valid)
        return false;
#if defined(_WIN32)
    // The public Windows counter is DWORD and may wrap.
    value = std::uint32_t(after.count) - std::uint32_t(before.count);
#else
    if (after.count < before.count)
        return false;
    value = after.count - before.count;
#endif
    return true;
}

template <bool Destination> void inspect_pages(const std::vector<HostCopy>& copies, HostCopyProfile& profile) noexcept {
#if defined(_WIN32)
    const auto started = CopyClock::now();
    auto& calls = Destination ? profile.destination_probe_calls : profile.source_probe_calls;
    auto& resident = Destination ? profile.destination_pages_resident : profile.source_pages_resident;
    auto& nonresident = Destination ? profile.destination_pages_nonresident : profile.source_pages_nonresident;
    auto& unknown = Destination ? profile.destination_pages_unknown : profile.source_pages_unknown;
    ++calls;
    SYSTEM_INFO system{};
    GetSystemInfo(&system);
    const std::uintptr_t page = system.dwPageSize;
    std::array<PSAPI_WORKING_SET_EX_INFORMATION, 128> query{};
    std::size_t count = 0;
    const auto flush = [&] {
        if (!count)
            return;
        if (K32QueryWorkingSetEx(GetCurrentProcess(), query.data(), DWORD(count * sizeof(query[0])))) {
            for (std::size_t i = 0; i < count; ++i) {
                const auto& attributes = query[i].VirtualAttributes;
                if (attributes.Valid) {
                    ++resident;
                    if constexpr (Destination) {
                        const auto protection = attributes.Win32Protection & 0xff;
                        profile.destination_pages_writable +=
                            protection == PAGE_READWRITE || protection == PAGE_EXECUTE_READWRITE;
                        profile.destination_pages_copy_on_write +=
                            protection == PAGE_WRITECOPY || protection == PAGE_EXECUTE_WRITECOPY;
                        profile.destination_pages_shared += attributes.Shared;
                    }
                } else
                    ++nonresident;
            }
        } else
            unknown += count;
        count = 0;
    };
    for (const auto& copy : copies)
        if (copy.bytes) {
            const auto first = reinterpret_cast<std::uintptr_t>(Destination ? copy.destination : copy.source);
            if (!page || copy.bytes - 1 > std::numeric_limits<std::uintptr_t>::max() - first) {
                ++unknown;
                continue;
            }
            const auto last = first + copy.bytes - 1;
            // Query the first legal endpoint byte, then only page starts strictly
            // inside this range. Never query an aligned address before its start.
            for (auto at = first;;) {
                query[count] = {};
                query[count++].VirtualAddress = reinterpret_cast<void*>(at);
                if (count == query.size())
                    flush();
                const auto step = page - at % page;
                if (last - at < step)
                    break;
                at += step;
            }
        }
    flush();
    auto& elapsed = Destination ? profile.destination_probe_ns : profile.source_probe_ns;
    elapsed += duration_ns(started, CopyClock::now());
#else
    (void)copies;
    (void)profile;
#endif
}

struct CopyObservation {
    struct Range {
        std::uint64_t wall_ns = 0, cpu_ns = 0, cycles = 0, process_page_faults = 0;
        bool measured = false, cpu_valid = false, cycles_valid = false, faults_valid = false;
    };
    HostCopyProfile& profile;
    std::vector<Range> ranges;
    ProcessFaults faults;
    CopyClock::time_point started;

    void begin(const std::vector<HostCopy>& copies, bool serial, bool busy) {
        ranges.resize(copies.size());
        if (serial) {
            if (busy)
                ++profile.busy_fallback_calls;
            else
                ++profile.serial_calls;
            if (profile.inspect_source_pages)
                inspect_pages<false>(copies, profile);
            if (profile.inspect_destination_pages)
                inspect_pages<true>(copies, profile);
        } else
            ++profile.parallel_calls;
        faults = process_faults();
        started = CopyClock::now();
    }
    void copy(const HostCopy& part, std::size_t index) {
        if (!part.bytes) {
            copy_upload(part.destination, part.source, 0);
            return;
        }
        auto& range = ranges[index]; // Each range is claimed by exactly one worker.
        const auto faults_before = process_faults();
        const auto before = thread_counters();
        const auto begin = CopyClock::now();
        const auto finish = [&] {
            const auto end = CopyClock::now();
            const auto after = thread_counters();
            const auto faults_after = process_faults();
            range.wall_ns = duration_ns(begin, end);
            range.measured = true;
            range.faults_valid = fault_delta(faults_before, faults_after, range.process_page_faults);
            if (before.cpu_valid && after.cpu_valid && after.cpu_ns >= before.cpu_ns) {
                range.cpu_ns = after.cpu_ns - before.cpu_ns;
                range.cpu_valid = true;
            }
            if (before.cycles_valid && after.cycles_valid && after.cycles >= before.cycles) {
                range.cycles = after.cycles - before.cycles;
                range.cycles_valid = true;
            }
        };
        try {
            copy_upload(part.destination, part.source, part.bytes);
        } catch (...) {
            finish();
            throw;
        }
        finish();
    }
    void finish(const std::vector<HostCopy>& copies, bool serial, bool failed) noexcept {
        const auto ended = CopyClock::now();
        const auto after = process_faults();
        profile.wall_ns = duration_ns(started, ended);
        profile.failed = failed;
        if (fault_delta(faults, after, profile.process_page_faults))
            profile.process_fault_samples = 1;
        for (std::size_t i = 0; i < ranges.size(); ++i) {
            const auto& range = ranges[i];
            if (!range.measured)
                continue;
            ++profile.measured_ranges;
            profile.range_wall_ns += range.wall_ns;
            if (!profile.max_range_bytes || range.wall_ns > profile.max_range_wall_ns) {
                profile.max_range_wall_ns = range.wall_ns;
                profile.max_range_bytes = copies[i].bytes;
                profile.max_range_cpu_ns = range.cpu_ns;
                profile.max_range_cycles = range.cycles;
                profile.max_range_cpu_valid = range.cpu_valid;
                profile.max_range_cycles_valid = range.cycles_valid;
                profile.max_range_process_page_faults = range.process_page_faults;
                profile.max_range_faults_valid = range.faults_valid;
            }
            if (range.cpu_valid) {
                profile.thread_cpu_ns += range.cpu_ns;
                ++profile.cpu_time_samples;
            }
            if (range.cycles_valid) {
                profile.thread_cycles += range.cycles;
                ++profile.cpu_cycle_samples;
            }
        }
        if (serial && !copies.empty()) {
            profile.parallel.participants = 1;
            profile.parallel.callbacks = 1;
            profile.parallel.rows = failed ? 0 : copies.size();
            profile.parallel.wall_ns = profile.parallel.work_ns = profile.parallel.caller_work_ns = profile.wall_ns;
            profile.parallel.failed = failed;
        }
    }
};

struct CopyPool {
    HostParallelPool pool{{}, false};
    std::mutex dispatch;
    std::atomic<bool> reported{false};
};
CopyPool& copy_pool() {
    static CopyPool state;
    return state;
}
} // namespace
void copy_host_range(const HostCopy& copy) {
    if (copy.bytes && (!copy.destination || !copy.source))
        throw std::invalid_argument("host copy range has a null endpoint");
    copy_upload(copy.destination, copy.source, copy.bytes);
}
namespace {
template <bool Observed> void copy_ranges(const std::vector<HostCopy>& copies, CopyObservation* observation) {
    std::size_t bytes = 0;
    std::size_t bulk_ranges = 0;
    for (const auto& copy : copies) {
        if (copy.bytes && (!copy.destination || !copy.source))
            throw std::invalid_argument("host copy range has a null endpoint");
        if (copy.bytes > std::numeric_limits<std::size_t>::max() - bytes)
            throw std::overflow_error("host copy batch size overflow");
        bytes += copy.bytes;
        if (copy.bytes >= (256u << 10))
            ++bulk_ranges;
    }
    if constexpr (Observed)
        observation->profile.bytes = bytes;
    const auto copy = [&](std::int64_t begin, std::int64_t end) {
        for (auto i = begin; i < end; ++i) {
            const auto& part = copies[std::size_t(i)];
            if constexpr (Observed)
                observation->copy(part, std::size_t(i));
            else
                copy_upload(part.destination, part.source, part.bytes);
        }
    };
    const auto execute = [&](bool serial, bool busy, auto&& work) {
        if constexpr (Observed) {
            observation->begin(copies, serial, busy);
            try {
                work();
            } catch (...) {
                observation->finish(copies, serial, true);
                throw;
            }
            observation->finish(copies, serial, false);
        } else
            work();
    };
    const auto threads = static_cast<int>(std::min({bulk_ranges, bytes / (2u << 20), std::size_t(4),
                                                    std::size_t(std::max(1u, std::thread::hardware_concurrency()))}));
    if (threads < 2) {
        execute(true, false, [&] { copy(0, std::int64_t(copies.size())); });
        return;
    }
    auto& state = copy_pool();
    // Decode uploads and background residency updates own separate packets.
    // A busy shared pool should never delay the copy for another packet.
    const std::unique_lock claim(state.dispatch, std::try_to_lock);
    if (!claim.owns_lock()) {
        execute(true, true, [&] { copy(0, std::int64_t(copies.size())); });
        return;
    }
    const bool observe =
        !state.reported.load(std::memory_order_relaxed) && !state.reported.exchange(true, std::memory_order_relaxed);
    HostParallelProfile profile;
    auto* measured = observe ? &profile : nullptr;
    if constexpr (Observed)
        measured = &observation->profile.parallel;
    execute(false, false, [&] { state.pool.run(0, std::int64_t(copies.size()), 1, threads, copy, measured); });
    if (observe)
        std::fprintf(stderr,
                     "host_parallel_copy scope=first_large_batch enabled=1 ranges=%zu bytes=%zu participants=%d\n",
                     copies.size(), bytes, measured->participants);
}
} // namespace

void copy_host_ranges(const std::vector<HostCopy>& copies) { copy_ranges<false>(copies, nullptr); }

void copy_host_ranges_profiled(const std::vector<HostCopy>& copies, HostCopyProfile& profile) {
    const bool inspect = profile.inspect_source_pages;
    const bool inspect_destination = profile.inspect_destination_pages;
    profile = {};
    profile.inspect_source_pages = inspect;
    profile.inspect_destination_pages = inspect_destination;
    profile.calls = 1;
    profile.ranges = copies.size();
    CopyObservation observation{profile};
    try {
        copy_ranges<true>(copies, &observation);
    } catch (...) {
        profile.failed = true;
        throw;
    }
}

void HostCopyProfile::merge(const HostCopyProfile& other) noexcept {
    inspect_source_pages = inspect_source_pages || other.inspect_source_pages;
    inspect_destination_pages = inspect_destination_pages || other.inspect_destination_pages;
    failed = failed || other.failed;
#define SUM(field) field += other.field
    SUM(calls);
    SUM(serial_calls);
    SUM(parallel_calls);
    SUM(busy_fallback_calls);
    SUM(bytes);
    SUM(ranges);
    SUM(measured_ranges);
    SUM(wall_ns);
    SUM(range_wall_ns);
    SUM(thread_cpu_ns);
    SUM(thread_cycles);
    SUM(cpu_time_samples);
    SUM(cpu_cycle_samples);
    SUM(process_page_faults);
    SUM(process_fault_samples);
    SUM(source_probe_ns);
    SUM(source_probe_calls);
    SUM(source_pages_resident);
    SUM(source_pages_nonresident);
    SUM(source_pages_unknown);
    SUM(destination_probe_ns);
    SUM(destination_probe_calls);
    SUM(destination_pages_resident);
    SUM(destination_pages_nonresident);
    SUM(destination_pages_unknown);
    SUM(destination_pages_writable);
    SUM(destination_pages_copy_on_write);
    SUM(destination_pages_shared);
    SUM(parallel.wall_ns);
    SUM(parallel.dispatch_wait_ns);
    SUM(parallel.setup_ns);
    SUM(parallel.work_ns);
    SUM(parallel.caller_work_ns);
    SUM(parallel.caller_wait_ns);
    SUM(parallel.worker_wake_sum_ns);
    SUM(parallel.callbacks);
    SUM(parallel.rows);
    SUM(parallel.worker_arrivals);
#undef SUM
    if (other.max_range_bytes && (!max_range_bytes || other.max_range_wall_ns > max_range_wall_ns)) {
        max_range_wall_ns = other.max_range_wall_ns;
        max_range_bytes = other.max_range_bytes;
        max_range_cpu_ns = other.max_range_cpu_ns;
        max_range_cycles = other.max_range_cycles;
        max_range_cpu_valid = other.max_range_cpu_valid;
        max_range_cycles_valid = other.max_range_cycles_valid;
        max_range_process_page_faults = other.max_range_process_page_faults;
        max_range_faults_valid = other.max_range_faults_valid;
    }
    parallel.worker_wake_max_ns = std::max(parallel.worker_wake_max_ns, other.parallel.worker_wake_max_ns);
    parallel.participants = std::max(parallel.participants, other.parallel.participants);
    parallel.failed = parallel.failed || other.parallel.failed;
}
} // namespace tyloi
