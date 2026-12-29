#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>
#include <atomic>
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#elif defined(_MSC_VER) && (defined(_M_ARM64) || defined(_M_ARM))
#include <intrin.h>
#endif

namespace tyloi {

// Optional observations of one synchronous dispatch. Work sums span parallel
// participants; wake delays overlap compute and must not be added to wall time.
struct HostParallelProfile {
    std::uint64_t wall_ns = 0, dispatch_wait_ns = 0, setup_ns = 0;
    std::uint64_t work_ns = 0, caller_work_ns = 0, caller_wait_ns = 0;
    std::uint64_t worker_wake_sum_ns = 0, worker_wake_max_ns = 0;
    std::uint64_t callbacks = 0, rows = 0, worker_arrivals = 0;
    int participants = 0;
    bool failed = false;
};

// Independent worker groups let file reads overlap CPU expert computation.
class HostParallelPool {
  public:
    explicit HostParallelPool(std::function<void(std::size_t)> initialize = {}, bool wait_idle_workers = true,
                              std::uint64_t idle_spin_ns = 0, std::uint64_t completion_spin_ns = 0);
    ~HostParallelPool();
    HostParallelPool(const HostParallelPool&) = delete;
    HostParallelPool& operator=(const HostParallelPool&) = delete;
    void run(std::int64_t begin, std::int64_t end, std::int64_t grain, int threads,
             const std::function<void(std::int64_t, std::int64_t)>& function, HostParallelProfile* profile = nullptr);
    void run_staged(std::int64_t end, std::int64_t ready_end, int threads,
                    const std::function<void(std::int64_t, std::int64_t)>& function,
                    const std::function<void()>& ready);

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Persistent host workers. Concurrent callers are serialized; nested work
// executes on its calling worker so it cannot wait for the same pool.
void host_parallel_for(std::int64_t begin, std::int64_t end, std::int64_t grain, int threads,
                       const std::function<void(std::int64_t, std::int64_t)>& function);

namespace cpu {
enum class PoolAffinity { Auto, PCores, All };
enum class HostCore { First, Last };
struct CpuTopology {
    bool is_hybrid = false;
    int p_cores = 0, p_threads = 0, e_cores = 0;
    std::vector<int> worker_cores;
    int host_core = -1;
};
CpuTopology detect_cpu_topology(bool reserve_caller, PoolAffinity = PoolAffinity::All, HostCore = HostCore::First);
HostCore host_core_setting();
int planned_host_core();
std::vector<int> physical_cores(bool reserve_caller, PoolAffinity = PoolAffinity::All);
struct ThreadAffinity {
    std::vector<std::uint64_t> native;
    std::vector<unsigned long> cpu_sets;
    bool valid = false;
};
ThreadAffinity pin_current_thread(int core);
void restore_thread_affinity(const ThreadAffinity& previous);
class ScopedHostAffinity {
  public:
    explicit ScopedHostAffinity(int core) : previous_(pin_current_thread(core)) {}
    ~ScopedHostAffinity() { restore_thread_affinity(previous_); }
    ScopedHostAffinity(const ScopedHostAffinity&) = delete;
    ScopedHostAffinity& operator=(const ScopedHostAffinity&) = delete;

  private:
    ThreadAffinity previous_;
};

// Let a spinning worker release execution resources to its sibling.
inline void spin_pause() noexcept {
#if defined(_M_X64) || defined(_M_IX86) || defined(__x86_64__) || defined(__i386__)
    _mm_pause();
#elif defined(_MSC_VER) && (defined(_M_ARM64) || defined(_M_ARM))
    __yield();
#elif defined(__aarch64__)
    __asm__ __volatile__("yield" ::: "memory");
#else
    std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
}

bool has_avx2();
bool has_avx2_f16c();
bool has_avx2_f16c_fma();

// Copy non-overlapping host fields and publish their stores when the batch ends.
class HostMemoryCopyBatch {
    using Copy = void (*)(void*, const void*, std::size_t) noexcept;
    using Finish = void (*)() noexcept;
    Copy copy_;
    Finish finish_ = nullptr;

  public:
    explicit HostMemoryCopyBatch(bool streaming = true) noexcept;
    ~HostMemoryCopyBatch() noexcept {
        if (finish_)
            finish_();
    }
    HostMemoryCopyBatch(const HostMemoryCopyBatch&) = delete;
    HostMemoryCopyBatch& operator=(const HostMemoryCopyBatch&) = delete;
    void copy(void* destination, const void* source, std::size_t bytes) const noexcept { copy_(destination, source, bytes); }
};
} // namespace cpu

} // namespace tyloi

namespace tyloi {
struct HostCopy {
    void* destination;
    const void* source;
    std::size_t bytes;
};

// Copy on the calling thread, without serializing independent I/O workers.
// Uses the same DMA-friendly stores as the batch helper.
void copy_host_range(const HostCopy& copy);

// Synchronous completion; destinations must be mutually disjoint. Several
// large ranges can share persistent CPU workers before a DMA submission.
void copy_host_ranges(const std::vector<HostCopy>& copies);

// Explicit diagnostics only. Times are nanoseconds; CPU cycles are raw
// scheduled-thread cycles, never converted using an assumed CPU frequency.
struct HostCopyProfile {
    // Optional Windows endpoint working-set queries, before serial copies only.
    // Queries do not touch payload bytes. Repeated pages are counted
    // per range, and residency can change immediately after the observation.
    bool inspect_source_pages = false;
    bool inspect_destination_pages = false;
    // Path counts describe dispatch selection. A nested pool call can select
    // parallel while HostParallelPool safely executes it with participants=1.
    std::uint64_t calls = 0, serial_calls = 0, parallel_calls = 0, busy_fallback_calls = 0;
    std::uint64_t bytes = 0, ranges = 0, measured_ranges = 0;
    // Dispatch wall excludes source/destination queries and batch counter sampling.
    // range_wall sums only copy_upload calls and can exceed dispatch wall.
    std::uint64_t wall_ns = 0, range_wall_ns = 0;
    std::uint64_t max_range_wall_ns = 0, max_range_bytes = 0;
    std::uint64_t max_range_cpu_ns = 0, max_range_cycles = 0;
    bool max_range_cpu_valid = false, max_range_cycles_valid = false;
    // Still process-wide: concurrent faults can occur inside this range.
    std::uint64_t max_range_process_page_faults = 0;
    bool max_range_faults_valid = false;
    std::uint64_t thread_cpu_ns = 0, thread_cycles = 0;
    // A zero sample count means unavailable, not zero CPU work. Windows CPU
    // time may be quantized too coarsely for a short copy despite a valid sample.
    std::uint64_t cpu_time_samples = 0, cpu_cycle_samples = 0;
    // Process-wide soft+hard faults, including concurrent activity. These
    // counters cannot attribute faults to this copy or to source/destination.
    std::uint64_t process_page_faults = 0, process_fault_samples = 0;
    std::uint64_t source_probe_ns = 0, source_probe_calls = 0;
    std::uint64_t source_pages_resident = 0, source_pages_nonresident = 0, source_pages_unknown = 0;
    std::uint64_t destination_probe_ns = 0, destination_probe_calls = 0;
    std::uint64_t destination_pages_resident = 0, destination_pages_nonresident = 0, destination_pages_unknown = 0;
    // Protection/shared bits are counted only on Valid working-set entries.
    // Writable means READWRITE/EXECUTE_READWRITE; copy-on-write is separate.
    std::uint64_t destination_pages_writable = 0, destination_pages_copy_on_write = 0, destination_pages_shared = 0;
    HostParallelProfile parallel;
    bool failed = false;

    // Counts/times sum; maximum range keeps its matching byte count. Pool
    // participants and worker_wake_max_ns are maxima, and failures are ORed.
    void merge(const HostCopyProfile& other) noexcept;
};

// Same validation, copy algorithm and shared pool as copy_host_ranges.
// Resets results (preserving page-inspection options), joins all workers, and
// propagates the original exception. The one-argument API does no new probes.
void copy_host_ranges_profiled(const std::vector<HostCopy>& copies, HostCopyProfile& profile);

} // namespace tyloi
