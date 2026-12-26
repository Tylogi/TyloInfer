#include "host_copy.h"
#include "features.h"
#include "host_memory_copy.h"
#include "host_parallel.h"
#include <algorithm>
#include <atomic>
#include <array>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstring>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <thread>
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
#include <sys/resource.h>
#include <time.h>
#endif
#if defined(__x86_64__) || defined(_M_X64)
#include <emmintrin.h>
#endif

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
