#pragma once
#include "host_parallel.h"
#include <cstddef>
#include <cstdint>
#include <vector>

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
