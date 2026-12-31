#include "engine/memory/parallel.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <cstring>
#include <exception>
#include <iostream>
#include <limits>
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
#endif

namespace {
using tyloi::memory::HostCopy;
using tyloi::memory::HostCopyProfile;
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}

void accounting(const tyloi::memory::HostCopyProfile& profile, std::size_t bytes, std::size_t ranges) {
    require(!profile.failed && profile.calls == 1 && profile.bytes == bytes && profile.ranges == ranges,
            "copy profile lost batch counts");
    require(profile.serial_calls + profile.parallel_calls + profile.busy_fallback_calls == 1,
            "copy profile omitted or duplicated its actual path");
    require(profile.max_range_wall_ns <= profile.range_wall_ns && profile.max_range_wall_ns <= profile.wall_ns,
            "copy range wall escaped the dispatch interval");
    require(profile.cpu_time_samples <= profile.measured_ranges && profile.cpu_cycle_samples <= profile.measured_ranges,
            "copy profile counted counters for an unmeasured range");
    require(!profile.max_range_cpu_valid ||
                (profile.cpu_time_samples && profile.thread_cpu_ns >= profile.max_range_cpu_ns),
            "maximum range CPU time is not part of measured work");
    require(!profile.max_range_cycles_valid ||
                (profile.cpu_cycle_samples && profile.thread_cycles >= profile.max_range_cycles),
            "maximum range cycles are not part of measured work");
    require(!profile.max_range_faults_valid ||
                (profile.measured_ranges && (!profile.process_fault_samples ||
                                             profile.max_range_process_page_faults <= profile.process_page_faults)),
            "maximum range faults escaped the process-wide batch interval");
    require(profile.destination_pages_writable + profile.destination_pages_copy_on_write <=
                    profile.destination_pages_resident &&
                profile.destination_pages_shared <= profile.destination_pages_resident,
            "destination attributes were decoded from invalid working-set entries");
    require(profile.parallel.rows == ranges && profile.parallel.wall_ns <= profile.wall_ns,
            "copy profile lost completed pool rows or nested wall time");
    if (profile.serial_calls || profile.busy_fallback_calls) {
        require(profile.parallel.participants == 1 && profile.parallel.callbacks == 1 &&
                    profile.parallel.caller_wait_ns == 0 && profile.parallel.worker_arrivals == 0,
                "serial copy was reported as worker wait");
        require(profile.parallel.work_ns == profile.parallel.caller_work_ns,
                "serial work was assigned to another thread");
    }
}

void serial_checks() {
    tyloi::memory::HostCopyProfile total;
    for (const std::size_t bytes :
         {std::size_t(1), std::size_t(63), std::size_t(262145), std::size_t(600 * 1024 + 3)}) {
        std::vector<unsigned char> source(bytes + 7), target(bytes + 17, 0xa5);
        for (std::size_t i = 0; i < source.size(); ++i)
            source[i] = static_cast<unsigned char>(i * 137 + i / 17);
        tyloi::memory::HostCopyProfile profile;
        profile.inspect_source_pages = true;
        profile.inspect_destination_pages = true;
        tyloi::memory::copy_host_ranges_profiled({{target.data() + 5, source.data() + 3, bytes}, {nullptr, nullptr, 0}},
                                                 profile);
        accounting(profile, bytes, 2);
        require(profile.serial_calls == 1 && profile.measured_ranges == 1 && profile.max_range_bytes == bytes,
                "sub-MiB copy did not use the original serial path");
        require(std::equal(source.begin() + 3, source.begin() + 3 + bytes, target.begin() + 5) &&
                    std::all_of(target.begin(), target.begin() + 5, [](auto value) { return value == 0xa5; }) &&
                    std::all_of(target.begin() + 5 + bytes, target.end(), [](auto value) { return value == 0xa5; }),
                "profiled serial copy changed payload or guards");
#if defined(_WIN32)
        SYSTEM_INFO system{};
        GetSystemInfo(&system);
        const auto offset = reinterpret_cast<std::uintptr_t>(source.data() + 3) % system.dwPageSize;
        const auto pages = (offset + bytes + system.dwPageSize - 1) / system.dwPageSize;
        require(profile.source_probe_calls == 1 &&
                    profile.source_pages_resident + profile.source_pages_nonresident + profile.source_pages_unknown ==
                        pages,
                "source query omitted a legal page or queried outside the range");
        const auto destination_offset = reinterpret_cast<std::uintptr_t>(target.data() + 5) % system.dwPageSize;
        const auto destination_pages = (destination_offset + bytes + system.dwPageSize - 1) / system.dwPageSize;
        require(profile.destination_probe_calls == 1 && profile.destination_pages_resident +
                                                                profile.destination_pages_nonresident +
                                                                profile.destination_pages_unknown ==
                                                            destination_pages,
                "destination query omitted a legal page or queried outside the range");
        require(profile.destination_pages_writable == profile.destination_pages_resident &&
                    profile.destination_pages_copy_on_write == 0,
                "private writable destination protection was misclassified");
#else
        require(profile.source_probe_calls == 0 && profile.source_probe_ns == 0,
                "unsupported source residency query was reported as available");
        require(profile.destination_probe_calls == 0 && profile.destination_probe_ns == 0,
                "unsupported destination residency query was reported as available");
#endif
        total.merge(profile);
    }
    require(total.calls == 4 && total.serial_calls == 4 && total.measured_ranges == 4 && total.ranges == 8,
            "copy profile merge lost serial samples");

    // Keep function-pointer compatibility and verify that an ordinary call
    // cannot overwrite an unrelated, caller-owned diagnostic record.
    auto* ordinary = &tyloi::memory::copy_host_ranges;
    unsigned char source = 42, target = 0;
    const auto calls = total.calls;
    ordinary({{&target, &source, 1}});
    require(target == source && total.calls == calls, "ordinary copy changed diagnostic state");
    tyloi::memory::copy_host_ranges_profiled({}, total);
    require(total.calls == 1 && total.bytes == 0 && total.ranges == 0 && total.measured_ranges == 0 &&
                total.max_range_bytes == 0 && total.thread_cpu_ns == 0 && total.thread_cycles == 0 &&
                !total.max_range_faults_valid && total.inspect_source_pages && total.inspect_destination_pages &&
                total.destination_pages_resident == 0 && total.destination_pages_nonresident == 0,
            "empty copy retained previous measurements");
}

void failure_checks() {
    unsigned char source = 19, target = 0xa5;
    tyloi::memory::HostCopyProfile profile;
    profile.inspect_source_pages = true;
    profile.inspect_destination_pages = true;
    bool failed = false;
    try {
        tyloi::memory::copy_host_ranges_profiled({{&target, &source, 1}, {nullptr, &source, 1}}, profile);
    } catch (const std::invalid_argument&) {
        failed = true;
    }
    require(failed && profile.failed && target == 0xa5 && profile.measured_ranges == 0 &&
                profile.source_probe_calls == 0 && profile.destination_probe_calls == 0,
            "invalid copy did not fail before observation and writes");
    failed = false;
    try {
        tyloi::memory::copy_host_ranges_profiled(
            {{&target, &source, std::numeric_limits<std::size_t>::max()}, {&target, &source, 1}}, profile);
    } catch (const std::overflow_error&) {
        failed = true;
    }
    require(failed && profile.failed && target == 0xa5 && profile.measured_ranges == 0,
            "overflowing copy reached a destination");
    tyloi::memory::copy_host_ranges_profiled({{&target, &source, 1}}, profile);
    accounting(profile, 1, 1);
    require(target == source && profile.inspect_source_pages && profile.inspect_destination_pages,
            "copy failed to recover or lost its query options");
}

void parallel_checks() {
    constexpr int clients = 4, parts = 4, repeats = 3;
    constexpr std::size_t bytes = (2u << 20) + 17;
    std::vector<std::vector<unsigned char>> sources(parts);
    for (int part = 0; part < parts; ++part) {
        sources[part].resize(bytes);
        for (std::size_t i = 0; i < bytes; ++i)
            sources[part][i] = static_cast<unsigned char>(i * 31 + part * 73);
    }
    // Warm the public shared pool; concurrent callers may take its existing
    // nonblocking fallback. Do not require a particular OS scheduling order.
    std::vector<unsigned char> warm(parts * bytes);
    std::vector<tyloi::memory::HostCopy> warm_copies;
    for (int part = 0; part < parts; ++part)
        warm_copies.push_back({warm.data() + part * bytes, sources[part].data(), bytes});
    tyloi::memory::HostCopyProfile warm_profile;
    tyloi::memory::copy_host_ranges_profiled(warm_copies, warm_profile);
    accounting(warm_profile, parts * bytes, parts);
    if (std::thread::hardware_concurrency() >= 2)
        require(warm_profile.parallel_calls == 1, "large batch did not use the existing parallel policy");
    std::atomic<int> ready{0};
    std::atomic<bool> go{false};
    std::vector<std::thread> workers;
    std::vector<std::exception_ptr> errors(clients);
    std::vector<tyloi::memory::HostCopyProfile> totals(clients);
    struct ReleaseJoin {
        std::atomic<bool>& go;
        std::vector<std::thread>& workers;
        ~ReleaseJoin() {
            go = true;
            for (auto& worker : workers)
                if (worker.joinable())
                    worker.join();
        }
    } release{go, workers};
    for (int client = 0; client < clients; ++client)
        workers.emplace_back([&, client] {
            try {
                std::vector<unsigned char> target(parts * (bytes + 2), 0xa5);
                std::vector<tyloi::memory::HostCopy> copies;
                for (int part = 0; part < parts; ++part)
                    copies.push_back({target.data() + part * (bytes + 2) + 1, sources[part].data(), bytes});
                ++ready;
                const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
                while (!go.load() && std::chrono::steady_clock::now() < deadline)
                    std::this_thread::yield();
                require(go.load(), "concurrent copy start timed out");
                for (int repeat = 0; repeat < repeats; ++repeat) {
                    tyloi::memory::HostCopyProfile profile;
                    tyloi::memory::copy_host_ranges_profiled(copies, profile);
                    accounting(profile, parts * bytes, parts);
                    require(profile.measured_ranges == parts && profile.max_range_bytes == bytes,
                            "parallel copy lost range work");
                    for (int part = 0; part < parts; ++part) {
                        const auto start = target.begin() + part * (bytes + 2);
                        require(*start == 0xa5 && *(start + bytes + 1) == 0xa5 &&
                                    std::equal(sources[part].begin(), sources[part].end(), start + 1),
                                "parallel profile changed bytes or destination guards");
                    }
                    totals[client].merge(profile);
                }
            } catch (...) {
                errors[client] = std::current_exception();
            }
        });
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (ready.load() != clients && std::chrono::steady_clock::now() < deadline)
        std::this_thread::yield();
    go = true;
    for (auto& worker : workers)
        worker.join();
    for (const auto& error : errors)
        if (error)
            std::rethrow_exception(error);
    tyloi::memory::HostCopyProfile total;
    for (const auto& profile : totals)
        total.merge(profile);
    require(total.calls == clients * repeats && total.bytes == clients * repeats * parts * bytes &&
                total.measured_ranges == clients * repeats * parts,
            "concurrent profiles leaked or duplicated another caller's work");
    std::cout << "host copy concurrent paths parallel=" << total.parallel_calls
              << " busy_fallback=" << total.busy_fallback_calls << " serial=" << total.serial_calls << '\n';
}

void maximum_association() {
    tyloi::memory::HostCopyProfile first, slower;
    first.max_range_wall_ns = 100;
    first.max_range_bytes = 4096;
    first.max_range_cpu_ns = 30;
    first.max_range_cycles = 50;
    first.max_range_cpu_valid = first.max_range_cycles_valid = true;
    first.max_range_process_page_faults = 4;
    first.max_range_faults_valid = true;
    first.destination_pages_resident = 3;
    first.destination_pages_writable = 2;
    first.destination_pages_copy_on_write = 1;
    first.destination_pages_shared = 1;
    first.destination_probe_calls = 1;
    first.destination_probe_ns = 10;
    slower.max_range_wall_ns = 200;
    slower.max_range_bytes = 8192;
    slower.max_range_cpu_ns = 70;
    slower.max_range_cycles = 90;
    slower.max_range_cpu_valid = true;
    slower.max_range_cycles_valid = false;
    slower.max_range_process_page_faults = 9;
    slower.max_range_faults_valid = false;
    slower.inspect_destination_pages = true;
    slower.destination_pages_resident = 5;
    slower.destination_pages_writable = 4;
    slower.destination_pages_copy_on_write = 1;
    slower.destination_pages_shared = 2;
    slower.destination_pages_nonresident = 3;
    slower.destination_pages_unknown = 2;
    slower.destination_probe_calls = 1;
    slower.destination_probe_ns = 20;
    first.merge(slower);
    require(first.max_range_wall_ns == 200 && first.max_range_bytes == 8192 && first.max_range_cpu_ns == 70 &&
                first.max_range_cycles == 90 && first.max_range_cpu_valid && !first.max_range_cycles_valid &&
                first.max_range_process_page_faults == 9 && !first.max_range_faults_valid,
            "maximum range lost the associated thread counters or availability");
    require(first.inspect_destination_pages && first.destination_probe_calls == 2 && first.destination_probe_ns == 30 &&
                first.destination_pages_resident == 8 && first.destination_pages_writable == 6 &&
                first.destination_pages_copy_on_write == 2 && first.destination_pages_shared == 3 &&
                first.destination_pages_nonresident == 3 && first.destination_pages_unknown == 2,
            "destination page profiles did not aggregate counts/options independently");
    first.merge(tyloi::memory::HostCopyProfile{});
    require(first.max_range_bytes == 8192 && first.max_range_cpu_ns == 70, "empty profile replaced the slowest range");
}

#if defined(_WIN32)
void untouched_source_pages() {
    constexpr std::size_t bytes = 600 * 1024 + 17;
    struct Mapping {
        void* value = VirtualAlloc(nullptr, bytes + 1, MEM_RESERVE | MEM_COMMIT, PAGE_READWRITE);
        ~Mapping() {
            if (value)
                VirtualFree(value, 0, MEM_RELEASE);
        }
    } source;
    require(source.value != nullptr, "cannot reserve small source residency fixture");
    std::vector<unsigned char> target(bytes + 2, 0xa5);
    tyloi::memory::HostCopyProfile profile;
    profile.inspect_source_pages = true;
    tyloi::memory::copy_host_ranges_profiled(
        {{target.data() + 1, static_cast<unsigned char*>(source.value) + 1, bytes}}, profile);
    accounting(profile, bytes, 1);
    require(profile.source_probe_calls == 1, "serial source residency probe did not run");
    if (!profile.source_pages_unknown)
        require(profile.source_pages_nonresident > 0,
                "working-set probe touched every fresh source page before copying");
    require(target.front() == 0xa5 && target.back() == 0xa5 &&
                std::all_of(target.begin() + 1, target.end() - 1, [](auto value) { return value == 0; }),
            "source residency probe changed demand-zero bytes or guards");
    Mapping destination;
    require(destination.value != nullptr, "cannot reserve small destination residency fixture");
    tyloi::memory::HostCopyProfile destination_profile;
    destination_profile.inspect_destination_pages = true;
    tyloi::memory::copy_host_ranges_profiled(
        {{static_cast<unsigned char*>(destination.value) + 1, target.data() + 1, bytes}}, destination_profile);
    accounting(destination_profile, bytes, 1);
    require(destination_profile.source_probe_calls == 0 && destination_profile.destination_probe_calls == 1,
            "destination inspection implicitly enabled source inspection");
    if (!destination_profile.destination_pages_unknown)
        require(destination_profile.destination_pages_nonresident > 0,
                "destination working-set query touched every fresh page before copying");
    require(std::memcmp(static_cast<unsigned char*>(destination.value) + 1, target.data() + 1, bytes) == 0,
            "destination inspection changed copied bytes");
}
#endif
} // namespace

int main() {
    try {
        serial_checks();
        failure_checks();
        parallel_checks();
        maximum_association();
#if defined(_WIN32)
        untouched_source_pages();
#endif
        std::cout << "Host copy diagnostics: bytes/guards, serial/parallel/concurrent paths, counters, recovery, merge "
                     "PASS\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
