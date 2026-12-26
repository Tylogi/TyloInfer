#include "host.h"

#include <algorithm>
#include <cstddef>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <utility>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#elif defined(__linux__)
#include <unistd.h>
#include <fstream>
#include <sstream>
#include <string>
#if defined(__GLIBC__)
#include <malloc.h>
#endif
#elif defined(__APPLE__)
#include <mach/mach.h>
#include <malloc/malloc.h>
#include <sys/sysctl.h>
#endif

namespace {
struct Registry {
    std::mutex mutex;
    std::vector<std::weak_ptr<tyloi::HostCache>> caches;
};
Registry& registry() {
    static Registry instance;
    return instance;
}

#if defined(__linux__) || defined(__APPLE__)
std::uint64_t bytes(std::uint64_t count, std::uint64_t size) {
    if (size && count > std::numeric_limits<std::uint64_t>::max() / size)
        throw std::overflow_error("host memory measurement overflow");
    return count * size;
}
#endif
} // namespace

void tyloi::register_host_cache(const std::shared_ptr<HostCache>& cache) {
    if (!cache)
        throw std::invalid_argument("cannot register an absent host cache");
    auto& state = registry();
    std::lock_guard lock(state.mutex);
    state.caches.erase(
        std::remove_if(state.caches.begin(), state.caches.end(), [](const auto& entry) { return entry.expired(); }),
        state.caches.end());
    for (const auto& entry : state.caches)
        if (entry.lock() == cache)
            return;
    state.caches.push_back(cache);
}

namespace {
using HostReclaimer = std::size_t (tyloi::HostCache::*)(std::size_t);

std::size_t reclaim_caches(std::size_t bytes, HostReclaimer reclaim) noexcept {
    if (!bytes)
        return 0;
    std::size_t released = 0;
    try {
        std::vector<std::shared_ptr<tyloi::HostCache>> caches;
        {
            auto& state = registry();
            std::lock_guard lock(state.mutex);
            for (auto entry = state.caches.begin(); entry != state.caches.end();) {
                if (auto cache = entry->lock()) {
                    caches.push_back(std::move(cache));
                    ++entry;
                } else
                    entry = state.caches.erase(entry);
            }
        }
        // Cache reclamation can release other owners; keep the registry unlocked.
        for (const auto& cache : caches) {
            try {
                const auto reclaimed = ((*cache).*reclaim)(bytes - released);
                released += std::min(reclaimed, std::numeric_limits<std::size_t>::max() - released);
            } catch (...) {
            }
            if (released >= bytes)
                break;
        }
    } catch (...) {
    }
    return released;
}

std::size_t trim_allocator_storage() noexcept {
    const auto released = reclaim_caches(std::numeric_limits<std::size_t>::max(), &tyloi::HostCache::reclaim_unused);
#if defined(__GLIBC__)
    (void)malloc_trim(0);
#elif defined(__APPLE__)
    (void)malloc_zone_pressure_relief(malloc_default_zone(), 0);
#endif
    return released;
}

std::size_t reclaim_pressure(std::size_t bytes, std::uint64_t process_limit, HostReclaimer reclaim) noexcept {
    if (!bytes)
        return 0;
    try {
        auto available = tyloi::sample_host_memory().headroom(process_limit);
        if (available >= bytes)
            return 0;
        const auto unused = trim_allocator_storage();
        available = tyloi::sample_host_memory().headroom(process_limit);
        if (available >= bytes)
            return unused;
        const auto reclaimed = reclaim_caches(bytes - available, reclaim);
        // Cache eviction can enqueue physical frees. Complete them before the
        // caller samples RAM again; live tensor views remain untouched.
        trim_allocator_storage();
        return unused + std::min(reclaimed, std::numeric_limits<std::size_t>::max() - unused);
    } catch (...) {
    }
    return 0;
}
} // namespace

std::size_t tyloi::reclaim_host_caches(std::size_t bytes) noexcept {
    if (!bytes)
        return 0;
    const auto unused = trim_allocator_storage();
    const auto reclaimed = reclaim_caches(bytes - std::min(bytes, unused), &HostCache::reclaim);
    trim_allocator_storage();
    return unused + std::min(reclaimed, std::numeric_limits<std::size_t>::max() - unused);
}

std::size_t tyloi::reclaim_host(std::size_t bytes, std::uint64_t process_limit) noexcept {
    return reclaim_pressure(bytes, process_limit, &HostCache::reclaim);
}

std::size_t tyloi::reclaim_host_duplicates(std::size_t bytes) noexcept {
    return reclaim_pressure(bytes, 0, &HostCache::reclaim_duplicates);
}

void tyloi::restore_host_cache_margin() noexcept {
    try {
        const auto sample = sample_host_memory();
        const auto target = optional_host_cache_reserve(sample, 0, 0);
        // Refill the reserve only below its low watermark. Trimming on
        // every checkpoint churns pinned transfer buffers and expert mirrors.
        if (sample.headroom() < target - target / 8)
            reclaim_host_duplicates(target);
    } catch (const std::runtime_error&) {
        // An unavailable memory sample must not prevent checkpoint creation.
    }
}

tyloi::HostMemorySample tyloi::sample_host_memory() {
#if defined(_WIN32)
    PROCESS_MEMORY_COUNTERS process{};
    process.cb = sizeof(process);
    MEMORYSTATUSEX system{};
    system.dwLength = sizeof(system);
    if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &process, sizeof(process)) || !GlobalMemoryStatusEx(&system))
        throw std::runtime_error("cannot measure host memory");
    return {process.WorkingSetSize, system.ullAvailPhys, system.ullAvailPageFile, system.ullTotalPhys, std::nullopt};
#elif defined(__linux__)
    std::uint64_t virtual_pages = 0, resident_pages = 0;
    std::ifstream status("/proc/self/statm");
    const auto page_size = sysconf(_SC_PAGESIZE);
    if (!(status >> virtual_pages >> resident_pages) || page_size <= 0)
        throw std::runtime_error("cannot measure process resident memory");
    std::ifstream meminfo("/proc/meminfo");
    std::string line;
    std::optional<std::uint64_t> total, available;
    while (std::getline(meminfo, line)) {
        constexpr auto total_key = "MemTotal:";
        constexpr auto available_key = "MemAvailable:";
        const bool is_total = line.compare(0, sizeof("MemTotal:") - 1, total_key) == 0;
        const bool is_available = line.compare(0, sizeof("MemAvailable:") - 1, available_key) == 0;
        if (!is_total && !is_available)
            continue;
        std::istringstream entry(line.substr(is_total ? sizeof("MemTotal:") - 1 : sizeof("MemAvailable:") - 1));
        std::uint64_t value = 0;
        std::string unit;
        if (!(entry >> value >> unit) || unit != "kB")
            throw std::runtime_error("invalid physical memory data in /proc/meminfo");
        (is_total ? total : available) = bytes(value, 1024);
        if (total && available)
            break;
    }
    if (!total || !*total || !available)
        throw std::runtime_error("cannot measure physical memory");
    return {bytes(resident_pages, static_cast<std::uint64_t>(page_size)), *available, std::nullopt, *total,
            std::nullopt};
#elif defined(__APPLE__)
    std::uint64_t total = 0;
    std::size_t total_size = sizeof(total);
    if (sysctlbyname("hw.memsize", &total, &total_size, nullptr, 0) != 0 || total_size != sizeof(total) || !total)
        throw std::runtime_error("cannot measure total physical memory");
    const auto host = mach_host_self();
    if (host == MACH_PORT_NULL)
        throw std::runtime_error("cannot obtain Mach host port");
    vm_size_t page_size = 0;
    vm_statistics64_data_t statistics{};
    mach_msg_type_number_t count = HOST_VM_INFO64_COUNT;
    const bool valid =
        host_page_size(host, &page_size) == KERN_SUCCESS &&
        host_statistics64(host, HOST_VM_INFO64, reinterpret_cast<host_info64_t>(&statistics), &count) == KERN_SUCCESS;
    const auto released = mach_port_deallocate(mach_task_self(), host);
    if (!valid || released != KERN_SUCCESS || !page_size || count < HOST_VM_INFO64_COUNT)
        throw std::runtime_error("cannot measure available physical memory");
    task_vm_info_data_t process{};
    mach_msg_type_number_t process_count = TASK_VM_INFO_COUNT;
    if (task_info(mach_task_self(), TASK_VM_INFO, reinterpret_cast<task_info_t>(&process), &process_count) !=
            KERN_SUCCESS ||
        process_count < TASK_VM_INFO_REV1_COUNT)
        throw std::runtime_error("cannot measure process resident memory");
    const auto pages = std::uint64_t(statistics.free_count) + std::uint64_t(statistics.inactive_count);
    return {std::uint64_t(process.resident_size), std::min(total, bytes(pages, page_size)), std::nullopt, total,
            std::uint64_t(process.phys_footprint)};
#else
    throw std::runtime_error("host memory measurement is unavailable on this platform");
#endif
}

std::size_t tyloi::trim_host_cache() noexcept { return trim_allocator_storage(); }
