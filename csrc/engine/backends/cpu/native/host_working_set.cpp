#include "host_working_set.h"

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#ifndef WIN32_LEAN_AND_MEAN
#define WIN32_LEAN_AND_MEAN
#endif
#include <windows.h>
#include <psapi.h>

#include <algorithm>
#include <cstdint>
#include <iterator>
#include <limits>
#include <map>
#include <mutex>
#include <utility>

namespace tyloi {
namespace {
struct Settings {
    SIZE_T minimum = 0, maximum = 0;
    DWORD flags = 0;
    bool operator==(const Settings& other) const noexcept {
        return minimum == other.minimum && maximum == other.maximum && flags == other.flags;
    }
};
bool read_settings(Settings& settings) noexcept {
    return GetProcessWorkingSetSizeEx(GetCurrentProcess(), &settings.minimum, &settings.maximum, &settings.flags) !=
           FALSE;
}
bool write_settings(const Settings& settings) noexcept {
    return SetProcessWorkingSetSizeEx(GetCurrentProcess(), settings.minimum, settings.maximum, settings.flags) != FALSE;
}
bool add(SIZE_T first, SIZE_T second, SIZE_T& result) noexcept {
    if (second > std::numeric_limits<SIZE_T>::max() - first)
        return false;
    result = first + second;
    return true;
}
struct Manager {
    std::mutex mutex;
    std::map<std::uintptr_t, SIZE_T> regions;
    SIZE_T page = 0, live = 0;
    Settings original, applied;
    bool initialized = false, owned = true;

    Manager() noexcept {
        SYSTEM_INFO info{};
        GetSystemInfo(&info);
        page = info.dwPageSize;
        initialized = page && read_settings(original) && original.minimum <= original.maximum;
        applied = original;
    }
    bool desired(SIZE_T bytes, Settings& result) const noexcept {
        result = original;
        if (!add(original.minimum, bytes, result.minimum))
            return false;
        // Lowering either bound can trim unrelated pageable source images.
        // Keep the quota high-water mark until the last live lease is gone.
        result.minimum = std::max(result.minimum, applied.minimum);
        if (original.flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE) {
            // A caller's hard upper limit is never enlarged or disabled.
            if (result.minimum > original.maximum)
                return false;
        } else {
            if (!add(original.maximum, bytes, result.maximum))
                return false;
            result.maximum = std::max(result.maximum, applied.maximum);
        }
        return true;
    }
    // No Windows CAS exists for working-set settings. Compare immediately
    // before each write, under our own manager lock, and relinquish ownership
    // permanently for this lease epoch if another writer changed any field.
    bool change(Settings target, SIZE_T incoming = 0, bool preserve_resident = false) noexcept {
        if (!owned)
            return true;
        Settings current;
        if (!read_settings(current))
            return false;
        if (!(current == applied)) {
            owned = false;
            return true;
        }
        if (target == applied)
            return true;
        if (preserve_resident && !(original.flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE)) {
            // A soft maximum can be far below the actual working set. Even an
            // increase of the minimum must not trim it back to that stale max.
            // Cover the new lock as well, without a fixed per-allocation pad.
            PROCESS_MEMORY_COUNTERS memory{};
            memory.cb = sizeof(memory);
            SIZE_T retained;
            if (!K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)) ||
                !add(memory.WorkingSetSize, incoming, retained))
                return false;
            target.maximum = std::max(target.maximum, retained);
            // Keep the ownership comparison immediately before the write.
            if (!read_settings(current))
                return false;
            if (!(current == applied)) {
                owned = false;
                return true;
            }
        }
        if (!write_settings(target))
            return false;
        applied = target;
        // Windows can round the requested bounds. Later ownership checks
        // compare the value actually installed, not the unrounded request.
        Settings actual;
        if (!read_settings(actual))
            return false;
        applied = actual;
        return true;
    }
    void rollback(const Settings& previous) noexcept {
        if (owned && !(previous == applied))
            (void)change(previous);
    }
    void restore_idle() noexcept {
        // The soft maximum is not a cache budget. Returning the last lock
        // must not evict still-live pageable sources just to restore a stale
        // startup number. Only process-domain teardown restores it exactly.
        if (owned)
            (void)change(original, 0, true);
    }
    void release(std::uintptr_t first, SIZE_T bytes) noexcept {
        try {
            const std::lock_guard<std::mutex> lock(mutex);
            // The allocation remains owned by the caller until this returns.
            (void)VirtualUnlock(reinterpret_cast<void*>(first), bytes);
            const auto found = regions.find(first);
            if (found == regions.end())
                return;
            live -= found->second;
            regions.erase(found);
            // Do not rewrite either quota while another lease remains. In
            // particular a smaller minimum can initiate a working-set trim.
            if (!live)
                restore_idle();
        } catch (...) {
            // Acquiring the mutex is the only throwing operation above.
            // Residency is optional even during an exceptional teardown.
            (void)VirtualUnlock(reinterpret_cast<void*>(first), bytes);
        }
    }
    ~Manager() {
        // A failed acquisition can leave no lease to retry a failed rollback.
        // Restore only if the process still has our exact last applied value.
        if (!live && initialized && owned)
            rollback(original);
    }
};

std::shared_ptr<Manager> shared_manager() {
    // One process domain also prevents an old manager's final restoration
    // racing construction of a new domain. Leases retain it past static
    // registry teardown; the manager never retains any lease.
    static const auto manager = std::make_shared<Manager>();
    return manager;
}

struct Lease {
    std::shared_ptr<Manager> manager;
    std::uintptr_t first = 0;
    SIZE_T bytes = 0;
    bool locked = false;
    explicit Lease(std::shared_ptr<Manager> value) : manager(std::move(value)) {}
    ~Lease() {
        if (locked)
            manager->release(first, bytes);
    }
};
} // namespace

std::shared_ptr<void> retain_host_working_set(void* allocation, std::size_t bytes) noexcept {
    if (!allocation || !bytes)
        return {};
    try {
        auto manager = shared_manager();
        if (!manager->initialized)
            return {};
        const auto address = reinterpret_cast<std::uintptr_t>(allocation);
        const auto limit = std::numeric_limits<std::uintptr_t>::max();
        if (bytes - 1 > limit - address)
            return {};
        const auto first = address - address % manager->page;
        const auto last = address + bytes - 1;
        const auto remainder = manager->page - 1 - last % manager->page;
        if (remainder >= limit - last)
            return {}; // Exclusive end must not wrap.
        const auto end = last + remainder + 1;
        const auto covered = static_cast<SIZE_T>(end - first);
        auto lease = std::make_shared<Lease>(manager);
        const std::lock_guard<std::mutex> lock(manager->mutex);
        const auto next = manager->regions.lower_bound(first);
        if (next != manager->regions.end() && next->first < end)
            return {};
        if (next != manager->regions.begin()) {
            const auto previous = std::prev(next);
            if (previous->second > first - previous->first)
                return {};
        }
        SIZE_T live;
        if (!add(manager->live, covered, live))
            return {};
        Settings target;
        if (manager->owned && !manager->desired(live, target))
            return {};
        // All potentially throwing ownership allocations precede OS changes.
        const auto inserted = manager->regions.emplace(first, covered).first;
        if ((manager->owned && !manager->change(target, covered, true)) ||
            !VirtualLock(reinterpret_cast<void*>(first), covered)) {
            manager->regions.erase(inserted);
            // A failed additional lock must not trim successful live leases
            // or unrelated pageable sources. The final release restores the
            // idle minimum/flags; a failed empty epoch does the same without
            // cutting the soft maximum below the actual resident footprint.
            if (!manager->live)
                manager->restore_idle();
            return {};
        }
        manager->live = live;
        lease->first = first;
        lease->bytes = covered;
        lease->locked = true;
        return lease;
    } catch (...) {
        return {};
    }
}
} // namespace tyloi
#else
namespace tyloi {
std::shared_ptr<void> retain_host_working_set(void*, std::size_t) noexcept { return {}; }
} // namespace tyloi
#endif
