#include "engine/memory/host.h"

#include <cstdint>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <vector>

#if defined(_WIN32)
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <psapi.h>
#endif

namespace {
void require(bool value, const char* message) {
    if (!value)
        throw std::runtime_error(message);
}
#if defined(_WIN32)
struct Settings {
    SIZE_T minimum = 0, maximum = 0;
    DWORD flags = 0;
    bool operator==(const Settings& other) const {
        return minimum == other.minimum && maximum == other.maximum && flags == other.flags;
    }
};
Settings settings() {
    Settings value;
    require(GetProcessWorkingSetSizeEx(GetCurrentProcess(), &value.minimum, &value.maximum, &value.flags) != FALSE,
            "cannot read this test process's working set");
    return value;
}
bool apply(const Settings& value) {
    return SetProcessWorkingSetSizeEx(GetCurrentProcess(), value.minimum, value.maximum, value.flags) != FALSE;
}
struct Allocation {
    void* value;
    explicit Allocation(std::size_t bytes, bool commit = true)
        : value(VirtualAlloc(nullptr, bytes, MEM_RESERVE | (commit ? MEM_COMMIT : 0), PAGE_READWRITE)) {
        require(value != nullptr, "cannot allocate small working-set fixture");
    }
    ~Allocation() { VirtualFree(value, 0, MEM_RELEASE); }
};
void locked(void* address) {
    PSAPI_WORKING_SET_EX_INFORMATION page{};
    page.VirtualAddress = address;
    require(K32QueryWorkingSetEx(GetCurrentProcess(), &page, sizeof(page)) != FALSE,
            "cannot inspect this test process's locked page");
    require(page.VirtualAttributes.Valid && page.VirtualAttributes.Locked,
            "a successful residency lease did not retain the CPU working-set page");
}
SIZE_T working_set_bytes() {
    PROCESS_MEMORY_COUNTERS memory{};
    memory.cb = sizeof(memory);
    require(K32GetProcessMemoryInfo(GetCurrentProcess(), &memory, sizeof(memory)) != FALSE,
            "cannot inspect this test process's working-set size");
    return memory.WorkingSetSize;
}
std::size_t resident_pages(const Allocation& allocation, std::size_t bytes, std::size_t page_size) {
    std::vector<PSAPI_WORKING_SET_EX_INFORMATION> pages(bytes / page_size);
    for (std::size_t i = 0; i < pages.size(); ++i)
        pages[i].VirtualAddress = static_cast<unsigned char*>(allocation.value) + i * page_size;
    require(K32QueryWorkingSetEx(GetCurrentProcess(), pages.data(),
                                 static_cast<DWORD>(pages.size() * sizeof(pages[0]))) != FALSE,
            "cannot inspect this test process's pageable source");
    std::size_t count = 0;
    for (const auto& page : pages)
        count += page.VirtualAttributes.Valid ? 1 : 0;
    return count;
}
void growth(const Settings& original, std::size_t peak_live) {
    const auto current = settings();
    require(current.flags == original.flags, "working-set lease changed existing policy flags");
    require(current.minimum == original.minimum + peak_live,
            "working-set minimum did not retain the live-page high-water mark");
    if (original.flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE)
        require(current.maximum == original.maximum, "working-set lease enlarged a hard limit");
    else
        require(current.maximum >= original.maximum + peak_live, "working-set maximum lost its live-page quota");
}
void idle(const Settings& original) {
    const auto resident = working_set_bytes();
    const auto current = settings();
    require(current.minimum == original.minimum && current.flags == original.flags,
            "idle locking domain did not restore its original minimum and flags");
    if (original.flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE)
        require(current.maximum == original.maximum, "idle locking domain enlarged a hard limit");
    else
        require(current.maximum >= original.maximum && current.maximum >= resident,
                "idle locking domain restored a stale soft maximum below its resident footprint");
}
void windows_checks() {
    SYSTEM_INFO info{};
    GetSystemInfo(&info);
    const std::size_t page = info.dwPageSize;
    require(page != 0, "invalid system page size");
    const auto original = settings();
    require(!tyloi::memory::retain_host_working_set(nullptr, page), "null allocation obtained a lease");
    require(!tyloi::memory::retain_host_working_set(reinterpret_cast<void*>(page), 0), "zero bytes obtained a lease");
    require(!tyloi::memory::retain_host_working_set(
                reinterpret_cast<void*>(std::numeric_limits<std::uintptr_t>::max() - 1), 4),
            "wrapping allocation obtained a lease");
    require(settings() == original, "invalid ranges changed process working-set policy");
    {
        Allocation reserved(page, false);
        require(!tyloi::memory::retain_host_working_set(reserved.value, page), "uncommitted storage was locked");
        idle(original);
    }
    // Keep a small unrelated, unlocked source resident before growing the
    // locking quota. Bounds, rather than OS eviction under outside pressure,
    // prove that this API cannot actively trim it to the stale soft maximum.
    const std::size_t source_bytes = 8u * 1024u * 1024u;
    Allocation source(source_bytes), first(page + 1), second(3 * page);
    auto* source_data = static_cast<volatile unsigned char*>(source.value);
    for (std::size_t i = 0; i < source_bytes; i += page)
        source_data[i] = 91;
    const auto source_before = resident_pages(source, source_bytes, page);
    const auto working_set_before = working_set_bytes();
    auto first_lease = tyloi::memory::retain_host_working_set(first.value, page + 1);
    if (!first_lease) {
        idle(original);
        std::cout
            << "SKIP real working-set leases: this environment declined optional VirtualLock/working-set growth\n";
        return;
    }
    growth(original, 2 * page);
    if (!(original.flags & QUOTA_LIMITS_HARDWS_MAX_ENABLE))
        require(settings().maximum >= working_set_before + 2 * page,
                "quota growth did not preserve the preexisting working set and incoming lock");
    locked(first.value);
    locked(static_cast<unsigned char*>(first.value) + page);
    auto shared_first = first_lease;
    first_lease.reset();
    growth(original, 2 * page);
    locked(first.value);
    const auto first_settings = settings();
    require(!tyloi::memory::retain_host_working_set(first.value, page + 1),
            "overlapping covered pages obtained another lease");
    require(settings() == first_settings, "overlap rejection changed working-set settings");
    auto second_lease = tyloi::memory::retain_host_working_set(second.value, 3 * page);
    if (!second_lease) {
        const auto failed_settings = settings();
        require(failed_settings.flags == first_settings.flags && failed_settings.minimum >= first_settings.minimum &&
                    failed_settings.maximum >= first_settings.maximum,
                "second lock failure lowered a live lease's working-set quota");
        shared_first.reset();
        idle(original);
        std::cout << "SKIP multiple real leases: environment declined the second optional lock; first "
                     "lease/restoration PASS\n";
        return;
    }
    growth(original, 5 * page);
    const auto peak_settings = settings();
    locked(second.value);
    shared_first.reset();
    growth(original, 5 * page);
    require(settings() == peak_settings, "partial lease release rewrote or lowered the working-set quota");
    locked(second.value);
    {
        Allocation reserved(page, false);
        require(!tyloi::memory::retain_host_working_set(reserved.value, page),
                "uncommitted storage was locked with live leases");
        require(settings() == peak_settings, "failed lock within the high-water quota rewrote its settings");
    }
    // Acquire again within the existing high-water quota: no growth or shrink
    // is required, and the other allocation remains locked throughout.
    first_lease = tyloi::memory::retain_host_working_set(first.value, page + 1);
    require(bool(first_lease), "a released allocation could not reuse the live locking quota");
    require(settings() == peak_settings, "reusing the high-water quota rewrote its settings");
    first_lease.reset();
    {
        Allocation reserved(4 * page, false);
        const auto before_failure = settings();
        require(!tyloi::memory::retain_host_working_set(reserved.value, 4 * page), "uncommitted growth was locked");
        const auto after_failure = settings();
        require(after_failure.flags == before_failure.flags && after_failure.minimum >= before_failure.minimum &&
                    after_failure.maximum >= before_failure.maximum,
                "failed quota growth reduced the remaining lease's working set");
    }
    const auto source_after = resident_pages(source, source_bytes, page);
    std::cout << "Pageable source resident pages before/after quota changes: " << source_before << '/' << source_after
              << "; high-water bounds retained the preexisting working set\n";
    second_lease.reset();
    idle(original);
    const auto source_idle = resident_pages(source, source_bytes, page);
    std::cout << "Pageable source resident pages after last lease release: " << source_idle << '\n';

    // Emulate an independent process-local policy writer. Change only the
    // minimum by one page; never modify flags or enlarge an existing hard max.
    struct RestoreExternal {
        Settings original, expected;
        bool armed = false;
        ~RestoreExternal() {
            if (!armed)
                return;
            Settings current;
            if (GetProcessWorkingSetSizeEx(GetCurrentProcess(), &current.minimum, &current.maximum, &current.flags) &&
                current == expected)
                (void)apply(original);
        }
    } restore{original, {}};
    auto external_lease = tyloi::memory::retain_host_working_set(first.value, page + 1);
    require(bool(external_lease), "small previously successful lease stopped working");
    growth(original, 2 * page);
    auto external = settings();
    const auto before_external = external;
    if (external.maximum - external.minimum >= page)
        external.minimum += page;
    else
        external.minimum -= page;
    if (!apply(external)) {
        external_lease.reset();
        idle(original);
        std::cout << "SKIP external-policy mutation: environment declined the independent one-page change\n";
    } else {
        restore.expected = settings();
        restore.armed = true;
        require(!(restore.expected == before_external), "external-policy fixture did not change a setting");
        auto another = tyloi::memory::retain_host_working_set(second.value, 3 * page);
        require(settings() == restore.expected, "new lease overwrote an independent working-set policy");
        another.reset();
        external_lease.reset();
        require(settings() == restore.expected, "lease teardown overwrote an independent working-set policy");
    }
    std::cout << "Host working set: actual locked pages, live-page high-water quota, pageable source preservation, "
                 "shared/multiple leases, rollback and external-policy ownership PASS\n";
}
#endif
} // namespace

int main() {
    try {
#if defined(_WIN32)
        windows_checks();
#else
        unsigned char memory[32]{};
        require(!tyloi::memory::retain_host_working_set(memory, sizeof(memory)),
                "unsupported platform changed residency");
        require(!tyloi::memory::retain_host_working_set(nullptr, 0),
                "empty unsupported-platform allocation obtained a lease");
        std::cout << "Host working set: optional mechanism unavailable on this platform; empty leases PASS\n";
#endif
        return 0;
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n';
        return 1;
    }
}
