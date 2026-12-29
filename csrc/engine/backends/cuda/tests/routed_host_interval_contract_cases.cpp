#include "routed_expert_cases.h"

#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/host.h"
#include "engine/backends/cuda/executor/residency/cache.h"

#include <array>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>

#include <array>
#include <cstdint>
#include <cstring>
#include <iostream>
#include <stdexcept>

namespace tyloi::cuda::test {

void verify_routed_host_interval_contract(Device device) {
    const auto require = [](bool condition, const char* message) {
        if (!condition)
            throw std::runtime_error(message);
    };
    int mapping = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapping, cudaDevAttrCanMapHostMemory, device.index));
    if (!mapping) {
        std::cout << "SKIP public pinned host intervals: mapped host allocations unavailable\n";
        return;
    }
    weights::RoutedPinnedHost pool;
    auto first = pool.allocate(device.index, 128, 1024, 0, true, 0);
    require(bool(first), "pinned interval fixture could not create its bounded arena");
    auto gap = pool.allocate(device.index, 128, 1024, 0, false, 0);
    auto live = pool.allocate(device.index, 256, 1024, 0, false, 0);
    auto tail = pool.allocate(device.index, 512, 1024, 0, false, 0);
    require(gap && live && tail && pool.reserved_bytes() == 1024 && pool.free_bytes() == 0,
            "pinned host allocation exceeded its requested backing or left unexpected holes");
    auto* beginning = first->data();
    auto* protected_address = live->data();
    auto* tail_address = tail->data();
    for (std::size_t i = 0; i < live->bytes(); ++i)
        live->data()[i] = static_cast<std::uint8_t>(i ^ 0xa5);
    std::memset(tail->data(), 73, tail->bytes());
    require(!pool.allocate(device.index, 16, 1024, 0, false, 0),
            "a full pinned arena reused an interval with a live owner");
    first.reset();
    gap.reset();
    require(pool.free_bytes() == 256, "released neighboring pinned intervals were not accounted");

    // Reuse precedes the growth budget: existing holes remain valid when no
    // additional host allocation is allowed, as during KV memory pressure.
    auto reused = pool.allocate(device.index, 256, 0, 0, false, 0);
    require(reused && reused->data() == beginning && pool.reserved_bytes() == 1024,
            "pinned host pressure ignored a reusable hole or grew physical backing");
    require(!pool.allocate(device.index, 16, 0, 0, false, 0),
            "pinned interval reuse admitted memory beyond its available holes");
    reused.reset();
    tail.reset();
    require(pool.free_bytes() == 768 && !pool.allocate(device.index, 768, 0, 0, false, 0),
            "separated free intervals were treated as one writable range");
    require(pool.trim(SIZE_MAX) == 0 && pool.reserved_bytes() == 1024,
            "pinned host trimming released backing protected by a live reader");

    std::array<std::uint8_t, 512> bytes;
    for (std::size_t i = 0; i < bytes.size(); ++i)
        bytes[i] = static_cast<std::uint8_t>(i * 29 + 7);
    auto repinned = pool.repin(bytes.data(), bytes.size());
    require(repinned && repinned->data() == tail_address &&
                std::memcmp(repinned->data(), bytes.data(), bytes.size()) == 0 && pool.reserved_bytes() == 1024,
            "pageable image repinning did not use its existing bounded interval");
    require(live->data() == protected_address, "pinned host interval reuse moved an unrelated live reader");
    for (std::size_t i = 0; i < live->bytes(); ++i)
        require(live->data()[i] == static_cast<std::uint8_t>(i ^ 0xa5),
                "pinned host interval reuse changed an unrelated reader's bytes");
    live.reset();
    repinned.reset();
    require(pool.free_bytes() == 1024 && pool.trim(SIZE_MAX) == 1024 && pool.reserved_bytes() == 0 &&
                pool.free_bytes() == 0,
            "retired pinned intervals did not return their complete physical backing");
    std::cout << "Public pinned host intervals: full budget, adjacent holes, fragmented rejection, repin, live readers "
                 "and physical release PASS\n";
}

} // namespace tyloi::cuda::test
