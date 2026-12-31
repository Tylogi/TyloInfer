#include "engine/weights/moe/lru.h"
#include "engine/weights/moe/spec.h"
#include "engine/weights/moe/cost.h"
#include "engine/weights/moe/metrics.h"
#include "engine/weights/moe/policy.h"
#include "engine/backends/cuda/executor/residency/host/sources.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/backends/cuda/executor/residency/eviction.h"

#include <array>
#include <atomic>
#include <chrono>
#include <thread>
#include <cstring>
#include <new>
#include <cstdint>
#include <iostream>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

void require(bool condition, const char* message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_pinned_batch_return_hint() {
    using Pool = tyloi::memory::PageablePool;
    struct Storage {
        std::shared_ptr<void> owner;
    };
    struct Image {
        std::shared_ptr<Storage> allocation;
        std::byte* data;
        std::size_t bytes;
    };
    struct Ledger {
        std::atomic_size_t charged{0}, frees{0};
        static void destroy(void* context, Pool::Block block) noexcept {
            auto& self = *static_cast<Ledger*>(context);
            ::operator delete(block.data, std::align_val_t{64});
            self.charged.fetch_sub(block.bytes);
            self.frees.fetch_add(1);
        }
    } ledger;
    constexpr std::size_t payload = Pool::min_pool_block + 1, capacity = Pool::min_pool_block + 4096;
    auto pool = std::make_shared<Pool>(Ledger::destroy, &ledger, 2 * capacity);
    using Batch = tyloi::weights::RoutedPinnedSources<Image>;
    using Owner = Batch::Owner;
    const auto source = [&]() -> Owner {
        auto* data = static_cast<std::byte*>(::operator new(capacity, std::align_val_t{64}));
        std::memset(data, 0x6d, capacity);
        ledger.charged.fetch_add(capacity);
        auto allocation = std::make_shared<Storage>();
        allocation->owner = tyloi::memory::make_pageable_storage_owner(pool, {data, capacity});
        return std::make_shared<Image>(Image{std::move(allocation), data, payload});
    };
    const auto target = [&]() -> Owner {
        auto data = std::make_shared<std::vector<std::byte>>(payload, std::byte{0xa5});
        auto allocation = std::make_shared<Storage>();
        allocation->owner = std::shared_ptr<void>(data, data->data());
        return std::make_shared<Image>(Image{std::move(allocation), data->data(), payload});
    };
    // Existing idle blocks may be retired by a hint even if copying later
    // fails. Their physical free must not affect the still-live source bytes.
    for (int i = 0; i < 2; ++i) {
        auto idle = source();
    }
    Owner first = source(), alias = first, second = source(), external = second;
    std::array<Owner, 2> cached{first, second};
    const auto first_target = target(), second_target = target();
    Batch batch(3);
    batch.add(0, first, first_target, {first_target->data, first->data, payload}, first);
    require(batch.alias(0, alias), "return hint fixture lost its aliased snapshot view");
    batch.add(1, second, second_target, {second_target->data, second->data, payload}, second);
    const auto cache_owns = [&](const auto& change) { return cached.at(change.key) == change.before; };
    const auto storage = [](const Image& image) -> const auto& { return image.allocation; };
    require(batch.prepare_returns(cache_owns, storage) == capacity,
            "external image lease entered a return hint or aliases doubled its capacity");
    external.reset();
    require(batch.prepare_returns(cache_owns, storage) == 2 * capacity,
            "known cache/views references rejected a future final owner or guessed payload alignment");
    auto held_storage = first->allocation;
    require(batch.prepare_returns(cache_owns, storage) == capacity,
            "a separately retained storage view entered the return hint");
    held_storage.reset();
    auto held_owner = first->allocation->owner;
    require(batch.prepare_returns(cache_owns, storage) == capacity,
            "a separately retained allocation owner entered the return hint");
    held_owner.reset();
    require(batch.prepare_returns([](const auto&) { return false; }, storage) == 0,
            "a stale cache mapping entered the return hint");
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::seconds(5);
    while (pool->snapshot().idle_bytes || pool->snapshot().pending_bytes) {
        require(std::chrono::steady_clock::now() < deadline, "hinted idle frees did not complete");
        std::this_thread::yield();
    }
    require(!pool->acquire(capacity).data && ledger.frees == 2 && ledger.charged == 2 * capacity,
            "advisory hint did not retire idle matches independently of its live sources");
    std::weak_ptr<const Image> old_first = first, old_second = second;
    std::size_t publications = 0;
    bool failed = false;
    try {
        batch.complete([&](const auto&) { ++publications; },
                       [&](const auto& copies) {
                           std::memcpy(copies.front().destination, copies.front().source, copies.front().bytes);
                           throw std::bad_alloc();
                       });
    } catch (const std::bad_alloc&) {
        failed = true;
    }
    require(failed && !publications && cached[0] == first && alias == first && cached[1] == second &&
                first->data[payload - 1] == std::byte{0x6d} && !old_first.expired() && !old_second.expired() &&
                ledger.charged == 2 * capacity && ledger.frees == 2,
            "a failed hinted copy published or retired a live source");
    // A failed advisory attempt can retry the original copy and publish all
    // aliases. The batch's before refs are the last image owners afterwards.
    require(batch.prepare_returns(cache_owns, storage) == 2 * capacity, "failed copy changed hint eligibility");
    batch.complete(
        [&](const auto& change) {
            cached.at(change.key) = change.after;
            ++publications;
        },
        [](const auto& copies) {
            for (const auto& copy : copies)
                std::memcpy(copy.destination, copy.source, copy.bytes);
        });
    batch.retire_old_sources();
    require(publications == 2 && alias == first && first == first_target && second == second_target &&
                first->data[payload - 1] == std::byte{0x6d} && second->data[payload - 1] == std::byte{0x6d} &&
                old_first.expired() && old_second.expired() && ledger.charged <= 2 * capacity,
            "successful hinted publication lost numerical bytes, alias owners or physical accounting");
    pool->close();
    require(!ledger.charged && ledger.frees == 4,
            "hinted idle/source allocations did not physically free exactly once");
}

void test_routed_linear_eviction_plan() {
    using tyloi::weights::Lru;
    using tyloi::weights::trim_routed_lru;
    for (const int count : {1024, 32768}) {
        Lru<int, int> cache(count);
        for (int key = 0; key < count; ++key)
            cache.put(key, key, 1);
        std::size_t classifications = 0, protection_checks = 0, evictions = 0;
        trim_routed_lru(
            cache, 0,
            [&](int) {
                ++classifications;
                return false;
            },
            [&](int) {
                ++protection_checks;
                return false;
            },
            [&](int key) {
                require(key == static_cast<int>(evictions), "unique eviction changed LRU order");
                ++evictions;
                cache.evict(key);
            });
        require(cache.empty() && evictions == count && classifications == count && protection_checks <= 2 * count,
                "unique expert eviction rescanned the cache instead of making linear progress");
    }
    {
        Lru<int, std::shared_ptr<int>> cache(12);
        for (int key = 0; key < 12; ++key)
            cache.put(key, std::make_shared<int>(key), 1);
        const auto lease = cache.at(6);
        std::vector<int> groups;
        trim_routed_lru(
            cache, 3, [](int key) { return key / 3 == 1 || key / 3 == 3; }, [](int key) { return key / 3 == 2; },
            [&](int key) {
                const auto first = key / 3 * 3;
                groups.push_back(first);
                for (int role = 0; role < 3; ++role)
                    cache.evict(first + role);
            });
        require(groups == std::vector<int>{3, 9, 0} && cache.used() == 3 && cache.find(6) && *lease == 6,
                "eviction plan lost complete groups, recovery priority or a protected lease");
    }
    {
        Lru<int, int> cache(3);
        for (int key = 0; key < 3; ++key)
            cache.put(key, key, 1);
        bool protect_oldest = false;
        trim_routed_lru(
            cache, 1, [](int key) { return key == 1; }, [&](int key) { return key == 0 && protect_oldest; },
            [&](int key) {
                cache.evict(key);
                if (key == 1)
                    protect_oldest = true;
            });
        require(cache.used() == 1 && cache.find(0), "deferred eviction ignored a changed protection condition");
    }
}

void test_routed_candidate_cursor() {
    tyloi::weights::Lru<int, int> cache(3);
    std::optional<int> cursor;
    require(!cache.next_recent(cursor) && !cursor, "empty candidate cursor retained a key");
    for (int key = 0; key < 3; ++key)
        cache.put(key, key, 1);
    const auto revision = cache.revision();
    require(*cache.next_recent(cursor) == 2 && *cache.oldest() == 0 && cache.revision() == revision,
            "candidate probing changed residency or eviction order");
    cache.erase(1);
    require(*cache.next_recent(cursor) == 2 && *cache.next_recent(cursor) == 0 && !cursor,
            "candidate cursor retained an erased successor or did not wrap");
    require(*cache.next_recent(cursor) == 2, "candidate cursor did not restart after wrapping");
    cache.get(0);
    require(*cache.next_recent(cursor) == 0 && *cache.next_recent(cursor) == 2 && !cursor,
            "candidate cursor became invalid after a recency update");
    cursor = 0;
    cache.clear();
    require(!cache.next_recent(cursor) && !cursor, "cleared candidate cursor retained an entry");
    cache.put(7, 7, 1);
    require(*cache.next_recent(cursor) == 7 && !cursor, "candidate cursor could not reuse a cleared cache");
}

void test_routed_linear_backup_plan() {
    using tyloi::weights::Lru;
    using tyloi::weights::RoutedBackupPlan;
    constexpr int count = 32768;
    Lru<int, int> full(count);
    for (int key = 0; key < count; ++key)
        full.put(key, key, 1);
    RoutedBackupPlan<int> plan;
    std::size_t examined = 0;
    const std::unordered_set<int> none;
    for (int attempt = 0; attempt < count; ++attempt)
        plan.reserve(full, 1, none, [&](int) {
            ++examined;
            return false;
        });
    require(examined == count && full.used() == count, "failed source backups repeatedly scanned unique RAM sources");

    Lru<int, std::shared_ptr<int>> mixed(6);
    for (int key = 0; key < 6; ++key)
        mixed.put(key, std::make_shared<int>(key), 1);
    auto lease = mixed.at(1);
    const std::unordered_set<int> protected_keys{2};
    RoutedBackupPlan<int> mirrors;
    mirrors.reserve(mixed, 3, protected_keys, [](int key) { return key >= 1 && key <= 4; });
    require(mixed.available() == 3 && mixed.find(0) && mixed.find(2) && mixed.find(5) && *lease == 1,
            "mirror plan removed unique/protected sources or invalidated a live lease");
    mixed.put(6, std::make_shared<int>(6), 1);
    mirrors.reserve(mixed, 3, protected_keys, [](int key) { return key == 6; });
    require(mixed.available() == 2 && mixed.find(6),
            "new outgoing backup was recycled as a mirror in the same eviction batch");
}

void test_retention_ranks_only_required_victims() {
    using tyloi::weights::ExpertRetention;
    std::vector<ExpertRetention> items{{10, 0, 6, 1.f, true},   {11, 0, 4, 1.f, true},  {12, 0, 2, 1.f, true},
                                       {20, 0, 12, 4.f, false}, {21, 0, 2, 3.f, false}, {22, 0, 6, 2.75f, false}};
    tyloi::weights::ExpertRetentionIndex index;
    const std::array<std::uint64_t, 3> sources{2, 5, 6};
    index.reserve(sources);
    index.bind(sources, 0, items.size());
    const auto image = [](std::uint64_t source, std::uint32_t expert) { return (source << 32) | expert; };
    require(index.contains(image(5, 2), items) && !index.contains(image(6, 4), items),
            "expert projections did not share the original retention decision");
    tyloi::weights::select_expert_retention(items, 12, false);
    require(items[0].retained && items[1].retained && !items[2].retained && !items[3].retained && items[4].retained &&
                !items[5].retained,
            "a rejected replacement changed the victim ordering");
    for (const auto source : sources)
        require(!index.contains(image(source, 2), items) && index.contains(image(source, 4), items),
                "expert projections did not see the updated retention decision");
    require(!index.contains(image(4, 4), items) && !index.contains(image(5, 6), items),
            "retention index matched an unregistered image");
}

void test_retention_stable_placement() {
    using tyloi::weights::ExpertRetention;
    using tyloi::weights::select_expert_retention;
    const auto margin = tyloi::weights::expert_replacement_margin;
    std::vector<ExpertRetention> items{
        {1, 0, 2, 3.f, true}, {2, 0, 2, 4.f, true}, {3, 0, 2, 3.f + margin - .01f, false}, {4, 0, 0, 9.f, true}};
    select_expert_retention(items, 4, false);
    require(items[0].retained && items[1].retained && !items[2].retained && !items[3].retained,
            "unprofitable retention changed a stable placement");
    items[2].heat = 3.f + margin;
    select_expert_retention(items, 4, false);
    require(!items[0].retained && items[1].retained && items[2].retained,
            "retention rejected an exchange at its exact margin");
    items = {{1, 0, 1, 10.f, true}, {2, 0, 1, 2.f, false}};
    select_expert_retention(items, 2, false);
    require(items[0].retained && items[1].retained, "free capacity incorrectly required an eviction");
    items = {{1, 0, 1, -2.f, true}, {2, 0, 1, -1.f, true}, {3, 0, 2, 2.f, false}};
    select_expert_retention(items, 2, false);
    require(!items[0].retained && !items[1].retained && items[2].retained,
            "retention rejected a profitable combined eviction");
}

void test_retention_candidate_order() {
    using tyloi::weights::ExpertRetention;
    std::vector<ExpertRetention> ties{
        {10, 0, 2, 0.f, true}, {21, 0, 2, 2.f, false}, {21, 0, 2, 2.f, false}, {1, 0, 0, 10.f, true}};
    tyloi::weights::select_expert_retention(ties, 2, false);
    require(!ties[0].retained && ties[1].retained && !ties[2].retained && !ties[3].retained,
            "equal candidates lost stable order or a zero-byte image remained retained");

    // A larger candidate can be rejected while a smaller, cooler one fits.
    std::vector<ExpertRetention> sizes{
        {1, 0, 2, 3.f, true}, {2, 0, 2, 3.f, true}, {3, 0, 4, 6.f, false}, {4, 0, 2, 4.5f, false}};
    tyloi::weights::select_expert_retention(sizes, 4, false);
    require(sizes[0].retained && !sizes[1].retained && !sizes[2].retained && sizes[3].retained,
            "a rejected large candidate blocked an affordable smaller candidate");

    std::vector<ExpertRetention> capped;
    const auto limit = tyloi::weights::expert_replacements_per_window;
    for (std::size_t i = 0; i < limit + 3; ++i)
        capped.push_back({i, 0, 1, 2.f, false});
    tyloi::weights::select_expert_retention(capped, capped.size(), false);
    for (std::size_t i = 0; i < capped.size(); ++i)
        require(capped[i].retained == (i < limit), "candidate selection changed the per-window admission cap");
}

void test_distinct_routed_host_sources() {
    using tyloi::weights::Lru;
    using tyloi::weights::reserve_distinct_routed_sources;
    Lru<int, int> host(12), resident(12);
    host.put(1, 1, 4); // The oldest image is the only RAM copy.
    host.put(2, 2, 4);
    host.put(3, 3, 4);
    resident.put(2, 2, 4);
    resident.put(3, 3, 4);
    int indexed = 0;
    const auto key = [&](int image) {
        ++indexed;
        return image;
    };
    reserve_distinct_routed_sources(host, 0, resident, key);
    require(indexed == 0 && host.used() == 12, "unpressured RAM copies were discarded or indexed");
    host.get(2);
    reserve_distinct_routed_sources(host, 4, resident, key);
    require(host.find(1) && host.find(2) && !host.find(3),
            "source admission did not evict the oldest GPU duplicate before the sole RAM image");
    require(indexed == 2, "source admission did not index resident placement once");
    host.put(4, 4, 4);
    reserve_distinct_routed_sources(host, 4, resident, key);
    require(host.find(1) && host.find(4) && !host.find(2) && indexed == 2,
            "another source admission rescanned unchanged placement or discarded a unique image");

    resident.erase(2);
    resident.put(4, 4, 4);
    reserve_distinct_routed_sources(host, 8, resident, key);
    require(host.find(1) && !host.find(4) && indexed == 4,
            "GPU placement changes did not refresh duplicate preference");
    host.put(4, 4, 4);
    host.put(5, 5, 4);
    reserve_distinct_routed_sources(host, 4, resident, key);
    require(host.find(1) && host.find(5) && !host.find(4) && indexed == 4,
            "a newly inserted GPU backup lost preference or forced another full index");
    host.put(4, 4, 4);
    resident.erase(4);
    reserve_distinct_routed_sources(host, 4, resident, key);
    require(host.find(1) && host.find(4) && host.find(5),
            "a former GPU backup was discarded after its last device copy left");

    Lru<int, int> cold(12), copies(12);
    cold.put(1, 1, 4);
    cold.put(2, 2, 4, true);
    cold.put(3, 3, 4, true);
    copies.put(2, 2, 4);
    copies.put(3, 3, 4);
    reserve_distinct_routed_sources(cold, 4, copies, [](int image) { return image; });
    require(cold.find(1) && cold.find(2) && !cold.find(3), "duplicate indexing changed cold-insertion LRU order");
    cold.get(2);
    tyloi::weights::limit_routed_host(cold, 4, copies, [](int key) { return key; });
    require(cold.used() == 4 && cold.find(1) && !cold.find(2),
            "shared RAM limit discarded a sole host copy before a device duplicate");

    Lru<int, std::shared_ptr<int>> held(8);
    Lru<int, int> devices(8);
    held.put(1, std::make_shared<int>(11), 4);
    held.put(2, std::make_shared<int>(22), 4);
    auto lease = held.at(2);
    const std::weak_ptr<int> lifetime = lease;
    devices.put(21, 0, 4);
    devices.put(22, 0, 4);
    const auto image = [](int device_key) { return device_key / 10; };
    devices.erase(21);
    reserve_distinct_routed_sources(held, 4, devices, image);
    require(held.find(1) && !held.find(2) && held.available() == 4 && !lifetime.expired() && *lease == 22,
            "logical duplicate release invalidated a live DMA lease or ignored another GPU copy");
    lease.reset();
    require(lifetime.expired(), "released source backing outlived its last lease");
    held.put(2, std::make_shared<int>(33), 4);
    devices.clear();
    const auto removed = tyloi::weights::trim_distinct_routed_sources(held, 8, devices, image);
    require(removed == 0 && held.find(1) && held.find(2),
            "duplicate trimming evicted sole RAM images after device clear");

    Lru<int, int> backing(20);
    for (int key = 1; key <= 5; ++key)
        backing.put(key, key, 4);
    tyloi::weights::reserve_routed_backup_room(backing, 8, std::unordered_set<int>{2, 4},
                                               [](int key) { return key > 1; });
    require(backing.available() == 8 && backing.find(1) && backing.find(2) && backing.find(4),
            "slot writeback displaced a unique source or another selected swap's backup");

    Lru<int, bool> physical_host(12), physical_device(8);
    physical_host.put(1, false, 4); // A pinned mirror cannot release its arena alone.
    physical_host.put(2, true, 4);
    physical_host.put(3, true, 4);
    physical_device.put(1, true, 4);
    physical_device.put(2, true, 4);
    const auto released = tyloi::weights::reclaim_routed_host(
        physical_host, physical_device, 4, true, [](int key) { return key; },
        [&] { return physical_host.find(2) ? 12U : 8U; }, [](bool can_free) { return can_free; }, [](std::size_t) {},
        [](std::size_t) {});
    require(released == 4 && physical_host.find(1) && !physical_host.find(2) && physical_host.find(3),
            "RAM reclaim discarded a pinned mirror instead of a separately allocated duplicate");
}

void test_fragmented_duplicate_reclamation() {
    using tyloi::weights::Lru;
    const auto key = [](int image) { return image; };
    for (const bool duplicates_only : {false, true}) {
        // Two 64-byte arenas each contain a 16-byte unique source and three
        // 16-byte mirrors. No whole arena can be released after one removal.
        Lru<int, int> host(128), resident(96);
        host.put(1, 1, 16);
        host.put(2, 2, 16);
        for (int image = 3; image < 9; ++image) {
            host.put(image, image, 16);
            resident.put(image, image, 16);
        }
        std::size_t physical = 128, attempts = 0;
        const auto released = tyloi::weights::reclaim_routed_host(
            host, resident, 16, duplicates_only, key, [&] { return physical; }, [](int) { return false; },
            [](std::size_t) {},
            [&](std::size_t) {
                ++attempts;
                // Remaining blocks fit in one arena only after enough idle
                // mirrors have gone. Compaction then releases the other one.
                if (host.used() <= 64)
                    physical = 64;
            });
        require(released == 64 && attempts == 4 && host.evictions() == 4 && host.find(1) && host.find(2) &&
                    host.used() == 64,
                "fragmented mirrors stopped physical reclamation before unique sources were protected");
    }
    {
        std::size_t physical = 8, attempts = 0;
        Lru<int, std::shared_ptr<int>> host(8);
        Lru<int, int> resident(4);
        const auto image = [&](int value) {
            return std::shared_ptr<int>(new int(value), [&](int* owned) {
                delete owned;
                physical -= 4;
            });
        };
        host.put(1, image(1), 4);
        host.put(2, image(2), 4);
        resident.put(2, 2, 4);
        auto packet = host.at(2);
        const std::weak_ptr<int> lifetime = packet;
        const auto released = tyloi::weights::reclaim_routed_host(
            host, resident, 4, true, key, [&] { return physical; }, [](const auto&) { return false; },
            [](std::size_t) {}, [&](std::size_t) { ++attempts; });
        require(released == 0 && physical == 8 && attempts == 2 && host.evictions() == 1 && host.find(1) &&
                    !host.find(2) && !lifetime.expired() && *packet == 2,
                "busy mirror reclamation invented physical capacity or failed to terminate");
        packet.reset();
        require(lifetime.expired() && physical == 4, "removed mirror backing did not wait for its last packet lease");
    }
}

void test_prefill_preserves_available_host_sources() {
    using tyloi::weights::Lru;
    using tyloi::weights::prepare_routed_host_sources;
    const auto key = [](int image) { return image; };
    std::size_t reclaimed = 0;
    const auto reclaim = [&](std::size_t bytes) { reclaimed += bytes; };
    {
        Lru<int, int> host(12), resident(12);
        host.put(1, 1, 4);
        require(!prepare_routed_host_sources(host, resident, 4, 8, 8, true, key, reclaim) && host.find(1) &&
                    !host.evictions() && reclaimed == 0,
                "prefill discarded a reusable source despite sufficient logical and physical capacity");
        host.put(2, 2, 4);
        host.put(3, 3, 4);
        require(prepare_routed_host_sources(host, resident, 4, 4, 8, true, key, reclaim) && host.used() == 12 &&
                    !host.evictions(),
                "full prefill scan evicted a unique decode source");
        resident.put(2, 2, 4);
        require(!prepare_routed_host_sources(host, resident, 4, 4, 8, true, key, reclaim) && host.find(1) &&
                    !host.find(2) && host.find(3) && host.available() == 4,
                "prefill did not replace a redundant mirror before choosing transient storage");
        require(prepare_routed_host_sources(host, resident, 16, 16, 32, true, key, reclaim) && host.find(1) &&
                    host.find(3),
                "oversized prefill read displaced unique sources");
    }
    {
        Lru<int, std::shared_ptr<int>> host(8);
        Lru<int, int> resident(8);
        host.put(1, std::make_shared<int>(1), 4);
        host.put(2, std::make_shared<int>(2), 4);
        auto packet = host.at(2);
        const std::weak_ptr<int> lifetime = packet;
        resident.put(2, 2, 4);
        reclaimed = 0;
        require(!prepare_routed_host_sources(host, resident, 4, 8, 2, true, key, reclaim) && reclaimed == 6 &&
                    host.available() == 4 && !lifetime.expired() && *packet == 2,
                "logical mirror removal was counted as physical memory while a packet retained it");
        packet.reset();
        require(lifetime.expired(), "prefill packet retained an evicted source after release");
    }
    {
        Lru<int, int> host(12), resident(12);
        host.put(1, 1, 4);
        require(!prepare_routed_host_sources(host, resident, 8, 8, 8, true, key, reclaim),
                "prefill read did not initially fit its cache capacity");
        // Another request consumes half the remaining budget during the read.
        host.put(2, 2, 4);
        const std::array<std::size_t, 2> indices{0, 1};
        tyloi::weights::cache_routed_host_sources(
            host, resident, std::span{indices}, key, [](auto i) { return int(i) + 3; },
            [](auto i) { return int(i) + 3; }, [](auto) { return std::size_t(4); }, true);
        require(host.used() == 12 && host.find(1) && host.find(2) && host.find(3) && !host.find(4) && !host.evictions(),
                "concurrent prefill admission replaced a unique source after its capacity disappeared");
    }
}

void test_workspace_loan_restores_the_complete_expert() {
    using tyloi::weights::RoutedDisplacements;
    const std::array<std::uint64_t, 3> banks{1, 2, 3};
    const auto key = [](std::uint64_t bank, std::uint32_t expert) { return (bank << 32) | expert; };
    RoutedDisplacements placement;
    placement.register_banks(0, banks);
    std::unordered_set<std::uint64_t> resident{key(1, 7), key(2, 7), key(3, 7), key(1, 8)};
    placement.displace(
        0, key(2, 7), [&](auto image) { return resident.contains(image); }, [&](auto image) { resident.erase(image); });
    require(resident.size() == 1 && resident.contains(key(1, 8)),
            "a workspace loan split the expert or displaced an unrelated slot");
    const auto ready = [&](auto image) { return resident.contains(image); };
    require(!placement.pending(1, ready) && placement.pending(0, ready)->size() == 3,
            "workspace displacement was lost or exposed on another device");
    resident.insert(key(2, 7));
    const auto* incomplete = placement.pending(0, ready);
    require(incomplete && incomplete->size() == 2 && RoutedDisplacements::contains(incomplete, banks, 7),
            "partial restore forgot the slot's remaining projections");
    resident.insert(key(1, 7));
    resident.insert(key(3, 7));
    require(!placement.pending(0, ready), "restored slot still held a displacement record");

    const std::array rows{16};
    tyloi::weights::PrefillRouteJournal first(rows), second(rows), third(rows);
    first.displace(0, key(1, 7));
    second.displace(0, key(1, 8));
    second.displace(1, key(2, 9));
    placement.finish_prefill(first);
    placement.finish_prefill(second);
    placement.finish_prefill(third);
    const auto* first_device = placement.prompt_images(0);
    const auto* second_device = placement.prompt_images(1);
    require(first_device && second_device && first_device->size() == 2 && second_device->size() == 1,
            "a later prompt chunk discarded earlier displacements");
    placement.retire_prompt(0);
    require(!placement.prompt_images(0) && placement.prompt_images(1)->contains(key(2, 9)),
            "retiring one device discarded another device's prompt displacements");
}

void test_accepted_prefills_share_one_decode_boundary() {
    using tyloi::weights::expert_prefill_usage;
    using tyloi::weights::expert_replacement_margin;
    using tyloi::weights::expert_usage_retention;
    using tyloi::weights::PrefillRouteJournal;
    using tyloi::weights::RouteHistory;
    const std::array first_rows{2}, rejected_rows{1}, second_rows{3};
    const std::array packed_rows{2, 1, 3};
    const std::array<int32_t, 4> first_ids{0, 0, 0, 1};
    const std::array<int32_t, 2> rejected_ids{3, 3};
    const std::array<int32_t, 6> second_ids{1, 2, 2, 1, 2, 2};
    const std::array<std::uint8_t, 1> accept{1}, reject{0};
    const std::array<std::uint8_t, 3> packed_accept{1, 0, 1};
    for (const bool cold : {false, true}) {
        tyloi::weights::RouteHistory separate({{4, true}}, tyloi::weights::RouteHistory::HeatMode::count,
                                              tyloi::weights::expert_usage_retention);
        tyloi::weights::RouteHistory packed({{4, true}}, tyloi::weights::RouteHistory::HeatMode::count,
                                            tyloi::weights::expert_usage_retention);
        for (auto* history : {&separate, &packed}) {
            history->seed(0, std::array{2.f, 3.f, 4.f, 0.f});
            history->observe(0, std::array<int32_t, 2>{1, 3}, 1);
        }

        PrefillRouteJournal first(first_rows), rejected(rejected_rows), second(second_rows);
        first.observe(0, 4, first_ids, 2, 0, 2);
        rejected.observe(0, 4, rejected_ids, 1, 0, 1);
        second.observe(0, 4, second_ids, 3, 0, 3);
        require(first.commit(separate, accept, cold), "first accepted prompt did not publish");
        const auto before_reject = separate.refill_heat(0, 3);
        require(!rejected.commit(separate, reject, cold) && separate.refill_heat(0, 3) == before_reject,
                "rejected prompt changed pending refill scores");
        // A cohort established during cold startup remains a seed at this
        // boundary even if a later journal now sees warm decode history.
        require(second.commit(separate, accept, false), "second accepted prompt did not publish");

        PrefillRouteJournal together(packed_rows);
        together.observe(0, 4, first_ids, 2, 0, 6);
        together.observe(0, 4, rejected_ids, 1, 2, 6);
        together.observe(0, 4, second_ids, 3, 3, 6);
        require(together.commit(packed, packed_accept, cold), "packed prompt did not publish");
        for (int expert = 0; expert < 4; ++expert) {
            require(separate.heat(0, expert) == packed.heat(0, expert) &&
                        separate.total_heat(0, expert) == packed.total_heat(0, expert) &&
                        separate.refill_heat(0, expert) == packed.refill_heat(0, expert),
                    "separate accepted prompts did not match packed expert counts and tails");
        }
        require(separate.refill_heat(0, 0) > separate.refill_heat(0, 3) &&
                    separate.refill_heat(0, 3) == (cold ? 0.f : 1.f) &&
                    separate.refill_margin(0) == packed.refill_margin(0) &&
                    separate.refill_margin(0) ==
                        tyloi::weights::expert_replacement_margin * tyloi::weights::expert_prefill_usage(1, 5),
                "the boundary did not preserve both accepted prompts while excluding the rejected lane");

        const auto decode_heat = separate.total_heat(0, 0);
        separate.clear_refill_heat(0);
        require(separate.refill_margin(0) == 0.f && separate.refill_heat(0, 0) == decode_heat,
                "clearing prompt refill changed the persistent decode heat");
        PrefillRouteJournal next(second_rows);
        next.observe(0, 4, second_ids, 3, 0, 3);
        require(next.commit(separate, accept, false) && separate.refill_heat(0, 0) == decode_heat &&
                    separate.refill_margin(0) ==
                        tyloi::weights::expert_replacement_margin * tyloi::weights::expert_prefill_usage(1, 3),
                "the next decode boundary kept an already consumed prompt");
    }
}

void test_lru_replaces_oldest_non_inflight_slot() {
    tyloi::weights::MoeCacheSlotBook book(2);
    const tyloi::weights::MoeCacheKey first{1, 0, 3};
    const tyloi::weights::MoeCacheKey second{1, 0, 4};
    const tyloi::weights::MoeCacheKey third{2, 0, 9};

    const auto first_lease = book.acquire(first);
    const auto second_lease = book.acquire(second);
    require(!first_lease.replaced.has_value(), "first lease replaced a key");
    require(!second_lease.replaced.has_value(), "second lease replaced a key");

    book.touch(first_lease.slot);
    const auto third_lease = book.acquire(third);
    require(third_lease.replaced == std::optional<tyloi::weights::MoeCacheKey>(second),
            "LRU did not replace the oldest key");
    require(book.slot_for(first) == first_lease.slot, "touched key was evicted");
    require(book.slot_for(third) == third_lease.slot, "new key was not installed");
}

void test_inflight_slot_is_not_replaced() {
    tyloi::weights::MoeCacheSlotBook book(2);
    const tyloi::weights::MoeCacheKey first{0, 0, 0};
    const tyloi::weights::MoeCacheKey second{0, 0, 1};
    const tyloi::weights::MoeCacheKey third{0, 0, 2};

    const auto first_lease = book.acquire(first);
    const auto second_lease = book.acquire(second);
    book.mark_inflight(first_lease.slot);
    book.touch(second_lease.slot);

    const auto third_lease = book.acquire(third);
    require(third_lease.replaced == std::optional<tyloi::weights::MoeCacheKey>(second),
            "in-flight slot was selected for replacement");
    require(book.slot_for(first) == first_lease.slot, "in-flight key was evicted");
}

void test_all_inflight_slots_reject_replacement() {
    tyloi::weights::MoeCacheSlotBook book(1);
    const auto lease = book.acquire({0, 0, 0});
    book.mark_inflight(lease.slot);
    bool rejected = false;
    try {
        (void)book.acquire({0, 0, 1});
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "all-inflight cache accepted a replacement");
}

void test_failed_lease_can_be_discarded() {
    tyloi::weights::MoeCacheSlotBook book(1);
    const tyloi::weights::MoeCacheKey failed{0, 1, 2};
    const auto lease = book.acquire(failed);
    book.mark_inflight(lease.slot);

    require(book.discard(failed, lease.slot, lease.generation), "failed lease was not discarded");
    require(book.size() == 0, "discarded lease remained resident");
    require(book.slot_for(failed) == -1, "discarded key remained mapped");
    require(!book.discard(failed, lease.slot, lease.generation), "stale lease discarded a free slot");

    const tyloi::weights::MoeCacheKey replacement{0, 1, 3};
    const auto next = book.acquire(replacement);
    require(next.slot == lease.slot, "discarded slot was not reusable");
    require(!next.hit, "replacement unexpectedly hit the cache");
    require(!book.discard(failed, next.slot, lease.generation), "stale lease discarded a newer generation");
    require(book.slot_for(replacement) == next.slot, "newer cache generation was damaged");
}

void test_budget_planner_honors_minimums_and_hard_limit() {
    const std::vector<tyloi::weights::MoeArenaDemand> demands{
        {"nint4-gu", 256, 8, 64},
        {"nint4-down", 128, 8, 64},
    };
    const auto plan = tyloi::weights::plan_moe_arena_slots(4096, demands);
    require(plan.at("nint4-gu") >= 8, "gate/up minimum was not satisfied");
    require(plan.at("nint4-down") >= 8, "down minimum was not satisfied");
    const int64_t used =
        static_cast<int64_t>(plan.at("nint4-gu")) * 256 + static_cast<int64_t>(plan.at("nint4-down")) * 128;
    require(used <= 4096, "planner exceeded its hard byte budget");
}

void test_budget_planner_rejects_insufficient_budget() {
    const std::vector<tyloi::weights::MoeArenaDemand> demands{
        {"nint4-gu", 256, 8, 64},
        {"nint4-down", 128, 8, 64},
    };
    bool rejected = false;
    try {
        (void)tyloi::weights::plan_moe_arena_slots(3071, demands);
    } catch (const std::runtime_error&) {
        rejected = true;
    }
    require(rejected, "planner accepted less than the minimum working set");
}

void test_budget_planner_caps_registered_experts() {
    const std::vector<tyloi::weights::MoeArenaDemand> demands{
        {"small", 64, 2, 3},
        {"large", 128, 2, 4},
    };
    const auto plan = tyloi::weights::plan_moe_arena_slots(1 << 20, demands);
    require(plan.at("small") == 3, "planner exceeded small registered count");
    require(plan.at("large") == 4, "planner exceeded large registered count");
}

} // namespace

namespace {
struct CountLookupHash {
    inline static std::size_t calls = 0;
    std::size_t operator()(int key) const {
        ++calls;
        return std::hash<int>{}(key);
    }
};
void test_retained_lru_lookup() {
    using Cache = tyloi::weights::Lru<int, int, CountLookupHash>;
    Cache cache(2), other(2);
    Cache::Lookup lookup;
    cache.put(1, 11, 1);
    cache.put(2, 22, 1);
    require(*cache.get(1, lookup) == 11, "retained lookup lost its value");
    const auto hashes = CountLookupHash::calls;
    require(*cache.get(1, lookup) == 11 && CountLookupHash::calls == hashes,
            "unchanged retained lookup repeated its hash search");
    cache.put(3, 33, 1);
    require(!cache.find(2) && *cache.get(1, lookup) == 11, "retained lookup changed eviction recency");
    cache.erase(1);
    require(!cache.get(1, lookup), "retained lookup survived an erased entry");
    cache.put(1, 44, 1);
    require(*cache.get(1, lookup) == 44 && *cache.get(3, lookup) == 33,
            "retained lookup reused a replaced key or payload");
    cache.clear();
    require(!cache.get(3, lookup), "retained lookup survived cache clear");
    other.put(3, 55, 1);
    require(*other.get(3, lookup) == 55, "retained lookup crossed cache ownership");
}

void test_batched_lru_recency() {
    using Cache = tyloi::weights::Lru<int, int>;
    Cache expected(128), actual(128);
    std::array<Cache::Lookup, 160> lookups;
    std::vector<Cache::Touch> touches;
    const auto compare = [&] {
        require(expected.keys() == actual.keys() && expected.used() == actual.used() &&
                    expected.evictions() == actual.evictions(),
                "batched LRU touches changed ordering or accounting");
    };
    for (int i = 0; i < 128; ++i) {
        expected.put(i, i, 1);
        actual.put(i, i, 1);
    }
    for (int round = 0; round < 12; ++round) {
        if (round == 6) {
            expected.clear();
            actual.clear();
            for (int i = 32; i < 128; ++i) {
                expected.put(i, i, 1);
                actual.put(i, i, 1);
            }
        }
        for (int count : {0, 1, 15, 16, 31, 32, 33, 65, 129, 768}) {
            touches.clear();
            for (int i = 0; i < count; ++i) {
                const auto key = (i * 23 + round * 7) % 160;
                expected.get(key);
                touches.push_back({key, &lookups[key]});
            }
            actual.touch_all(touches);
            compare();
        }
        for (int i = 0; i < 16; ++i) {
            const auto key = (round * 13 + i) % 160;
            expected.erase(key);
            actual.erase(key);
            expected.put(key, round, 1);
            actual.put(key, round, 1);
        }
        compare();
    }
}
} // namespace

int main() {
    try {
        {
            tyloi::weights::MoeCacheSlotBook book(1);
            const tyloi::weights::MoeCacheKey old{0, 0, 0}, fresh{0, 0, 1};
            const auto lease = book.acquire(old);
            book.mark_inflight(lease.slot);
            if (book.replace(lease.slot, {0, 0, 9}, fresh))
                throw std::runtime_error("stale GPU exchange committed");
            if (!book.replace(lease.slot, old, fresh) || book.slot_for(old) != -1 || book.slot_for(fresh) != 0 ||
                book.inflight(0) || book.discard(old, lease.slot, lease.generation))
                throw std::runtime_error("GPU exchange ownership or generation is invalid");
        }
        {
            tyloi::weights::MoeCacheSlotBook book(2);
            const tyloi::weights::MoeCacheKey a{0, 0, 0}, b{0, 0, 1}, c{1, 0, 0}, d{1, 0, 1};
            auto first = book.acquire(a), second = book.acquire(b);
            auto left = book.prepare_replace(first.slot, a, c), right = book.prepare_replace(second.slot, b, d);
            book.mark_inflight(first.slot);
            book.mark_inflight(second.slot);
            require(book.slot_for(c) < 0 && book.slot_for(d) < 0, "prepared replacement was published early");
            require(book.commit_replace(left) && book.commit_replace(right), "prepared replacements failed to commit");
            book.rollback_replace(right);
            book.rollback_replace(left);
            require(book.slot_for(a) == first.slot && book.slot_for(b) == second.slot && book.slot_for(c) < 0 &&
                        book.slot_for(d) < 0 && !book.inflight(first.slot) && !book.inflight(second.slot),
                    "batch rollback did not restore original GPU keys");
            auto stale = book.prepare_replace(first.slot, a, c);
            require(book.replace(first.slot, a, d) && !book.commit_replace(stale),
                    "stale prepared generation committed");
            book.mark_inflight(first.slot);
            book.rollback_replace(stale);
            require(book.inflight(first.slot) && book.slot_for(d) == first.slot,
                    "stale rollback changed another owner's slot");
        }
        {
            tyloi::weights::MoeCacheSlotBook book(3);
            const tyloi::weights::MoeCacheKey encoder{0, 0, 0}, decoder{1, 0, 0}, held{1, 0, 1};
            auto early = book.acquire(encoder), cold = book.acquire(decoder), busy = book.acquire(held);
            book.mark_inflight(busy.slot);
            book.set_low_priority_sources({1});
            auto fresh = book.acquire({0, 0, 1});
            require(fresh.replaced == decoder && book.slot_for(encoder) == early.slot && book.inflight(busy.slot),
                    "prefill priority evicted an Encoder or in-flight Decoder expert");
            book.set_low_priority_sources({});
            book.clear_inflight(busy.slot);
            fresh = book.acquire({1, 0, 2});
            require(fresh.replaced == encoder, "decode did not restore ordinary GPU LRU");
        }
        test_lru_replaces_oldest_non_inflight_slot();
        test_retained_lru_lookup();
        test_batched_lru_recency();
        test_routed_linear_eviction_plan();
        test_pinned_batch_return_hint();
        test_routed_candidate_cursor();
        test_routed_linear_backup_plan();
        test_distinct_routed_host_sources();
        test_fragmented_duplicate_reclamation();
        test_prefill_preserves_available_host_sources();
        test_workspace_loan_restores_the_complete_expert();
        test_accepted_prefills_share_one_decode_boundary();
        test_retention_ranks_only_required_victims();
        test_retention_candidate_order();
        test_retention_stable_placement();
        test_inflight_slot_is_not_replaced();
        test_all_inflight_slots_reject_replacement();
        test_failed_lease_can_be_discarded();
        test_budget_planner_honors_minimums_and_hard_limit();
        test_budget_planner_rejects_insufficient_budget();
        test_budget_planner_caps_registered_experts();
        std::cout << "moe_cache_policy_tests=21 passed=21\n";
        return 0;
    } catch (const std::exception& error) {
        std::cerr << "moe_cache_policy_test failure=" << error.what() << "\n";
        return 1;
    }
}
