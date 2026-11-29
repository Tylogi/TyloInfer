#include "engine/weights/moe/residency/cache_policy.h"
#include "engine/weights/moe/residency/retention.h"
#include "engine/weights/cache/routed_sources.h"
#include "engine/weights/cache/routed_placement.h"

#include <array>
#include <cstdint>
#include <iostream>
#include <memory>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace {

void require(bool condition, const char * message) {
    if (!condition) {
        throw std::runtime_error(message);
    }
}

void test_retention_ranks_only_required_victims() {
    using tyloi::weights::ExpertRetention;
    std::vector<ExpertRetention> items{
        {10, 0, 6, 1.f, true}, {11, 0, 4, 1.f, true}, {12, 0, 2, 1.f, true},
        {20, 0, 12, 4.f, false}, {21, 0, 2, 3.f, false}, {22, 0, 6, 2.75f, false}};
    tyloi::weights::ExpertRetentionIndex index;
    const std::array<std::uint64_t, 3> sources{2, 5, 6};
    index.reserve(sources);
    index.bind(sources, 0, items.size());
    const auto image = [](std::uint64_t source, std::uint32_t expert) { return (source << 32) | expert; };
    require(index.contains(image(5, 2), items) && !index.contains(image(6, 4), items),
        "expert projections did not share the original retention decision");
    tyloi::weights::select_expert_retention(items, 12, false);
    require(items[0].retained && items[1].retained && !items[2].retained &&
            !items[3].retained && items[4].retained && !items[5].retained,
        "a rejected replacement changed the victim ordering");
    for (const auto source : sources)
        require(!index.contains(image(source, 2), items) && index.contains(image(source, 4), items),
            "expert projections did not see the updated retention decision");
    require(!index.contains(image(4, 4), items) && !index.contains(image(5, 6), items),
        "retention index matched an unregistered image");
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
    const auto key = [&](int image) { ++indexed; return image; };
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
    require(cold.find(1) && cold.find(2) && !cold.find(3),
        "duplicate indexing changed cold-insertion LRU order");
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
    for (int key = 1; key <= 5; ++key) backing.put(key, key, 4);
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
    const auto released = tyloi::weights::reclaim_routed_host(physical_host, physical_device, 4, true,
        [](int key) { return key; }, [&] { return physical_host.find(2) ? 12U : 8U; },
        [](bool can_free) { return can_free; }, [](std::size_t) {}, [](std::size_t) {});
    require(released == 4 && physical_host.find(1) && !physical_host.find(2) && physical_host.find(3),
        "RAM reclaim discarded a pinned mirror instead of a separately allocated duplicate");
}

void test_workspace_loan_restores_the_complete_expert() {
    using tyloi::weights::RoutedDisplacements;
    const std::array<std::uint64_t, 3> banks{1, 2, 3};
    const auto key = [](std::uint64_t bank, std::uint32_t expert) { return (bank << 32) | expert; };
    RoutedDisplacements placement;
    placement.register_banks(0, banks);
    std::unordered_set<std::uint64_t> resident{key(1, 7), key(2, 7), key(3, 7), key(1, 8)};
    placement.displace(0, key(2, 7), [&](auto image) { return resident.contains(image); },
        [&](auto image) { resident.erase(image); });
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

void test_lru_replaces_oldest_non_inflight_slot() {
    tyloi::MoeCacheSlotBook book(2);
    const tyloi::MoeCacheKey first{1, 0, 3};
    const tyloi::MoeCacheKey second{1, 0, 4};
    const tyloi::MoeCacheKey third{2, 0, 9};

    const auto first_lease = book.acquire(first);
    const auto second_lease = book.acquire(second);
    require(!first_lease.replaced.has_value(), "first lease replaced a key");
    require(!second_lease.replaced.has_value(), "second lease replaced a key");

    book.touch(first_lease.slot);
    const auto third_lease = book.acquire(third);
    require(
        third_lease.replaced == std::optional<tyloi::MoeCacheKey>(second),
        "LRU did not replace the oldest key");
    require(book.slot_for(first) == first_lease.slot, "touched key was evicted");
    require(book.slot_for(third) == third_lease.slot, "new key was not installed");
}

void test_inflight_slot_is_not_replaced() {
    tyloi::MoeCacheSlotBook book(2);
    const tyloi::MoeCacheKey first{0, 0, 0};
    const tyloi::MoeCacheKey second{0, 0, 1};
    const tyloi::MoeCacheKey third{0, 0, 2};

    const auto first_lease = book.acquire(first);
    const auto second_lease = book.acquire(second);
    book.mark_inflight(first_lease.slot);
    book.touch(second_lease.slot);

    const auto third_lease = book.acquire(third);
    require(
        third_lease.replaced == std::optional<tyloi::MoeCacheKey>(second),
        "in-flight slot was selected for replacement");
    require(book.slot_for(first) == first_lease.slot, "in-flight key was evicted");
}

void test_all_inflight_slots_reject_replacement() {
    tyloi::MoeCacheSlotBook book(1);
    const auto lease = book.acquire({0, 0, 0});
    book.mark_inflight(lease.slot);
    bool rejected = false;
    try {
        (void)book.acquire({0, 0, 1});
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "all-inflight cache accepted a replacement");
}

void test_failed_lease_can_be_discarded() {
    tyloi::MoeCacheSlotBook book(1);
    const tyloi::MoeCacheKey failed{0, 1, 2};
    const auto lease = book.acquire(failed);
    book.mark_inflight(lease.slot);

    require(
        book.discard(failed, lease.slot, lease.generation),
        "failed lease was not discarded");
    require(book.size() == 0, "discarded lease remained resident");
    require(book.slot_for(failed) == -1, "discarded key remained mapped");
    require(
        !book.discard(failed, lease.slot, lease.generation),
        "stale lease discarded a free slot");

    const tyloi::MoeCacheKey replacement{0, 1, 3};
    const auto next = book.acquire(replacement);
    require(next.slot == lease.slot, "discarded slot was not reusable");
    require(!next.hit, "replacement unexpectedly hit the cache");
    require(
        !book.discard(failed, next.slot, lease.generation),
        "stale lease discarded a newer generation");
    require(
        book.slot_for(replacement) == next.slot,
        "newer cache generation was damaged");
}

void test_budget_planner_honors_minimums_and_hard_limit() {
    const std::vector<tyloi::MoeArenaDemand> demands{
        {"nint4-gu", 256, 8, 64},
        {"nint4-down", 128, 8, 64},
    };
    const auto plan = tyloi::plan_moe_arena_slots(4096, demands);
    require(plan.at("nint4-gu") >= 8, "gate/up minimum was not satisfied");
    require(plan.at("nint4-down") >= 8, "down minimum was not satisfied");
    const int64_t used =
        static_cast<int64_t>(plan.at("nint4-gu")) * 256 +
        static_cast<int64_t>(plan.at("nint4-down")) * 128;
    require(used <= 4096, "planner exceeded its hard byte budget");
}

void test_budget_planner_rejects_insufficient_budget() {
    const std::vector<tyloi::MoeArenaDemand> demands{
        {"nint4-gu", 256, 8, 64},
        {"nint4-down", 128, 8, 64},
    };
    bool rejected = false;
    try {
        (void)tyloi::plan_moe_arena_slots(3071, demands);
    } catch (const std::runtime_error &) {
        rejected = true;
    }
    require(rejected, "planner accepted less than the minimum working set");
}

void test_budget_planner_caps_registered_experts() {
    const std::vector<tyloi::MoeArenaDemand> demands{
        {"small", 64, 2, 3},
        {"large", 128, 2, 4},
    };
    const auto plan = tyloi::plan_moe_arena_slots(1 << 20, demands);
    require(plan.at("small") == 3, "planner exceeded small registered count");
    require(plan.at("large") == 4, "planner exceeded large registered count");
}

}  // namespace

int main() {
    try {
        {
            tyloi::MoeCacheSlotBook book(1);
            const tyloi::MoeCacheKey old{0,0,0},fresh{0,0,1};
            const auto lease=book.acquire(old);
            book.mark_inflight(lease.slot);
            if(book.replace(lease.slot,{0,0,9},fresh))throw std::runtime_error("stale GPU exchange committed");
            if(!book.replace(lease.slot,old,fresh) || book.slot_for(old)!=-1 || book.slot_for(fresh)!=0 ||
                book.inflight(0) || book.discard(old,lease.slot,lease.generation))
                throw std::runtime_error("GPU exchange ownership or generation is invalid");
        }
        {
            tyloi::MoeCacheSlotBook book(2);
            const tyloi::MoeCacheKey a{0,0,0},b{0,0,1},c{1,0,0},d{1,0,1};
            auto first=book.acquire(a),second=book.acquire(b);
            auto left=book.prepare_replace(first.slot,a,c),right=book.prepare_replace(second.slot,b,d);
            book.mark_inflight(first.slot);book.mark_inflight(second.slot);
            require(book.slot_for(c)<0 && book.slot_for(d)<0,"prepared replacement was published early");
            require(book.commit_replace(left) && book.commit_replace(right),"prepared replacements failed to commit");
            book.rollback_replace(right);book.rollback_replace(left);
            require(book.slot_for(a)==first.slot && book.slot_for(b)==second.slot &&
                book.slot_for(c)<0 && book.slot_for(d)<0 && !book.inflight(first.slot) &&
                !book.inflight(second.slot),"batch rollback did not restore original GPU keys");
            auto stale=book.prepare_replace(first.slot,a,c);
            require(book.replace(first.slot,a,d) && !book.commit_replace(stale),"stale prepared generation committed");
            book.mark_inflight(first.slot);book.rollback_replace(stale);
            require(book.inflight(first.slot) && book.slot_for(d)==first.slot,"stale rollback changed another owner's slot");
        }
        {
            tyloi::MoeCacheSlotBook book(3);
            const tyloi::MoeCacheKey encoder{0,0,0},decoder{1,0,0},held{1,0,1};
            auto early=book.acquire(encoder),cold=book.acquire(decoder),busy=book.acquire(held);
            book.mark_inflight(busy.slot);book.set_low_priority_sources({1});
            auto fresh=book.acquire({0,0,1});
            require(fresh.replaced==decoder && book.slot_for(encoder)==early.slot && book.inflight(busy.slot),
                    "prefill priority evicted an Encoder or in-flight Decoder expert");
            book.set_low_priority_sources({});book.clear_inflight(busy.slot);
            fresh=book.acquire({1,0,2});
            require(fresh.replaced==encoder,"decode did not restore ordinary GPU LRU");
        }
        test_lru_replaces_oldest_non_inflight_slot();
        test_distinct_routed_host_sources();
        test_workspace_loan_restores_the_complete_expert();
        test_retention_ranks_only_required_victims();
        test_inflight_slot_is_not_replaced();
        test_all_inflight_slots_reject_replacement();
        test_failed_lease_can_be_discarded();
        test_budget_planner_honors_minimums_and_hard_limit();
        test_budget_planner_rejects_insufficient_budget();
        test_budget_planner_caps_registered_experts();
        std::cout << "moe_cache_policy_tests=12 passed=12\n";
        return 0;
    } catch (const std::exception & error) {
        std::cerr << "moe_cache_policy_test failure=" << error.what() << "\n";
        return 1;
    }
}
