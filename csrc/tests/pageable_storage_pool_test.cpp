#include "engine/memory/pool.h"

#include <array>
#include <atomic>
#include <chrono>
#include <condition_variable>
#include <cstring>
#include <future>
#include <iostream>
#include <memory>
#include <mutex>
#include <new>
#include <stdexcept>
#include <thread>
#include <utility>

namespace {
using Pool = tyloi::memory::PageablePool;
using namespace std::chrono_literals;
void check(bool condition, const char* message) {
    if (!condition)
        throw std::runtime_error(message);
}
template <class Ready> bool wait_until(Ready ready) {
    const auto deadline = std::chrono::steady_clock::now() + 5s;
    while (!ready()) {
        if (std::chrono::steady_clock::now() >= deadline)
            return false;
        std::this_thread::yield();
    }
    return true;
}

struct Allocations {
    struct Live {
        void* data = nullptr;
        std::size_t bytes = 0;
    };
    std::array<Live, Pool::idle_limit + Pool::pending_limit + 64> live{};
    std::array<std::thread::id, Pool::idle_limit + Pool::pending_limit + 64> freeing_threads{};
    std::mutex mutex;
    std::condition_variable changed;
    std::atomic_size_t charged{0}, freed{0}, allocated{0};
    bool block_next = false, entered = false, opened = false, valid = true;

    Pool::Block allocate(std::size_t bytes) {
        auto* data = ::operator new(bytes, std::align_val_t{64});
        std::lock_guard lock(mutex);
        for (auto& item : live)
            if (!item.data) {
                item = {data, bytes};
                allocated.fetch_add(1);
                charged.fetch_add(bytes);
                std::memset(data, 0x6d, bytes);
                return {data, bytes};
            }
        ::operator delete(data, std::align_val_t{64});
        throw std::runtime_error("test allocation ledger is full");
    }
    static void destroy(void* state, Pool::Block block) noexcept {
        auto& self = *static_cast<Allocations*>(state);
        {
            std::unique_lock lock(self.mutex);
            if (self.block_next && !self.entered) {
                self.entered = true;
                self.changed.notify_all();
                self.changed.wait(lock, [&] { return self.opened; });
            }
            Live* found = nullptr;
            for (auto& item : self.live)
                if (item.data == block.data) {
                    found = &item;
                    break;
                }
            if (!found || found->bytes != block.bytes) {
                self.valid = false;
                return;
            }
            *found = {};
        }
        ::operator delete(block.data, std::align_val_t{64});
        // Physical charge changes after the actual deallocation, as in CUDA.
        self.charged.fetch_sub(block.bytes);
        {
            std::lock_guard lock(self.mutex);
            const auto index = self.freed.fetch_add(1);
            if (index < self.freeing_threads.size())
                self.freeing_threads[index] = std::this_thread::get_id();
            else
                self.valid = false;
        }
        self.changed.notify_all();
    }
    bool wait_entered() {
        std::unique_lock lock(mutex);
        return changed.wait_for(lock, 5s, [&] { return entered; });
    }
    void open() {
        {
            std::lock_guard lock(mutex);
            opened = true;
        }
        changed.notify_all();
    }
};

struct Gate {
    Allocations& state;
    explicit Gate(Allocations& value) : state(value) {
        std::lock_guard lock(state.mutex);
        state.block_next = true;
    }
    ~Gate() { state.open(); }
};

std::shared_ptr<void> owner(const std::shared_ptr<Pool>& pool, Pool::Block block) {
    return tyloi::memory::make_pageable_storage_owner(pool, block);
}

void owners_and_reuse() {
    Allocations memory;
    auto pool = std::make_shared<Pool>(Allocations::destroy, &memory);
    auto block = memory.allocate(128);
    auto first = owner(pool, block), reader = first;
    first.reset();
    check(!pool->acquire(128).data && memory.charged == 128, "a retained reader was reclaimed before its last owner");
    check(static_cast<unsigned char*>(reader.get())[127] == 0x6d, "live reader data changed");
    reader.reset();
    auto reused = pool->acquire(128);
    check(reused.data == block.data && memory.charged == 128 && memory.freed == 0,
          "reuse changed physical charge or allocation identity");
    auto live = owner(pool, reused), other = live;
    pool->close();
    check(pool->snapshot().closed && memory.charged == 128, "closing the cache freed a live allocation");
    std::weak_ptr<Pool> weak = pool;
    pool.reset();
    live.reset();
    check(!weak.expired() && memory.charged == 128, "the last reader lost its pool lifetime");
    other.reset();
    check(weak.expired() && memory.charged == 0 && memory.freed == 1 && memory.valid,
          "release after close did not free exactly once");

    auto last = std::make_shared<Pool>(Allocations::destroy, &memory);
    auto final_owner = owner(last, memory.allocate(64));
    std::weak_ptr<Pool> final_weak = last;
    last.reset();
    final_owner.reset();
    check(final_weak.expired() && memory.charged == 0 && memory.valid,
          "pool destructor retained itself through an owner or worker");
}

void pending_bound_and_shutdown() {
    Allocations memory;
    constexpr auto total_slots = Pool::idle_limit + Pool::pending_limit;
    Pool pool(Allocations::destroy, &memory, (total_slots + 32) * 64);
    check(pool.snapshot().background, "background worker did not start");
    Gate gate(memory);
    for (std::size_t i = 0; i <= Pool::idle_limit; ++i)
        pool.release(memory.allocate(64));
    check(memory.wait_entered(), "first physical free did not enter the worker");
    for (auto i = Pool::idle_limit + 1; i < total_slots; ++i)
        pool.release(memory.allocate(64));
    const auto full = pool.snapshot();
    check(full.idle_slots == Pool::idle_limit && full.pending_slots == Pool::pending_limit &&
              full.idle_bytes == Pool::idle_limit * 64 && full.pending_bytes == Pool::pending_limit * 64 &&
              memory.charged == total_slots * 64 && memory.freed == 0,
          "queued or executing frees escaped the slot/physical-byte bounds");
    const auto caller = std::this_thread::get_id();
    pool.release(memory.allocate(64));
    const auto pressure = pool.snapshot();
    check(pressure.pending_slots == Pool::pending_limit && memory.freed == 1 && memory.charged == total_slots * 64 &&
              memory.freeing_threads[0] == caller,
          "a full queue failed to apply synchronous backpressure");
    auto closing = std::async(std::launch::async, [&] { pool.close(); });
    const bool started = wait_until([&] { return pool.snapshot().closed; });
    const bool blocked = started && closing.wait_for(20ms) == std::future_status::timeout;
    memory.open();
    closing.get();
    const auto empty = pool.snapshot();
    check(blocked && empty.closed && !empty.idle_bytes && !empty.pending_bytes && memory.charged == 0 &&
              memory.freed == total_slots + 1 && memory.valid,
          "shutdown returned before draining its queued and executing frees");
}

void shared_byte_budget_and_trim() {
    Allocations memory;
    constexpr auto budget = (Pool::idle_limit + 1) * 64;
    Pool pool(Allocations::destroy, &memory, budget);
    Gate gate(memory);
    for (std::size_t i = 0; i <= Pool::idle_limit; ++i)
        pool.release(memory.allocate(64));
    check(memory.wait_entered(), "byte-budget free did not start");
    pool.release(memory.allocate(64));
    const auto state = pool.snapshot();
    check(state.idle_bytes + state.pending_bytes == budget && state.pending_slots == 1 && memory.charged == budget &&
              memory.freed == 1,
          "pending storage was treated as room before its physical free");
    auto trimming = std::async(std::launch::async, [&] { return pool.drain(); });
    const bool started = wait_until([&] { return pool.snapshot().idle_bytes == 0; });
    const bool blocked = started && trimming.wait_for(20ms) == std::future_status::timeout;
    memory.open();
    const auto released = trimming.get();
    check(blocked && released == budget && memory.charged == 0 && memory.valid,
          "pressure drain reported queued bytes before physical completion");
    check(pool.trim(64) == 0, "empty pool reported physical release twice");

    pool.release(memory.allocate(128));
    auto active = pool.acquire(128);
    check(active.data && pool.trim(128) == 0 && memory.charged == 128,
          "acquiring a cached block was reported as physical free");
    pool.release(active);
    check(pool.trim(128) == 128 && memory.charged == 0 && pool.trim(128) == 0,
          "idle trim did not report exactly completed physical bytes");
}

void image_batch_exact_reuse() {
    Allocations memory;
    auto pool = std::make_shared<Pool>(Allocations::destroy, &memory);
    constexpr std::size_t count = 48;
    std::array<Pool::Block, count> original;
    std::array<std::shared_ptr<void>, count> owners;
    std::size_t bytes = 0;
    for (std::size_t i = 0; i < count; ++i) {
        // Real page-rounded image capacities from 0.625 to 0.992 MiB. More
        // than sixteen independent sizes must survive the whole batch return.
        const auto size = (640u << 10) + i * (8u << 10);
        check(size >= Pool::min_pool_block && size <= Pool::max_pool_block,
              "batch fixture is outside the public reusable allocation range");
        original[i] = memory.allocate(size);
        owners[i] = owner(pool, original[i]);
        bytes += size;
    }
    check(bytes <= Pool::default_budget && memory.charged == bytes,
          "image batch exceeded the existing physical byte budget");
    for (int round = 0; round < 3; ++round) {
        for (auto& item : owners)
            item.reset();
        const auto idle = pool->snapshot();
        check(idle.idle_slots == count && idle.idle_bytes == bytes && !idle.pending_bytes && memory.charged == bytes &&
                  !memory.freed,
              "image batch was retired before using the available idle byte budget");
        for (std::size_t offset = 0; offset < count; ++offset) {
            const auto i = count - 1 - offset;
            const auto reused = pool->acquire(original[i].bytes);
            check(reused.data == original[i].data && reused.bytes == original[i].bytes,
                  "page-rounded image capacity was not reused exactly");
            check(static_cast<const unsigned char*>(reused.data)[reused.bytes - 1] == 0x6d,
                  "batch reuse changed the owned allocation bytes");
            owners[i] = owner(pool, reused);
        }
        check(memory.allocated == count && memory.charged == bytes && bytes <= Pool::default_budget,
              "batch reacquisition allocated new storage or exceeded the physical byte budget");
    }
    for (auto& item : owners)
        item.reset();
    pool->close();
    check(!memory.charged && memory.freed == count && memory.valid,
          "image batch final owners leaked or freed an allocation twice");
}

void default_byte_boundary(bool close_pending) {
    Allocations memory;
    auto pool = std::make_shared<Pool>(Allocations::destroy, &memory);
    Gate gate(memory);
    static_assert(Pool::default_budget % Pool::max_pool_block == 0);
    constexpr auto count = Pool::default_budget / Pool::max_pool_block;
    std::array<std::shared_ptr<void>, count> owners;
    for (auto& item : owners)
        item = owner(pool, memory.allocate(Pool::max_pool_block));
    for (auto& item : owners)
        item.reset();
    check(memory.wait_entered(), "byte-full lookahead did not start a physical free");
    const auto full = pool->snapshot();
    check(full.idle_slots == count - 1 && full.pending_slots == 1 &&
              full.idle_bytes == Pool::default_budget - Pool::max_pool_block &&
              full.pending_bytes == Pool::max_pool_block &&
              full.idle_bytes + full.pending_bytes == Pool::default_budget && memory.charged == Pool::default_budget &&
              !memory.freed,
          "lookahead prematurely credited a queued or executing physical free");
    // Reacquire and return an existing block, so even live plus retained test
    // storage never exceeds 64 MiB. The pending free already covers the next
    // same-sized return and must not cause another idle block to be queued.
    auto reused = pool->acquire(Pool::max_pool_block);
    check(reused.data && memory.charged == Pool::default_budget, "lookahead lost all compatible idle allocations");
    pool->release(reused);
    const auto repeated = pool->snapshot();
    check(repeated.pending_slots == 1 && repeated.pending_bytes == full.pending_bytes &&
              repeated.idle_bytes == full.idle_bytes && memory.charged == Pool::default_budget && !memory.freed,
          "repeated release ignored the future space already covered by its pending free");
    auto retirement = std::async(std::launch::async, [&] {
        if (close_pending) {
            pool->close();
            return std::size_t(0);
        }
        return pool->drain();
    });
    const bool started = wait_until([&] {
        return close_pending ? pool->snapshot().closed
                             : pool->snapshot().idle_bytes == 0 && memory.charged == Pool::max_pool_block;
    });
    const bool blocked = started && retirement.wait_for(20ms) == std::future_status::timeout;
    memory.open();
    const auto released = retirement.get();
    check(blocked && (close_pending || released == Pool::default_budget) && !memory.charged && memory.freed == count &&
              memory.valid,
          "trim or close returned before its queued physical free completed");
    pool->close();
}

void lookahead_keeps_latest() {
    Allocations memory;
    Pool pool(Allocations::destroy, &memory, Pool::min_pool_block);
    auto block = memory.allocate(Pool::min_pool_block);
    pool.release(block);
    const auto retained = pool.snapshot();
    check(retained.idle_slots == 1 && !retained.pending_slots && retained.idle_bytes == block.bytes && !memory.freed,
          "lookahead retired its newest sole block under a small cache budget");
    auto reused = pool.acquire(block.bytes);
    check(reused.data == block.data && memory.charged == block.bytes && !memory.freed,
          "lookahead removed the only compatible exact-reuse allocation");
    pool.release(reused);
    pool.close();
    check(!memory.charged && memory.freed == 1 && memory.valid,
          "small-budget latest block did not release exactly once");
}

void lookahead_real_size_queue_bound() {
    Allocations memory;
    Pool pool(Allocations::destroy, &memory);
    Gate gate(memory);
    constexpr std::size_t small = Pool::min_pool_block, medium = 1u << 20;
    static_assert(Pool::pending_limit * small < Pool::max_pool_block);
    constexpr auto medium_count = (Pool::default_budget - Pool::pending_limit * small - Pool::max_pool_block) / medium;
    for (std::size_t i = 0; i < Pool::pending_limit; ++i)
        pool.release(memory.allocate(small));
    for (std::size_t i = 0; i < medium_count; ++i)
        pool.release(memory.allocate(medium));
    pool.release(memory.allocate(Pool::max_pool_block));
    check(memory.wait_entered(), "real-size lookahead did not occupy a background worker");
    const auto full = pool.snapshot();
    check(full.pending_slots == Pool::pending_limit && full.pending_bytes == Pool::pending_limit * small &&
              full.idle_bytes + full.pending_bytes == Pool::default_budget && memory.charged == Pool::default_budget &&
              !memory.freed,
          "lookahead exceeded the original byte or queued/in-flight ticket limit");
    pool.prepare_returns(Pool::default_budget);
    check(pool.snapshot().pending_slots == Pool::pending_limit && memory.charged == Pool::default_budget,
          "batch hint exceeded full queued/in-flight ticket or physical limits");
    auto reused = pool.acquire(Pool::max_pool_block);
    check(reused.data, "full-ticket lookahead lost its large idle allocation");
    pool.release(reused);
    const auto repeated = pool.snapshot();
    check(repeated.pending_slots == full.pending_slots && repeated.pending_bytes == full.pending_bytes &&
              repeated.idle_bytes + repeated.pending_bytes == Pool::default_budget && !memory.freed,
          "a full background queue admitted another physical retirement ticket");
    // This new live allocation belongs to the caller until release, outside
    // the retained budget. Handing it back must synchronously free real bytes;
    // the blocked queued bytes cannot be counted as current room.
    const auto caller = std::this_thread::get_id();
    pool.release(memory.allocate(medium));
    const auto pressure = pool.snapshot();
    check(pressure.pending_slots == Pool::pending_limit &&
              pressure.idle_bytes + pressure.pending_bytes == Pool::default_budget &&
              memory.charged == Pool::default_budget && memory.freed == 1 && memory.freeing_threads[0] == caller,
          "byte-full queue did not preserve physical synchronous backpressure");
    auto closing = std::async(std::launch::async, [&] { pool.close(); });
    const bool started = wait_until([&] { return pool.snapshot().closed; });
    const bool blocked = started && closing.wait_for(20ms) == std::future_status::timeout;
    memory.open();
    closing.get();
    check(blocked && !memory.charged && memory.valid && memory.freed == Pool::pending_limit + medium_count + 2,
          "real-size pending shutdown leaked or double-freed its owners");
}

std::thread failed_start(void (*)(void*), void*) { throw std::runtime_error("injected worker start failure"); }

void batch_hint_actual_capacity_and_pools() {
    constexpr std::size_t unit = 1u << 20, padded = unit + 3 * 4096;
    Allocations first, second;
    auto left = std::make_shared<Pool>(Allocations::destroy, &first, 4 * unit);
    auto right = std::make_shared<Pool>(Allocations::destroy, &second, 4 * unit);
    Gate left_gate(first), right_gate(second);
    for (int i = 0; i < 4; ++i) {
        left->release(first.allocate(unit));
        right->release(second.allocate(unit));
    }
    check(first.wait_entered() && second.wait_entered(), "batch hint fixture did not gate both pool workers");
    auto one = owner(left, first.allocate(padded));
    auto two = owner(left, first.allocate(unit));
    auto three = owner(right, second.allocate(2 * unit));
    const auto* metadata = std::get_deleter<tyloi::memory::PageableStorageDeleter>(one);
    check(metadata && metadata->pool == left && metadata->capacity == padded,
          "named owner lost its exact allocation capacity or pool identity");
    std::array<int, 4> identities{};
    tyloi::memory::PageableReturnBatch batch(4);
    check(batch.add(&identities[0], one) && batch.add(&identities[1], two) && batch.add(&identities[2], three),
          "batch hint rejected real pooled owners");
    std::shared_ptr<void> alias(one, static_cast<std::byte*>(one.get()) + 1);
    check(!batch.add(&identities[3], alias) && !batch.add(&identities[0], one),
          "batch hint counted aliased owner or storage identity twice");
    alias.reset();
    check(batch.bytes() == padded + 3 * unit, "batch hint inferred payload size instead of actual capacity");
    batch.prepare();
    const auto a = left->snapshot(), b = right->snapshot();
    check(a.idle_bytes + a.pending_bytes == 4 * unit && a.pending_bytes == 3 * unit &&
              b.idle_bytes + b.pending_bytes == 4 * unit && b.pending_bytes == 2 * unit &&
              first.charged == 4 * unit + padded + unit && second.charged == 6 * unit && !first.freed && !second.freed,
          "batch hint freed live sources, mixed pool totals or prematurely credited queued bytes");
    auto kept = left->acquire(unit);
    check(kept.data && !left->acquire(unit).data, "batch hint exposed queued storage as an idle exact match");
    left->release(kept);
    batch.prepare();
    check(left->snapshot().pending_bytes == a.pending_bytes && right->snapshot().pending_bytes == b.pending_bytes,
          "batch hint ignored pending future space on repeated preparation");
    first.open();
    second.open();
    left->close();
    right->close();
    check(first.charged == padded + unit && second.charged == 2 * unit,
          "batch hint or shutdown reclaimed an owner that had not been returned");
    std::weak_ptr<void> before = one;
    one.reset();
    two.reset();
    three.reset();
    check(before.expired() && !first.charged && !second.charged && first.valid && second.valid,
          "batch retained a live payload or changed real owner finalization");
    batch.prepare(); // Closed pools ignore later advisory hints.
}

void return_hint_precedes_byte_pressure() {
    Allocations memory;
    Pool pool(Allocations::destroy, &memory);
    Gate gate(memory);
    constexpr std::size_t block_bytes = 4u << 20;
    for (int i = 0; i < 12; ++i)
        pool.release(memory.allocate(block_bytes));
    check(!pool.snapshot().pending_bytes && !memory.freed,
          "unhinted reusable storage was retired before its byte allowance");
    pool.prepare_returns(block_bytes);
    check(memory.wait_entered(), "known returns did not retire old storage ahead of byte pressure");
    const auto prepared = pool.snapshot();
    check(prepared.pending_bytes && prepared.idle_bytes <= Pool::default_budget / 2 &&
              prepared.idle_bytes + prepared.pending_bytes == 12 * block_bytes && memory.charged == 12 * block_bytes &&
              !memory.freed,
          "early retirement credited unfinished frees or lost physical storage");
    // The worker remains deliberately blocked. Several subsequent returns must
    // fit without calling their deleter on this thread or raising the budget.
    for (int i = 0; i < 3; ++i)
        pool.release(memory.allocate(block_bytes));
    const auto returned = pool.snapshot();
    check(!memory.freed && memory.charged == 15 * block_bytes &&
              returned.idle_bytes + returned.pending_bytes == memory.charged &&
              memory.charged <= Pool::default_budget && returned.pending_slots <= Pool::pending_limit,
          "a bounded return burst synchronously freed storage despite early retirement");
    memory.open();
    pool.close();
    check(!memory.charged && memory.freed == 15 && memory.valid,
          "early retirement lost an allocation or released one twice");
}

void failed_initialization() {
    Allocations memory;
    {
        Pool pool(Allocations::destroy, &memory, (Pool::idle_limit + 32) * 64, failed_start);
        check(!pool.snapshot().background, "failed worker initialization was not retained");
        for (std::size_t i = 0; i < Pool::idle_limit + 2; ++i)
            pool.release(memory.allocate(64));
        check(memory.freed == 2 && pool.snapshot().pending_slots == 0,
              "failed worker initialization lost synchronous cache eviction");
        check(pool.drain() == Pool::idle_limit * 64 && memory.charged == 0,
              "synchronous fallback could not drain physical storage");
    }
    check(memory.valid, "worker initialization failure damaged owners");
    {
        Pool pool(Allocations::destroy, &memory, Pool::default_budget, failed_start);
        constexpr auto count = Pool::default_budget / Pool::max_pool_block;
        for (std::size_t i = 0; i < count; ++i)
            pool.release(memory.allocate(Pool::max_pool_block));
        pool.prepare_returns(Pool::default_budget);
        const auto full = pool.snapshot();
        check(!full.background && full.pending_slots == 0 && full.idle_bytes == Pool::default_budget &&
                  memory.charged == Pool::default_budget,
              "failed initialization created a lookahead queue or lost idle reuse");
        pool.release(memory.allocate(Pool::min_pool_block));
        const auto pressure = pool.snapshot();
        check(pressure.pending_slots == 0 && pressure.idle_bytes <= Pool::default_budget &&
                  memory.charged == pressure.idle_bytes,
              "failed initialization treated a deferred free as real physical room");
        pool.close();
        check(!memory.charged && memory.valid, "real-size fallback did not drain after initialization failure");
    }
}

void pressure_interface_and_concurrent_trim() {
    Allocations memory;
    Pool pool(Allocations::destroy, &memory);
    tyloi::memory::HostCache& pressure = pool;
    for (int i = 0; i < 4; ++i)
        pool.release(memory.allocate(64));
    check(pressure.reclaim(192) == 0 && pressure.reclaim_duplicates(192) == 0 && memory.charged == 256,
          "allocator storage participated twice in owner-cache reclamation");
    auto first = std::async(std::launch::async, [&] { return pressure.reclaim_unused(192); });
    auto second = std::async(std::launch::async, [&] { return pool.trim(192); });
    check(first.get() + second.get() == 256 && memory.charged == 0 && memory.freed == 4,
          "concurrent pressure callbacks counted a physical free twice");
    check(pressure.reclaim(64) == 0 && memory.valid, "the public pressure interface reported already-freed storage");
}

class OwnerCache final : public tyloi::memory::HostCache {
  public:
    OwnerCache(Allocations& memory, const std::shared_ptr<Pool>& pool, std::size_t direct_bytes,
               std::size_t pooled_bytes)
        : bytes_(direct_bytes + pooled_bytes) {
        if (direct_bytes) {
            const auto block = memory.allocate(direct_bytes);
            direct_ = {block.data, [&memory, block](void*) noexcept { Allocations::destroy(&memory, block); }};
        }
        if (pooled_bytes)
            pooled_ = owner(pool, memory.allocate(pooled_bytes));
    }
    std::size_t reclaim(std::size_t requested) override {
        ++calls;
        last_request = requested;
        if (!requested)
            return 0;
        direct_.reset();
        pooled_.reset();
        return std::exchange(bytes_, 0);
    }
    std::size_t calls = 0, last_request = 0;

  private:
    std::size_t bytes_;
    std::shared_ptr<void> direct_, pooled_;
};

void owner_allocator_owner_aggregate() {
    Allocations memory;
    auto pool = std::make_shared<Pool>(Allocations::destroy, &memory);
    // A retires six units: two free directly and four enter the allocator.
    // B owns four other units, which must still be reclaimed for a ten-unit gap.
    auto first = std::make_shared<OwnerCache>(memory, pool, 2 * 64, 4 * 64);
    auto second = std::make_shared<OwnerCache>(memory, pool, 4 * 64, 0);
    tyloi::memory::register_host_cache(first);
    tyloi::memory::register_host_cache(pool);
    tyloi::memory::register_host_cache(second);
    const auto released = tyloi::memory::reclaim_host_caches(10 * 64);
    check(first->calls == 1 && second->calls == 1 && second->last_request == 4 * 64,
          "allocator double counting skipped the next owner cache");
    check(released == 10 * 64 && memory.charged == 0 && memory.freed == 3 && memory.valid,
          "owner/allocator aggregate reported more than the actual completed free");
}

void trim_ignores_new_returns() {
    Allocations memory;
    Pool pool(Allocations::destroy, &memory);
    Gate gate(memory);
    pool.release(memory.allocate(128));
    auto trimming = std::async(std::launch::async, [&] { return pool.drain(); });
    const bool entered = memory.wait_entered();
    if (entered)
        pool.release(memory.allocate(64));
    memory.open();
    const auto released = trimming.get();
    check(entered, "trim did not enter the original physical free");
    const auto retained = pool.snapshot();
    check(released == 128 && retained.idle_bytes == 64 && memory.charged == 64,
          "trim extended its entry target to a newly returned allocation");
    check(pool.drain() == 64 && memory.charged == 0 && memory.valid,
          "the next trim could not reclaim the later return");
}

void concurrent_close_and_last_owners() {
    Allocations memory;
    auto pool = std::make_shared<Pool>(Allocations::destroy, &memory);
    std::array<std::shared_ptr<void>, 64> owners;
    for (auto& item : owners)
        item = owner(pool, memory.allocate(128));
    std::promise<void> start;
    auto ready = start.get_future().share();
    std::array<std::thread, 4> releasers;
    for (std::size_t worker = 0; worker < releasers.size(); ++worker)
        releasers[worker] = std::thread([&, worker] {
            ready.wait();
            for (auto i = worker; i < owners.size(); i += releasers.size())
                owners[i].reset();
        });
    std::thread closer([&] {
        ready.wait();
        pool->close();
    });
    start.set_value();
    for (auto& thread : releasers)
        thread.join();
    closer.join();
    check(memory.charged == 0 && memory.freed == owners.size() && memory.valid,
          "concurrent close/release leaked or double-freed physical storage");
    std::weak_ptr<Pool> weak = pool;
    pool.reset();
    check(weak.expired(), "concurrent retirement left a worker ownership cycle");
}
} // namespace

int main() try {
    static_assert(noexcept(std::declval<Pool&>().release({})));
    owners_and_reuse();
    pending_bound_and_shutdown();
    shared_byte_budget_and_trim();
    image_batch_exact_reuse();
    default_byte_boundary(false);
    default_byte_boundary(true);
    lookahead_keeps_latest();
    lookahead_real_size_queue_bound();
    batch_hint_actual_capacity_and_pools();
    return_hint_precedes_byte_pressure();
    failed_initialization();
    pressure_interface_and_concurrent_trim();
    owner_allocator_owner_aggregate();
    trim_ignores_new_returns();
    concurrent_close_and_last_owners();
    std::cout << "pageable storage owners, bounds, pressure, shutdown and fallback PASS\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n';
    return 1;
}
