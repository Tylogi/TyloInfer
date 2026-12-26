#include "pageable_storage_pool.h"
#include "host_allocation_profile.h"

#include <algorithm>
#include <stdexcept>
#include <limits>
#include <utility>

namespace tyloi {
namespace {
std::thread start_worker(void (*entry)(void*), void* self) { return std::thread(entry, self); }
} // namespace

PageableStoragePool::PageableStoragePool(Destroy destroy, void* context, std::size_t budget, StartWorker start)
    : destroy_(destroy), context_(context), budget_(budget) {
    if (!destroy_ || !budget_)
        throw std::invalid_argument("invalid pageable storage pool");
    try {
        // The worker borrows this object; it never owns a shared_ptr to itself.
        worker_ = (start ? start : start_worker)(entry, this);
        background_ = worker_.joinable();
    } catch (...) {
        // Thread creation is optional. Cache reuse and synchronous free survive.
        background_ = false;
    }
}

PageableStoragePool::~PageableStoragePool() { close(); }

PageableStoragePool::Block PageableStoragePool::acquire(std::size_t capacity) {
    auto* profile = active_host_allocation_profile;
    const auto started = profile ? HostAllocationClock::now() : HostAllocationClock::time_point{};
    std::lock_guard lock(mutex_);
    const auto locked = profile ? HostAllocationClock::now() : HostAllocationClock::time_point{};
    if (profile)
        profile->pool_wait_ms += std::chrono::duration<double, std::milli>(locked - started).count();
    const auto finish = [&](bool hit) {
        if (!profile)
            return;
        profile->pool_locked_ms +=
            std::chrono::duration<double, std::milli>(HostAllocationClock::now() - locked).count();
        if (hit)
            ++profile->pool_hits;
        else
            ++profile->pool_misses;
    };
    if (closed_) {
        finish(false);
        return {};
    }
    for (auto& item : idle_)
        if (item.block.data && item.block.bytes == capacity) {
            const auto block = item.block;
            item = {};
            idle_bytes_ -= block.bytes;
            retained_bytes_ -= block.bytes;
            finish(true);
            return block;
        }
    finish(false);
    return {};
}

bool PageableStoragePool::queue_idle_locked(std::size_t bytes, const Idle* keep) noexcept {
    bool notify = false;
    while (background_ && background_pending_ < pending_limit && bytes > budget_ - idle_bytes_) {
        auto* next = static_cast<Idle*>(nullptr);
        for (auto& item : idle_)
            if (&item != keep && item.block.data && (!next || item.order < next->order))
                next = &item;
        if (!next)
            break;
        queue_[(head_ + queued_) % queue_.size()] = next->block;
        idle_bytes_ -= next->block.bytes;
        *next = {};
        ++queued_;
        ++background_pending_;
        notify = true;
    }
    return notify;
}

void PageableStoragePool::prepare_returns(std::size_t bytes) noexcept {
    if (!bytes)
        return;
    bool notify = false;
    {
        std::lock_guard lock(mutex_);
        // Known returns can arrive faster than a physical free completes.
        // Start retiring older idle storage before the immediate batch fills
        // the cache, while keeping queued bytes charged to the same budget.
        if (!closed_)
            notify = queue_idle_locked(std::max(std::min(bytes, budget_), budget_ / 2), nullptr);
    }
    if (notify)
        ready_.notify_one();
}

void PageableStoragePool::release(Block block) noexcept {
    if (!block.data)
        return;
    auto* profile = active_host_allocation_profile;
    if (profile && !profile->release_enabled)
        profile = nullptr;
    if (profile) {
        ++profile->pool_release_calls;
        profile->pool_release_bytes += block.bytes;
    }
    for (;;) {
        std::unique_lock lock(mutex_);
        // These observations reuse the existing lock and still count queued
        // and executing frees until their deleters physically finish.
        const auto observe = [&] {
            if (!profile)
                return;
            profile->pool_retained_peak = std::max(profile->pool_retained_peak, retained_bytes_);
            profile->pool_idle_peak = std::max(profile->pool_idle_peak, idle_bytes_);
            profile->pool_pending_peak = std::max(profile->pool_pending_peak, retained_bytes_ - idle_bytes_);
            profile->pool_pending_slots_peak = std::max(profile->pool_pending_slots_peak, background_pending_);
        };
        observe();
        if (closed_ || block.bytes > budget_) {
            const auto reason = closed_ ? HostReleaseReason::closed : HostReleaseReason::oversize;
            lock.unlock();
            profile_host_release(reason, block.bytes, [&] { destroy_(context_, block); });
            return;
        }
        auto* free = static_cast<Idle*>(nullptr);
        auto* oldest = static_cast<Idle*>(nullptr);
        for (auto& item : idle_) {
            if (!item.block.data)
                free = &item;
            else if (!oldest || item.order < oldest->order)
                oldest = &item;
        }
        const bool room = block.bytes <= budget_ - retained_bytes_;
        if (free && room) {
            *free = {block, ++order_};
            idle_bytes_ += block.bytes;
            retained_bytes_ += block.bytes;
            const bool notify = queue_idle_locked(block.bytes, free);
            observe();
            lock.unlock();
            if (notify)
                ready_.notify_one();
            return;
        }
        if (!oldest) {
            // Pending frees still consume the byte budget. Do not count them
            // as available room or wait for an unrelated background callback.
            lock.unlock();
            profile_host_release(HostReleaseReason::no_idle, block.bytes, [&] { destroy_(context_, block); });
            return;
        }
        const auto retired = oldest->block;
        if (!free && room && background_ && background_pending_ < pending_limit) {
            // A queued or executing free keeps its byte and ticket charge.
            queue_[(head_ + queued_) % queue_.size()] = retired;
            ++queued_;
            ++background_pending_;
            *oldest = {block, ++order_};
            idle_bytes_ = idle_bytes_ - retired.bytes + block.bytes;
            retained_bytes_ += block.bytes;
            queue_idle_locked(block.bytes, oldest);
            observe();
            lock.unlock();
            ready_.notify_one();
            return;
        }
        // Preserve newest-idle reuse under pressure. Remove the oldest entry,
        // free outside the lock, then admit only after its physical free ends.
        *oldest = {};
        idle_bytes_ -= retired.bytes;
        ++synchronous_pending_;
        const auto reason = !room          ? HostReleaseReason::byte_full
                            : !background_ ? HostReleaseReason::no_worker
                                           : HostReleaseReason::queue_full;
        if (profile && background_pending_ == pending_limit)
            ++profile->pool_sync_at_full_queue;
        observe();
        lock.unlock();
        profile_host_release(reason, retired.bytes, [&] { destroy_retained(retired, false); });
    }
}

void PageableStoragePool::destroy_retained(Block block, bool background) noexcept {
    destroy_(context_, block);
    {
        std::lock_guard lock(mutex_);
        retained_bytes_ -= block.bytes;
        released_bytes_ += block.bytes;
        if (background)
            --background_pending_;
        else
            --synchronous_pending_;
    }
    ready_.notify_all();
}

void PageableStoragePool::entry(void* self) noexcept { static_cast<PageableStoragePool*>(self)->work(); }

std::size_t PageableStoragePool::trim(std::size_t bytes) noexcept {
    if (!bytes)
        return 0;
    std::lock_guard serialize(trim_mutex_);
    std::unique_lock lock(mutex_);
    const auto before = released_bytes_;
    const auto target = std::min(bytes, retained_bytes_);
    for (;;) {
        const auto released = released_bytes_ - before;
        if (released >= target || !retained_bytes_)
            return released;
        auto* oldest = static_cast<Idle*>(nullptr);
        for (auto& item : idle_)
            if (item.block.data && (!oldest || item.order < oldest->order))
                oldest = &item;
        if (oldest) {
            const auto block = oldest->block;
            *oldest = {};
            idle_bytes_ -= block.bytes;
            ++synchronous_pending_;
            lock.unlock();
            destroy_retained(block, false);
            lock.lock();
        } else {
            // Every retained byte is still being freed. Wait for physical
            // completion rather than treating queue removal as reclaimed RAM.
            ready_.wait(lock);
        }
    }
}

std::size_t PageableStoragePool::drain() noexcept { return trim(std::numeric_limits<std::size_t>::max()); }

void PageableStoragePool::work() noexcept {
    for (;;) {
        Block block;
        {
            std::unique_lock lock(mutex_);
            ready_.wait(lock, [&] { return closed_ || queued_; });
            if (!queued_)
                return;
            block = queue_[head_];
            queue_[head_] = {};
            head_ = (head_ + 1) % queue_.size();
            --queued_;
        }
        destroy_retained(block, true);
    }
}

void PageableStoragePool::close() noexcept {
    std::call_once(close_once_, [this] {
        {
            std::lock_guard lock(mutex_);
            closed_ = true;
        }
        ready_.notify_all();
        if (worker_.joinable())
            worker_.join();
        for (auto& item : idle_) {
            Block block;
            {
                std::lock_guard lock(mutex_);
                block = item.block;
                item = {};
                if (block.data) {
                    idle_bytes_ -= block.bytes;
                    ++synchronous_pending_;
                }
            }
            if (block.data)
                destroy_retained(block, false);
        }
        std::unique_lock lock(mutex_);
        ready_.wait(lock, [&] { return synchronous_pending_ == 0; });
    });
}

PageableStoragePool::Snapshot PageableStoragePool::snapshot() const {
    std::lock_guard lock(mutex_);
    std::size_t idle_slots = 0;
    for (const auto& item : idle_)
        idle_slots += item.block.data != nullptr;
    return {idle_bytes_, retained_bytes_ - idle_bytes_, idle_slots, background_pending_, closed_, background_};
}

void PageableStorageDeleter::operator()(void* data) const noexcept { pool->release({data, capacity}); }

std::shared_ptr<void> make_pageable_storage_owner(const std::shared_ptr<PageableStoragePool>& pool,
                                                  PageableStoragePool::Block block) {
    if (!pool || !block.data)
        throw std::invalid_argument("missing pageable storage owner");
    return {block.data, PageableStorageDeleter{pool, block.bytes}};
}

bool PageableReturnBatch::add(const void* storage, const std::shared_ptr<void>& owner) {
    const auto* allocation = std::get_deleter<PageableStorageDeleter>(owner);
    if (!storage || !allocation || !allocation->pool || !allocation->capacity)
        return false;
    for (const auto& source : sources_)
        if (source.storage == storage || (!source.owner.owner_before(owner) && !owner.owner_before(source.owner)))
            return false;
    if (allocation->capacity > std::numeric_limits<std::size_t>::max() - bytes_)
        return false;
    auto pool =
        std::find_if(pools_.begin(), pools_.end(), [&](const auto& entry) { return entry.pool == allocation->pool; });
    if (pool == pools_.end()) {
        pools_.push_back({allocation->pool, 0});
        pool = std::prev(pools_.end());
    }
    sources_.push_back({storage, owner});
    pool->bytes += allocation->capacity;
    bytes_ += allocation->capacity;
    return true;
}

void PageableReturnBatch::prepare() const noexcept {
    for (const auto& entry : pools_)
        entry.pool->prepare_returns(entry.bytes);
}

} // namespace tyloi
