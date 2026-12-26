#pragma once

#include "engine/memory/host.h"
#include <array>
#include <condition_variable>
#include <cstddef>
#include <cstdint>
#include <mutex>
#include <memory>
#include <thread>
#include <vector>

namespace tyloi {

// Reuses idle pageable allocations and bounds physical retirement independently
// of any tensor backend. The deleter updates physical accounting after free.
class PageableStoragePool final : public HostCache {
  public:
    static constexpr std::size_t default_budget = 64u << 20;
    static constexpr std::size_t min_pool_block = 256u << 10, max_pool_block = 8u << 20;
    static constexpr std::size_t idle_limit = default_budget / min_pool_block, pending_limit = 16;
    struct Block {
        void* data = nullptr;
        std::size_t bytes = 0;
    };
    using Destroy = void (*)(void*, Block) noexcept;
    using StartWorker = std::thread (*)(void (*)(void*), void*);
    struct Snapshot {
        std::size_t idle_bytes, pending_bytes, idle_slots, pending_slots;
        bool closed, background;
    };

    explicit PageableStoragePool(Destroy destroy, void* context = nullptr, std::size_t budget = default_budget,
                                 StartWorker start = nullptr);
    ~PageableStoragePool() override;
    PageableStoragePool(const PageableStoragePool&) = delete;
    PageableStoragePool& operator=(const PageableStoragePool&) = delete;

    // A reused allocation becomes live again without changing physical charge.
    Block acquire(std::size_t capacity);
    // Called only after the final reader releases its owner. Does not allocate.
    void release(Block block) noexcept;
    // Advisory only: queue idle storage ahead of known final-owner returns.
    // Pending frees remain charged and do not increase current admission room.
    void prepare_returns(std::size_t bytes) noexcept;
    // Pressure recovery returns bytes only after their deleters have completed.
    std::size_t trim(std::size_t bytes) noexcept;
    std::size_t drain() noexcept;
    // Owner-cache eviction already reports its retired bytes. Only the
    // allocator phase drains those same bytes, without counting them twice.
    std::size_t reclaim(std::size_t) noexcept override { return 0; }
    std::size_t reclaim_duplicates(std::size_t) noexcept override { return 0; }
    std::size_t reclaim_unused(std::size_t bytes) noexcept override { return trim(bytes); }
    // Drain retained storage. Live owners may release after close, synchronously.
    void close() noexcept;
    Snapshot snapshot() const;

  private:
    struct Idle {
        Block block;
        std::uint64_t order = 0;
    };
    bool queue_idle_locked(std::size_t bytes, const Idle* keep) noexcept;
    static void entry(void* self) noexcept;
    void work() noexcept;
    void destroy_retained(Block block, bool background) noexcept;

    Destroy destroy_;
    void* context_;
    const std::size_t budget_;
    mutable std::mutex mutex_;
    std::mutex trim_mutex_;
    std::condition_variable ready_;
    std::once_flag close_once_;
    std::array<Idle, idle_limit> idle_{};
    std::array<Block, pending_limit> queue_{};
    std::size_t idle_bytes_ = 0, retained_bytes_ = 0;
    std::size_t released_bytes_ = 0;
    std::size_t head_ = 0, queued_ = 0, background_pending_ = 0, synchronous_pending_ = 0;
    std::uint64_t order_ = 0;
    bool closed_ = false, background_ = false;
    std::thread worker_;
};

// The deleter already needs these values to return its physical allocation.
// A named type lets common callers identify it without changing tensor layout.
struct PageableStorageDeleter {
    std::shared_ptr<PageableStoragePool> pool;
    std::size_t capacity;
    void operator()(void* data) const noexcept;
};
std::shared_ptr<void> make_pageable_storage_owner(const std::shared_ptr<PageableStoragePool>& pool,
                                                  PageableStoragePool::Block block);

class PageableReturnBatch {
    struct Source {
        const void* storage;
        std::weak_ptr<void> owner;
    };
    struct Pool {
        std::shared_ptr<PageableStoragePool> pool;
        std::size_t bytes;
    };
    std::vector<Source> sources_;
    std::vector<Pool> pools_;
    std::size_t bytes_ = 0;

  public:
    explicit PageableReturnBatch(std::size_t count = 0) {
        sources_.reserve(count);
        pools_.reserve(count);
    }
    bool add(const void* storage, const std::shared_ptr<void>& owner);
    std::size_t bytes() const noexcept { return bytes_; }
    void prepare() const noexcept;
};

} // namespace tyloi
