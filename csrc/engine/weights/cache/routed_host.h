#pragma once

#include "components/error.h"
#include "engine/backends/cuda/executor/graph/registry.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/memory/host.h"
#include "engine/weights/moe/host/arena.h"

#include <algorithm>
#include <atomic>
#include <cstring>
#include <map>
#include <type_traits>
#include <unordered_map>
#include <vector>

namespace tyloi::weights {

inline constexpr std::size_t routed_host_reserve = std::size_t(2) << 30;

inline std::size_t routed_host_headroom(std::size_t process_limit) {
    try {
        return sample_host_memory().headroom(process_limit);
    } catch (const std::runtime_error&) {
        return 0;
    }
}

inline std::size_t routed_startup_host_room(std::size_t process_limit) {
    const auto available = routed_host_headroom(process_limit);
    return available - std::min(available, routed_host_reserve);
}

struct RoutedStartupHostSpace {
    std::size_t available;
    std::size_t reserve_shortfall;
};

inline RoutedStartupHostSpace routed_startup_host_space(std::size_t logical, std::size_t process_limit) {
    const auto physical = routed_host_headroom(process_limit);
    const auto reserve = std::min(physical, routed_host_reserve);
    return {std::min(logical, physical - reserve), routed_host_reserve - reserve};
}

inline std::size_t routed_host_cache_budget(std::size_t configured, std::size_t process_limit) {
    return configured ? configured : routed_startup_host_room(process_limit);
}

// Scratch uploads hold their sources until DMA completes. A short-lived
// prefill source can use free RAM without displacing decode sources.
inline bool use_temporary_prefill_source(bool scratch_upload, std::size_t bytes, std::size_t process_limit) {
    return scratch_upload && bytes <= routed_host_headroom(process_limit);
}

// Caller serializes allocation and trimming. Each block retains its backing
// independently until the last transfer using it has completed.
class RoutedPinnedHost {
public:
    std::size_t startup_room(int device, std::size_t budget, std::size_t process_limit,
            std::size_t host_reserve = routed_host_reserve) const {
        const auto free = free_bytes();
        const auto growth = growth_failed_ ? 0 : growth_room(device, budget, process_limit, host_reserve);
        return free + std::min(SIZE_MAX - free, growth);
    }

    std::shared_ptr<MoePinnedExpertArena::Block> allocate(int device, std::size_t bytes,
            std::size_t budget, std::size_t process_limit, bool allow_growth,
            std::size_t host_reserve = routed_host_reserve) {
        if (auto block = reuse(bytes)) return block;
        if (!allow_growth || growth_failed_ || budget <= reserved_) return {};
        auto registration = cuda::try_host_registration();
        if (!registration.owns_lock()) return {};

        constexpr auto arena_bytes = std::size_t(64) << 20;
        const auto capacity = std::min(std::max(arena_bytes, bytes),
            growth_room(device, budget, process_limit, host_reserve)) & ~std::size_t(15);
        if (capacity < bytes) return {};

        const cuda::DeviceGuard target(device);
        int mapping = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapping, cudaDevAttrCanMapHostMemory, device));
        try {
            if (mapping) {
                auto arena = std::make_unique<MoePinnedExpertArena>(capacity, releases_);
                auto block = arena->allocate(bytes);
                if (!block) return {};
                arenas_.push_back(std::move(arena));
                reserved_ += capacity;
                releases_->fetch_add(1, std::memory_order_release);
                return block;
            }
        } catch (const MfqResourceExhausted&) {}
        growth_failed_ = true;
        return {};
    }

    std::shared_ptr<MoePinnedExpertArena::Block> repin(const void* data, std::size_t bytes) {
        auto block = reuse(bytes);
        if (block) std::memcpy(block->data(), data, bytes);
        return block;
    }

    std::size_t trim(std::size_t target) {
        if (!target || arenas_.empty()) return 0;
        auto registration = cuda::try_host_registration();
        if (!registration.owns_lock()) return 0;
        return trim_empty(target);
    }

    // Reserve the complete move in existing intervals before replacing
    // any cache entry. A backing with live readers remains unchanged.
    template<class Cache, class IdleBlock, class Replace>
    std::size_t compact(std::size_t target, Cache& cache, IdleBlock idle_block, Replace replace) {
        if (!target || arenas_.size() < 2) return 0;
        auto registration = cuda::try_host_registration();
        if (!registration.owns_lock()) return 0;
        auto released = trim_empty(target);
        if (released >= target || arenas_.size() < 2) return released;

        using Key = std::remove_cvref_t<decltype(cache.entries().begin()->first)>;
        using Block = MoePinnedExpertArena::Block;
        struct Image { Key key; const Block* block; };
        struct Victim {
            MoePinnedExpertArena* arena;
            std::size_t used;
            std::vector<Image> images;
        };
        std::unordered_map<const void*, Victim> by_allocation;
        const auto free = free_bytes();
        for (const auto& arena : arenas_)
            if (arena->bytes() <= free)
                by_allocation.emplace(arena->allocation_id(), Victim{arena.get(), arena->used_bytes(), {}});
        if (by_allocation.empty()) return released;
        for (const auto& [key, entry] : cache.entries())
            if (const auto* block = idle_block(entry.value))
                if (const auto found = by_allocation.find(block->allocation_id()); found != by_allocation.end())
                    found->second.images.push_back({key, block});

        std::vector<Victim> victims;
        for (const auto& arena : arenas_) {
            const auto found = by_allocation.find(arena->allocation_id());
            if (found == by_allocation.end()) continue;
            auto& victim = found->second;
            std::size_t accounted = 0;
            for (const auto& image : victim.images) accounted += image.block->bytes();
            if (victim.used == accounted && accounted)
                victims.push_back(std::move(victim));
        }
        std::stable_sort(victims.begin(), victims.end(), [](const auto& a, const auto& b) { return a.used < b.used; });

        for (auto& victim : victims) {
            if (victim.arena->used_bytes() != victim.used) continue;
            std::multimap<std::size_t, MoePinnedExpertArena*> targets;
            for (const auto& arena : arenas_)
                if (arena.get() != victim.arena)
                    if (const auto available = arena->largest_free_bytes()) targets.emplace(available, arena.get());
            std::sort(victim.images.begin(), victim.images.end(),
                [](const auto& a, const auto& b) { return a.block->bytes() > b.block->bytes(); });
            std::vector<std::shared_ptr<Block>> leases;
            leases.reserve(victim.images.size());
            for (const auto& image : victim.images) {
                const auto found = targets.lower_bound(image.block->bytes());
                if (found == targets.end()) break;
                auto* arena = found->second;
                targets.erase(found);
                auto lease = arena->allocate(image.block->bytes());
                if (!lease) break;
                if (const auto available = arena->largest_free_bytes()) targets.emplace(available, arena);
                leases.push_back(std::move(lease));
            }
            if (leases.size() != victim.images.size()) continue;
            for (std::size_t i = 0; i < leases.size(); ++i) {
                const auto& image = victim.images[i];
                std::memcpy(leases[i]->data(), image.block->data(), image.block->bytes());
                replace(cache.at(image.key), std::move(leases[i]));
            }
            released += trim_empty(target - released);
            if (released >= target) break;
        }
        return released;
    }

    std::size_t reserved_bytes() const noexcept { return reserved_; }
    std::size_t free_bytes() const {
        std::size_t bytes = 0;
        for (const auto& arena : arenas_) bytes += arena->bytes() - arena->used_bytes();
        return bytes;
    }

private:
    std::size_t growth_room(int device, std::size_t budget, std::size_t process_limit,
            std::size_t host_reserve) const {
        const auto configured = cuda::options::moe_ram_pin_bytes().value_or(0);
        if (configured > 0) budget = std::min(budget, static_cast<std::size_t>(configured));
        if (budget <= reserved_) return 0;
        const auto reserve = static_cast<std::size_t>(
            cuda::options::moe_ram_pin_reserve_bytes().value_or(host_reserve));
        const auto spare = cuda::routed_host_pinning_room(device, routed_host_headroom(process_limit), reserve);
        return std::min(budget - reserved_, spare);
    }

    std::shared_ptr<MoePinnedExpertArena::Block> reuse(std::size_t bytes) {
        if (!bytes) return {};
        const auto revision = releases_->load(std::memory_order_acquire);
        // An unsuccessful scan remains valid until a lease releases space.
        if (failed_at_ == revision && bytes >= smallest_miss_) return {};
        for (auto arena = arenas_.rbegin(); arena != arenas_.rend(); ++arena)
            if (auto block = (*arena)->allocate(bytes)) return block;
        if (failed_at_ != revision) smallest_miss_ = bytes;
        else smallest_miss_ = std::min(smallest_miss_, bytes);
        failed_at_ = revision;
        return {};
    }

    std::size_t trim_empty(std::size_t target) {
        std::size_t released = 0;
        for (auto it = arenas_.begin(); it != arenas_.end() && released < target;) {
            if ((*it)->used_bytes()) { ++it; continue; }
            released += (*it)->bytes();
            it = arenas_.erase(it);
        }
        reserved_ -= released;
        if (released) growth_failed_ = false;
        return released;
    }
    std::vector<std::unique_ptr<MoePinnedExpertArena>> arenas_;
    std::shared_ptr<std::atomic_size_t> releases_ = std::make_shared<std::atomic_size_t>(0);
    std::size_t failed_at_ = 0, smallest_miss_ = SIZE_MAX;
    std::size_t reserved_ = 0;
    bool growth_failed_ = false;
};

} // namespace tyloi::weights
