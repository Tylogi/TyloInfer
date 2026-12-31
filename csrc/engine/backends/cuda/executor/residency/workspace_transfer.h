#pragma once

#include "engine/weights/moe/lru.h"

#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/storage.h"

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <ranges>
#include <span>
#include <type_traits>
#include <unordered_map>
#include <utility>
#include <vector>
#include "engine/backends/cuda/executor/residency/workspace_scan.h"
namespace tyloi::weights {
template <class Key, class Value, class Hash, class Keys, class View, class Source, class Displace>
auto detach_routed_workspace(const std::vector<RoutedWorkspaceBacking<Key>>& backings, Lru<Key, Value, Hash>& cache,
                             Keys members, View view, Source source, Displace displace) {
    using Images = std::vector<RoutedWorkspaceImage<Key, Value>>;
    std::vector<std::shared_ptr<tensor::TensorStorage>> owners;
    Images images;
    std::unordered_set<Key, Hash> writable, saved;
    for (const auto& backing : backings) {
        owners.push_back(*backing.storage);
        writable.insert(backing.images.begin(), backing.images.end());
    }
    for (const auto& backing : backings)
        for (const auto& key : backing.images) {
            const auto group = images.size();

            for (const auto& entry : members(key)) {
                if (!entry || !cache.find(*entry) || !saved.insert(*entry).second)
                    continue;
                const auto& old = cache.entries().at(*entry);
                const bool borrowed = writable.contains(*entry);
                auto backup = source(*entry);
                images.push_back({*entry, old.value, view(old.value), old.bytes, group, borrowed, std::move(backup)});
            }
        }
    for (const auto& backing : backings)
        for (const auto& key : backing.images)
            displace(key);
    return std::pair{std::move(owners), std::move(images)};
}

template <class Key, class Value, class Hash, class Publish, class Transferred>
void return_routed_workspace(Lru<Key, Value, Hash>& cache, std::size_t budget,
                             std::vector<RoutedWorkspaceImage<Key, Value>> images,
                             std::optional<WorkspaceRegions> writes, Publish publish, Transferred transferred) {
    cache.limit(budget);
    std::vector<std::size_t> group_bytes(images.size());
    std::vector<bool> valid(images.size(), true);
    const auto visit_writes = [&](const auto& image, auto visit) {
        if (!image.writable)
            return false;
        const auto size = image.view.nbytes();
        if (!writes)
            return visit(std::size_t{0}, size);
        const auto first = reinterpret_cast<std::uintptr_t>(image.view.data_ptr());
        const auto last = first + size;
        auto it = std::upper_bound(writes->begin(), writes->end(), first, [](auto address, const auto& range) {
            return address < reinterpret_cast<std::uintptr_t>(range.first) + range.second;
        });
        for (; it != writes->end(); ++it) {
            const auto begin = reinterpret_cast<std::uintptr_t>(it->first);
            if (begin >= last)
                break;
            const auto from = std::max(first, begin);
            const auto to = std::min(last, begin + it->second);
            if (to > from && visit(from - first, to - from))
                return true;
        }
        return false;
    };
    for (const auto& image : images) {
        group_bytes[image.group] += image.bytes;
        if (cache.find(image.key))
            valid[image.group] = false;
        if (valid[image.group] && !image.source.owner && visit_writes(image, [](auto, auto) { return true; }))
            valid[image.group] = false;
    }
    auto available = cache.available();
    for (std::size_t group = group_bytes.size(); group-- > 0;) {
        if (group_bytes[group] > available)
            valid[group] = false;
        if (valid[group])
            available -= group_bytes[group];
    }
    std::vector<cuda::DmaCopy> mapped, pageable;
    std::vector<CUdeviceptr> aliases;
    std::size_t copied_bytes = 0;
    for (const auto& image : images) {
        if (!valid[image.group] || !image.source.owner)
            continue;
        visit_writes(image, [&](auto offset, auto bytes) {
            cuda::DmaCopy copy{image.view.template data_ptr<std::byte>() + offset, image.source.payload + offset,
                               bytes};
            if (image.source.mapped) {
                mapped.push_back(copy);
                aliases.push_back(reinterpret_cast<CUdeviceptr>(image.source.mapped + offset));
            } else
                pageable.push_back(copy);
            copied_bytes += bytes;
            return false;
        });
    }
    if (!mapped.empty() || !pageable.empty()) {
        const cuda::DeviceGuard device(images.front().view.get_device());
        const auto stream = cuda::current_stream(images.front().view.get_device()).stream();
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone)
            throw std::logic_error("routed workspace return requires an uncaptured stream");
        try {
            std::size_t index = 0;
            // Pageable sources must not force the independent pinned writes
            // off the batched copy engine.
            submit_routed_copies(mapped, stream, routed_dma_mode(),
                                 [&](const void*, std::size_t) { return aliases[index++]; });
            submit_routed_copies(pageable, stream, 0, [](const void*, std::size_t) { return CUdeviceptr{0}; });
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
        } catch (...) {
            // The old views may have been overwritten. Keep every image
            // unpublished unless the restore copies finished successfully.
            if (cudaStreamSynchronize(stream) != cudaSuccess)
                std::terminate();
            throw;
        }
    }
    transferred(copied_bytes);
    cache.reserve_entries(cache.entries().size() + images.size());
    for (std::size_t begin = 0; begin < images.size();) {
        auto end = begin + 1;
        while (end < images.size() && images[end].group == begin)
            ++end;
        if (valid[begin]) {
            auto inserted = begin;
            try {
                for (; inserted < end; ++inserted) {
                    auto& image = images[inserted];
                    cache.put(image.key, std::move(image.image), image.bytes);
                }
            } catch (...) {
                for (auto i = begin; i < inserted; ++i)
                    cache.erase(images[i].key);
                throw;
            }
            for (auto i = begin; i < end; ++i)
                publish(images[i].key);
        }
        begin = end;
    }
}

// Use the youngest image in each backing to order whole allocations. Evicting
// only a view cannot give that backing's physical bytes to compute.
template <class Key, class Value, class Hash, class Storage, class Retained, class Backed, class Evict,
          class Remaining = std::nullptr_t>
bool reclaim_routed_backing(Lru<Key, Value, Hash>& cache, tensor::Device device, std::size_t bytes,
                            long references_per_image, Storage storage, Retained retained, Backed backed, Evict evict,
                            bool protect_retained = false, Remaining remaining = nullptr) {
    if (!bytes)
        return false;
    struct Backing {
        std::size_t bytes;
        std::size_t recency;
        const std::shared_ptr<tensor::TensorStorage>* owner;
        bool retained, recoverable;
        std::vector<Key> keys;
        std::size_t physical_bytes = 0;
        const tensor::TensorStorage* identity = nullptr;
    };
    std::unordered_map<const tensor::TensorStorage*, std::size_t> indexes;
    std::vector<Backing> backings;
    std::size_t recency = 0;
    for (auto it = cache.keys().rbegin(); it != cache.keys().rend(); ++it) {
        const auto& owner = storage(cache.entries().at(*it).value);
        if (!owner || owner->device != device)
            continue;
        const auto [index, inserted] = indexes.try_emplace(owner.get(), backings.size());
        if (inserted)
            backings.push_back({owner->bytes, 0, &owner, false, true, {}});
        auto& backing = backings[index->second];
        backing.recency = recency++;
        backing.retained |= retained(*it);
        backing.recoverable = backing.recoverable && backed(*it);
        backing.keys.push_back(*it);
    }
    const auto context = cuda::default_context(device.index);
    std::erase_if(backings, [&](const auto& backing) {
        return backing.owner->use_count() != static_cast<long>(backing.keys.size()) * references_per_image;
    });
    for (auto& backing : backings) {
        backing.identity = backing.owner->get();
        if (backing.recoverable &&
            backing.owner->use_count() == static_cast<long>(backing.keys.size()) * references_per_image)
            backing.physical_bytes = context->routed_segment_bytes((*backing.owner)->base);
    }
    const auto older = [](const Backing& left, const Backing& right) {
        if (left.recoverable != right.recoverable)
            return left.recoverable;
        // Releasing a complete mapping returns device memory even if the
        // routed async pool has fragmented pages that cannot be trimmed.
        if (bool(left.physical_bytes) != bool(right.physical_bytes))
            return left.physical_bytes > 0;
        if (left.retained != right.retained)
            return !left.retained;
        return left.recency < right.recency;
    };
    std::stable_sort(backings.begin(), backings.end(), older);
    bool reclaimed = false;
    bool pending = false;
    for (const auto& backing : backings) {
        if (protect_retained && backing.retained)
            continue;
        // A preceding whole-expert eviction may have removed some of this
        // allocation's views. Recheck surviving owners without rebuilding
        // the candidate table, and never count an external lease as free.
        std::size_t live = 0;
        const std::shared_ptr<tensor::TensorStorage>* owner = nullptr;
        for (const auto& key : backing.keys) {
            const auto entry = cache.entries().find(key);
            if (entry == cache.entries().end())
                continue;
            const auto& current = storage(entry->second.value);
            if (current.get() != backing.identity)
                continue;
            owner = &current;
            ++live;
        }
        if (!owner || owner->use_count() != static_cast<long>(live) * references_per_image)
            continue;
        for (const auto& key : backing.keys)
            if (cache.find(key))
                evict(key);
        reclaimed = pending = true;
        bytes -= std::min(bytes, backing.physical_bytes ? backing.physical_bytes : backing.bytes);
        if (!bytes) {
            if constexpr (std::is_same_v<Remaining, std::nullptr_t>)
                break;
            else {
                // Fence a whole batch rather than every allocation. Physical
                // release can lag removal; continue this same bounded plan
                // using the caller's measured deficit, without rescanning.
                bytes = remaining();
                pending = false;
                if (!bytes)
                    break;
            }
        }
    }
    if constexpr (!std::is_same_v<Remaining, std::nullptr_t>) {
        if (pending)
            (void)remaining();
    }
    return reclaimed;
}

} // namespace tyloi::weights
