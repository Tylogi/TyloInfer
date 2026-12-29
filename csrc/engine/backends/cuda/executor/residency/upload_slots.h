#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::weights {

// Each planned image uses a full aligned interval in the existing upload arena.
class RoutedUploadSlots {
  public:
    struct Request {
        std::uint64_t key;
        std::size_t bytes;
    };
    struct Slot {
        std::uint64_t key;
        std::size_t offset, bytes;
        bool available;
    };

    void clear() noexcept {
        slots_.clear();
        planned_ = false;
    }
    void advance() noexcept {
        if (!planned_)
            slots_.clear();
        planned_ = false;
    }

    void plan(std::vector<Request> requests, std::size_t begin, std::size_t bytes, std::size_t alignment) {
        const auto end = begin + bytes;
        if (!alignment || end < begin)
            throw std::logic_error("invalid routed upload arena");
        std::ranges::sort(requests, {}, &Request::key);
        std::vector<Slot> next;
        std::vector<std::pair<std::size_t, std::size_t>> occupied;
        next.reserve(requests.size());
        occupied.reserve(requests.size());
        for (const auto& request : requests) {
            const auto* old = find(request.key);
            const bool reuse = old && old->available && old->bytes == request.bytes && old->offset >= begin &&
                               old->offset <= end && old->bytes <= end - old->offset &&
                               (old->offset - begin) % alignment == 0;
            next.push_back({request.key, reuse ? old->offset : 0, request.bytes, reuse});
            if (reuse)
                occupied.emplace_back(old->offset, old->offset + old->bytes);
        }
        std::ranges::sort(occupied);
        const auto align = [&](std::size_t offset) {
            const auto residue = (offset - begin) % alignment;
            return residue ? std::min(end - offset, alignment - residue) + offset : offset;
        };
        const auto allocate = [&] {
            for (auto& image : next) {
                if (image.available)
                    continue;
                auto cursor = begin;
                auto position = occupied.begin();
                for (; position != occupied.end(); ++position) {
                    if (cursor <= position->first && image.bytes <= position->first - cursor)
                        break;
                    cursor = std::max(cursor, align(position->second));
                }
                if (image.bytes > end - cursor)
                    return false;
                occupied.insert(position, {cursor, cursor + image.bytes});
                image.offset = cursor;
            }
            return true;
        };
        if (!allocate()) {
            // All copies are still pending. A packed plan can overwrite the
            // old contents if retaining them would fragment this arena.
            occupied.clear();
            for (auto& image : next)
                image.available = false;
            if (!allocate())
                throw std::logic_error("routed expert images exceed the upload arena");
        }
        slots_ = std::move(next);
        planned_ = true;
    }

    Slot* find(std::uint64_t key) noexcept {
        const auto it = std::ranges::lower_bound(slots_, key, {}, &Slot::key);
        return it != slots_.end() && it->key == key ? &*it : nullptr;
    }

  private:
    std::vector<Slot> slots_;
    bool planned_ = false;
};

} // namespace tyloi::weights
