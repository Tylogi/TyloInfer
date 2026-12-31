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
namespace tyloi::weights {
template <class Key> struct RoutedWorkspaceBacking {
    const std::shared_ptr<tensor::TensorStorage>* storage = nullptr;
    std::vector<Key> images;
    std::size_t bytes = 0;
    bool retained = false;
};

// All byte counts refer to unique physical backings, not logical images.

// Only the cache's own references may point into a writable loan. A retained
// graph view, pending upload, or external image lease disqualifies its backing.
template <class Key, class Value, class Hash, class Storage, class Ready, class Retained, class Backed>
std::vector<RoutedWorkspaceBacking<Key>>
find_routed_workspace(const Lru<Key, Value, Hash>& cache, tensor::Device device, std::size_t minimum,
                      long references_per_image, Storage storage, Ready ready, Retained retained, Backed backed,
                      std::size_t* capacity = nullptr, RoutedWorkspaceProbe* probe = nullptr,
                      bool allow_backup = false) {
    struct Candidate {
        RoutedWorkspaceBacking<Key> backing;
        bool ready = true, recoverable = true, joinable = false;
        std::size_t count = 0, last_use = 0;
    };
    std::unordered_map<const tensor::TensorStorage*, std::size_t> indexes;
    std::vector<Candidate> candidates;
    std::size_t order = 0;
    for (auto it = cache.keys().rbegin(); it != cache.keys().rend(); ++it) {
        const auto& image = cache.entries().at(*it).value;
        const auto& owner = storage(image);
        if (!owner || owner->device != device || reinterpret_cast<std::uintptr_t>(owner->base) % 256)
            continue;
        const auto bytes = owner->bytes & ~std::size_t(255);
        if (!bytes)
            continue;
        const auto [index, inserted] = indexes.try_emplace(owner.get(), candidates.size());
        if (inserted)
            candidates.push_back({{&owner, {}, bytes}});
        auto& candidate = candidates[index->second];
        ++candidate.count;
        candidate.ready = candidate.ready && ready(image);
        if (!capacity) {
            candidate.backing.images.push_back(*it);
            candidate.backing.retained |= retained(*it);
            candidate.last_use = order++;
        }
    }
    std::erase_if(candidates, [&](const auto& candidate) {
        if (!probe)
            return !candidate.ready ||
                   candidate.backing.storage->use_count() != static_cast<long>(candidate.count) * references_per_image;
        const bool pending = !candidate.ready;
        const bool aliased =
            candidate.backing.storage->use_count() != static_cast<long>(candidate.count) * references_per_image;
        const auto bytes = candidate.backing.bytes;
        ++probe->backings;
        probe->total_bytes += bytes;
        if (pending) {
            probe->pending_bytes += bytes;
            ++probe->pending_backings;
        }
        if (aliased) {
            probe->aliased_bytes += bytes;
            ++probe->aliased_backings;
        }
        if (pending && aliased)
            probe->pending_aliased_bytes += bytes;
        if (!pending && !aliased)
            probe->eligible_bytes += bytes;
        return pending || aliased;
    });
    if (capacity) {
        *capacity = 0;
        for (const auto& candidate : candidates)
            *capacity += candidate.backing.bytes;
        return {};
    }
    if (minimum) {
        const auto context = cuda::default_context(device.index);
        std::unordered_map<std::size_t, std::size_t> joined_sizes;
        for (auto& candidate : candidates) {
            candidate.recoverable = std::ranges::all_of(candidate.backing.images, backed);
            if ((candidate.recoverable || allow_backup) &&
                context->routed_segment_bytes((*candidate.backing.storage)->base) == candidate.backing.bytes) {
                candidate.joinable = true;
                joined_sizes[candidate.backing.bytes] += candidate.backing.bytes;
            }
        }
        std::size_t preferred = 0, largest = 0;
        for (const auto& [size, total] : joined_sizes)
            if (total > largest || (total == largest && size > preferred)) {
                preferred = size;
                largest = total;
            }
        // Only trade a backup copy for mappings that can cover the loan.
        const bool join = allow_backup && minimum > preferred && largest >= minimum;
        std::sort(candidates.begin(), candidates.end(), [preferred, join](const auto& a, const auto& b) {
            const bool a_contiguous = a.joinable && a.backing.bytes == preferred;
            const bool b_contiguous = b.joinable && b.backing.bytes == preferred;
            if (join && a_contiguous != b_contiguous)
                return a_contiguous;
            if (a.recoverable != b.recoverable)
                return a.recoverable;
            if (a_contiguous != b_contiguous)
                return a_contiguous;
            if (a.backing.retained != b.backing.retained)
                return !a.backing.retained;
            return a.last_use < b.last_use;
        });
    }
    std::vector<RoutedWorkspaceBacking<Key>> result;
    std::size_t bytes = 0;
    for (auto& candidate : candidates) {
        bytes += candidate.backing.bytes;
        result.push_back(std::move(candidate.backing));
        if (minimum && bytes >= minimum)
            break;
    }
    if (bytes < minimum)
        result.clear();
    return result;
}

template <class Key, class Value> struct RoutedWorkspaceImage {
    Key key;
    Value image;
    tensor::DenseTensor view;
    std::size_t bytes;
    std::size_t group;
    bool writable;
    RoutedWorkspaceSource source;
};

template <class Value> struct RoutedWorkspaceReplacement {
    Value image;
    tensor::DenseTensor view;
    RoutedWorkspaceSource source;
};

template <class Bundles, class Include>
std::vector<RoutedWorkspaceLayerHeat> routed_workspace_layer_heat(const PrefillRouteJournal& prompt,
                                                                  const weights::RouteHistory& history,
                                                                  const Bundles& bundles, bool warm, Include include) {
    std::vector<RoutedWorkspaceLayerHeat> layers;
    layers.reserve(bundles.size());
    for (std::size_t index = 0; index < bundles.size(); ++index) {
        const auto& bundle = bundles[index];
        if (!include(bundle))
            continue;
        auto heat = prompt.refill_heat(index);
        if (heat.scores.size() != bundle.count || heat.margin <= 0.f)
            continue;
        if (warm) {
            for (std::size_t expert = 0; expert < bundle.count; ++expert)
                heat.scores[expert] += history.total_heat(index, static_cast<int>(expert));
        }
        layers.push_back(
            {{bundle.sources[0], bundle.sources[1], bundle.sources[2]}, std::move(heat.scores), heat.margin});
    }
    return layers;
}

// A replacement may reuse a slot only if every projection would have been
// completely rewritten anyway. Its source and destination geometry must match.
template <class Key, class Value, class Hash, class ImageId, class MakeKey, class Replace>
std::vector<std::pair<Key, Key>>
refine_routed_workspace(const Lru<Key, Value, Hash>& cache, std::vector<RoutedWorkspaceImage<Key, Value>>& images,
                        WorkspaceRegions writes, std::span<const RoutedWorkspaceLayerHeat> layers, ImageId image_id,
                        MakeKey make_key, Replace replace) {
    if (writes.empty() || layers.empty())
        return {};
    struct Slot {
        std::size_t begin, end;
        std::uint32_t expert;
    };
    std::unordered_map<std::uint64_t, std::size_t> layer_by_source;
    std::vector<std::vector<Slot>> slots(layers.size());
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        if (layers[layer].scores.empty() || layers[layer].margin <= 0.f)
            continue;
        for (const auto source : layers[layer].sources)
            if (source)
                layer_by_source.try_emplace(source, layer);
    }
    std::unordered_set<std::uint64_t> returning;
    returning.reserve(images.size());
    for (const auto& image : images)
        returning.insert(image_id(image.key));
    const auto overwritten = [&](const auto& image) {
        if (!image.writable || !image.source.owner || cache.entries().contains(image.key))
            return false;
        const auto first = reinterpret_cast<std::uintptr_t>(image.view.data_ptr());
        const auto it = std::upper_bound(writes.begin(), writes.end(), first, [](auto address, const auto& range) {
            return address < reinterpret_cast<std::uintptr_t>(range.first) + range.second;
        });
        if (it == writes.end())
            return false;
        const auto begin = reinterpret_cast<std::uintptr_t>(it->first);
        return first >= begin && image.view.nbytes() <= it->second - (first - begin);
    };
    for (std::size_t begin = 0; begin < images.size();) {
        auto end = begin + 1;
        while (end < images.size() && images[end].group == begin)
            ++end;
        const auto id = image_id(images[begin].key);
        const auto layer = layer_by_source.find(id >> 32);
        if (layer != layer_by_source.end()) {
            const auto& heat = layers[layer->second];
            const auto expert = std::uint32_t(id);
            const auto group = std::span{images}.subspan(begin, end - begin);
            std::size_t roles = 0;
            bool complete = expert < heat.scores.size();
            for (auto it = heat.sources.begin(); it != heat.sources.end(); ++it) {
                if (!*it || std::find(heat.sources.begin(), it, *it) != it)
                    continue;
                ++roles;
                const auto key = (*it << 32) | expert;
                complete &= std::ranges::any_of(
                    group, [&](const auto& image) { return image_id(image.key) == key && overwritten(image); });
            }
            if (complete && roles == group.size())
                slots[layer->second].push_back({begin, end, expert});
        }
        begin = end;
    }

    struct Change {
        std::size_t index;
        Key incoming;
        RoutedWorkspaceReplacement<Value> replacement;
    };
    std::vector<Change> changes;
    changes.reserve(images.size());
    std::vector<std::uint32_t> candidates;
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        auto& victims = slots[layer];
        if (victims.empty())
            continue;
        const auto& heat = layers[layer];
        candidates.clear();
        for (std::uint32_t expert = 0; expert < heat.scores.size(); ++expert) {
            if (heat.scores[expert] <= 0.f)
                continue;
            if (std::ranges::none_of(heat.sources, [&](auto source) {
                    const auto key = (source << 32) | expert;
                    return source && (returning.contains(key) || cache.entries().contains(make_key(key)));
                }))
                candidates.push_back(expert);
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [&](auto a, auto b) { return heat.scores[a] > heat.scores[b]; });
        std::stable_sort(victims.begin(), victims.end(),
                         [&](const auto& a, const auto& b) { return heat.scores[a.expert] < heat.scores[b.expert]; });
        for (const auto& victim : victims) {
            const auto group = std::span{images}.subspan(victim.begin, victim.end - victim.begin);
            for (auto incoming = candidates.begin(); incoming != candidates.end(); ++incoming) {
                if (heat.scores[*incoming] <= heat.scores[victim.expert] + heat.margin)
                    break;
                std::array<std::optional<RoutedWorkspaceReplacement<Value>>, 3> prepared;
                const auto next_key = [&](std::size_t role) {
                    return make_key((image_id(group[role].key) & 0xffffffff00000000ull) | *incoming);
                };
                bool fits = true;
                for (std::size_t role = 0; role < group.size(); ++role) {
                    const auto& old = group[role];
                    auto& replacement = prepared[role];
                    replacement = replace(next_key(role), old);
                    if (!replacement || !replacement->source.owner || !replacement->source.payload ||
                        !replacement->view.defined() || !replacement->view.nbytes() ||
                        replacement->view.nbytes() > old.view.nbytes() ||
                        replacement->view.storage() != old.view.storage() ||
                        replacement->view.byte_offset() != old.view.byte_offset() ||
                        (old.source.mapped && !replacement->source.mapped)) {
                        fits = false;
                        break;
                    }
                }
                if (!fits)
                    continue;
                for (std::size_t role = 0; role < group.size(); ++role) {
                    changes.push_back({victim.begin + role, next_key(role), std::move(*prepared[role])});
                }
                candidates.erase(incoming);
                break;
            }
        }
    }
    std::vector<std::pair<Key, Key>> replacements;
    replacements.reserve(changes.size());
    for (auto& change : changes) {
        auto& image = images[change.index];
        replacements.emplace_back(image.key, change.incoming);
        image.key = change.incoming;
        image.image = std::move(change.replacement.image);
        image.view = std::move(change.replacement.view);
        image.source = std::move(change.replacement.source);
    }
    return replacements;
}

} // namespace tyloi::weights
