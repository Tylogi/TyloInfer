#pragma once

#include "engine/backends/cuda/executor/residency/host.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/error.h"
#include "engine/weights/moe/metrics.h"
#include "engine/weights/moe/profile.h"

#include <algorithm>
#include <array>
#include <charconv>
#include <climits>
#include <map>
#include <optional>
#include <tuple>
#include <vector>

namespace tyloi::weights {

struct RoutedStartupSource {
    struct Image {
        std::size_t host_bytes, device_bytes;
        bool in_host, in_device;
    };
    std::uint64_t id;
    std::string_view name;
    std::vector<Image> images;
    int layer = -1;
};

enum class RoutedStartupTier { device, host };

inline int routed_startup_layer(std::string_view name, int explicit_layer = -1) {
    if (explicit_layer >= 0)
        return explicit_layer;
    constexpr std::string_view prefix = "model.block.";
    if (!name.starts_with(prefix))
        return -1;
    name.remove_prefix(prefix.size());
    const auto separator = name.find('.');
    if (separator == std::string_view::npos)
        return -1;
    int layer = -1;
    const auto [end, error] = std::from_chars(name.data(), name.data() + separator, layer);
    return error == std::errc{} && end == name.data() + separator && layer >= 0 ? layer : -1;
}

// Apply the available bytes to complete experts in both tiers. Absent a
// checkpoint prior, walk the layers before advancing to the next expert ID.
class RoutedStartup {
  public:
    RoutedStartup(std::span<const RoutedStartupSource> sources, const ExpertStartupProfile& profile,
                  const std::unordered_map<int, int>* registered_layers = nullptr)
        : sources_(sources) {
        std::map<std::string_view, std::array<std::optional<std::size_t>, 4>> roles;
        std::vector<bool> assigned(sources.size());
        constexpr std::array<std::string_view, 4> suffixes{".gate.weight", ".up.weight", ".down.weight",
                                                           ".gate_up.weight"};
        for (std::size_t i = 0; i < sources.size(); ++i) {
            for (std::size_t role = 0; role < suffixes.size(); ++role) {
                const auto name = sources[i].name;
                if (name.ends_with(suffixes[role])) {
                    roles[name.substr(0, name.size() - suffixes[role].size())][role] = i;
                    break;
                }
            }
        }
        for (const auto& [name, indices] : roles) {
            if (!indices[2] || (!indices[1] && !indices[3]))
                continue;
            Group group;
            if (indices[1]) {
                if (indices[0])
                    group.sources.push_back(*indices[0]);
                group.sources.push_back(*indices[1]);
            } else {
                group.sources.push_back(*indices[3]);
            }
            group.sources.push_back(*indices[2]);
            const auto count = sources[*indices[2]].images.size();
            if (!std::ranges::all_of(group.sources, [&](const auto i) { return sources[i].images.size() == count; }))
                continue;
            group.experts = count;
            group.profile_layer = profile_layer(name, count, profile);
            for (const auto i : group.sources)
                assigned[i] = true;
            groups_.push_back(std::move(group));
        }
        // Some architectures load ungated or individually named projections.
        for (std::size_t i = 0; i < sources.size(); ++i)
            if (!assigned[i])
                groups_.push_back({{i}, sources[i].images.size(), std::nullopt, {}});

        if (profile.explicit_profile) {
            apply_profile(*profile.explicit_profile, registered_layers);
            return;
        }

        std::vector<std::size_t> ranks(profile.ranks.size(), profile.ranks.size());
        for (std::size_t i = 0; i < profile.ranks.size(); ++i)
            if (profile.ranks[i] < ranks.size())
                ranks[profile.ranks[i]] = i;
        prior_heat_.resize(ranks.size());
        for (std::size_t i = 0; i < ranks.size(); ++i)
            if (ranks[i] < ranks.size())
                prior_heat_[i] =
                    weights::expert_replacement_margin + float(ranks.size() - ranks[i]) / float(ranks.size());
        for (std::size_t group = 0; group < groups_.size(); ++group) {
            auto& layout = groups_[group];
            if (layout.profile_layer) {
                const auto begin = prior_heat_.begin() + *layout.profile_layer * layout.experts;
                layout.heat.assign(begin, begin + layout.experts);
            }
            for (std::size_t expert = 0; expert < layout.experts; ++expert) {
                const auto priority =
                    layout.profile_layer ? ranks[*layout.profile_layer * layout.experts + expert] : ranks.size();
                order_.push_back({group, expert, priority});
            }
        }
        std::sort(order_.begin(), order_.end(), [](const auto& a, const auto& b) {
            return std::tie(a.priority, a.expert, a.group) < std::tie(b.priority, b.expert, b.group);
        });
    }

    template <class DeviceRoom, class HostRoom, class PinnedRoom, class Warm, class Reclaim>
    void warm(tensor::Device device, std::size_t device_room, DeviceRoom physical_room, HostRoom host_room,
              PinnedRoom pinned_room, const Warm& materialize, std::size_t workspace, Reclaim reclaim_mirrors) {
        run(device, RoutedStartupTier::device, std::min(device_room, physical_room()), physical_room, materialize);
        auto initial = host_room();
        // Make room for distinct RAM sources before growing pinned arenas.
        // Only redundant backing may be sacrificed for the optional margin.
        if (initial.room_with_margin && initial.reclaimable_backing.value_or(0) > workspace) {
            std::size_t demand = 0;
            for (const auto& source : sources_)
                for (const auto& image : source.images)
                    if (!image.in_device && !image.in_host)
                        demand += image.host_bytes;
            if (demand > *initial.room_with_margin) {
                reclaim_mirrors(std::min(demand - *initial.room_with_margin, *initial.reclaimable_backing - workspace));
                initial = host_room();
            }
        }
        auto available_host = initial.available;
        const auto pinned = available_host ? pinned_room() : 0;
        // Batch file reads by bank within each pass. Reserve the scarce pinned
        // space in priority order before loading the rest into pageable RAM.
        if (pinned && pinned < available_host) {
            run(device, RoutedStartupTier::host, pinned, physical_room, materialize);
            available_host = host_room().available;
        }
        run(device, RoutedStartupTier::host, available_host, physical_room, materialize);
        // Recheck placement after the pageable pass. Reclaim only the mirrors
        // needed to finish whole experts while preserving prefill's backing.
        const auto current_host = host_room();
        available_host = current_host.available;
        std::size_t missing = 0, mirrors = 0;
        for (const auto& source : sources_)
            for (const auto& image : source.images) {
                if (image.in_device && image.in_host)
                    mirrors += image.host_bytes;
                if (!image.in_device && !image.in_host)
                    missing += image.host_bytes;
            }
        if (!missing)
            return;
        // A late registration plans only its new sources. The cache can
        // reclaim mirrors and idle arena intervals belonging to older banks.
        const auto reclaimable = current_host.reclaimable_backing.value_or(mirrors);
        const auto surplus = reclaimable - std::min(reclaimable, workspace);
        const auto usable_surplus = surplus - std::min(surplus, current_host.reserve_shortfall);
        const auto distributable =
            available_host + std::min(missing - std::min(missing, available_host), usable_surplus);
        auto remaining = distributable;
        for (const auto& item : order_)
            if (const auto after = fit(item, RoutedStartupTier::host, remaining))
                remaining = *after;
        const auto planned = distributable - remaining;
        if (planned > available_host) {
            reclaim_mirrors(planned - available_host + current_host.reserve_shortfall);
            available_host = host_room().available;
        }
        run(device, RoutedStartupTier::host, available_host, physical_room, materialize);
    }

    template <class Register> void register_routes(Register register_group) const {
        for (const auto& group : groups_) {
            if (group.sources.size() < 2)
                continue;
            std::array<std::uint64_t, 3> sources{};
            for (std::size_t role = 0; role < group.sources.size(); ++role)
                sources[role] = sources_[group.sources[role]].id;
            register_group(std::span{sources}.first(group.sources.size()), std::span<const float>{group.heat});
        }
    }

  private:
    struct Group {
        std::vector<std::size_t> sources;
        std::size_t experts;
        std::optional<std::size_t> profile_layer;
        std::vector<float> heat;
    };
    struct Expert {
        std::size_t group, expert, priority;
    };

    void apply_profile(const weights::MoeCacheProfile& profile, const std::unordered_map<int, int>* registered_layers) {
        std::unordered_map<int, int> counts;
        std::vector<int> layers(groups_.size(), -1);
        for (std::size_t index = 0; index < groups_.size(); ++index) {
            const auto& group = groups_[index];
            for (const auto source : group.sources) {
                const auto layer = routed_startup_layer(sources_[source].name, sources_[source].layer);
                if (layer < 0)
                    continue;
                if (layers[index] >= 0 && layers[index] != layer)
                    throw std::invalid_argument("expert projection group spans different profile layers");
                layers[index] = layer;
            }
            if (layers[index] < 0)
                continue;
            if (group.experts > INT_MAX)
                throw std::invalid_argument("expert profile layer is too large");
            const auto [entry, inserted] = counts.emplace(layers[index], int(group.experts));
            if (!inserted && entry->second != int(group.experts))
                throw std::invalid_argument("expert profile layer has inconsistent expert counts");
        }
        validate_moe_cache_profile(profile, registered_layers ? *registered_layers : counts);
        const auto ranked = order_moe_profile_candidates(profile, false);
        std::map<std::pair<int, int>, std::size_t> ranks;
        for (std::size_t rank = 0; rank < ranked.size(); ++rank)
            ranks.emplace(std::pair{ranked[rank].layer, ranked[rank].expert}, rank);
        for (std::size_t index = 0; index < groups_.size(); ++index) {
            auto& group = groups_[index];
            group.heat.resize(group.experts);
            for (std::size_t expert = 0; expert < group.experts; ++expert) {
                const auto found = ranks.find({layers[index], int(expert)});
                const auto rank = found == ranks.end() ? ranks.size() : found->second;
                if (rank < ranks.size())
                    group.heat[expert] =
                        weights::expert_replacement_margin + float(ranks.size() - rank) / float(ranks.size());
                order_.push_back({index, expert, rank});
            }
        }
        std::sort(order_.begin(), order_.end(), [](const auto& a, const auto& b) {
            return std::tie(a.priority, a.expert, a.group) < std::tie(b.priority, b.expert, b.group);
        });
    }

    std::optional<std::size_t> fit(const Expert& item, RoutedStartupTier tier, std::size_t room) const {
        for (const auto i : groups_[item.group].sources) {
            const auto bytes = needed(sources_[i].images[item.expert], tier);
            if (bytes > room)
                return std::nullopt;
            room -= bytes;
        }
        return room;
    }

    template <class DeviceRoom, class Warm>
    void run(tensor::Device device, RoutedStartupTier tier, std::size_t room, const DeviceRoom& physical_room,
             const Warm& materialize) {
        if (!room)
            return;
        struct Batch {
            std::vector<std::int64_t> experts;
            std::vector<tensor::DenseTensor> targets;
        };
        std::vector<Batch> batches(sources_.size());
        const cuda::RoutedWeightAllocationScope resident;
        RoutedAllocationBatch backing;
        for (const auto& item : order_) {
            const auto& group = groups_[item.group];
            const auto remaining = fit(item, tier, room);
            if (!remaining)
                continue;
            tensor::DenseTensor slot;
            const auto bytes = room - *remaining;
            if (!bytes)
                continue;
            if (tier == RoutedStartupTier::device) {
                // Reserve every missing role at once. Source reads remain
                // batched by bank, but a slot never spans two allocations.
                const auto limit = bytes <= backing.remaining() ? backing.remaining() : std::min(room, physical_room());
                if (bytes > limit)
                    continue;
                try {
                    slot = backing.allocate(device, bytes,
                                            std::min(limit, RoutedAllocationBatch::segment_bytes) &
                                                ~(RoutedAllocationBatch::alignment - 1));
                } catch (const engine::ResourceExhausted&) {
                    break;
                }
            }
            room = *remaining;
            std::size_t offset = 0;
            for (const auto i : group.sources) {
                const auto length = needed(sources_[i].images[item.expert], tier);
                if (!length)
                    continue;
                auto& batch = batches[i];
                batch.experts.push_back(static_cast<std::int64_t>(item.expert));
                if (slot.defined())
                    batch.targets.push_back(
                        slot.narrow(0, static_cast<std::int64_t>(offset), static_cast<std::int64_t>(length)));
                offset += length;
            }
        }
        for (std::size_t i = 0; i < batches.size(); ++i)
            if (!batches[i].experts.empty())
                materialize(tier, sources_[i].id, std::span<const std::int64_t>{batches[i].experts},
                            std::span<const tensor::DenseTensor>{batches[i].targets});
    }

    static std::optional<std::size_t> profile_layer(std::string_view name, std::size_t count,
                                                    const ExpertStartupProfile& profile) {
        constexpr std::string_view prefix = "model.block.";
        constexpr std::string_view suffix = ".mlp.experts";
        if (profile.experts_per_layer <= 0 || std::size_t(profile.experts_per_layer) != count ||
            !name.starts_with(prefix) || !name.ends_with(suffix) || name.size() <= prefix.size() + suffix.size())
            return {};
        const auto digits = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
        std::size_t layer = 0;
        const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), layer);
        if (error != std::errc{} || end != digits.data() + digits.size() || layer >= profile.ranks.size() / count)
            return {};
        return layer;
    }

    static std::size_t needed(const RoutedStartupSource::Image& image, RoutedStartupTier tier) {
        if (image.in_device)
            return 0;
        if (tier == RoutedStartupTier::device)
            return image.device_bytes;
        return image.in_host ? 0 : image.host_bytes;
    }

    std::span<const RoutedStartupSource> sources_;
    std::vector<Group> groups_;
    std::vector<Expert> order_;
    std::vector<float> prior_heat_;
};

} // namespace tyloi::weights
