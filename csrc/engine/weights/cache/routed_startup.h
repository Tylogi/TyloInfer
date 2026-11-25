#pragma once

#include "components/error.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/moe/residency/startup_profile.h"
#include "engine/weights/moe/residency/heat.h"

#include <algorithm>
#include <array>
#include <charconv>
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
};

enum class RoutedStartupTier { device, host };

// Apply the available bytes to complete experts in both tiers. Absent a
// checkpoint prior, walk the layers before advancing to the next expert ID.
class RoutedStartup {
public:
    RoutedStartup(std::span<const RoutedStartupSource> sources, const ExpertStartupProfile& profile)
        : sources_(sources) {
        std::map<std::string_view, std::array<std::optional<std::size_t>, 4>> roles;
        std::vector<bool> assigned(sources.size());
        constexpr std::array<std::string_view, 4> suffixes{
            ".gate.weight", ".up.weight", ".down.weight", ".gate_up.weight"};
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
            if (!indices[2] || (!indices[1] && !indices[3])) continue;
            Group group;
            if (indices[1]) {
                if (indices[0]) group.sources.push_back(*indices[0]);
                group.sources.push_back(*indices[1]);
            } else {
                group.sources.push_back(*indices[3]);
            }
            group.sources.push_back(*indices[2]);
            const auto count = sources[*indices[2]].images.size();
            if (!std::ranges::all_of(group.sources, [&](const auto i) {
                    return sources[i].images.size() == count;
                })) continue;
            group.experts = count;
            group.profile_layer = profile_layer(name, count, profile);
            for (const auto i : group.sources) assigned[i] = true;
            groups_.push_back(std::move(group));
        }
        // Some architectures load ungated or individually named projections.
        for (std::size_t i = 0; i < sources.size(); ++i)
            if (!assigned[i]) groups_.push_back({{i}, sources[i].images.size(), std::nullopt});

        std::vector<std::size_t> ranks(profile.ranks.size(), profile.ranks.size());
        for (std::size_t i = 0; i < profile.ranks.size(); ++i)
            if (profile.ranks[i] < ranks.size()) ranks[profile.ranks[i]] = i;
        prior_heat_.resize(ranks.size());
        for (std::size_t i = 0; i < ranks.size(); ++i)
            if (ranks[i] < ranks.size())
                prior_heat_[i] = engine::expert_replacement_margin + float(ranks.size() - ranks[i]) / float(ranks.size());
        for (std::size_t group = 0; group < groups_.size(); ++group) {
            const auto& layout = groups_[group];
            for (std::size_t expert = 0; expert < layout.experts; ++expert) {
                const auto priority = layout.profile_layer ?
                    ranks[*layout.profile_layer * layout.experts + expert] : ranks.size();
                order_.push_back({group, expert, priority});
            }
        }
        std::sort(order_.begin(), order_.end(), [](const auto& a, const auto& b) {
            return std::tie(a.priority, a.expert, a.group) < std::tie(b.priority, b.expert, b.group);
        });
    }

    template<class DeviceRoom, class HostRoom, class Warm>
    void warm(Device device, std::size_t device_room, DeviceRoom physical_room,
            HostRoom host_room, const Warm& materialize) {
        run(device, RoutedStartupTier::device, std::min(device_room, physical_room()), physical_room, materialize);
        run(device, RoutedStartupTier::host, host_room(), physical_room, materialize);
    }

    template<class Register>
    void register_routes(Register register_group) const {
        for (const auto& group : groups_) {
            if (group.sources.size() < 2) continue;
            std::array<std::uint64_t, 3> sources{};
            for (std::size_t role = 0; role < group.sources.size(); ++role)
                sources[role] = sources_[group.sources[role]].id;
            const auto heat = group.profile_layer
                ? std::span<const float>(prior_heat_).subspan(*group.profile_layer * group.experts, group.experts)
                : std::span<const float>();
            register_group(std::span{sources}.first(group.sources.size()), heat);
        }
    }

private:
    template<class DeviceRoom, class Warm>
    void run(Device device, RoutedStartupTier tier, std::size_t room,
            const DeviceRoom& physical_room, const Warm& materialize) {
        if (!room) return;
        struct Batch {
            std::vector<std::int64_t> experts;
            std::vector<DenseTensor> targets;
        };
        std::vector<Batch> batches(sources_.size());
        const cuda::RoutedWeightAllocationScope resident;
        RoutedAllocationBatch backing;
        constexpr std::size_t segment_bytes = std::size_t(64) << 20;
        for (const auto& item : order_) {
            const auto& group = groups_[item.group];
            std::size_t remaining = room;
            bool fits = true;
            for (const auto i : group.sources) {
                const auto bytes = needed(sources_[i].images[item.expert], tier);
                if (bytes > remaining) { fits = false; break; }
                remaining -= bytes;
            }
            if (!fits) continue;
            DenseTensor slot;
            const auto bytes = room - remaining;
            if (!bytes) continue;
            if (tier == RoutedStartupTier::device) {
                // Reserve every missing role at once. Source reads remain
                // batched by bank, but a slot never spans two allocations.
                const auto limit = bytes <= backing.remaining()
                    ? backing.remaining() : std::min(room, physical_room());
                if (bytes > limit) continue;
                try {
                    slot = backing.allocate(device, bytes,
                        std::min(limit, segment_bytes) & ~std::size_t{255});
                } catch (const MfqResourceExhausted&) {
                    break;
                }
            }
            room = remaining;
            std::size_t offset = 0;
            for (const auto i : group.sources) {
                const auto length = needed(sources_[i].images[item.expert], tier);
                if (!length) continue;
                auto& batch = batches[i];
                batch.experts.push_back(static_cast<std::int64_t>(item.expert));
                if (slot.defined())
                    batch.targets.push_back(slot.narrow(0, static_cast<std::int64_t>(offset),
                        static_cast<std::int64_t>(length)));
                offset += length;
            }
        }
        for (std::size_t i = 0; i < batches.size(); ++i)
            if (!batches[i].experts.empty())
                materialize(tier, sources_[i].id, std::span<const std::int64_t>{batches[i].experts},
                    std::span<const DenseTensor>{batches[i].targets});
    }

    struct Group {
        std::vector<std::size_t> sources;
        std::size_t experts;
        std::optional<std::size_t> profile_layer;
    };
    struct Expert { std::size_t group, expert, priority; };

    static std::optional<std::size_t> profile_layer(std::string_view name,
            std::size_t count, const ExpertStartupProfile& profile) {
        constexpr std::string_view prefix = "model.block.";
        constexpr std::string_view suffix = ".mlp.experts";
        if (profile.experts_per_layer <= 0 || std::size_t(profile.experts_per_layer) != count || !name.starts_with(prefix) ||
            !name.ends_with(suffix) || name.size() <= prefix.size() + suffix.size()) return {};
        const auto digits = name.substr(prefix.size(), name.size() - prefix.size() - suffix.size());
        std::size_t layer = 0;
        const auto [end, error] = std::from_chars(digits.data(), digits.data() + digits.size(), layer);
        if (error != std::errc{} || end != digits.data() + digits.size() || layer >= profile.ranks.size() / count)
            return {};
        return layer;
    }

    static std::size_t needed(const RoutedStartupSource::Image& image, RoutedStartupTier tier) {
        if (image.in_device) return 0;
        if (tier == RoutedStartupTier::device) return image.device_bytes;
        return image.in_host ? 0 : image.host_bytes;
    }

    std::span<const RoutedStartupSource> sources_;
    std::vector<Group> groups_;
    std::vector<Expert> order_;
    std::vector<float> prior_heat_;
};

} // namespace tyloi::weights
