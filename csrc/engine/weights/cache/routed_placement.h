#pragma once

#include "engine/weights/moe/residency/prefill_routes.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <new>
#include <span>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tyloi::weights {

// A workspace loan displaces one logical expert, even when its projections
// occupy different device allocations. Keep its original owner until replay
// can use the recovered image.
class RoutedDisplacements {
  public:
    using Images = PrefillRouteJournal::Images;

    // A request may finish several prefill chunks before the next decode.
    void finish_prefill(PrefillRouteJournal& journal) noexcept {
        auto next = journal.take_displacements();
        if (prompt_.devices.empty()) {
            prompt_ = std::move(next);
            return;
        }
        try {
            prompt_.devices.merge(next.devices);
            for (auto& [device, images] : next.devices)
                prompt_.devices.at(device).merge(images);
            if (prompt_.bundles.size() < next.bundles.size())
                prompt_.bundles.resize(next.bundles.size());
            for (std::size_t bundle = 0; bundle < next.bundles.size(); ++bundle)
                prompt_.bundles[bundle] |= next.bundles[bundle];
        } catch (const std::bad_alloc&) { /* Ordinary displacement tracking still applies. */
        }
    }
    const Images* prompt_images(int device) const {
        const auto found = prompt_.devices.find(device);
        return found == prompt_.devices.end() ? nullptr : &found->second;
    }
    bool prompt_bundle(std::size_t bundle) const {
        return bundle < prompt_.bundles.size() && prompt_.bundles[bundle] != 0;
    }
    void retire_prompt(int device) {
        prompt_.devices.erase(device);
        if (prompt_.devices.empty())
            prompt_.bundles.clear();
    }
    void consume(int device, std::span<const std::uint64_t> images) {
        const auto placement = devices_.find(device);
        if (placement == devices_.end())
            return;
        for (auto key : images)
            placement->second.displaced.erase(key);
    }

    void register_banks(int device, std::span<const std::uint64_t> banks) {
        if (banks.size() < 2)
            return;
        if (banks.size() > 3)
            throw std::invalid_argument("too many routed slot projections");
        auto& placement = devices_[device];
        for (const auto source : banks)
            if (source && placement.by_bank.contains(source))
                return;
        const auto group = placement.groups.size();
        auto& members = placement.groups.emplace_back();
        std::size_t count = 0;
        for (const auto source : banks) {
            if (!source || !placement.by_bank.try_emplace(source, group).second)
                continue;
            members[count++] = source;
        }
    }

    template <class Present, class Evict>
    void displace(int device, std::uint64_t image, Present present, Evict evict,
                  PrefillRouteJournal* prompt = nullptr) {
        const auto group = members(device, image);
        const auto release = [&](auto key) {
            if (!present(key))
                return;
            record(device, key);
            evict(key);
            if (prompt)
                prompt->displace(device, key);
        };
        for (const auto member : group)
            if (member)
                release(member);
    }

    std::array<std::uint64_t, 3> members(int device, std::uint64_t image) const {
        if (const auto placement = devices_.find(device); placement != devices_.end()) {
            const auto group = placement->second.by_bank.find(image >> 32);
            if (group != placement->second.by_bank.end()) {
                auto keys = placement->second.groups[group->second];
                for (auto& source : keys)
                    if (source)
                        source = (source << 32) | std::uint32_t(image);
                return keys;
            }
        }
        return {image, 0, 0};
    }

    template <class Ready> const Images* pending(int device, Ready ready) {
        const auto placement = devices_.find(device);
        if (placement == devices_.end())
            return nullptr;
        auto& images = placement->second.displaced;
        std::erase_if(images, ready);
        return images.empty() ? nullptr : &images;
    }

    template <class Banks> static bool contains(const Images* displaced, const Banks& banks, std::size_t expert) {
        return displaced && std::ranges::any_of(banks, [&](auto bank) {
                   return bank && displaced->contains((std::uint64_t(bank) << 32) | expert);
               });
    }

  private:
    struct Placement {
        std::unordered_map<std::uint64_t, std::size_t> by_bank;
        std::vector<std::array<std::uint64_t, 3>> groups;
        Images displaced;
    };
    std::unordered_map<int, Placement> devices_;
    PrefillRouteJournal::Displacements prompt_;

    void record(int device, std::uint64_t image) noexcept {
        try {
            devices_[device].displaced.insert(image);
        } catch (const std::bad_alloc&) { /* Retire storage even under host pressure. */
        }
    }
};

} // namespace tyloi::weights
