#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <span>
#include <vector>

namespace tyloi::weights {

struct PrefillAdmissionPlan {
    std::size_t prefix = 0;
    std::vector<std::int64_t> victims;
};

// Retain the number of complete groups originally placed in this layer.
// Only reclaim an entire lower-priority group with safe host copies.
template <class Resident, class Missing, class Reclaimable>
PrefillAdmissionPlan plan_startup_prefill(std::int64_t experts, std::span<const std::int64_t> ordered,
                                          std::size_t available, Resident resident, Missing missing,
                                          Reclaimable reclaimable) {
    if (experts <= 0 || ordered.empty())
        return {};
    std::vector<bool> routed(static_cast<std::size_t>(experts));
    for (const auto expert : ordered) {
        if (expert < 0 || expert >= experts || routed[expert])
            return {};
        routed[expert] = true;
    }
    std::size_t quota = 0;
    for (std::int64_t expert = 0; expert < experts; ++expert)
        if (resident(expert))
            ++quota;
    quota = std::min(quota, ordered.size());
    std::size_t bytes = 0;
    for (const auto expert : ordered.first(quota)) {
        const auto required = missing(expert);
        if (required > std::numeric_limits<std::size_t>::max() - bytes)
            return {};
        bytes += required;
    }
    if (!bytes)
        return {};
    PrefillAdmissionPlan plan{quota, {}};
    std::size_t deficit = bytes - std::min(bytes, available);
    const auto consider = [&](std::int64_t expert) {
        const auto capacity = reclaimable(expert);
        if (!capacity)
            return;
        plan.victims.push_back(expert);
        deficit -= std::min(deficit, capacity);
    };
    for (std::int64_t expert = 0; expert < experts && deficit; ++expert)
        if (!routed[expert])
            consider(expert);
    for (std::size_t i = ordered.size(); i > quota && deficit; --i)
        consider(ordered[i - 1]);
    return deficit ? PrefillAdmissionPlan{} : plan;
}

} // namespace tyloi::weights
