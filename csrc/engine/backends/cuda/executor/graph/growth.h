#pragma once

#include "engine/tensor/tensor.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda {

inline void add_graph_growth(std::vector<std::pair<Device, std::size_t>>& growth, Device device, std::size_t bytes,
                             std::size_t count = 1) {
    if (count && bytes > std::numeric_limits<std::size_t>::max() / count)
        throw std::overflow_error("Graph storage growth overflows");
    bytes *= count;
    if (!bytes)
        return;
    const auto found = std::ranges::find(growth, device, &std::pair<Device, std::size_t>::first);
    if (found == growth.end())
        growth.emplace_back(device, bytes);
    else {
        if (bytes > std::numeric_limits<std::size_t>::max() - found->second)
            throw std::overflow_error("Graph storage growth overflows");
        found->second += bytes;
    }
}

// Pinned growth is a subset of CPU storage, keyed by its CUDA mapping device.
inline void add_graph_pinned_growth(std::vector<std::pair<Device, std::size_t>>* growth, Device device,
                                    std::size_t bytes, std::size_t count = 1) {
    if (!growth)
        return;
    if (!device.is_cuda())
        throw std::invalid_argument("Pinned Graph storage requires a CUDA device");
    add_graph_growth(*growth, device, bytes, count);
}

} // namespace tyloi::cuda
