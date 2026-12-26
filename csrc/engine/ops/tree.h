#pragma once

#include <algorithm>
#include <limits>
#include <span>
#include <stdexcept>
#include <vector>

namespace tyloi::ops {

inline std::vector<int> tree_depths(std::span<const int> parents, int maximum_rows = std::numeric_limits<int>::max(),
                                    int maximum_path = std::numeric_limits<int>::max()) {
    if (parents.empty() || parents.size() > std::size_t(maximum_rows) || parents.front() != -1 || maximum_rows <= 0 ||
        maximum_path <= 0)
        throw std::invalid_argument("invalid verification tree root or size");
    std::vector<int> depths(parents.size());
    for (std::size_t node = 1; node < parents.size(); ++node) {
        const auto parent = parents[node];
        if (parent < 0 || std::size_t(parent) >= node)
            throw std::invalid_argument("verification tree parent must precede its child");
        depths[node] = depths[parent] + 1;
        if (depths[node] >= maximum_path)
            throw std::invalid_argument("verification tree exceeds path capacity");
    }
    return depths;
}

inline std::vector<int> tree_path(std::span<const int> parents, int node) {
    tree_depths(parents);
    if (node < -1 || node >= int(parents.size()))
        throw std::out_of_range("verification tree resolution node is outside the tree");
    std::vector<int> path;
    for (; node >= 0; node = parents[node])
        path.push_back(node);
    std::reverse(path.begin(), path.end());
    return path;
}

} // namespace tyloi::ops
