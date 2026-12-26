#pragma once
#include "routed_snapshot.h"
#include <cuda_runtime.h>

namespace tyloi::cuda {

// Compact groups often share two or more routes. Launch fewer empty blocks
// for full tiles and let the same grid drain disjoint expert selections.
template <int Capacity> constexpr unsigned route_grid_y(int tokens, int routes) {
    return unsigned((Capacity < 4 ? tokens : (tokens + 1) / 2) * routes);
}

template <int Capacity, class Visit>
__device__ __forceinline__ void visit_route_tiles(const RouteGroup* groups, Visit visit) {
    const int first = int(blockIdx.y);
    if constexpr (Capacity < 4) {
        if (!groups || first < groups[0].count)
            visit(first);
    } else {
        const int count = groups[0].count;
        for (int i = first; i < count; i += int(gridDim.y)) {
            // A tile may reuse the previous activation and reduction scratch.
            if (i != first)
                __syncthreads();
            visit(i);
        }
    }
}

} // namespace tyloi::cuda
