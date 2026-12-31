#pragma once

#include "backend.h"

#include <cstddef>
#include <cstdint>
#include <memory>
#include <unordered_map>
#include <vector>

namespace tyloi::cuda {
class Collectives;
}

struct MoeRoutePlan;

MoeRoutePlan build_moe_route_plan(tyloi::tensor::DenseTensor ids, int n_experts, bool prefill = false);

const MoeRoutePlan& moe_route_to_device(tyloi::cuda::Collectives& collectives, const MoeRoutePlan& route, int device);
int select_nint_prefill_route_tile(const MoeRoutePlan& route, int tokens, int routes, int experts);
const tyloi::tensor::DenseTensor& nint_route_tile_bounds(const MoeRoutePlan& route, int tile_m);
const tyloi::tensor::DenseTensor& nint_route_tile_experts(const MoeRoutePlan& route, int tile_m);

struct MoeRoutePlan {
    tyloi::tensor::DenseTensor ids;
    tyloi::tensor::DenseTensor ids_dst;
    tyloi::tensor::DenseTensor expert_bounds;
    tyloi::tensor::DenseTensor tile_bounds;
    tyloi::tensor::DenseTensor tile_experts;
    tyloi::tensor::DenseTensor mma_tile_bounds;
    tyloi::tensor::DenseTensor mma_tile_experts;
    tyloi::tensor::DenseTensor wide_tile_bounds;
    tyloi::tensor::DenseTensor wide_tile_experts;
    tyloi::tensor::DenseTensor counts;
    tyloi::tensor::DenseTensor cursors;
    int n_experts = 0;
    // Packed-window coordinates for route publication.  The tensors remain
    // local to this route; these fields identify their rows in the window.
    std::int64_t row_offset = 0;
    std::int64_t row_total = 0;
    bool prefill = false;
    int mma_tile_m = 8;
    int wide_tile_m = 8;
    bool map_ready = false;
    uint64_t generation = 0;
    mutable std::shared_ptr<std::vector<int32_t>> host_unique_experts;
    mutable std::shared_ptr<std::unordered_map<int, std::shared_ptr<MoeRoutePlan>>> device_replicas =
        std::make_shared<std::unordered_map<int, std::shared_ptr<MoeRoutePlan>>>();
};
