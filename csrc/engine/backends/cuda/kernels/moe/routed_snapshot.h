#pragma once
#include "published_words.h"
#include "plugins/cuda/route_group.h"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>

namespace tyloi::cuda {
// Shared bounded register tile. Repeated expert routes keep independent
// input/output slots while reusing each decoded weight row within the tile.
inline constexpr int route_group_capacity(int tokens) noexcept { return tokens < 4 ? tokens : 4; }
// Allocate slots+1 entries. Entry zero holds the number of compact groups.
void prepare_route_groups(const std::int64_t* ids, std::int64_t slots, int tokens, RouteGroup* groups,
                          cudaStream_t stream);
void prepare_route_groups(const std::int32_t* ids, std::int64_t* wide_ids, std::int64_t slots, int tokens,
                          RouteGroup* groups, cudaStream_t stream);
struct RoutePublication {
    std::int32_t* ids = nullptr;
    std::uint32_t* ready = nullptr;
    std::uint64_t* start_clock = nullptr;
    bool wide_ids = false;
};
// One slot per thread permits a cooperative address/group snapshot. Larger
// route sets retain the separate kernels when this exceeds the kernel limit.
bool try_prepare_resident_routes(const std::uint64_t* mapped, std::uint64_t* device, const std::int64_t* ids,
                                 std::int64_t slots, std::int64_t experts, int group_capacity, RouteGroup* groups,
                                 const std::uint32_t* admission_ready, std::uint64_t* start_clock, cudaStream_t stream,
                                 const std::uint64_t* upload_ready = nullptr);
bool try_prepare_resident_routes_cached(const std::uint64_t* mapped, std::uint64_t* device, const std::int64_t* ids,
                                        std::int64_t slots, std::int64_t experts, int capacity, RouteGroup* groups,
                                        cudaStream_t stream, const std::uint64_t* upload_ready,
                                        const std::uint64_t* generation, std::uint64_t* cached_generations,
                                        RoutePublication publish);
bool try_prepare_resident_routes(const std::uint64_t* mapped, std::uint64_t* device, const std::int32_t* ids,
                                 std::int64_t* wide_ids, std::int64_t slots, std::int64_t experts, int group_capacity,
                                 RouteGroup* groups, cudaStream_t stream, const std::uint64_t* upload_ready,
                                 const std::uint64_t* generation = nullptr, std::uint64_t* cached_generations = nullptr,
                                 RoutePublication publish = {});
void split_resident_routes_m1(const std::uint64_t* mapped, const std::uint8_t* ready, std::uint64_t* device,
                              const std::int64_t* ids, int slots, std::int64_t experts, RouteGroup* resident,
                              RouteGroup* streamed, std::uint32_t* masks, cudaStream_t stream,
                              const std::uint64_t* admission_ready = nullptr);
void split_resident_routes_m1(const std::uint64_t* mapped, const std::uint8_t* ready, std::uint64_t* device,
                              const std::int32_t* ids, std::int64_t* wide_ids, int slots, std::int64_t experts,
                              RouteGroup* resident, RouteGroup* streamed, std::uint32_t* masks, cudaStream_t stream,
                              const std::uint64_t* admission_ready);
// The caller owns both ranges through replay and publishes the entire mapped
// range before the phase's ready signal. Cancellation zeros the device range.
struct PublishedPayload {
    const void* mapped = nullptr;
    void* device = nullptr;
    std::size_t bytes = 0;
};

// All mapped inputs are published by ready before the snapshot. Address
// tables, CPU slots, route groups and operator payloads are optional.
struct StreamPlanSnapshot {
    const std::uint32_t* ready = nullptr;
    const void* mapped = nullptr;
    const std::uint32_t* cancelled = nullptr;
    void* snapshot = nullptr;
    std::uint64_t capacity = 0;
    const std::int32_t* cpu_slots = nullptr;
    std::int32_t* device_slots = nullptr;
    std::int64_t slots = 0;
    const RouteGroup* host_groups = nullptr;
    RouteGroup* device_groups = nullptr;
    std::int64_t group_capacity = 0;
    const std::uint64_t* mapped_addresses = nullptr;
    std::uint64_t* addresses = nullptr;
    const std::int64_t* ids = nullptr;
    std::int64_t selected_slots = 0, experts = 0;
    const std::int32_t* ids32 = nullptr;
    int address_tables = 3;
    PublishedPayload operator_payload;
    // Optional device views prepared on the producer stream before the copy
    // branch forks. Every supplied role must be resident to bypass streaming.
    const std::uint64_t* resident_addresses[3]{};
};
void snapshot_stream_plan(const StreamPlanSnapshot&, cudaStream_t stream);
// The device destination reserves moe_staged_copy_plan_bytes(capacity).
// Packet descriptors are immutable through the following copy. Completed
// phases publish consumers here; pending phases leave publication to one CTA
// in moe_copy_mapped_staged. Consumer targets must not alias live copy ranges.
void snapshot_staged_copy_plan(const StreamPlanSnapshot&, const std::uint32_t* packet_ready, cudaStream_t stream);
// The resident map belongs to the replay lease and covers all projection roles.
// A complete resident selection publishes empty streamed consumers without
// waiting for host packet preparation. Resident kernels own any pending uploads.
void snapshot_staged_copy_plan(const StreamPlanSnapshot&, const std::uint32_t* packet_ready,
                               const std::uint8_t* resident_ready, cudaStream_t stream);
// A stable, GPU-readable residency table can prove that no selected expert
// needs streaming. No CPU slots may be active. The caller still serves the
// CPU task before reusing its mapped packet, preserving route learning.
struct ResidentStreamPlan {
    const std::uint64_t* addresses = nullptr;
    const std::uint32_t* ready = nullptr;
    std::uint32_t* gate_up_done = nullptr;
    std::uint32_t* down_done = nullptr;
    // When the resident and streamed passes share a partition, use its
    // replay-stable readiness map. The resident pass owns pending DMA waits.
    const std::uint8_t* expert_ready = nullptr;
    const std::int32_t* route_ids = nullptr;
};
void snapshot_stream_plan(const StreamPlanSnapshot&, const ResidentStreamPlan&, cudaStream_t stream);
// Snapshot only selected pointers; the host table is stable after its doorbell.
void snapshot_routed_addresses(const std::uint64_t* mapped, std::uint64_t* device, const std::int64_t* ids,
                               std::int64_t slots, std::int64_t experts, cudaStream_t stream,
                               const std::uint32_t* admission_ready = nullptr, int banks = 3,
                               const std::uint32_t* active_slots = nullptr, const std::uint64_t* upload_ready = nullptr,
                               PublishedWords words = {});
void snapshot_routed_addresses(const std::uint64_t* mapped, std::uint64_t* device, const std::int32_t* ids,
                               std::int64_t slots, std::int64_t experts, cudaStream_t stream,
                               const std::uint32_t* admission_ready = nullptr, int banks = 3,
                               const std::uint32_t* active_slots = nullptr, const std::uint64_t* upload_ready = nullptr,
                               PublishedWords words = {});

} // namespace tyloi::cuda
