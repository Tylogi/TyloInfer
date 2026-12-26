#pragma once
#include "routed_snapshot.h"
#include "../copy_bytes.cuh"
namespace tyloi::cuda::stream_plan_detail {
struct Header {
    std::uint64_t count;
    std::uint32_t abort;
    int group_count;
};
__device__ __forceinline__ void read_header(const StreamPlanSnapshot& p, Header& state, bool cancelled = false,
                                            bool publish_groups = true) {
    if (threadIdx.x)
        return;
    const auto* source = static_cast<const std::uint64_t*>(p.mapped);
    auto* destination = static_cast<std::uint64_t*>(p.snapshot);
    state.count = source[0];
    const bool empty = state.count == ~std::uint64_t(0);
    if (empty)
        state.count = 0;
    state.abort =
        cancelled || *reinterpret_cast<const volatile std::uint32_t*>(p.cancelled) || state.count > p.capacity;
    destination[0] = state.abort ? 0 : state.count;
    destination[1] = source[1];
    destination[2] = state.abort ? 1u : empty ? 2u : 0u;
    destination[3] = state.abort || empty ? 0 : source[3];
    state.group_count = !state.abort && publish_groups && p.host_groups ? p.host_groups[0].count : 0;
    if (state.group_count < 0 || state.group_count > p.group_capacity)
        state.group_count = 0;
    if (publish_groups && p.device_groups)
        p.device_groups[0].count = state.abort ? 0 : state.group_count;
}
// The caller synchronizes after read_header. Keep legacy and fused snapshots
// identical for cancellation, empty plans, payload bounds and CPU fallback.
__device__ __forceinline__ void copy_controls(const StreamPlanSnapshot& p, const Header& state) {
    detail::snapshot_published_words({reinterpret_cast<const std::uint32_t*>(p.cpu_slots),
                                      reinterpret_cast<std::uint32_t*>(p.device_slots), p.slots},
                                     !state.abort);
    if (state.abort)
        return;
    if (p.host_groups && p.device_groups) {
        const auto* input = reinterpret_cast<const volatile std::uint32_t*>(p.host_groups + 1);
        auto* output = reinterpret_cast<std::uint32_t*>(p.device_groups + 1);
        for (auto i = std::int64_t(threadIdx.x); i < std::int64_t(state.group_count) * sizeof(RouteGroup) / 4;
             i += blockDim.x)
            output[i] = input[i];
    }
}
__device__ __forceinline__ void copy_descriptors(const StreamPlanSnapshot& p, const Header& state) {
    if (state.abort)
        return;
    const auto* source = static_cast<const std::uint64_t*>(p.mapped);
    auto* destination = static_cast<std::uint64_t*>(p.snapshot);
    for (auto word = std::uint64_t(threadIdx.x); word < state.count * 4; word += blockDim.x)
        destination[4 + word] = source[4 + word];
}
__device__ __forceinline__ void copy_payload(const StreamPlanSnapshot& p, const Header& state) {
    copy_controls(p, state);
    copy_descriptors(p, state);
}
__device__ __forceinline__ std::int64_t route_id(const StreamPlanSnapshot& p, std::int64_t slot) {
    return p.ids32 ? p.ids32[slot] : p.ids[slot];
}
template <bool OperatorPayload>
__device__ __forceinline__ void copy_consumers(const StreamPlanSnapshot& p, const Header& header) {
    // Pointer consumers share the copy packet's cancellation status.
    if (p.mapped_addresses) {
        for (auto slot = std::int64_t(threadIdx.x); slot < p.selected_slots; slot += blockDim.x) {
            const auto expert = route_id(p, slot);
            bool first = expert >= 0 && expert < p.experts;
            for (std::int64_t i = 0; first && i < slot; ++i)
                first = route_id(p, i) != expert;
            if (first)
                for (int role = 0; role < p.address_tables; ++role)
                    p.addresses[role * p.experts + expert] =
                        header.abort ? 0 : p.mapped_addresses[role * p.experts + expert];
        }
    }
    copy_controls(p, header);
    if constexpr (OperatorPayload) {
        const auto& payload = p.operator_payload;
        auto* destination = static_cast<unsigned char*>(payload.device);
        if (header.abort) {
            for (std::size_t i = threadIdx.x; i < payload.bytes; i += blockDim.x)
                destination[i] = 0;
        } else {
            copy_bytes(destination, static_cast<const unsigned char*>(payload.mapped), payload.bytes, threadIdx.x,
                       blockDim.x);
        }
    }
}
} // namespace tyloi::cuda::stream_plan_detail
