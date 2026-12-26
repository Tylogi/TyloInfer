#pragma once
#include "published_words.h"
#include <cuda_runtime_api.h>
#include <cstddef>
#include <cstdint>
namespace tyloi::cuda {
struct MoeMappedCopyDescriptor {
    uint64_t destination = 0, source = 0, offset = 0, bytes = 0;
};
static_assert(sizeof(MoeMappedCopyDescriptor) == 32);
__host__ __device__ constexpr std::size_t moe_copy_packet_bytes(std::size_t capacity) {
    return 4 * sizeof(std::uint64_t) + capacity * sizeof(MoeMappedCopyDescriptor);
}
// Device-only state follows the immutable descriptor capacity. Mode is zero
// while pending, one when already valid, and two when already cancelled.
// A pending copy elects exactly one CTA to publish final consumers.
struct alignas(16) MoeStagedCopyState {
    std::uint32_t claim, status, leader, mode;
};
static_assert(sizeof(MoeStagedCopyState) == 16);
__host__ __device__ constexpr std::size_t moe_staged_copy_plan_bytes(std::size_t capacity) {
    return moe_copy_packet_bytes(capacity) + sizeof(MoeStagedCopyState);
}
cudaError_t moe_mapped_copy_launch_geometry(int* blocks, int* threads);
// An awaited signal is 1 for valid data and 2 for cancellation. A non-awaited
// signal is a cancellation word for a packet whose producer already finished.
void moe_snapshot_mapped(const void* host_table, const uint32_t* signal, void* device_table, uint64_t capacity,
                         cudaStream_t, bool await_publication = false);
void moe_copy_mapped(const void* table, const uint32_t* cancelled, int blocks, int threads, cudaStream_t);
struct StreamPlanSnapshot;
// snapshot_staged_copy_plan precedes this launch. The direct-byte boundary
// is immutable in header word 3. Staged bytes and consumers require final ready.
void moe_copy_mapped_staged(const StreamPlanSnapshot&, int blocks, int threads, cudaStream_t);
// Phase packets retain their byte boundary in header word 3.
// Both phases use the original descriptor offsets; cancellation stays in word 2.
void moe_copy_mapped_phase(const void* table, const uint32_t* cancelled, int blocks, int threads, int phase,
                           cudaStream_t);
void moe_publish_routes(const void* half_input, const int32_t* ids, float* mapped_input, int32_t* mapped_ids,
                        uint32_t* sequence, int input_elements, int route_entries, cudaStream_t,
                        std::uint64_t* start_clock = nullptr);
// Optional GPU-domain CPU completion time: zero when ready on entry. A
// blocking wait publishes its entry timestamp, then its completion timestamp.
// Consumers use the final value only after the stream finishes.
// entered_at additionally records arrival even when the CPU was already ready.
void wait_mapped_flag(const uint32_t* flag, cudaStream_t, std::uint64_t* waited_until = nullptr,
                      std::uint64_t* entered_at = nullptr, PublishedWords selection = {});
void wait_mapped_plan(const uint32_t* flag, const int32_t* host_kind, int32_t* device_kind, int experts,
                      const uint32_t* host_abort, uint32_t* device_abort, cudaStream_t);
void signal_mapped_flag(uint32_t* flag, cudaStream_t);
void snapshot_mapped_payload(const uint32_t* ready, const void* source, void* destination, std::size_t bytes,
                             cudaStream_t stream, PublishedWords words = {});
void moe_stamp_clock(std::uint64_t* clock, cudaStream_t);
void moe_update_dispatch_maps(const uint64_t* pointers, int maps, int experts, const int32_t* kind,
                              const uint32_t* abort, cudaStream_t);
void moe_classify_resident(const uint64_t* dispatch_pointers, int gate_maps, int up_maps, int down_maps, int experts,
                           int32_t* kind, uint32_t* abort, cudaStream_t);
void moe_update_nvq_maps(const uint64_t* maps, int pools, int experts, int32_t* pool, int32_t* local, cudaStream_t);
void moe_plan_nvq_routes(const uint64_t* maps, int pools, int experts, const int32_t* ids, int pairs, int32_t* plan,
                         cudaStream_t);
cudaError_t moe_wire_launch_geometry(int* blocks, int* threads);
void moe_scatter_wire(const void* wire, const uint32_t* cancelled, int blocks, int threads, cudaStream_t);
void moe_scatter_wire_phase(const void* wire, const uint32_t* cancelled, int blocks, int threads, int phase,
                            cudaStream_t);
// A device snapshot's word 2 guards the wire copy: 0 valid, 1 cancelled,
// 2 empty. The separate expert-cancellation flag remains boolean.
void moe_scatter_wire_and_loan_phase(const void* wire, const void* loan, uint64_t capacity, const uint32_t* cancelled,
                                     int blocks, int threads, int phase, cudaStream_t, bool device_snapshot = true);
void wait_mapped_plan_snapshot(const uint32_t* ready, const uint32_t* host_abort, uint32_t* device_abort,
                               const void* table, void* snapshot, uint64_t capacity, cudaStream_t,
                               const void* host_descriptors = nullptr, void* device_descriptors = nullptr,
                               uint64_t descriptor_capacity = 0);
void moe_merge_results(const void* hot, const void* transfer, const void* cpu, const int32_t* ids, const int32_t* kind,
                       void* output, int entries, int width, cudaStream_t);
} // namespace tyloi::cuda
