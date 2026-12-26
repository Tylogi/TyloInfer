#include <cuda_runtime.h>
#include "routed_snapshot.cuh"
#include "pipeline.h"
#include "../copy_bytes.cuh"
#include "../kernel_dispatch_trace.h"
#include "../dependent_launch.cuh"
#include "../system_ready.cuh"
#include <stdexcept>
#include <climits>
#include <algorithm>
namespace tyloi::cuda {
namespace {
// Every bit represents a route slot. Prefix popcounts select one leader per
// register tile, then each leader walks its own mask in original slot order.
template <int Words> struct RouteMask {
    unsigned matches[Words]{};
    int previous = 0;

    __device__ __forceinline__ void add(int word, unsigned bits) {
        const int warp = int(threadIdx.x) / 32;
        const unsigned lower = (1u << (threadIdx.x % 32)) - 1;
        const unsigned before = word < warp ? ~0u : word == warp ? lower : 0u;
        previous += __popc(bits & before);
        matches[word] = bits & ~before;
    }

    __device__ __forceinline__ void store(RouteGroup* groups, std::int64_t expert, int slots, int capacity) const {
        const int slot = int(threadIdx.x);
        const bool leader = slot < slots && previous % capacity == 0;
        const unsigned leaders = __ballot_sync(0xffffffffu, leader);
        int index = __popc(leaders & ((1u << (slot % 32)) - 1));
        if constexpr (Words == 1) {
            if (!slot)
                groups[0].count = __popc(leaders);
        } else {
            __shared__ int sizes[Words];
            if (slot % 32 == 0)
                sizes[slot / 32] = __popc(leaders);
            __syncthreads();
            int total = 0;
#pragma unroll
            for (int w = 0; w < Words; ++w) {
                if (w < slot / 32)
                    index += sizes[w];
                total += sizes[w];
            }
            if (!slot)
                groups[0].count = total;
        }
        if (!leader)
            return;
        auto& group = groups[1 + index];
        group.expert = expert;
        int n = 0;
#pragma unroll
        for (int w = 0; w < Words; ++w) {
            unsigned bits = matches[w];
            while (bits && n < capacity) {
                group.slots[n++] = 32 * w + __ffs(bits) - 1;
                bits &= bits - 1;
            }
        }
        group.count = n;
    }
};

template <class Id, int Words> __device__ __forceinline__ RouteMask<Words> match_routes(Id expert, int count) {
    RouteMask<Words> result;
#if __CUDA_ARCH__ >= 700
    if constexpr (Words == 1) {
        const auto selected = __ballot_sync(0xffffffffu, int(threadIdx.x) < count);
        const auto bits = int(threadIdx.x) < count ? __match_any_sync(selected, expert) : 0u;
        result.add(0, bits);
        return result;
    }
#endif
    if constexpr (Words > 1) {
        // Two columns per lane keep the table proportional to the route tile.
        // An outlying ID sends the entire block through the full-width comparison.
        constexpr int lanes = 32 * Words;
        __shared__ unsigned masks[Words][2 * lanes];
        const int slot = int(threadIdx.x);
#pragma unroll
        for (int w = 0; w < Words; ++w) {
            masks[w][slot] = 0;
            masks[w][slot + lanes] = 0;
        }
        const int outside = __syncthreads_or(slot < count && (expert < 0 || expert >= 2 * lanes));
        if (!outside) {
            if (slot < count)
                atomicOr(&masks[slot / 32][expert], 1u << (slot % 32));
            __syncthreads();
            if (slot < count) {
#pragma unroll
                for (int w = 0; w < Words; ++w)
                    result.add(w, masks[w][expert]);
            }
            return result;
        }
    }
    __shared__ Id selected[32 * Words];
    selected[threadIdx.x] = expert;
    __syncthreads();
#pragma unroll
    for (int w = 0; w < Words; ++w) {
        unsigned bits = 0;
#pragma unroll
        for (int lane = 0; lane < 32; ++lane) {
            const int i = 32 * w + lane;
            if (selected[i] == expert && i < count)
                bits |= 1u << lane;
        }
        result.add(w, bits);
    }
    return result;
}

template <class Id, int Words>
__global__ void group_routes(const Id* ids, std::int64_t* wide_ids, std::int64_t count, int capacity,
                             RouteGroup* groups) {
    dependent_release();
    dependent_wait();
    const auto slot = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto expert = slot < count ? ids[slot] : Id(-1);
    if constexpr (sizeof(Id) < sizeof(std::int64_t))
        if (slot < count)
            wide_ids[slot] = expert;
    if constexpr (Words > 0) {
        const auto mask = match_routes<Id, Words>(expert, int(count));
        mask.store(groups, expert, int(count), capacity);
        return;
    }
    if (slot >= count)
        return;
    int previous = 0;
    for (std::int64_t i = 0; i < slot; ++i)
        previous += ids[i] == expert;
    if (previous % capacity)
        return;
    auto& group = groups[1 + atomicAdd(&groups[0].count, 1)];
    group.count = 0;
    group.expert = expert;
    for (auto i = slot; i < count && group.count < capacity; ++i)
        if (ids[i] == expert)
            group.slots[group.count++] = int(i);
}

// The same tile geometry drives standalone grouping and resident snapshots.
// Larger tables keep the general scan path without extra per-thread masks.
template <class Select> static auto route_tile(std::int64_t slots, Select select) {
    if (slots <= 32)
        return select.template operator()<1>();
    if (slots <= 128)
        return select.template operator()<4>();
    if (slots <= 256)
        return select.template operator()<8>();
    return select.template operator()<0>();
}

template <class Id, bool CacheViews, int Words>
__global__ void prepare_resident(const std::uint64_t* mapped, std::uint64_t* device, const Id* ids,
                                 std::int64_t* wide_ids, std::int64_t slots, std::int64_t experts, int capacity,
                                 RouteGroup* groups, const std::uint32_t* admission_ready, std::uint64_t* start_clock,
                                 const std::uint64_t* upload_ready, const std::uint64_t* generation,
                                 std::uint64_t* cached_generations, RoutePublication publish) {
    if (admission_ready) {
        if (!threadIdx.x) {
            tyloi::cuda::detail::wait_system_ready(admission_ready);
        }
        __syncthreads();
    }
    const auto slot = std::int64_t(threadIdx.x);
    const auto expert = slot < slots ? ids[slot] : -1;
    // The host mailbox and the resident snapshot only share read-only IDs.
    // Publish in a separate block so the system release can overlap the
    // mapped generation read. Both blocks finish before the copy-stream fork.
    if (publish.ready && !blockIdx.x) {
        if (slot < slots) {
            if (publish.wide_ids)
                reinterpret_cast<std::int64_t*>(publish.ids)[slot] = expert;
            else
                publish.ids[slot] = static_cast<std::int32_t>(expert);
        }
        __syncthreads();
        if (!slot) {
            if (publish.start_clock) {
                unsigned long long now;
                asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
                *reinterpret_cast<volatile std::uint64_t*>(publish.start_clock) = now;
            }
            detail::store_system_release(publish.ready, 1);
        }
        if (gridDim.x > 1)
            return;
    }
    std::uint64_t epoch = 0;
    if constexpr (CacheViews) {
        __shared__ std::uint64_t shared_epoch;
        if (!threadIdx.x)
            shared_epoch = *static_cast<const volatile std::uint64_t*>(generation);
        __syncthreads();
        epoch = shared_epoch;
    }
    if constexpr (sizeof(Id) < sizeof(std::int64_t))
        if (slot < slots)
            wide_ids[slot] = expert;
    RouteMask<Words ? Words : 1> mask;
    if constexpr (Words > 0) {
        mask = match_routes<Id, Words>(expert, int(slots));
    } else if (slot < slots) {
        for (std::int64_t i = 0; i < slot; ++i)
            mask.previous += ids[i] == expert;
    }
    const int previous = mask.previous;
    const bool changed =
        !previous && expert >= 0 && expert < experts && (!CacheViews || cached_generations[expert] != epoch);
    if (changed)
        detail::wait_system_ready_at(upload_ready, expert);
    if (Words == 1 && 3 * slots <= 32) {
        // A complete three-table packet fits in one warp. Idle route lanes
        // fetch the other projections concurrently instead of issuing three
        // serial mapped-memory reads. The ballot joins each owner's upload wait.
        const auto changed_slots = __ballot_sync(0xffffffffu, changed);
        const int at = int(threadIdx.x);
        const int role = int(at >= slots) + int(at >= 2 * slots);
        const int owner = at < 3 * slots ? at - role * int(slots) : 0;
        const auto selected = __shfl_sync(0xffffffffu, expert, owner);
        if (at < 3 * slots && (changed_slots & (1u << owner))) {
            const auto index = role * experts + selected;
            device[index] = mapped[index];
        }
    } else if (changed) {
        for (int role = 0; role < 3; ++role)
            device[role * experts + expert] = mapped[role * experts + expert];
    }
    if constexpr (CacheViews)
        if (changed)
            cached_generations[expert] = epoch;
    __syncthreads();
    if (!threadIdx.x) {
        // Keep the CPU/GPU balance clock after the snapshot and before group
        // construction, as in the separate snapshot/stamp/group sequence.
        if (start_clock) {
            unsigned long long now = 0;
            asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(now));
            *reinterpret_cast<volatile std::uint64_t*>(start_clock) = now;
        }
        if constexpr (!Words)
            if (groups)
                groups[0].count = 0;
    }
    if (!groups)
        return;
    if constexpr (Words > 0) {
        mask.store(groups, expert, int(slots), capacity);
        return;
    }
    __syncthreads();
    if (slot >= slots || previous % capacity)
        return;
    auto& group = groups[1 + atomicAdd(&groups[0].count, 1)];
    group.expert = expert;
    group.count = 0;
    for (auto i = slot; i < slots && group.count < capacity; ++i)
        if (ids[i] == expert)
            group.slots[group.count++] = int(i);
}

template <class Id>
__global__ void split_resident_m1(const std::uint64_t* mapped, const std::uint8_t* ready, std::uint64_t* device,
                                  const Id* ids, std::int64_t* wide_ids, int slots, std::int64_t experts,
                                  RouteGroup* resident, RouteGroup* streamed, std::uint32_t* masks,
                                  const std::uint64_t* admission_ready) {
    const int slot = threadIdx.x;
    const auto expert = slot < slots ? ids[slot] : -1;
    if constexpr (sizeof(Id) < sizeof(std::int64_t)) {
        if (slot < slots)
            wide_ids[slot] = expert;
    }
    const bool valid = expert >= 0 && expert < experts;
    const bool is_resident = valid && ready[expert] != 0;
    const auto resident_slots = __ballot_sync(0xffffffffu, is_resident);
    const auto streamed_slots = __ballot_sync(0xffffffffu, valid && !is_resident);
    if (!slot) {
        resident[0].count = __popc(resident_slots);
        streamed[0].count = __popc(streamed_slots);
        masks[0] = resident_slots;
        masks[1] = streamed_slots;
    }
    if (!valid)
        return;
    const auto mask = is_resident ? resident_slots : streamed_slots;
    auto& group = (is_resident ? resident : streamed)[1 + __popc(mask & ((1u << slot) - 1))];
    group.expert = expert;
    group.slots[0] = slot;
    group.count = 1;
    for (int i = 0; i < slot; ++i)
        if (ids[i] == expert)
            return;
    if (is_resident)
        detail::wait_system_ready_at(admission_ready, expert);
    for (int role = 0; role < 3; ++role)
        device[role * experts + expert] = is_resident ? mapped[role * experts + expert] : 0;
}

template <class Id, bool Masked, bool ControlWords = false>
__global__ void snapshot_addresses(const std::uint64_t* mapped, std::uint64_t* device, const Id* ids,
                                   std::int64_t slots, std::int64_t experts, const std::uint32_t* admission_ready,
                                   int banks, const std::uint32_t* active_slots, const std::uint64_t* upload_ready,
                                   PublishedWords words) {
    if constexpr (Masked)
        if (!*active_slots)
            return;
    __shared__ bool admitted;
    if (admission_ready) {
        if (!threadIdx.x) {
            const auto* observed = reinterpret_cast<const volatile std::uint32_t*>(admission_ready);
            while (!*observed) {
#if __CUDA_ARCH__ >= 700
                __nanosleep(64);
#endif
            }
            admitted = *observed == 1;
            __threadfence_system();
        }
        __syncthreads();
    }
    const bool accepted = !admission_ready || admitted;
    if constexpr (ControlWords)
        if (!blockIdx.x)
            detail::snapshot_published_words(words, accepted);
    const auto slot = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (slot >= slots)
        return;
    if constexpr (Masked)
        if (!(*active_slots & (1u << slot)))
            return;
    const auto expert = ids[slot];
    if (expert < 0 || expert >= experts)
        return;
    for (std::int64_t earlier = 0; earlier < slot; ++earlier)
        if (ids[earlier] == expert)
            return;
    if (accepted)
        detail::wait_system_ready_at(upload_ready, expert);
    for (int role = 0; role < banks; ++role) {
        const auto offset = role * experts + expert;
        device[offset] = accepted ? mapped[offset] : 0;
    }
}
__device__ __forceinline__ void wait_ready(const std::uint32_t* ready) {
    tyloi::cuda::detail::wait_system_ready(ready);
}
__device__ __forceinline__ std::int64_t stream_id(const StreamPlanSnapshot& plan, std::int64_t slot) {
    return plan.ids32 ? plan.ids32[slot] : plan.ids[slot];
}
template <bool ResidentBypass, bool OperatorPayload = false>
__global__ void snapshot_stream_plan_kernel(StreamPlanSnapshot p, ResidentStreamPlan resident) {
    __shared__ stream_plan_detail::Header header;
    if constexpr (ResidentBypass) {
        if (!threadIdx.x)
            wait_ready(resident.ready);
        __syncthreads();
        bool missing = (!resident.expert_ready && !resident.addresses) || (p.addresses && !p.ids && !p.ids32) ||
                       (p.mapped_addresses && !p.addresses) || (!p.ids && !p.ids32 && !resident.route_ids) ||
                       p.experts <= 0 || p.selected_slots <= 0 || p.cpu_slots || p.device_slots || p.slots ||
                       (p.cancelled && *reinterpret_cast<const volatile std::uint32_t*>(p.cancelled));
        if (!missing)
            for (auto slot = std::int64_t(threadIdx.x); slot < p.selected_slots; slot += blockDim.x) {
                const auto expert = resident.route_ids ? resident.route_ids[slot] : stream_id(p, slot);
                if (expert < 0 || expert >= p.experts) {
                    missing = true;
                    break;
                }
                if (resident.expert_ready) {
                    missing |= !static_cast<const volatile std::uint8_t*>(resident.expert_ready)[expert];
                } else {
                    const auto* addresses = reinterpret_cast<const volatile std::uint64_t*>(resident.addresses);
                    for (int role = 0; role < 3; ++role)
                        if (!addresses[role * p.experts + expert])
                            missing = true;
                }
            }
        if (!__syncthreads_or(missing)) {
            // All three projections are already owned by the resident pass.
            // Publish an empty streamed pass without reading a CPU packet
            // which may still describe the preceding replay.
            if (!threadIdx.x) {
                auto* output = static_cast<std::uint64_t*>(p.snapshot);
                for (int word = 0; word < 4; ++word)
                    output[word] = 0;
                if (p.device_groups)
                    p.device_groups[0].count = 0;
            }
            if (p.addresses)
                for (auto slot = std::int64_t(threadIdx.x); slot < p.selected_slots; slot += blockDim.x) {
                    const auto expert = stream_id(p, slot);
                    bool first = expert >= 0 && expert < p.experts;
                    for (std::int64_t previous = 0; first && previous < slot; ++previous)
                        first = stream_id(p, previous) != expert;
                    if (first)
                        for (int role = 0; role < p.address_tables; ++role)
                            p.addresses[role * p.experts + expert] = 0;
                }
            __syncthreads();
            if (!threadIdx.x) {
                __threadfence_system();
                if (resident.gate_up_done)
                    *reinterpret_cast<volatile std::uint32_t*>(resident.gate_up_done) = 1;
                if (resident.down_done)
                    *reinterpret_cast<volatile std::uint32_t*>(resident.down_done) = 1;
                __threadfence_system();
            }
            return;
        }
    }
    if (!threadIdx.x) {
        wait_ready(p.ready);
        const bool cancelled = p.ready && *reinterpret_cast<const volatile std::uint32_t*>(p.ready) != 1;
        stream_plan_detail::read_header(p, header, cancelled);
    }
    __syncthreads();
    stream_plan_detail::copy_descriptors(p, header);
    stream_plan_detail::copy_consumers<OperatorPayload>(p, header);
}

template <bool OperatorPayload>
__global__ void snapshot_staged_copy_plan_kernel(StreamPlanSnapshot p, const std::uint32_t* packet_ready,
                                                 const std::uint8_t* resident_ready) {
    __shared__ stream_plan_detail::Header header;
    __shared__ std::uint32_t complete;
    if ((resident_ready || p.resident_addresses[0]) && p.selected_slots > 0) {
        bool missing = false;
        for (auto slot = std::int64_t(threadIdx.x); slot < p.selected_slots; slot += blockDim.x) {
            const auto expert = stream_plan_detail::route_id(p, slot);
            if (expert < 0 || expert >= p.experts) {
                missing = true;
                continue;
            }
            if (p.resident_addresses[0]) {
#pragma unroll
                for (int role = 0; role < 3; ++role)
                    if (p.resident_addresses[role] && !p.resident_addresses[role][expert])
                        missing = true;
            } else if (!resident_ready[expert])
                missing = true;
        }
        if (!__syncthreads_or(missing)) {
            if (!threadIdx.x) {
                // Clear every streamed consumer, including stale CPU masks and
                // operator payloads, without reading the unpublished packet.
                header = {0, 1, 0};
                auto* words = static_cast<std::uint64_t*>(p.snapshot);
                words[0] = words[1] = words[2] = words[3] = 0;
                auto* state = reinterpret_cast<MoeStagedCopyState*>(static_cast<unsigned char*>(p.snapshot) +
                                                                    moe_copy_packet_bytes(p.capacity));
                *state = MoeStagedCopyState{0, 3, 0, 3};
                if (p.device_groups)
                    p.device_groups[0].count = 0;
            }
            __syncthreads();
            stream_plan_detail::copy_consumers<OperatorPayload>(p, header);
            return;
        }
    }
    if (!threadIdx.x) {
        std::uint32_t packet_status;
        while (!(packet_status = detail::load_system_acquire(packet_ready)))
            detail::system_wait_pause();
        const auto final_status = packet_status == 1 ? detail::load_system_acquire(p.ready) : 2u;
        // Pending descriptors must not publish even the route-group count.
        stream_plan_detail::read_header(p, header, final_status != 0 && final_status != 1, final_status != 0);
        complete = header.abort ? 2 : final_status;
        auto* state = reinterpret_cast<MoeStagedCopyState*>(static_cast<unsigned char*>(p.snapshot) +
                                                            moe_copy_packet_bytes(p.capacity));
        *state = MoeStagedCopyState{0, complete, 0, complete};
        if (complete && p.device_groups)
            p.device_groups[0].count = header.abort ? 0 : header.group_count;
    }
    __syncthreads();
    stream_plan_detail::copy_descriptors(p, header);
    if (complete)
        stream_plan_detail::copy_consumers<OperatorPayload>(p, header);
}
} // namespace
template <class Id, bool Cached = false>
static bool launch_prepare_resident_routes(const std::uint64_t* mapped, std::uint64_t* device, const Id* ids,
                                           std::int64_t* wide_ids, std::int64_t slots, std::int64_t experts,
                                           int capacity, RouteGroup* groups, const std::uint32_t* admission_ready,
                                           std::uint64_t* start_clock, cudaStream_t stream,
                                           const std::uint64_t* upload_ready, const std::uint64_t* generation = nullptr,
                                           std::uint64_t* cached_generations = nullptr, RoutePublication publish = {}) {
    if (slots < 0 || experts < 0 ||
        (groups && (capacity <= 0 || capacity > int(sizeof(RouteGroup::slots) / sizeof(std::int32_t)))))
        throw std::invalid_argument("routed resident preparation geometry");
    cudaFuncAttributes attributes{};
    unsigned threads = 0;
    const auto function = route_tile(slots, [&]<int Words>() {
        threads = 32 * Words;
        return prepare_resident<Id, Cached, Words>;
    });
    const auto status = cudaFuncGetAttributes(&attributes, function);
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    if (slots > attributes.maxThreadsPerBlock)
        return false;
    if (!threads)
        threads = unsigned((slots + 31) / 32) * 32;
    if (threads > unsigned(attributes.maxThreadsPerBlock))
        return false;
    const int blocks = Cached && publish.ready && !admission_ready ? 2 : 1;
    function<<<blocks, threads, 0, stream>>>(mapped, device, ids, wide_ids, slots, experts, capacity, groups,
                                             admission_ready, start_clock, upload_ready, generation, cached_generations,
                                             publish);
    const auto launched = cudaGetLastError();
    if (launched != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(launched));
    if (tyloi::cuda::dispatch_trace::enabled())
        tyloi::cuda::dispatch_trace::record(
            stream, "gguf_resident_prepare", reinterpret_cast<const void*>(function),
            "slots=" + std::to_string(slots) + " groups=" + std::to_string(groups != nullptr) +
                " clock=" + std::to_string(start_clock != nullptr) +
                " layer_admission_guard=" + std::to_string(admission_ready != nullptr) +
                " widen_ids=" + std::to_string(wide_ids != nullptr) + " cached_views=" + std::to_string(Cached) +
                " publish_routes=" + std::to_string(publish.ready != nullptr) +
                " parallel_publish=" + std::to_string(blocks > 1));
    return true;
}

bool try_prepare_resident_routes(const std::uint64_t* mapped, std::uint64_t* device, const std::int64_t* ids,
                                 std::int64_t slots, std::int64_t experts, int capacity, RouteGroup* groups,
                                 const std::uint32_t* admission_ready, std::uint64_t* start_clock, cudaStream_t stream,
                                 const std::uint64_t* upload_ready) {
    return launch_prepare_resident_routes(mapped, device, ids, nullptr, slots, experts, capacity, groups,
                                          admission_ready, start_clock, stream, upload_ready);
}

bool try_prepare_resident_routes_cached(const std::uint64_t* mapped, std::uint64_t* device, const std::int64_t* ids,
                                        std::int64_t slots, std::int64_t experts, int capacity, RouteGroup* groups,
                                        cudaStream_t stream, const std::uint64_t* upload_ready,
                                        const std::uint64_t* generation, std::uint64_t* cached_generations,
                                        RoutePublication publish) {
    if (generation && cached_generations)
        return launch_prepare_resident_routes<std::int64_t, true>(
            mapped, device, ids, nullptr, slots, experts, capacity, groups, nullptr, nullptr, stream, upload_ready,
            generation, cached_generations, publish);
    return launch_prepare_resident_routes(mapped, device, ids, nullptr, slots, experts, capacity, groups, nullptr,
                                          nullptr, stream, upload_ready, nullptr, nullptr, publish);
}

bool try_prepare_resident_routes(const std::uint64_t* mapped, std::uint64_t* device, const std::int32_t* ids,
                                 std::int64_t* wide_ids, std::int64_t slots, std::int64_t experts, int capacity,
                                 RouteGroup* groups, cudaStream_t stream, const std::uint64_t* upload_ready,
                                 const std::uint64_t* generation, std::uint64_t* cached_generations,
                                 RoutePublication publish) {
    if (generation && cached_generations)
        return launch_prepare_resident_routes<std::int32_t, true>(
            mapped, device, ids, wide_ids, slots, experts, capacity, groups, nullptr, nullptr, stream, upload_ready,
            generation, cached_generations, publish);
    return launch_prepare_resident_routes(mapped, device, ids, wide_ids, slots, experts, capacity, groups, nullptr,
                                          nullptr, stream, upload_ready, nullptr, nullptr, publish);
}

template <class Id>
static void launch_resident_route_split(const std::uint64_t* mapped, const std::uint8_t* ready, std::uint64_t* device,
                                        const Id* ids, std::int64_t* wide_ids, int slots, std::int64_t experts,
                                        RouteGroup* resident, RouteGroup* streamed, std::uint32_t* masks,
                                        cudaStream_t stream, const std::uint64_t* admission_ready) {
    if (!ready || slots < 1 || slots > 32 || experts < 1)
        throw std::invalid_argument("routed single-row expert split geometry");
    split_resident_m1<Id><<<1, 32, 0, stream>>>(mapped, ready, device, ids, wide_ids, slots, experts, resident,
                                                streamed, masks, admission_ready);
    const auto result = cudaGetLastError();
    if (result != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(result));
    if (dispatch_trace::enabled())
        dispatch_trace::record(stream, "gguf_split_resident_m1", reinterpret_cast<const void*>(split_resident_m1<Id>),
                               "slots=" + std::to_string(slots) + " widen_ids=" + std::to_string(wide_ids != nullptr) +
                                   " layer_admission_guard=" + std::to_string(admission_ready != nullptr));
}

void split_resident_routes_m1(const std::uint64_t* mapped, const std::uint8_t* ready, std::uint64_t* device,
                              const std::int64_t* ids, int slots, std::int64_t experts, RouteGroup* resident,
                              RouteGroup* streamed, std::uint32_t* masks, cudaStream_t stream,
                              const std::uint64_t* admission_ready) {
    launch_resident_route_split(mapped, ready, device, ids, nullptr, slots, experts, resident, streamed, masks, stream,
                                admission_ready);
}

void split_resident_routes_m1(const std::uint64_t* mapped, const std::uint8_t* ready, std::uint64_t* device,
                              const std::int32_t* ids, std::int64_t* wide_ids, int slots, std::int64_t experts,
                              RouteGroup* resident, RouteGroup* streamed, std::uint32_t* masks, cudaStream_t stream,
                              const std::uint64_t* admission_ready) {
    launch_resident_route_split(mapped, ready, device, ids, wide_ids, slots, experts, resident, streamed, masks, stream,
                                admission_ready);
}

void snapshot_stream_plan(const StreamPlanSnapshot& p, cudaStream_t stream) {
    const auto launch = [&]<bool OperatorPayload>() {
        const auto kernel = snapshot_stream_plan_kernel<false, OperatorPayload>;
        kernel<<<1, 256, 0, stream>>>(p, {});
        const auto status = cudaGetLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        if (dispatch_trace::enabled())
            dispatch_trace::record(
                stream, "gguf_stream_plan_snapshot", reinterpret_cast<const void*>(kernel),
                "wait_and_metadata=1 address_snapshot=" + std::to_string(p.mapped_addresses != nullptr) +
                    " operator_payload=" + std::to_string(OperatorPayload) + " launches=1");
    };
    if (p.operator_payload.bytes) {
        if (!p.ready || !p.operator_payload.mapped || !p.operator_payload.device)
            throw std::invalid_argument("operator payload snapshot requires published source and destination");
        launch.template operator()<true>();
    } else
        launch.template operator()<false>();
}

void snapshot_staged_copy_plan(const StreamPlanSnapshot& p, const std::uint32_t* packet_ready, cudaStream_t stream) {
    snapshot_staged_copy_plan(p, packet_ready, nullptr, stream);
}

void snapshot_staged_copy_plan(const StreamPlanSnapshot& p, const std::uint32_t* packet_ready,
                               const std::uint8_t* resident_ready, cudaStream_t stream) {
    if (!p.ready || !packet_ready || !p.snapshot || !p.mapped || !p.cancelled)
        throw std::invalid_argument("copy publication requires packet and final readiness");
    if (p.operator_payload.bytes && (!p.operator_payload.mapped || !p.operator_payload.device))
        throw std::invalid_argument("operator payload snapshot requires published source and destination");
    const auto launch = [&]<bool OperatorPayload>() {
        const auto kernel = snapshot_staged_copy_plan_kernel<OperatorPayload>;
        kernel<<<1, 256, 0, stream>>>(p, packet_ready, resident_ready);
        const auto status = cudaGetLastError();
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
        if (dispatch_trace::enabled())
            dispatch_trace::record(stream, "routed_copy_plan_snapshot", reinterpret_cast<const void*>(kernel),
                                   "staged_copy_mode=1 operator_payload=" + std::to_string(OperatorPayload) +
                                       " resident_empty=" + std::to_string(resident_ready != nullptr) +
                                       " resident_device=" + std::to_string(p.resident_addresses[0] != nullptr) +
                                       " launches=1");
    };
    if (p.operator_payload.bytes)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
}
void snapshot_stream_plan(const StreamPlanSnapshot& p, const ResidentStreamPlan& resident, cudaStream_t stream) {
    // Operator payloads can describe arbitrary work, so expert residency alone
    // does not prove that the host has no plan to publish.
    if (p.operator_payload.bytes)
        return snapshot_stream_plan(p, stream);
    snapshot_stream_plan_kernel<true><<<1, 256, 0, stream>>>(p, resident);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    if (dispatch_trace::enabled())
        dispatch_trace::record(stream, "gguf_stream_plan_snapshot",
                               reinterpret_cast<const void*>(snapshot_stream_plan_kernel<true>),
                               "resident_only_bypass=1 wait_on_miss=1 address_tables=" +
                                   std::to_string(p.mapped_addresses ? p.address_tables : 0) + " launches=1");
}
template <class Id>
void snapshot_routed_addresses_impl(const std::uint64_t* mapped, std::uint64_t* device, const Id* ids,
                                    std::int64_t slots, std::int64_t experts, cudaStream_t stream,
                                    const std::uint32_t* admission_ready, int banks, const std::uint32_t* active_slots,
                                    const std::uint64_t* upload_ready, PublishedWords words) {
    if (banks < 1 || banks > 3)
        throw std::invalid_argument("invalid routed snapshot bank count");
    if (active_slots && (slots < 0 || slots > 32))
        throw std::invalid_argument("invalid routed snapshot slot mask");
    if (words.count < 0 || (words.count && (!words.mapped || !words.device || !admission_ready || active_slots)))
        throw std::invalid_argument("invalid routed snapshot control words");
    if (!slots)
        return;
    const auto launch = [&]<bool Masked, bool ControlWords = false>() {
        const auto function = snapshot_addresses<Id, Masked, ControlWords>;
        function<<<unsigned((slots + 127) / 128), 128, 0, stream>>>(
            mapped, device, ids, slots, experts, admission_ready, banks, active_slots, upload_ready, words);
        if (tyloi::cuda::dispatch_trace::enabled())
            tyloi::cuda::dispatch_trace::record(
                stream, "gguf_resident_snapshot", reinterpret_cast<const void*>(function),
                "slots=" + std::to_string(slots) + " layer_admission_guard=" +
                    std::to_string(admission_ready != nullptr) + " slot_mask=" + std::to_string(Masked));
    };
    if (words.count)
        launch.template operator()<false, true>();
    else if (active_slots)
        launch.template operator()<true>();
    else
        launch.template operator()<false>();
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
}

void snapshot_routed_addresses(const std::uint64_t* mapped, std::uint64_t* device, const std::int64_t* ids,
                               std::int64_t slots, std::int64_t experts, cudaStream_t stream,
                               const std::uint32_t* admission_ready, int banks, const std::uint32_t* active_slots,
                               const std::uint64_t* upload_ready, PublishedWords words) {
    snapshot_routed_addresses_impl(mapped, device, ids, slots, experts, stream, admission_ready, banks, active_slots,
                                   upload_ready, words);
}

void snapshot_routed_addresses(const std::uint64_t* mapped, std::uint64_t* device, const std::int32_t* ids,
                               std::int64_t slots, std::int64_t experts, cudaStream_t stream,
                               const std::uint32_t* admission_ready, int banks, const std::uint32_t* active_slots,
                               const std::uint64_t* upload_ready, PublishedWords words) {
    snapshot_routed_addresses_impl(mapped, device, ids, slots, experts, stream, admission_ready, banks, active_slots,
                                   upload_ready, words);
}

template <class Id>
static void submit_route_groups(const Id* ids, std::int64_t* wide_ids, std::int64_t slots, int tokens,
                                RouteGroup* groups, cudaStream_t stream) {
    if (slots < 0 || slots > INT_MAX || tokens <= 0 ||
        (slots && (!ids || !groups || (sizeof(Id) < sizeof(std::int64_t) && !wide_ids))))
        throw std::invalid_argument("invalid routed group geometry");
    if (!slots)
        return;
    unsigned threads = 0;
    const auto kernel = route_tile(slots, [&]<int Words>() {
        threads = Words ? 32 * Words : 128;
        return group_routes<Id, Words>;
    });
    const unsigned blocks = unsigned((slots + threads - 1) / threads);
    if (blocks > 1) {
        const auto status = cudaMemsetAsync(&groups[0].count, 0, sizeof(int), stream);
        if (status != cudaSuccess)
            throw std::runtime_error(cudaGetErrorString(status));
    }
    launch_dependent(true, kernel, blocks, threads, 0, stream, ids, wide_ids, slots, route_group_capacity(tokens),
                     groups);
    const auto status = cudaGetLastError();
    if (status != cudaSuccess)
        throw std::runtime_error(cudaGetErrorString(status));
    if (dispatch_trace::enabled())
        dispatch_trace::record(stream, "route_groups", reinterpret_cast<const void*>(kernel),
                               "slots=" + std::to_string(slots) + " widen_ids=" + std::to_string(wide_ids != nullptr) +
                                   " blocks=" + std::to_string(blocks));
}

void prepare_route_groups(const std::int64_t* ids, std::int64_t slots, int tokens, RouteGroup* groups,
                          cudaStream_t stream) {
    submit_route_groups(ids, nullptr, slots, tokens, groups, stream);
}

void prepare_route_groups(const std::int32_t* ids, std::int64_t* wide_ids, std::int64_t slots, int tokens,
                          RouteGroup* groups, cudaStream_t stream) {
    submit_route_groups(ids, wide_ids, slots, tokens, groups, stream);
}
} // namespace tyloi::cuda
