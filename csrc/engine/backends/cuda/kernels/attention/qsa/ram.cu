#include "ram.h"
#include <algorithm>
#include <climits>
#include <cstdint>
#include <limits>

namespace tyloinfer::qsa {
namespace {
__global__ void publish_indexer_request(const float* query, const std::int64_t* positions, std::size_t elements,
                                        int queries, float* mapped_query, std::int64_t* mapped_positions,
                                        std::uint32_t* ready) {
    for (std::size_t i = threadIdx.x; i < elements; i += blockDim.x)
        mapped_query[i] = query[i];
    for (int i = threadIdx.x; i < queries; i += blockDim.x)
        mapped_positions[i] = positions[i];
    __threadfence_system();
    __syncthreads();
    if (!threadIdx.x) {
        *reinterpret_cast<volatile std::uint32_t*>(ready) = 1;
        __threadfence_system();
    }
}

__global__ void import_indexer_selection(const SelectedBlock* mapped, SelectedBlock* output, int count) {
    const int at = blockIdx.x * blockDim.x + threadIdx.x;
    if (at < count)
        output[at] = mapped[at];
}

__global__ void publish_sources(RamBlockView* destination, const std::int32_t* ids, const RamBlockView* source,
                                int count, int capacity, TqBlockView* live) {
    const auto at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= count)
        return;
    const int id = ids[at];
    if (id < 0 || id >= capacity) {
        asm volatile("trap;");
        return;
    }
    const auto record = source[at];
    destination[id] = record;
    if (live)
        live[id] = record.image;
}
struct PublicationBatch {
    RamPublication updates[ram_inline_publication_capacity];
};
static_assert(sizeof(PublicationBatch) + 64 <= 4096);
__global__ void publish_batch(PublicationBatch batch, int count) {
    const int at = threadIdx.x;
    if (at < count) {
        const auto& update = batch.updates[at];
        *update.destination = update.image;
        if (update.live)
            *update.live = update.image.image;
    }
}
template <int Count> struct InlinePublication {
    RamBlockView images[Count];
    std::int32_t ids[Count];
};
static_assert(sizeof(InlinePublication<ram_inline_publication_capacity>) + 64 <= 4096);
template <int Count>
__global__ void publish_sources_inline(RamBlockView* destination, TqBlockView* live, InlinePublication<Count> records,
                                       int count) {
    const auto at = threadIdx.x;
    if (at < count) {
        const auto id = records.ids[at];
        const auto image = records.images[at];
        destination[id] = image;
        if (live)
            live[id] = image.image;
    }
}

__device__ void publish_append_record(RamBlockView* destination, const TqBlockView* live, std::int64_t start,
                                      std::int64_t id, unsigned fp16_bytes, unsigned affine8_bytes, int capacity) {
    if (start < 0 || id < 0 || id >= capacity) {
        asm volatile("trap;");
        return;
    }
    const auto image = live[id];
    const unsigned k = image.key_bits & 255u, v = image.value_bits & 255u;
    if ((k != 0 && k != 254) || (v != 0 && v != 254)) {
        asm volatile("trap;");
        return;
    }
    destination[id] = {image, k ? affine8_bytes : fp16_bytes, v ? affine8_bytes : fp16_bytes, ram_uncached_generation};
}
__global__ void publish_append(RamBlockView* destination, const TqBlockView* live, const std::int64_t* position,
                               std::int64_t host_position, int tokens, unsigned fp16_bytes, unsigned affine8_bytes,
                               int capacity) {
    const auto start = position ? *position : host_position;
    const auto id = start / 4 + std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (id < (start + tokens + 3) / 4)
        publish_append_record(destination, live, start, id, fp16_bytes, affine8_bytes, capacity);
}
__global__ void mark_first_use(const SelectedBlock* selected, std::uint32_t* first, int count, int capacity,
                               std::uint64_t* frame = nullptr) {
    const auto at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (!at && frame)
        atomicAdd(reinterpret_cast<unsigned long long*>(frame), 1ULL);
    if (at >= count)
        return;
    const auto s = selected[at];
    if (s.id >= 0 && s.id < capacity && s.token_mask)
        atomicMin(first + s.id, unsigned(at));
}

template <bool Warp = false> __device__ void copy_image(std::uint8_t* out, const std::uint8_t* in, unsigned bytes) {
    const unsigned thread = Warp ? threadIdx.x & 31 : threadIdx.x, threads = Warp ? 32 : blockDim.x;
    // Archives can have only byte alignment. Aligned images use coalesced
    // vector reads; the remaining bytes never read beyond the source image.
    if (((reinterpret_cast<std::uintptr_t>(out) | reinterpret_cast<std::uintptr_t>(in)) & 15u) == 0) {
        for (std::size_t at = thread * 16; at + 16 <= bytes; at += threads * 16)
            *reinterpret_cast<uint4*>(out + at) = __ldg(reinterpret_cast<const uint4*>(in + at));
        const std::size_t tail = bytes & ~15u;
        for (std::size_t at = tail + thread; at < bytes; at += threads)
            out[at] = in[at];
    } else {
        for (std::size_t at = thread; at < bytes; at += threads)
            out[at] = in[at];
    }
}

__global__ void reset_cache_slots(RamCacheSlot* slots, int count) {
    const auto at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at < count)
        slots[at] = RamCacheSlot{};
}

template <bool Dynamic = false>
__global__ void initialize_staging(std::uint32_t* first, int capacity, RamStageCache cache, std::uint64_t* copied,
                                   std::uint64_t* hits, const RamStageCache* device_cache = nullptr) {
    if constexpr (Dynamic)
        cache = *device_cache;
    const auto at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at < capacity)
        first[at] = UINT_MAX;
    if (at < cache.sets)
        cache.locks[at] = 0;
    if (!at) {
        if (cache.frame)
            ++*cache.frame;
        if (copied)
            *copied = 0;
        if (hits)
            *hits = 0;
    }
}

template <bool Resume = false, bool Dynamic = false, bool Unique = false>
__global__ void bucket_cached_hits(const RamBlockView* source, const SelectedBlock* selected, std::uint32_t* first,
                                   TqBlockView* output, int count, int capacity, std::size_t stride,
                                   RamStageCache cache, std::uint64_t* hits,
                                   const RamStageCache* device_cache = nullptr) {
    if constexpr (Dynamic)
        cache = *device_cache;
    const int lane = threadIdx.x & 31;
    const auto at = std::int64_t(blockIdx.x) * (blockDim.x / 32) + threadIdx.x / 32;
    if (at >= count)
        return;
    const auto s = selected[at];
    if (s.id < 0 || s.id >= capacity || !s.token_mask) {
        if constexpr (Unique)
            if (!lane)
                output[at] = {};
        return;
    }
    if constexpr (Unique) {
        if (!cache.sets)
            return;
    } else {
        unsigned claimed = 0;
        if (!lane) {
            if constexpr (Resume)
                claimed = first[s.id] == unsigned(at) && !output[at].key;
            else
                claimed = atomicCAS(first + s.id, UINT_MAX, unsigned(at)) == UINT_MAX;
        }
        if (!__shfl_sync(0xffffffff, claimed, 0))
            return;
    }
    const auto record = source[s.id];
    const auto extent = (std::size_t(record.key_bytes) + 15u) & ~std::size_t(15u);
    if (extent + record.value_bytes > stride) {
        asm volatile("trap;");
        return;
    }
    const int set = int(ram_cache_set(unsigned(s.id), unsigned(cache.sets), cache.owner)), base = set * ram_cache_ways;
    bool match = false;
    if (record.generation != ram_uncached_generation && lane < ram_cache_ways) {
        const auto id = __ldcg(&cache.slots[base + lane].id);
        const auto generation =
            __ldcg(reinterpret_cast<const unsigned long long*>(&cache.slots[base + lane].generation));
        const auto owner = __ldcg(reinterpret_cast<const unsigned long long*>(&cache.slots[base + lane].owner));
        match = id == s.id && generation == record.generation && owner == cache.owner;
    }
    const unsigned found = __ballot_sync(0xffffffff, match);
    if (found) {
        if (match)
            cache.slots[base + lane].last_frame = *cache.frame;
        if (!lane) {
            const auto* key = cache.payload + std::size_t(base + __ffs(found) - 1) * cache.slot_bytes;
            output[at] = {key, key + extent, record.image.key_bits, record.image.value_bits};
            if (hits)
                atomicAdd(reinterpret_cast<unsigned long long*>(hits), 1ULL);
        }
    } else if (!lane) {
        const auto next = atomicExch(cache.locks + set, unsigned(at) + 1);
        output[at].key = reinterpret_cast<const std::uint8_t*>(std::uintptr_t(next));
    }
}

__device__ int reserve_cache_slot(const RamStageCache& cache, int set, std::uint64_t frame, int width) {
    const int lane = threadIdx.x & 31, base = set * ram_cache_ways;
    int id = -1, slot = -1;
    unsigned long long generation = 0, last = 0, owner = 0;
    if (lane < ram_cache_ways) {
        id = __ldcg(&cache.slots[base + lane].id);
        last = __ldcg(reinterpret_cast<const unsigned long long*>(&cache.slots[base + lane].last_frame));
    }
    // The preceding hit bucket marks every selected owner with this frame.
    // Newly copied images use the same frame, including across SSD hydration.
    const bool eligible = lane < ram_cache_ways && last != frame;
    const unsigned empty = __ballot_sync(0xffffffff, eligible && id < 0);
    if (width > 1) {
        const unsigned available = __ballot_sync(0xffffffff, eligible);
        const unsigned group = ((1u << width) - 1u) << lane;
        const bool candidate = lane < ram_cache_ways && lane % width == 0 && (available & group) == group;
        auto newest = last;
        for (int offset = 1; offset < width; offset *= 2)
            newest = max(newest, __shfl_down_sync(0xffffffff, newest, offset));
        unsigned rank = candidate ? ((empty & group) == group ? 0u : 1u) : 2u;
        unsigned way = candidate ? unsigned(lane) : UINT_MAX;
        auto age = candidate ? newest : ~0ULL;
#pragma unroll
        for (int offset = ram_cache_ways / 2; offset; offset /= 2) {
            const auto other_rank = __shfl_down_sync(0xffffffff, rank, offset);
            const auto other_age = __shfl_down_sync(0xffffffff, age, offset);
            const auto other_way = __shfl_down_sync(0xffffffff, way, offset);
            if (other_rank < rank ||
                (other_rank == rank &&
                 (other_age < age || (other_age == age && (rank == 0 ? other_way > way : other_way < way))))) {
                rank = other_rank;
                age = other_age;
                way = other_way;
            }
        }
        way = __shfl_sync(0xffffffff, way, 0);
        slot = way == UINT_MAX ? -1 : base + int(way);
    } else {
        // Match serial LRU ties: the last empty way wins; occupied ways prefer
        // the oldest frame, then the first way. Check all ways in parallel.
        if (empty)
            slot = base + 31 - __clz(empty);
        else {
            unsigned way = eligible && id >= 0 && last != ~0ULL ? unsigned(lane) : UINT_MAX;
            auto oldest = way == UINT_MAX ? ~0ULL : last;
#pragma unroll
            for (int offset = ram_cache_ways / 2; offset; offset /= 2) {
                const auto other = __shfl_down_sync(0xffffffff, oldest, offset);
                const auto other_way = __shfl_down_sync(0xffffffff, way, offset);
                if (other < oldest || (other == oldest && other_way < way)) {
                    oldest = other;
                    way = other_way;
                }
            }
            way = __shfl_sync(0xffffffff, way, 0);
            slot = way == UINT_MAX ? -1 : base + int(way);
        }
    }
    if (slot >= 0) {
        if (lane < ram_cache_ways) {
            generation = __ldcg(reinterpret_cast<const unsigned long long*>(&cache.slots[base + lane].generation));
            owner = __ldcg(reinterpret_cast<const unsigned long long*>(&cache.slots[base + lane].owner));
        }
        // Evict an overlapping image as a whole. Leaving one of its other
        // ways behind would let a later lookup mistake a fragment for a hit.
        bool victim = false;
        for (int at = 0; at < width; ++at) {
            const int id_to_evict = __shfl_sync(0xffffffff, id, slot - base + at);
            const auto version = __shfl_sync(0xffffffff, generation, slot - base + at);
            const auto owner_to_evict = __shfl_sync(0xffffffff, owner, slot - base + at);
            victim |= id_to_evict >= 0 && id == id_to_evict && generation == version && owner == owner_to_evict;
        }
        if (lane < ram_cache_ways && victim)
            cache.slots[base + lane] = RamCacheSlot{};
        __syncwarp();
    }
    return slot;
}

template <int Step, bool Unique>
__device__ void stage_selected_impl(const RamBlockView* source, const SelectedBlock* selected,
                                    const std::uint32_t* first, TqBlockView* output, std::uint8_t* arena,
                                    std::size_t stride, int count, int capacity, std::uint64_t* bytes);

template <bool AllowMissing = false, bool Dynamic = false, bool Unique = false, bool Deferred = false>
__global__ void stage_cache_misses(const RamBlockView* source, const SelectedBlock* selected, TqBlockView* output,
                                   std::uint8_t* arena, std::size_t stride, RamStageCache cache, std::uint64_t* copied,
                                   const RamStageCache* device_cache = nullptr, int count = 0, int capacity = 0) {
    if constexpr (Dynamic)
        cache = *device_cache;
    if constexpr (Unique)
        if (!cache.sets) {
            stage_selected_impl<0, true>(source, selected, nullptr, output, arena, stride, count, capacity, copied);
            return;
        }
    const auto frame = *cache.frame;
    __shared__ RamBlockView record;
    __shared__ TqBlockView destination;
    __shared__ int slot, slot_width;
    __shared__ unsigned next;
    // One complete CTA owns each set. Its warps cooperate on the payload,
    // preserving enough outstanding reads even for a small packed cache.
    // Set ownership keeps the LRU deterministic and needs no inter-CTA lock.
    for (std::int64_t set = blockIdx.x; set < cache.sets; set += gridDim.x) {
        auto link = cache.locks[set];
        while (link) {
            const auto at = std::int64_t(link) - 1;
            const auto s = selected[at];
            if (threadIdx.x < 32) {
                const auto local_record = source[s.id];
                const auto extent = (std::size_t(local_record.key_bytes) + 15u) & ~std::size_t(15u);
                if (extent + local_record.value_bytes > stride) {
                    asm volatile("trap;");
                    return;
                }
                int chosen = -1;
                int width = 1;
                while (width < ram_cache_ways && extent + local_record.value_bytes > cache.slot_bytes * width)
                    width *= 2;
                if (local_record.image.key && local_record.image.value &&
                    local_record.generation != ram_uncached_generation &&
                    extent + local_record.value_bytes <= cache.slot_bytes * width)
                    chosen = reserve_cache_slot(cache, int(set), frame, width);
                if (!threadIdx.x) {
                    next = unsigned(reinterpret_cast<std::uintptr_t>(output[at].key));
                    record = local_record;
                    slot = chosen;
                    slot_width = width;
                    if (!record.image.key || !record.image.value) {
                        if constexpr (AllowMissing)
                            destination = {};
                        else {
                            asm volatile("trap;");
                            return;
                        }
                    } else {
                        auto* key = slot < 0 ? arena + std::size_t(at) * stride
                                             : cache.payload + std::size_t(slot) * cache.slot_bytes;
                        destination = {key, key + extent, record.image.key_bits, record.image.value_bits};
                    }
                }
            }
            __syncthreads();
            const auto following = next;
            if constexpr (!Deferred)
                if (destination.key) {
                    copy_image(const_cast<std::uint8_t*>(destination.key), record.image.key, record.key_bytes);
                    copy_image(const_cast<std::uint8_t*>(destination.value), record.image.value, record.value_bytes);
                    __syncthreads();
                }
            if (!threadIdx.x) {
                output[at] = destination;
                // Cache/arena destinations are 16-byte aligned. The transient
                // low bit marks a planned copy; the following kernel clears
                // it before any attention reader can observe these views.
                if constexpr (Deferred)
                    if (destination.key)
                        output[at].key = reinterpret_cast<const std::uint8_t*>(
                            reinterpret_cast<std::uintptr_t>(destination.key) | 1u);
                if (destination.key) {
                    if (slot >= 0)
                        for (int way = 0; way < slot_width; ++way)
                            cache.slots[slot + way] = {s.id, record.generation, frame, cache.owner};
                    if (copied)
                        atomicAdd(reinterpret_cast<unsigned long long*>(copied),
                                  static_cast<unsigned long long>(record.key_bytes) + record.value_bytes);
                }
            }
            // Capture the next link before any warp overwrites shared state.
            __syncthreads();
            link = following;
        }
    }
}

// A window uses at most 32768 selections. Keep the copy flag in its owner
// table so every block can read the final image descriptor concurrently.
constexpr unsigned copy_image_bit = 1u << 31;

// Resolve a selected window cooperatively, then copy independent PCIe
// images in parallel. The directory avoids scanning hash ways on every hit.
template <bool Multi>
__global__ __launch_bounds__(1024) void plan_fixed_cache(RamBlockView* source, const SelectedBlock* selected,
                                                         TqBlockView* output, std::uint8_t* arena, int count,
                                                         int capacity, std::size_t stride,
                                                         const RamStageCache* descriptor, std::int32_t* directory,
                                                         std::uint64_t* copied, std::uint64_t* hits,
                                                         RamStageAppend append, std::uint32_t* owners) {
    // A single query owns one selection per thread. Its slot lookup can
    // overlap append publication, which changes sources but not the directory.
    const int tid = threadIdx.x;
    SelectedBlock first{};
    int first_slot = -1;
    if constexpr (!Multi)
        if (tid < count) {
            first = selected[tid];
            if (first.id >= 0 && first.id < capacity && first.token_mask)
                first_slot = directory[first.id];
        }
    const auto cache = *descriptor;
    // A fixed image occupies one slot. All selected hits are protected before
    // allocating any miss, including hits belonging to preceding layer calls.
    if (cache.sets && (!cache.slot_bytes || !cache.locks || !cache.frame || !cache.slots || !cache.payload ||
                       std::size_t(cache.sets) * ram_cache_ways > cache.payload_bytes / cache.slot_bytes)) {
        asm volatile("trap;");
        return;
    }
    auto* hand = cache.locks;
    // Cache admission consumes the same descriptors as the initial lookup.
    // Keep them on chip rather than chasing selected -> source a second time.
    __shared__ int miss[1024], ids[1024], requested, cut;
    __shared__ std::uint64_t generation[1024];
    __shared__ unsigned bytes[1024], key_bits[1024], value_bits[1024];
    __shared__ int populations[32];
    __shared__ std::uint64_t frame;
    __shared__ unsigned revisit;
    if (!tid) {
        requested = 0;
        if (copied)
            *copied = 0;
        if (hits)
            *hits = 0;
    }
    if (tid == 32) {
        // Reserve a separate warp for the clock and read both counters together.
        // Collisions affect eviction age only; hits still check the full owner.
        auto* last = cache.owner && cache.sets > 1 ? hand + 1 + cache.owner % unsigned(cache.sets - 1) : nullptr;
        const unsigned prior = last ? *last : 0;
        const auto current = cache.frame ? ++*cache.frame : 1;
        frame = current;
        revisit = last ? unsigned(current) - prior : 1;
        if (last)
            *last = unsigned(current);
    }
    if (append.tokens) {
        const auto start = append.position ? *append.position : append.host_position;
        for (auto id = start / 4 + tid; id < (start + append.tokens + 3) / 4; id += blockDim.x)
            publish_append_record(source, append.live, start, id, append.fp16_bytes, append.affine8_bytes, capacity);
    }
    if constexpr (Multi) {
        // Choose one owner for every selected image. Only valid ids in this
        // window are read, so the scratch directory needs no capacity-wide reset.
        for (int at = tid; at < count; at += blockDim.x) {
            const auto item = selected[at];
            if (item.id >= 0 && item.id < capacity && item.token_mask)
                atomicExch(owners + item.id, unsigned(at));
        }
    }
    const auto generation_at = [&](int slot, int id) {
        if (slot < 0 || slot >= cache.sets * ram_cache_ways)
            return ram_uncached_generation;
        const auto& entry = cache.slots[slot];
        return entry.id == id && entry.owner == cache.owner ? entry.generation : ram_uncached_generation;
    };
    auto first_generation = ram_uncached_generation;
    if constexpr (!Multi)
        first_generation = generation_at(first_slot, first.id);
    // Source reads must use the newly published generation, including on replay.
    __syncthreads();
    for (int at = tid; at < (Multi ? count : min(count, 1024)); at += 1024) {
        const auto item = Multi ? selected[at] : first;
        if (item.id < 0 || item.id >= capacity || !item.token_mask)
            output[at] = {};
        else {
            if constexpr (Multi) {
                // The owner may already have marked a miss while other warps
                // are still checking this ID. Its index never changes.
                if ((atomicAdd(owners + item.id, 0u) & ~copy_image_bit) != unsigned(at))
                    continue;
            }
            const auto record = source[item.id];
            const auto extent = (std::size_t(record.key_bytes) + 15) & ~std::size_t(15);
            if (extent + record.value_bytes > stride) {
                asm volatile("trap;");
                return;
            }
            const int sl = Multi ? directory[item.id] : first_slot;
            const auto version = Multi ? generation_at(sl, item.id) : first_generation;
            const bool cached = version != ram_uncached_generation && version == record.generation;
            if (cached) {
                cache.slots[sl].last_frame = frame;
                const auto* key = cache.payload + std::size_t(sl) * cache.slot_bytes;
                output[at] = {key, key + extent, record.image.key_bits, record.image.value_bits};
                if (hits)
                    atomicAdd(reinterpret_cast<unsigned long long*>(hits), 1ULL);
            } else if (record.generation == ram_uncached_generation &&
                       !(reinterpret_cast<std::uintptr_t>(record.image.key) & 15u)) {
                // The device append is owned by this serialized window. It
                // changes on replay and must not become a persistent cache hit.
                if (!record.image.key || !record.image.value) {
                    asm volatile("trap;");
                    return;
                }
                output[at] = record.image;
            } else {
                if (!record.image.key || !record.image.value) {
                    asm volatile("trap;");
                    return;
                }
                auto* key = arena + std::size_t(at) * stride;
                if constexpr (Multi)
                    atomicOr(owners + item.id, copy_image_bit);
                output[at] = {Multi ? key
                                    : reinterpret_cast<const std::uint8_t*>(reinterpret_cast<std::uintptr_t>(key) | 1),
                              key + extent, record.image.key_bits, record.image.value_bits};
                if (copied)
                    atomicAdd(reinterpret_cast<unsigned long long*>(copied),
                              static_cast<unsigned long long>(record.key_bytes) + record.value_bytes);
                if (cache.sets && record.generation != ram_uncached_generation &&
                    extent + record.value_bytes <= cache.slot_bytes) {
                    const int slot = atomicAdd(&requested, 1);
                    if (!Multi || slot < 1024) {
                        miss[slot] = at;
                        ids[slot] = item.id;
                        generation[slot] = record.generation;
                        bytes[slot] = record.key_bytes;
                        key_bits[slot] = record.image.key_bits;
                        value_bits[slot] = record.image.value_bits;
                    }
                }
            }
        }
    }
    __syncthreads();
    // Extra misses already have transient arena slots. Admit at most one
    // page per window, after marking hits from every query as protected.
    const int need = Multi ? min(requested, 1024) : requested;
    if (!need)
        return;
    // Fixed slots never become empty except at cache reset. Remember a
    // completed empty-slot sweep in the high bit of the existing clock hand;
    // a full cache can then start at the age pass without rescanning all slots.
    // Reset clears this bit together with the hand, and no extra cache storage
    // or replacement-policy change is needed. Slot indices fit in 31 bits.
    constexpr unsigned full_bit = 1u << 31;
    int placed = 0;
    const int slots = cache.sets * ram_cache_ways;
    const unsigned state = slots ? *hand : 0;
    bool full = state & full_bit;
    int cursor = slots ? int((state & ~full_bit) % unsigned(slots)) : 0;
    // Keep blocks through the owner's next visit. Once full, inspect one
    // page of candidates and stage excess misses transiently. An unbounded
    // sweep would cycle the entire pool before earlier layers can reuse it.
    const int limit = full ? min(1024, slots) : slots;
    for (int scanned = 0; scanned < limit && placed < need; scanned += 1024) {
        const int active = min(1024, slots - scanned);
        const int at = tid < slots - cursor ? cursor + tid : tid - (slots - cursor);
        bool eligible = false;
        if (tid < active) {
            const auto entry = cache.slots[at];
            eligible = full ? frame - entry.last_frame > revisit : entry.id < 0;
        }
        // Each warp scans the same 32 counts. Its inclusive prefix minus
        // eligible lanes at and after this lane is the exclusive slot rank.
        const int lane = tid % 32, warp = tid / 32;
        const unsigned mask = __ballot_sync(0xffffffffu, eligible);
        if (!lane)
            populations[warp] = __popc(mask);
        __syncthreads();
        int prefix = populations[lane];
#pragma unroll
        for (int delta = 1; delta < 32; delta *= 2) {
            const int add = __shfl_up_sync(0xffffffffu, prefix, delta);
            if (lane >= delta)
                prefix += add;
        }
        const int total = __shfl_sync(0xffffffffu, prefix, 31);
        const int rank = __shfl_sync(0xffffffffu, prefix, warp) - __popc(mask & (0xffffffffu << lane));
        const int remaining = need - placed;
        if (eligible && rank == remaining - 1)
            cut = tid + 1;
        if (eligible && rank < remaining) {
            const int j = placed + rank;
            const auto extent = (std::size_t(bytes[j]) + 15) & ~std::size_t(15);
            auto* key = cache.payload + std::size_t(at) * cache.slot_bytes;
            output[miss[j]] = {Multi ? key
                                     : reinterpret_cast<const std::uint8_t*>(reinterpret_cast<std::uintptr_t>(key) | 1),
                               key + extent, key_bits[j], value_bits[j]};
            cache.slots[at] = {ids[j], generation[j], frame, cache.owner};
            directory[ids[j]] = at;
        }
        if (scanned + active == slots && total <= remaining)
            full = true;
        __syncthreads();
        const int advance = total >= remaining ? cut : active;
        cursor = advance < slots - cursor ? cursor + advance : advance - (slots - cursor);
        placed += min(total, remaining);
    }
    if (!tid && slots)
        *hand = unsigned(cursor) | (full ? full_bit : 0u);
}

template <bool Paired, bool Multi = false>
__global__ void copy_planned_images(const RamBlockView* source, const SelectedBlock* selected, TqBlockView* output,
                                    int count, const std::uint32_t* owners = nullptr, int capacity = 0) {
    const int at = blockIdx.x;
    if (at >= count)
        return;
    if constexpr (Multi) {
        const auto item = selected[at];
        if (item.id < 0 || item.id >= capacity || !item.token_mask)
            return;
        const auto entry = owners[item.id], owner = entry & ~copy_image_bit;
        if (owner != unsigned(at)) {
            if (!threadIdx.x)
                output[at] = output[owner];
            return;
        }
        if (!(entry & copy_image_bit))
            return;
    }
    const auto view = output[at];
    const auto address = reinterpret_cast<std::uintptr_t>(view.key);
    if constexpr (!Multi)
        if (!(address & 1u))
            return;
    const auto record = source[selected[at].id];
    auto* key = reinterpret_cast<std::uint8_t*>(address & ~std::uintptr_t(1));
    if constexpr (Paired) {
        if (threadIdx.x < 32)
            copy_image<true>(key, record.image.key, record.key_bytes);
        else
            copy_image<true>(const_cast<std::uint8_t*>(view.value), record.image.value, record.value_bytes);
    } else {
        copy_image(key, record.image.key, record.key_bytes);
        copy_image(const_cast<std::uint8_t*>(view.value), record.image.value, record.value_bytes);
    }
    if constexpr (!Multi) {
        __syncthreads();
        if (!threadIdx.x)
            output[at].key = key;
    }
}

__global__ void collect_missing(const RamBlockView* source, const SelectedBlock* selected, const std::uint32_t* first,
                                std::int32_t* missing, int* missing_count, int total, int capacity, RamStageCache cache,
                                const RamStageCache* device_cache = nullptr) {
    if (device_cache)
        cache = *device_cache;
    const auto at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= total)
        return;
    const auto s = selected[at];
    if (s.id < 0 || s.id >= capacity || !s.token_mask || first[s.id] != unsigned(at))
        return;
    const auto record = source[s.id];
    if (record.image.key && record.image.value)
        return;
    if (cache.sets && record.generation != ram_uncached_generation) {
        const int base = int(ram_cache_set(unsigned(s.id), unsigned(cache.sets), cache.owner)) * ram_cache_ways;
        for (int way = 0; way < ram_cache_ways; ++way)
            if (cache.slots[base + way].id == s.id && cache.slots[base + way].generation == record.generation &&
                cache.slots[base + way].owner == cache.owner)
                return;
    }
    missing[atomicAdd(missing_count, 1)] = s.id;
}

__global__ void resolve_cached_views(const SelectedBlock* selected, const std::uint32_t* first, TqBlockView* output,
                                     int total, int capacity) {
    const auto at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at >= total)
        return;
    const auto s = selected[at];
    if (s.id < 0 || s.id >= capacity || !s.token_mask)
        output[at] = TqBlockView{};
    else if (first[s.id] != unsigned(at))
        output[at] = output[first[s.id]];
}

bool valid_cache(const RamStageCache& c) {
    return c.sets > 0 && c.sets <= INT_MAX / ram_cache_ways && c.slots && c.locks && c.frame && c.payload &&
           c.slot_bytes && !(c.slot_bytes & 15u) && !(reinterpret_cast<std::uintptr_t>(c.payload) & 15u) &&
           c.slot_bytes <= std::numeric_limits<std::size_t>::max() / std::size_t(c.sets) / ram_cache_ways &&
           c.payload_bytes >= c.slot_bytes * std::size_t(c.sets) * ram_cache_ways;
}

template <int Step, bool Unique>
__device__ void stage_selected_impl(const RamBlockView* source, const SelectedBlock* selected,
                                    const std::uint32_t* first, TqBlockView* output, std::uint8_t* arena,
                                    std::size_t stride, int count, int capacity, std::uint64_t* bytes) {
    for (std::int64_t at = blockIdx.x; at < count; at += gridDim.x) {
        const auto s = selected[at];
        if (s.id < 0 || s.id >= capacity || !s.token_mask) {
            if (!threadIdx.x)
                output[at] = TqBlockView{};
            continue;
        }
        if constexpr (Step == 2)
            if (output[at].key)
                continue;
        const auto record = source[s.id];
        const std::size_t key_extent = (std::size_t(record.key_bytes) + 15u) & ~std::size_t(15u);
        if constexpr (Step == 1)
            if (!record.image.key || !record.image.value) {
                if (!threadIdx.x)
                    output[at] = {};
                continue;
            }
        if (std::uint64_t(key_extent) + record.value_bytes > stride || !record.image.key || !record.image.value) {
            // Publishing an incomplete resident image violates the same
            // invariant as tq_snapshot_blocks; never silently use zero KV.
            asm volatile("trap;");
            return;
        }
        const unsigned slot = Unique ? unsigned(at) : first[s.id];
        auto* key = arena + std::size_t(slot) * stride;
        auto* value = key + key_extent;
        if (!threadIdx.x)
            output[at] = {key, value, record.image.key_bits, record.image.value_bits};
        if (slot != unsigned(at))
            continue;
        copy_image(key, record.image.key, record.key_bytes);
        copy_image(value, record.image.value, record.value_bytes);
        if (!threadIdx.x && bytes)
            atomicAdd(reinterpret_cast<unsigned long long*>(bytes),
                      static_cast<unsigned long long>(record.key_bytes) + record.value_bytes);
    }
}

template <int Step = 0, bool Unique = false>
__global__ void stage_selected(const RamBlockView* source, const SelectedBlock* selected, const std::uint32_t* first,
                               TqBlockView* output, std::uint8_t* arena, std::size_t stride, int count, int capacity,
                               std::uint64_t* bytes) {
    stage_selected_impl<Step, Unique>(source, selected, first, output, arena, stride, count, capacity, bytes);
}

int staging_ctas(int count, int* result) {
    // Bound outstanding PCIe reads using the actual GPU's resources.
    // Cache the query on each worker; a device change refreshes it.
    static thread_local int cached_device = -1, cached_sms = 0;
    int device = 0;
    auto error = cudaGetDevice(&device);
    if (error != cudaSuccess)
        return error;
    if (device != cached_device) {
        error = cudaDeviceGetAttribute(&cached_sms, cudaDevAttrMultiProcessorCount, device);
        if (error != cudaSuccess)
            return error;
        cached_device = device;
    }
    *result = int(std::min<std::int64_t>(count, 4LL * cached_sms));
    return cudaSuccess;
}
} // namespace

int tq_stage_ram_selected(const RamBlockView* sources, int capacity, const SelectedBlock* selected, int queries,
                          int count, std::uint32_t* first, TqBlockView* output, void* arena, std::size_t arena_bytes,
                          std::size_t stride, std::uint64_t* copied_bytes, cudaStream_t stream) {
    if (queries < 0 || count < 0 || capacity < 0)
        return cudaErrorInvalidValue;
    if (!queries || !count)
        return cudaSuccess;
    if (!sources || !selected || (!first && queries != 1) || !output || !arena || !capacity || !stride ||
        (stride & 15u) || (reinterpret_cast<std::uintptr_t>(arena) & 15u) || queries > INT_MAX / count)
        return cudaErrorInvalidValue;
    const int total = queries * count;
    if (stride > std::numeric_limits<std::size_t>::max() / std::size_t(total) ||
        arena_bytes < std::size_t(total) * stride)
        return cudaErrorInvalidValue;
    int ctas = 0;
    auto error = staging_ctas(total, &ctas);
    if (error != cudaSuccess)
        return error;
    if (first) {
        error = cudaMemsetAsync(first, 0xff, std::size_t(capacity) * sizeof(*first), stream);
        if (error != cudaSuccess)
            return error;
    }
    if (copied_bytes) {
        error = cudaMemsetAsync(copied_bytes, 0, sizeof(*copied_bytes), stream);
        if (error != cudaSuccess)
            return error;
    }
    auto* bytes = static_cast<std::uint8_t*>(arena);
    if (first) {
        mark_first_use<<<unsigned((std::int64_t(total) + 255) / 256), 256, 0, stream>>>(selected, first, total,
                                                                                        capacity);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        stage_selected<>
            <<<ctas, 128, 0, stream>>>(sources, selected, first, output, bytes, stride, total, capacity, copied_bytes);
    } else {
        stage_selected<0, true><<<ctas, 128, 0, stream>>>(sources, selected, nullptr, output, bytes, stride, total,
                                                          capacity, copied_bytes);
    }
    return cudaGetLastError();
}

namespace {
__global__ void mark_prefill_blocks(const SelectedBlock* selected, int entries, int count, int recall_rows,
                                    int complete_blocks, int words, std::uint32_t* bitmaps) {
    const auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i >= entries)
        return;
    const auto block = selected[i];
    if (block.token_mask && block.id >= 0 && block.id < complete_blocks) {
        const auto window = i / count / recall_rows;
        atomicOr(bitmaps + window * words + block.id / 32, 1u << (block.id % 32));
    }
}

__global__ void reduce_prefill_blocks(const std::uint32_t* bitmaps, int words, int windows, std::uint32_t* result) {
    const auto word = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (word >= words)
        return;
    std::uint32_t combined = 0, reads = 0;
    for (int window = 0; window < windows; ++window) {
        const auto mask = bitmaps[std::int64_t(window) * words + word];
        combined |= mask;
        reads += __popc(mask);
    }
    result[word] = combined;
    result[words + word] = reads;
}

__global__ void publish_prefill_blocks(TqBlockView* destination, const IndexedTqBlockView* records, int count) {
    const auto i = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (i < count)
        destination[records[i].id] = records[i].view;
}
} // namespace

int tq_mark_prefill_blocks(const SelectedBlock* selected, int queries, int count, int recall_rows, int complete_blocks,
                           std::uint32_t* bitmaps, cudaStream_t stream) {
    if (!selected || queries <= 0 || count <= 0 || queries > INT_MAX / count || recall_rows <= 0 ||
        complete_blocks <= 0 || !bitmaps)
        return cudaErrorInvalidValue;
    const int entries = queries * count, words = int((std::int64_t(complete_blocks) + 31) / 32);
    mark_prefill_blocks<<<unsigned((std::int64_t(entries) + 255) / 256), 256, 0, stream>>>(
        selected, entries, count, recall_rows, complete_blocks, words, bitmaps);
    return cudaGetLastError();
}

int tq_reduce_prefill_blocks(const std::uint32_t* bitmaps, int words, int windows, std::uint32_t* result,
                             cudaStream_t stream) {
    if (!bitmaps || words <= 0 || windows <= 0 || !result)
        return cudaErrorInvalidValue;
    reduce_prefill_blocks<<<unsigned((std::int64_t(words) + 255) / 256), 256, 0, stream>>>(bitmaps, words, windows,
                                                                                           result);
    return cudaGetLastError();
}

int tq_publish_prefill_blocks(TqBlockView* destination, const IndexedTqBlockView* records, int count,
                              cudaStream_t stream) {
    if (!destination || !records || count <= 0)
        return cudaErrorInvalidValue;
    publish_prefill_blocks<<<unsigned((std::int64_t(count) + 255) / 256), 256, 0, stream>>>(destination, records,
                                                                                            count);
    return cudaGetLastError();
}

int tq_publish_ram_batch(const RamPublication* updates, int count, cudaStream_t stream) {
    if (count < 0 || count > ram_inline_publication_capacity || (count && !updates))
        return cudaErrorInvalidValue;
    if (!count)
        return cudaSuccess;
    PublicationBatch batch{};
    for (int i = 0; i < count; ++i) {
        if (!updates[i].destination)
            return cudaErrorInvalidValue;
        batch.updates[i] = updates[i];
    }
    publish_batch<<<1, 32, 0, stream>>>(batch, count);
    return cudaGetLastError();
}
int tq_publish_ram_sources_inline(RamBlockView* sources, int capacity, const std::int32_t* host_ids,
                                  const RamBlockView* host_images, int count, cudaStream_t stream, TqBlockView* live) {
    if (count < 0 || count > ram_inline_publication_capacity || capacity < 0)
        return cudaErrorInvalidValue;
    if (!count)
        return cudaSuccess;
    if (!sources || !host_ids || !host_images || !capacity)
        return cudaErrorInvalidValue;
    for (int i = 0; i < count; ++i)
        if (host_ids[i] < 0 || host_ids[i] >= capacity)
            return cudaErrorInvalidValue;
    if (count <= 4) {
        InlinePublication<4> records{};
        for (int i = 0; i < count; ++i) {
            records.ids[i] = host_ids[i];
            records.images[i] = host_images[i];
        }
        publish_sources_inline<<<1, 32, 0, stream>>>(sources, live, records, count);
    } else {
        InlinePublication<ram_inline_publication_capacity> records{};
        for (int i = 0; i < count; ++i) {
            records.ids[i] = host_ids[i];
            records.images[i] = host_images[i];
        }
        publish_sources_inline<<<1, 32, 0, stream>>>(sources, live, records, count);
    }
    return cudaGetLastError();
}

int tq_publish_ram_sources(RamBlockView* sources, int capacity, const std::int32_t* ids, const RamBlockView* images,
                           int count, cudaStream_t stream, TqBlockView* live) {
    if (count < 0 || capacity < 0)
        return cudaErrorInvalidValue;
    if (!count)
        return cudaSuccess;
    if (!sources || !ids || !images || !capacity)
        return cudaErrorInvalidValue;
    publish_sources<<<unsigned((std::int64_t(count) + 255) / 256), 256, 0, stream>>>(sources, ids, images, count,
                                                                                     capacity, live);
    return cudaGetLastError();
}
int tq_publish_ram_append(RamBlockView* sources, int capacity, const TqBlockView* live, const std::int64_t* position,
                          std::int64_t host_position, int tokens, std::uint32_t fp16_bytes, std::uint32_t affine8_bytes,
                          cudaStream_t stream) {
    if (!sources || !live || capacity <= 0 || tokens <= 0 || !fp16_bytes || !affine8_bytes ||
        (!position && (host_position < 0 || host_position + tokens > std::int64_t(capacity) * 4)))
        return cudaErrorInvalidValue;
    const auto maximum_blocks = (std::int64_t(tokens) + 6) / 4;
    publish_append<<<unsigned((maximum_blocks + 127) / 128), 128, 0, stream>>>(
        sources, live, position, host_position, tokens, fp16_bytes, affine8_bytes, capacity);
    return cudaGetLastError();
}

namespace {
__global__ void publish_ram_stage_cache(RamStageCache* target, RamStageCache cache) { *target = cache; }
} // namespace

int tq_publish_ram_stage_cache(RamStageCache* target, RamStageCache cache, cudaStream_t stream) {
    if (!target)
        return cudaErrorInvalidValue;
    publish_ram_stage_cache<<<1, 1, 0, stream>>>(target, cache);
    return cudaGetLastError();
}

int tq_reset_ram_stage_cache(const RamStageCache& cache, cudaStream_t stream) {
    if (!valid_cache(cache))
        return cudaErrorInvalidValue;
    auto error = cudaMemsetAsync(cache.locks, 0, std::size_t(cache.sets) * 4, stream);
    if (error != cudaSuccess)
        return error;
    error = cudaMemsetAsync(cache.frame, 0, sizeof(*cache.frame), stream);
    if (error != cudaSuccess)
        return error;
    const auto slots = std::int64_t(cache.sets) * ram_cache_ways;
    reset_cache_slots<<<unsigned((slots + 255) / 256), 256, 0, stream>>>(cache.slots, int(slots));
    return cudaGetLastError();
}

int tq_collect_ram_missing(const RamBlockView* sources, int capacity, const SelectedBlock* selected, int queries,
                           int count, std::uint32_t* first, std::int32_t* missing, int* missing_count,
                           const RamStageCache& cache, cudaStream_t stream) {
    if (capacity <= 0 || queries < 0 || count < 0 || (count && queries > INT_MAX / count) || !sources || !first ||
        !missing || !missing_count || (!selected && queries && count) || (cache.sets && !valid_cache(cache)))
        return cudaErrorInvalidValue;
    auto error = cudaMemsetAsync(missing_count, 0, sizeof(*missing_count), stream);
    if (error != cudaSuccess)
        return error;
    if (!queries || !count)
        return cudaSuccess;
    const int total = queries * count;
    error = cudaMemsetAsync(first, 0xff, std::size_t(capacity) * sizeof(*first), stream);
    if (error != cudaSuccess)
        return error;
    mark_first_use<<<unsigned((std::int64_t(total) + 255) / 256), 256, 0, stream>>>(selected, first, total, capacity);
    error = cudaGetLastError();
    if (error != cudaSuccess)
        return error;
    collect_missing<<<unsigned((std::int64_t(total) + 127) / 128), 128, 0, stream>>>(
        sources, selected, first, missing, missing_count, total, capacity, cache);
    return cudaGetLastError();
}

__global__ void export_selection(const std::int32_t* missing, const SelectedBlock* selected, std::int32_t* host_missing,
                                 SelectedBlock* host_selected, int count) {
    const auto at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (!at || (at <= missing[0] && at <= count))
        host_missing[at] = missing[at];
    if (at < count)
        host_selected[at] = selected[at];
}
__global__ void publish_graph_images(RamBlockView* sources, int capacity, const std::int32_t* ids,
                                     const RamBlockView* images, std::uint32_t* control, RamBlockView* backup,
                                     std::uint32_t* saved, int maximum) {
    __shared__ unsigned failed, count, ready;
    if (!threadIdx.x) {
        *saved = 0;
        failed = 0;
        const auto* observed = reinterpret_cast<const volatile std::uint32_t*>(control);
        ready = observed[RamGraphReady];
        count = observed[RamGraphImages];
        if (count > unsigned(maximum))
            failed = 1;
    }
    __syncthreads();
    if (ready != 1) {
        if (!threadIdx.x)
            *saved = ~std::uint32_t(0);
        return;
    }
    if (!failed)
        for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
            const auto id = reinterpret_cast<const volatile std::int32_t*>(ids)[i];
            const auto record = images[i];
            if (id < 0 || id >= capacity || !record.image.key || !record.image.value ||
                record.generation != sources[id].generation)
                atomicOr(&failed, 1u);
        }
    __syncthreads();
    if (failed) {
        if (!threadIdx.x) {
            reinterpret_cast<volatile std::uint32_t*>(control)[RamGraphError] = 1;
            *saved = ~std::uint32_t(0);
        }
        return;
    }
    for (unsigned i = threadIdx.x; i < count; i += blockDim.x) {
        const auto id = ids[i];
        backup[i] = sources[id];
        sources[id] = images[i];
    }
    __syncthreads();
    if (!threadIdx.x)
        *saved = count;
}
__global__ void cancel_graph_selection(SelectedBlock* selected, int count, const std::uint32_t* saved) {
    // The preceding publication reads the mapped host control once. Every
    // selection thread consults this device snapshot without PCIe loads.
    if (*saved != ~std::uint32_t(0))
        return;
    const auto at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    if (at < count)
        selected[at].token_mask = 0;
}
__global__ void restore_graph_images(RamBlockView* sources, const std::int32_t* ids, const RamBlockView* backup,
                                     const std::uint32_t* saved, int maximum) {
    const auto at = std::int64_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const auto count = *saved;
    if (count != ~std::uint32_t(0) && at < maximum && at < count)
        sources[ids[at]] = backup[at];
}

int tq_collect_ram_missing(const RamBlockView* sources, int capacity, const SelectedBlock* selected, int queries,
                           int count, std::uint32_t* first, std::int32_t* missing, int* missing_count,
                           const RamStageCache* device_cache, cudaStream_t stream) {
    if (capacity <= 0 || queries < 0 || count < 0 || (count && queries > INT_MAX / count) || !sources || !first ||
        !missing || !missing_count || !device_cache || (!selected && queries && count))
        return cudaErrorInvalidValue;
    auto error = cudaMemsetAsync(missing_count, 0, sizeof(*missing_count), stream);
    if (error != cudaSuccess)
        return error;
    if (!queries || !count)
        return cudaSuccess;
    const int total = queries * count;
    error = cudaMemsetAsync(first, 0xff, std::size_t(capacity) * sizeof(*first), stream);
    if (error != cudaSuccess)
        return error;
    mark_first_use<<<unsigned((std::int64_t(total) + 255) / 256), 256, 0, stream>>>(selected, first, total, capacity);
    error = cudaGetLastError();
    if (error != cudaSuccess)
        return error;
    collect_missing<<<unsigned((std::int64_t(total) + 127) / 128), 128, 0, stream>>>(
        sources, selected, first, missing, missing_count, total, capacity, {}, device_cache);
    return cudaGetLastError();
}

int tq_stage_ram_selected_fixed(RamBlockView* sources, int capacity, const SelectedBlock* selected, int count,
                                TqBlockView* output, void* arena, std::size_t arena_bytes, std::size_t stride,
                                const RamStageCache* descriptor, std::int32_t* directory, std::uint64_t* copied,
                                std::uint64_t* hits, cudaStream_t stream, RamStageAppend append,
                                std::uint32_t* owners) {
    if (count < 0 || count > (owners ? 32 * 1024 : 1024) || capacity <= 0 || !sources || !descriptor || !directory ||
        !stride || (stride & 15u))
        return cudaErrorInvalidValue;
    if (append.tokens < 0 ||
        (append.tokens && (!append.live || !append.fp16_bytes || !append.affine8_bytes ||
                           (!append.position && (append.host_position < 0 ||
                                                 append.host_position > std::int64_t(capacity) * 4 - append.tokens)))))
        return cudaErrorInvalidValue;
    if (!count)
        return append.tokens
                   ? tq_publish_ram_append(sources, capacity, append.live, append.position, append.host_position,
                                           append.tokens, append.fp16_bytes, append.affine8_bytes, stream)
                   : cudaSuccess;
    if (!selected || !output || !arena || (reinterpret_cast<std::uintptr_t>(arena) & 15u) ||
        stride > std::numeric_limits<std::size_t>::max() / std::size_t(count) ||
        arena_bytes < std::size_t(count) * stride)
        return cudaErrorInvalidValue;
    const auto plan = owners ? plan_fixed_cache<true> : plan_fixed_cache<false>;
    plan<<<1, 1024, 0, stream>>>(sources, selected, output, static_cast<std::uint8_t*>(arena), count, capacity, stride,
                                 descriptor, directory, copied, hits, append, owners);
    auto error = cudaGetLastError();
    if (error != cudaSuccess)
        return error;
    // Overlap mapped key and value reads with one warp per payload.
    const auto copy = owners ? copy_planned_images<true, true> : copy_planned_images<true>;
    copy<<<count, 64, 0, stream>>>(sources, selected, output, count, owners, capacity);
    return cudaGetLastError();
}

int tq_stage_ram_selected_cached(const RamBlockView* sources, int capacity, const SelectedBlock* selected, int queries,
                                 int count, std::uint32_t* first, TqBlockView* output, void* arena,
                                 std::size_t arena_bytes, std::size_t stride, const RamStageCache& cache,
                                 std::uint64_t* copied, std::uint64_t* hits, cudaStream_t stream) {
    return tq_stage_ram_selected_cached(sources, capacity, selected, queries, count, first, output, arena, arena_bytes,
                                        stride, cache, copied, hits, stream, nullptr);
}
int tq_stage_ram_selected_cached(const RamBlockView* sources, int capacity, const SelectedBlock* selected, int queries,
                                 int count, std::uint32_t* first, TqBlockView* output, void* arena,
                                 std::size_t arena_bytes, std::size_t stride, const RamStageCache& cache,
                                 std::uint64_t* copied, std::uint64_t* hits, cudaStream_t stream,
                                 const RamStageCache* device_cache) {
    if (queries < 0 || count < 0 || capacity < 0)
        return cudaErrorInvalidValue;
    if (!queries || !count)
        return cudaSuccess;
    const bool unique = !first && device_cache && queries == 1;
    if ((unique ? cache.sets <= 0 || cache.sets > INT_MAX / ram_cache_ways : !valid_cache(cache)) || !stride ||
        (stride & 15u) || !sources || !capacity || !selected || (!first && !unique) || !output || !arena ||
        (reinterpret_cast<std::uintptr_t>(arena) & 15u) || queries > INT_MAX / count)
        return cudaErrorInvalidValue;
    const int total = queries * count;
    if (stride > std::numeric_limits<std::size_t>::max() / std::size_t(total) ||
        arena_bytes < std::size_t(total) * stride)
        return cudaErrorInvalidValue;
    int ctas = 0;
    auto error = staging_ctas(cache.sets, &ctas);
    if (error != cudaSuccess)
        return error;
    if (unique) {
        const auto grid = unsigned((std::int64_t(cache.sets) + 255) / 256);
        initialize_staging<true><<<grid, 256, 0, stream>>>(nullptr, 0, cache, copied, hits, device_cache);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        bucket_cached_hits<false, true, true><<<unsigned((std::int64_t(total) + 7) / 8), 256, 0, stream>>>(
            sources, selected, nullptr, output, total, capacity, stride, cache, hits, device_cache);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        stage_cache_misses<false, true, true, true>
            <<<ctas, 32, 0, stream>>>(sources, selected, output, static_cast<std::uint8_t*>(arena), stride, cache,
                                      copied, device_cache, total, capacity);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        copy_planned_images<false><<<unsigned(total), 256, 0, stream>>>(sources, selected, output, total);
        return cudaGetLastError();
    }
    const auto grid = unsigned((std::int64_t(std::max(capacity, cache.sets)) + 255) / 256);
    if (device_cache) {
        initialize_staging<true><<<grid, 256, 0, stream>>>(first, capacity, cache, copied, hits, device_cache);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        bucket_cached_hits<false, true><<<unsigned((std::int64_t(total) + 7) / 8), 256, 0, stream>>>(
            sources, selected, first, output, total, capacity, stride, cache, hits, device_cache);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        stage_cache_misses<false, true><<<ctas, 512, 0, stream>>>(
            sources, selected, output, static_cast<std::uint8_t*>(arena), stride, cache, copied, device_cache);
    } else {
        initialize_staging<><<<grid, 256, 0, stream>>>(first, capacity, cache, copied, hits);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        bucket_cached_hits<><<<unsigned((std::int64_t(total) + 7) / 8), 256, 0, stream>>>(
            sources, selected, first, output, total, capacity, stride, cache, hits);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        stage_cache_misses<><<<ctas, 512, 0, stream>>>(sources, selected, output, static_cast<std::uint8_t*>(arena),
                                                       stride, cache, copied);
    }
    error = cudaGetLastError();
    if (error != cudaSuccess)
        return error;
    resolve_cached_views<<<unsigned((std::int64_t(total) + 255) / 256), 256, 0, stream>>>(selected, first, output,
                                                                                          total, capacity);
    return cudaGetLastError();
}

int tq_publish_indexer_request(const float* query, const std::int64_t* positions, std::size_t elements, int queries,
                               float* mapped_query, std::int64_t* mapped_positions, std::uint32_t* ready,
                               cudaStream_t stream) {
    publish_indexer_request<<<1, 128, 0, stream>>>(query, positions, elements, queries, mapped_query, mapped_positions,
                                                   ready);
    return int(cudaGetLastError());
}

int tq_import_indexer_selection(const SelectedBlock* mapped, SelectedBlock* output, int count, cudaStream_t stream) {
    import_indexer_selection<<<(count + 127) / 128, 128, 0, stream>>>(mapped, output, count);
    return int(cudaGetLastError());
}

int tq_export_ram_selection(const std::int32_t* missing, const SelectedBlock* selected, std::int32_t* mapped_missing,
                            SelectedBlock* mapped_selected, int queries, int count, cudaStream_t stream) {
    if (queries < 0 || count < 0 || (count && queries > INT_MAX / count))
        return cudaErrorInvalidValue;
    if (!queries || !count)
        return cudaSuccess;
    if (!missing || !selected || !mapped_missing || !mapped_selected)
        return cudaErrorInvalidValue;
    const auto total = queries * count;
    export_selection<<<unsigned((std::int64_t(total) + 256) / 256), 256, 0, stream>>>(missing, selected, mapped_missing,
                                                                                      mapped_selected, total);
    return cudaGetLastError();
}
int tq_publish_ram_graph(RamBlockView* sources, int capacity, const std::int32_t* ids, const RamBlockView* images,
                         std::uint32_t* control, RamBlockView* backup, std::uint32_t* saved, int maximum,
                         cudaStream_t stream) {
    if (!sources || capacity <= 0 || !ids || !images || !control || !backup || !saved || maximum <= 0)
        return cudaErrorInvalidValue;
    publish_graph_images<<<1, 128, 0, stream>>>(sources, capacity, ids, images, control, backup, saved, maximum);
    return cudaGetLastError();
}
int tq_cancel_ram_graph_selection(SelectedBlock* selected, int count, const std::uint32_t* control,
                                  cudaStream_t stream) {
    if (!selected || count <= 0 || !control)
        return cudaErrorInvalidValue;
    cancel_graph_selection<<<unsigned((std::int64_t(count) + 255) / 256), 256, 0, stream>>>(selected, count, control);
    return cudaGetLastError();
}
int tq_restore_ram_graph(RamBlockView* sources, const std::int32_t* ids, const RamBlockView* backup,
                         const std::uint32_t* saved, int maximum, cudaStream_t stream) {
    if (!sources || !ids || !backup || !saved || maximum <= 0)
        return cudaErrorInvalidValue;
    restore_graph_images<<<unsigned((std::int64_t(maximum) + 255) / 256), 256, 0, stream>>>(sources, ids, backup, saved,
                                                                                            maximum);
    return cudaGetLastError();
}

int tq_stage_ram_selected_step(const RamBlockView* sources, int capacity, const SelectedBlock* selected, int queries,
                               int count, std::uint32_t* first, TqBlockView* output, void* arena,
                               std::size_t arena_bytes, std::size_t stride, const RamStageCache& cache,
                               RamStageStep step, std::uint64_t* copied, std::uint64_t* hits, cudaStream_t stream) {
    if (queries < 0 || count < 0 || capacity < 0 || (step != RamStageStep::Available && step != RamStageStep::Hydrated))
        return cudaErrorInvalidValue;
    if (!queries || !count)
        return cudaSuccess;
    if (!sources || !selected || !first || !output || !arena || !capacity || !stride || (stride & 15u) ||
        (reinterpret_cast<std::uintptr_t>(arena) & 15u) || queries > INT_MAX / count ||
        (cache.sets && !valid_cache(cache)))
        return cudaErrorInvalidValue;
    const int total = queries * count;
    if (stride > std::numeric_limits<std::size_t>::max() / std::size_t(total) ||
        arena_bytes < std::size_t(total) * stride)
        return cudaErrorInvalidValue;
    const bool resume = step == RamStageStep::Hydrated;
    int ctas = 0;
    auto error = staging_ctas(cache.sets ? cache.sets : total, &ctas);
    if (error != cudaSuccess)
        return error;
    if (!resume) {
        initialize_staging<><<<unsigned((std::int64_t(std::max(capacity, cache.sets)) + 255) / 256), 256, 0, stream>>>(
            first, capacity, cache, copied, hits);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
    } else if (cache.sets) {
        error = cudaMemsetAsync(cache.locks, 0, std::size_t(cache.sets) * sizeof(*cache.locks), stream);
        if (error != cudaSuccess)
            return error;
    }
    if (cache.sets) {
        if (resume)
            bucket_cached_hits<true><<<unsigned((std::int64_t(total) + 7) / 8), 256, 0, stream>>>(
                sources, selected, first, output, total, capacity, stride, cache, hits);
        else
            bucket_cached_hits<><<<unsigned((std::int64_t(total) + 7) / 8), 256, 0, stream>>>(
                sources, selected, first, output, total, capacity, stride, cache, hits);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        if (resume)
            stage_cache_misses<><<<ctas, 512, 0, stream>>>(sources, selected, output, static_cast<std::uint8_t*>(arena),
                                                           stride, cache, copied);
        else
            stage_cache_misses<true><<<ctas, 512, 0, stream>>>(
                sources, selected, output, static_cast<std::uint8_t*>(arena), stride, cache, copied);
        error = cudaGetLastError();
        if (error != cudaSuccess)
            return error;
        resolve_cached_views<<<unsigned((std::int64_t(total) + 255) / 256), 256, 0, stream>>>(selected, first, output,
                                                                                              total, capacity);
    } else {
        if (!resume) {
            mark_first_use<<<unsigned((std::int64_t(total) + 255) / 256), 256, 0, stream>>>(selected, first, total,
                                                                                            capacity);
            error = cudaGetLastError();
            if (error != cudaSuccess)
                return error;
        }
        if (resume)
            stage_selected<2><<<ctas, 128, 0, stream>>>(
                sources, selected, first, output, static_cast<std::uint8_t*>(arena), stride, total, capacity, copied);
        else
            stage_selected<1><<<ctas, 128, 0, stream>>>(
                sources, selected, first, output, static_cast<std::uint8_t*>(arena), stride, total, capacity, copied);
    }
    return cudaGetLastError();
}
} // namespace tyloinfer::qsa
