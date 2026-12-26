// Adapted from Strata (MIT); see LICENSES/Strata-MIT.txt.
#pragma once
// Stable CUDA virtual address ranges with physical pages mapped on demand.
// MFQ currently retains growth headroom in the expert budget; direct physical
// page exchange with expert arenas is not enabled. Driver entry points are
// resolved through the runtime API, without linking the driver library.

#include <cstdint>
#include <span>
#include <vector>

namespace tyloi::cuda::vmm {

/// A physical chunk: the driver's allocation handle (CUmemGenericAllocationHandle); 0 = none.
using VmmChunk = unsigned long long;

/// The current device supports it and the entry points resolved.
bool vmm_available();
/// The chunk size (0 when not available).
uint64_t vmm_granularity();
/// A new physical chunk on the current device (0: out of memory), and its release.
VmmChunk vmm_chunk_new();
void vmm_chunk_free(VmmChunk h);

class VmmRange {
  public:
    VmmRange() = default;
    ~VmmRange() { release(); }
    VmmRange(const VmmRange&) = delete;
    VmmRange& operator=(const VmmRange&) = delete;

    /// Reserves `bytes` (rounded up to whole chunks) of addresses, nothing mapped.
    bool reserve(uint64_t bytes, uint64_t segment_bytes = 0);
    /// Maps equal-sized, single-chunk ranges into one contiguous alias.
    /// The original ranges retain ownership and must outlive the alias.
    bool alias(std::span<const VmmRange* const> sources);
    /// Unmaps every chunk, releases owned chunks, then frees the addresses.
    void release();
    uint8_t* base() const { return (uint8_t*)(uintptr_t)base_; }
    uint64_t granularity() const { return gran_; }
    int64_t chunks() const { return (int64_t)h_.size(); }
    bool mapped(int64_t i) const { return i >= 0 && i < chunks() && h_[(std::size_t)i] != 0; }
    int64_t mapped_count() const;
    /// Maps chunks [lo, hi) that are not mapped yet, each to `take()` or, when that returns 0, to a new chunk.
    /// Readable and writable when it returns; false: out of memory (what was mapped stays mapped).
    template <class Take> bool map_range(int64_t lo, int64_t hi, Take take);
    /// Unmaps chunk i and hands back its owned physical chunk, if any.
    VmmChunk unmap(int64_t i);

  private:
    VmmChunk new_chunk() const;
    bool map_one(int64_t i, VmmChunk h);
    bool set_access(int64_t lo, int64_t hi);
    /// Readable and writable [lo, hi) (all newly mapped); when that fails they are unmapped and freed again, so no
    /// chunk counts as mapped without access.
    bool commit_run(int64_t lo, int64_t hi);
    unsigned long long base_ = 0;
    uint64_t gran_ = 0;
    int device_ = -1;
    bool owns_chunks_ = true;
    std::vector<VmmChunk> h_; // per chunk: its physical chunk, 0 = unmapped
};

template <class Take> bool VmmRange::map_range(int64_t lo, int64_t hi, Take take) {
    if (!owns_chunks_)
        return false;
    lo = lo < 0 ? 0 : lo;
    hi = hi > chunks() ? chunks() : hi;
    int64_t run = -1; // access is set once per run of newly mapped chunks (it costs as much as the map)
    for (int64_t i = lo; i < hi; ++i) {
        if (mapped(i)) {
            if (run >= 0 && !commit_run(run, i))
                return false;
            run = -1;
            continue;
        }
        VmmChunk h = take();
        if (h == 0)
            h = new_chunk();
        if (h == 0 || !map_one(i, h)) {
            if (h != 0)
                vmm_chunk_free(h);
            if (run >= 0)
                commit_run(run, i);
            return false;
        }
        if (run < 0)
            run = i;
    }
    return run < 0 || commit_run(run, hi);
}

} // namespace tyloi::cuda::vmm
