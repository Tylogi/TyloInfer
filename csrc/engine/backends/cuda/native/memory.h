#pragma once

#include "stream.h"

#include <cuda_runtime_api.h>

#include <cstddef>
#include <memory>
#include <functional>

namespace tyloi::cuda {

class Context;

class Buffer final {
  public:
    Buffer() = default;
    Buffer(std::shared_ptr<Context> context, std::size_t bytes);
    ~Buffer() noexcept;

    Buffer(Buffer&& other) noexcept;
    Buffer& operator=(Buffer&& other) noexcept;
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;

    void* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return bytes_; }
    explicit operator bool() const noexcept { return data_ != nullptr; }

  private:
    void reset() noexcept;

    std::shared_ptr<Context> context_;
    void* data_ = nullptr;
    std::size_t bytes_ = 0;
    StreamHandle stream_;
};

// cudaHostAlloc reports an exhausted pinned-memory limit as
// cudaErrorMemoryAllocation on Linux, but WDDM can reject a large mapped
// allocation with a mapping error instead ("resource already mapped").
// Callers that retry smaller sizes or fall back to pageable memory treat all
// of these as recoverable resource exhaustion.
inline bool pinned_allocation_rejected(cudaError_t status) noexcept {
    return status == cudaErrorMemoryAllocation || status == cudaErrorAlreadyMapped ||
           status == cudaErrorMapBufferObjectFailed;
}

// A request owner may reclaim optional host pinning before retrying required
// execution storage. The scope stays on its thread; captured/worker allocations
// cannot call back into a model that is waiting for them.
class PinnedAllocationScope {
    friend std::size_t reclaim_pinned_allocation(std::size_t);
    const PinnedAllocationScope* previous_ = nullptr;
    int device_;
    cudaStream_t stream_;
    bool current_stream_ = false;
    std::function<std::size_t(std::size_t)> reclaim_;

  public:
    PinnedAllocationScope(int device, cudaStream_t stream, std::function<std::size_t(std::size_t)> reclaim);
    PinnedAllocationScope(int device, std::function<std::size_t(std::size_t)> reclaim);
    ~PinnedAllocationScope() noexcept;
    PinnedAllocationScope(const PinnedAllocationScope&) = delete;
    PinnedAllocationScope& operator=(const PinnedAllocationScope&) = delete;
};
class PinnedReclaimPause {
  public:
    PinnedReclaimPause() noexcept;
    ~PinnedReclaimPause() noexcept;
    PinnedReclaimPause(const PinnedReclaimPause&) = delete;
    PinnedReclaimPause& operator=(const PinnedReclaimPause&) = delete;
};
bool pinned_allocation_scope_active() noexcept;
std::size_t reclaim_pinned_allocation(std::size_t bytes);
// Upload arenas may use registered pages if their owner tracks the matching release.
enum class PinnedHostSource { allocated, registered_pages };
cudaError_t allocate_pinned_host(void** destination, std::size_t bytes, unsigned flags, const char* role,
                                 PinnedHostSource* upload = nullptr);
cudaError_t release_pinned_host(void* pointer, std::size_t bytes,
                                PinnedHostSource source = PinnedHostSource::allocated) noexcept;
struct PinnedMemoryBudgetStats {
    std::size_t live_bytes = 0, proven_bytes = 0;
    bool proven = false;
};
PinnedMemoryBudgetStats pinned_memory_budget_stats() noexcept;
std::size_t pinned_headroom_shortage(std::size_t live, std::size_t budget, std::size_t required,
                                     std::size_t margin) noexcept;
void reserve_pinned_workspace(std::size_t required, std::size_t margin,
                              const std::function<std::size_t(std::size_t)>& reclaim);

class HostBuffer final {
  public:
    explicit HostBuffer(std::size_t bytes, bool mapped = false);
    ~HostBuffer() noexcept;

    HostBuffer(HostBuffer&& other) noexcept;
    HostBuffer& operator=(HostBuffer&& other) noexcept;
    HostBuffer(const HostBuffer&) = delete;
    HostBuffer& operator=(const HostBuffer&) = delete;

    void* data() const noexcept { return data_; }
    std::size_t size() const noexcept { return bytes_; }

  private:
    void reset() noexcept;

    void* data_ = nullptr;
    std::size_t bytes_ = 0;
    std::shared_ptr<void> working_set_;
};

} // namespace tyloi::cuda
