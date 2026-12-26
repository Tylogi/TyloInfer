#pragma once

#include <cublas_v2.h>
#include <cuda_runtime_api.h>

#include "stream.h"
#include "graph_pool_retirement.h"
#include "engine/tensor/tensor.h"

#include <cstddef>
#include <atomic>
#include <cstdint>
#include <memory>
#include <map>
#include <mutex>
#include <optional>
#include <span>
#include <string>
#include <thread>
#include <tuple>
#include <exception>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tyloi::cuda {

namespace vmm {
class VmmRange;
}

void record_gpu_timestamp(uint64_t* timestamps, std::size_t index, cudaStream_t stream);

StreamHandle current_stream(int device = -1);
StreamHandle stream_from_pool(bool high_priority = false, int device = -1);

class StreamGuard final {
  public:
    explicit StreamGuard(StreamHandle stream);
    ~StreamGuard() noexcept;

    StreamGuard(const StreamGuard&) = delete;
    StreamGuard& operator=(const StreamGuard&) = delete;

  private:
    int device_ = 0;
    std::optional<StreamHandle> previous_;
};

class BlasHandle final {
  public:
    explicit BlasHandle(int device);
    ~BlasHandle() noexcept;

    BlasHandle(BlasHandle&& other) noexcept;
    BlasHandle& operator=(BlasHandle&& other) noexcept;
    BlasHandle(const BlasHandle&) = delete;
    BlasHandle& operator=(const BlasHandle&) = delete;

    cublasHandle_t get() const noexcept { return handle_; }
    void set_stream(cudaStream_t stream);
    void abandon() noexcept { handle_ = nullptr; }

  private:
    int device_ = 0;
    cublasHandle_t handle_ = nullptr;
};

struct AllocationBudget;
struct ParallelBatchMatmulContext;
struct DeviceMemoryStats {
    std::size_t limit = 0;
    std::size_t allocated = 0;
    std::size_t peak = 0;
};

// Eager allocation headroom for the calling thread's scopes. Both allocation
// classes share `free`; each can reuse only its own pool's idle pages. These
// totals neither reserve pages nor guarantee a contiguous allocation. Graph
// pools and expert workspace loans retain their separate allocation contracts.
struct AllocationHeadroom {
    std::size_t free = 0;
    std::size_t resident_reusable = 0;
    std::size_t workspace_reusable = 0;
};

struct PhysicalDeviceMemoryStats {
    std::size_t total = 0, free = 0, used = 0;
};
std::optional<PhysicalDeviceMemoryStats> physical_device_memory_stats(int device);

class Context;
struct FailedGraphRetirement {
    cudaGraph_t graph = nullptr;
    cudaGraphExec_t executable = nullptr;
    cudaStream_t capture_stream = nullptr;
    bool capturing = false;
    unsigned long long capture_id = 0;
    std::vector<int> devices;
    std::vector<std::pair<StreamHandle, std::shared_ptr<Context>>> participants;
    std::vector<Event> events;
    std::unique_ptr<FailedGraphRetirement> next;
};
class FailedContextOwner {
  public:
    FailedContextOwner() = default;
    FailedContextOwner(const FailedContextOwner&) = delete;
    FailedContextOwner& operator=(const FailedContextOwner&) = delete;
    virtual ~FailedContextOwner() noexcept = default;
    virtual void fence() {}

  private:
    friend class Context;
    FailedContextOwner* next_ = nullptr;
};

// Records the ordinary preparation pass; materialization happens only after admission.
class GraphAllocationPlan {
  public:
    using Sizes = std::vector<std::pair<std::size_t, std::size_t>>;
    ~GraphAllocationPlan();
    struct Miss final : std::exception {
        std::shared_ptr<Context> context;
        StreamHandle stream;
        std::size_t bytes, required;
        Miss(std::shared_ptr<Context> owner, StreamHandle participant, std::size_t b, std::size_t n)
            : context(std::move(owner)), stream(std::move(participant)), bytes(b), required(n) {}
        const char* what() const noexcept override { return "CUDA graph scratch plan is incomplete"; }
    };
    void begin();
    void end() noexcept;
    void begin_warmup();
    void end_warmup() noexcept;
    std::vector<std::pair<std::shared_ptr<Context>, StreamHandle>> participants() const;
    void freeze();
    void observe(Context& context, cudaStream_t stream, void* pointer, std::size_t bytes);
    void release(int device, void* pointer) noexcept;
    void add(const Miss& miss);
    Sizes sizes_for(const StreamHandle& stream) const;
    void seed(std::span<const Sizes::value_type> sizes, const std::shared_ptr<Context>& context,
              const StreamHandle& stream);
    void discard_sizes() noexcept;
    bool release_pool(int device, cudaStream_t stream) noexcept;
    std::vector<std::pair<tyloi::Device, std::size_t>> growth() const;
    void materialize();
    static GraphAllocationPlan* current() noexcept;
    static GraphAllocationPlan* warming() noexcept;

  private:
    using Key = std::tuple<int, cudaStream_t, std::size_t>;
    struct Bucket {
        std::shared_ptr<Context> context;
        std::size_t live = 0, peak = 0;
    };
    struct Lifetime {
        Key key;
        std::size_t event;
    };
    struct Event {
        Key key;
        std::size_t first;
        bool allocate, persistent = false;
    };
    std::map<Key, Bucket> buckets_;
    std::map<std::pair<int, cudaStream_t>, std::shared_ptr<Context>> owned_pools_;
    std::map<std::pair<int, cudaStream_t>, StreamHandle> streams_;
    void ensure_pool(const std::shared_ptr<Context>& context, const StreamHandle& stream);
    std::map<std::pair<int, std::uintptr_t>, Lifetime> live_;
    std::vector<Event> events_;
    bool conservative_ = false;
};

class Context final : public std::enable_shared_from_this<Context> {
  public:
    explicit Context(int device);
    ~Context() noexcept;

    int device() const noexcept { return device_; }
    Stream& stream() noexcept { return stream_; }
    const Stream& stream() const noexcept { return stream_; }
    BlasHandle& blas() {
        check_failure();
        return blas_;
    }
    BlasHandle& blas(cudaStream_t stream);
    std::size_t reusable_workspace_bytes() const;
    bool has_graph_pool(cudaStream_t stream) const;
    bool retain_graph_pool(cudaStream_t stream);
    std::size_t graph_available(cudaStream_t stream, std::size_t bytes) const;
    void graph_strict_warmup(cudaStream_t stream, bool enabled);
    std::shared_ptr<ParallelBatchMatmulContext> parallel_blas;
    void (*abandon_parallel_blas)(ParallelBatchMatmulContext*) noexcept = nullptr;
    cudaMemPool_t memory_pool() const noexcept { return pool_; }
    bool supports_async_allocations() const noexcept { return async_allocations_; }
    DeviceMemoryStats memory_stats() const noexcept;
    std::pair<std::uint64_t, std::uint64_t> pool_memory_stats() const;
    std::size_t local_memory_usage() const;
    // Process-owned pages, including idle allocator pages and CUDA libraries.
    std::size_t resident_memory_usage() const;
    // Storage owned by this execution context, excluding other loaded models.
    std::size_t owned_memory_usage() const;
    std::size_t available_memory() const;
    // Bound a freshly sampled CUDA free/resident pair using the same physical
    // and process limits. One telemetry call can reuse its own observations.
    std::size_t available_memory(std::size_t cuda_free, std::size_t resident) const;
    // Quotes ResidentAllocationScope enabled and disabled, respectively,
    // preserving the current weight/prefill scopes without creating pools.
    AllocationHeadroom allocation_headroom() const;
    std::size_t available_routed_weight_memory(std::size_t workspace_reserve) const;
    void reclaim_idle_memory();
    // Temporarily reuse already charged expert-cache storage on one ordered
    // compute stream. Graph/resident allocations never enter this workspace.
    void begin_workspace_loan(const std::vector<std::pair<void*, std::size_t>>& regions, cudaStream_t stream,
                              std::shared_ptr<void> backing = {});
    void suspend_workspace_loan();
    bool resume_workspace_loan(cudaStream_t stream);
    // Both engines are quiescent; transfer only an empty loan, preserving its backing.
    void transfer_workspace_loan(Context& target, cudaStream_t stream, bool transient_resident = false);
    void end_workspace_loan();
    // Keep the backing owner until all already-published suballocations retire.
    void retire_workspace_loan() noexcept;
    bool workspace_loan_active() const;
    bool owns_workspace_allocation(void* pointer) const;
    std::size_t workspace_available() const;
    std::size_t transient_workspace_available() const;
    std::size_t workspace_largest_available(cudaStream_t stream = nullptr) const;
    bool workspace_allocations_fit(const std::vector<std::size_t>& allocations, std::size_t ordinary,
                                   cudaStream_t stream = nullptr) const;
    std::vector<std::pair<void*, std::size_t>> workspace_touched_regions() const;
    void check_memory_limit(std::size_t additional = 0) const;
    void set_memory_limit(std::size_t bytes);

    void* allocate(std::size_t bytes, cudaStream_t stream = nullptr);
    void* try_allocate_routed_segment(std::size_t bytes, cudaStream_t stream);
    std::size_t routed_segment_bytes(void* base) const;
    void retire_routed_segment(void* pointer, cudaStream_t stream) noexcept;
    void release(void* pointer, std::size_t bytes, cudaStream_t stream = nullptr) noexcept;
    void begin_graph_pool(cudaStream_t stream);
    void begin_graph_warmup(cudaStream_t stream);
    void end_graph_warmup(cudaStream_t stream) noexcept;
    void begin_graph_capture(cudaStream_t stream);
    void end_graph_capture(cudaStream_t stream) noexcept;
    void end_graph_pool(cudaStream_t stream) noexcept;
    // Cleanup remains possible after failure; new GPU work does not.
    void drain_graph_retirements();
    void check_failure() const;
    bool has_failed_retirements() const noexcept;
    std::exception_ptr retirement_cleanup_failure() const;
    void retain_failed_graph(std::unique_ptr<FailedGraphRetirement> graph, std::exception_ptr failure) noexcept;
    void retain_failed_owner(std::unique_ptr<FailedContextOwner> owner, std::exception_ptr failure) noexcept;
    void trim();

  private:
    struct GraphPool {
        cudaMemPool_t memory = nullptr;
        std::size_t owners = 1;
        bool capturing = false;
        bool warming = false;
        bool strict_warmup = false;
        bool retiring = false, shared_user_released = false, trim_required = false, private_memory = false;
        detail::GraphPoolRetirement retirement;
        std::map<std::size_t, std::vector<void*>> available;
        std::unordered_set<void*> owned;
    };

    int device_ = 0;
    friend class Graph;
    void remember_failure(std::exception_ptr failure, std::exception_ptr cleanup = {}) noexcept;
    void abandon_unconfirmed() noexcept;
    std::atomic<bool> failed_{false};
    mutable std::mutex failure_mutex_;
    std::exception_ptr failure_;
    std::exception_ptr cleanup_failure_;
    mutable std::mutex retirement_mutex_;
    std::unique_ptr<FailedGraphRetirement> failed_graphs_;
    FailedContextOwner* failed_owners_ = nullptr;
    std::size_t retirements_in_progress_ = 0;
    std::map<std::size_t, std::vector<void*>> failed_releases_;
    detail::GraphPoolRetirement failed_release_retirement_;
    std::atomic<bool> untracked_retirement_{false};
    void retire_graph_pool(cudaStream_t stream, bool cleanup) noexcept;
    Stream stream_;
    BlasHandle blas_;
    cudaMemPool_t pool_ = nullptr;
    cudaMemPool_t resident_pool_ = nullptr;
    bool async_allocations_ = false;
    std::shared_ptr<AllocationBudget> allocation_budget_;
    std::atomic_size_t owned_allocated_{0};
    void charge_allocation(std::size_t bytes);
    void uncharge_allocation(std::size_t bytes) noexcept;
    struct RoutedSegments;
    std::unique_ptr<RoutedSegments> routed_segments_;
    void reclaim_routed_segments(bool synchronized);
    void trim_pool_pages() const;
    mutable std::mutex graph_pool_mutex_;
    // A tensor may use a larger cached graph block and outlive its pool.
    // Account/free the allocation's capacity, not that tensor's logical bytes.
    std::unordered_map<void*, std::size_t> graph_allocation_sizes_;
    struct WorkspaceLoan {
        ~WorkspaceLoan();
        int device = -1;
        cudaStream_t stream = nullptr;
        std::thread::id thread;
        bool enabled = true;
        bool retiring = false;
        bool transient_resident = false;
        std::map<std::uintptr_t, std::size_t> free;
        std::unordered_map<void*, std::size_t> live;
        std::vector<std::pair<std::uintptr_t, std::size_t>> touched;
        std::shared_ptr<void> backing;
        std::unique_ptr<vmm::VmmRange> alias;
        std::vector<std::uintptr_t> alias_origins;
        std::unique_ptr<WorkspaceLoan> next;
    };
    std::unique_ptr<WorkspaceLoan> workspace_loan_;
    std::unique_ptr<WorkspaceLoan> failed_workspace_loans_;
    void retire_loan_backing(std::unique_ptr<WorkspaceLoan> loan, cudaStream_t stream) noexcept;
    std::unordered_map<cudaStream_t, GraphPool> graph_pools_;
    std::mutex stream_blas_mutex_;
    std::unordered_map<cudaStream_t, std::unique_ptr<BlasHandle>> stream_blas_;
};

// One set belongs to one Engine; standalone tensor callers use a thread-local set.
using ContextSet = std::unordered_map<int, std::shared_ptr<Context>>;
class ContextGuard final {
  public:
    explicit ContextGuard(ContextSet& contexts);
    ~ContextGuard() noexcept;
    ContextGuard(const ContextGuard&) = delete;
    ContextGuard& operator=(const ContextGuard&) = delete;

  private:
    ContextSet* previous_;
    bool changed_;
    std::unordered_map<int, StreamHandle> streams_;
};

std::shared_ptr<Context> default_context(int device = 0);

} // namespace tyloi::cuda
