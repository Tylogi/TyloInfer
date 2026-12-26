#include "env.h"
#include "context.h"
#include "stream.h"
#include "device.h"
#include "resident_allocations.h"
#include "vmm.h"
#include "prefill_allocations.h"
#include "components/error.h"
#include "process_memory.h"
#include "engine/memory/operation_timing.h"
#include <cuda.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstring>
#include <limits>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <mutex>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>
#ifdef _WIN32
#ifndef NOMINMAX
#define NOMINMAX
#endif
#include <windows.h>
#include <dxgi1_4.h>
#include <wrl/client.h>
#endif

namespace tyloi::cuda {
std::optional<PhysicalDeviceMemoryStats> physical_device_memory_stats(int device) {
#ifdef _WIN32
    // Adapted from Strata's nvml_device_free (src/core/expert_cache.cpp, MIT;
    // ../../../third_party/strata.LICENSE). NVML reports the whole card while
    // CUDA/DXGI can expose this process's allowance under WDDM. A free-memory
    // bound must honor both before admitting revocable expert pages.
    // nvmlMemory_t ABI: NVIDIA NVML API, structnvmlMemory__t.html (v1).
    struct Memory {
        unsigned long long total, free, used;
    };
    struct Library {
        using Init = int (*)();
        using Handle = int (*)(const char*, void**);
        using Query = int (*)(void*, Memory*);
        Handle handle = nullptr;
        Query query = nullptr;
        Library() {
            const auto module = LoadLibraryExW(L"nvml.dll", nullptr, LOAD_LIBRARY_SEARCH_SYSTEM32);
            if (!module)
                return;
            const auto init = reinterpret_cast<Init>(GetProcAddress(module, "nvmlInit_v2"));
            const auto by_bus = reinterpret_cast<Handle>(GetProcAddress(module, "nvmlDeviceGetHandleByPciBusId_v2"));
            const auto memory = reinterpret_cast<Query>(GetProcAddress(module, "nvmlDeviceGetMemoryInfo"));
            if (init && by_bus && memory && init() == 0) {
                handle = by_bus;
                query = memory;
            }
            // The driver library remains loaded for the CUDA context lifetime.
        }
    };
    static const Library library;
    if (library.query) {
        char bus[64]{};
        void* handle = nullptr;
        Memory memory{};
        if (cudaDeviceGetPCIBusId(bus, sizeof(bus), device) == cudaSuccess && library.handle(bus, &handle) == 0 &&
            library.query(handle, &memory) == 0 && memory.free <= memory.total && memory.used <= memory.total)
            return PhysicalDeviceMemoryStats{std::size_t(memory.total), std::size_t(memory.free),
                                             std::size_t(memory.used)};
    }
#else
    (void)device;
#endif
    return {};
}
namespace {
__global__ void record_gpu_timestamp_kernel(uint64_t* timestamps, std::size_t index) {
    unsigned long long nanoseconds;
    asm volatile("mov.u64 %0, %%globaltimer;" : "=l"(nanoseconds));
    timestamps[index] = nanoseconds;
}
} // namespace
void record_gpu_timestamp(uint64_t* timestamps, std::size_t index, cudaStream_t stream) {
    record_gpu_timestamp_kernel<<<1, 1, 0, stream>>>(timestamps, index);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}
namespace {
thread_local bool resident_allocations = false, routed_weight_allocations = false, prefill_allocations = false;
thread_local bool dense_weight_allocations = false;
thread_local bool allocation_retry = true;
} // namespace
PrefillAllocationScope::PrefillAllocationScope(bool enabled) noexcept : previous_(prefill_allocations) {
    prefill_allocations = enabled;
}
PrefillAllocationScope::~PrefillAllocationScope() noexcept { prefill_allocations = previous_; }
ResidentAllocationScope::ResidentAllocationScope(bool enabled) noexcept : previous_(resident_allocations) {
    resident_allocations = enabled;
}
void ResidentAllocationScope::finish() noexcept {
    if (active_) {
        resident_allocations = previous_;
        active_ = false;
    }
}
RoutedWeightAllocationScope::RoutedWeightAllocationScope(bool enabled, bool retry) noexcept
    : resident_(enabled), previous_(routed_weight_allocations), previous_retry_(allocation_retry) {
    routed_weight_allocations = enabled;
    allocation_retry = allocation_retry && retry;
}
RoutedWeightAllocationScope::~RoutedWeightAllocationScope() noexcept {
    routed_weight_allocations = previous_;
    allocation_retry = previous_retry_;
}
bool RoutedWeightAllocationScope::retry_enabled() noexcept { return allocation_retry; }
DenseWeightAllocationScope::DenseWeightAllocationScope(bool enabled) noexcept
    : resident_(enabled), previous_(dense_weight_allocations) {
    dense_weight_allocations = enabled;
}
DenseWeightAllocationScope::~DenseWeightAllocationScope() noexcept { dense_weight_allocations = previous_; }

struct AllocationBudget {
    std::mutex graph_memory_mutex;
    std::unordered_set<cudaMemPool_t> graph_memory_pools;
    // Concurrent graph streams share backing pages. Their reuse/lifetime
    // bookkeeping remains stream-local; one driver pool per branch exhausts
    // finite CUDA pool handles even with ample free device memory. Keep the
    // one device-wide handle across windows and return its unused pages.
    cudaMemPool_t shared_graph_memory_pool = nullptr;
    std::size_t shared_graph_pool_users = 0;
    cudaMemPool_t resident_memory_pool = nullptr;
    cudaMemPool_t dense_weight_memory_pool = nullptr;
    cudaMemPool_t routed_weight_memory_pool = nullptr;
    cudaMemPool_t prefill_memory_pool = nullptr;
    std::size_t limit = 0;
    std::atomic<std::size_t> allocated{}, peak{};
#ifdef _WIN32
    Microsoft::WRL::ComPtr<IDXGIAdapter3> adapter;
#endif
    void acquire(std::size_t bytes) {
        auto before = allocated.load(std::memory_order_relaxed);
        do {
            if (bytes > std::numeric_limits<std::size_t>::max() - before ||
                (limit && (before > limit || bytes > limit - before)))
                throw ResourceExhausted("CUDA VRAM limit exceeded: requested=" + std::to_string(bytes) +
                                        " allocated=" + std::to_string(before) + " limit=" + std::to_string(limit));
        } while (!allocated.compare_exchange_weak(before, before + bytes, std::memory_order_relaxed));
        auto maximum = peak.load(std::memory_order_relaxed);
        while (maximum < before + bytes &&
               !peak.compare_exchange_weak(maximum, before + bytes, std::memory_order_relaxed)) {
        }
    }
    void release(std::size_t bytes) noexcept { allocated.fetch_sub(bytes, std::memory_order_relaxed); }
};
namespace {

std::mutex allocation_budgets_mutex;
std::unordered_map<int, std::shared_ptr<AllocationBudget>> allocation_budgets;
std::shared_ptr<AllocationBudget> device_allocation_budget(int device) {
    std::lock_guard lock(allocation_budgets_mutex);
    auto& budget = allocation_budgets[device];
    if (!budget) {
        auto candidate = std::make_shared<AllocationBudget>();
        if (const auto* value = tyloi::cuda::env_lookup("TYLOINFER_CUDA_VRAM_LIMIT_GIB")) {
            char* end = nullptr;
            const double gib = std::strtod(value, &end);
            const long double bytes = static_cast<long double>(gib) * 1024 * 1024 * 1024;
            if (end == value || *end || !std::isfinite(gib) || gib < 0 ||
                bytes > std::numeric_limits<std::size_t>::max() || (gib > 0 && bytes < 1))
                throw Error("TYLOINFER_CUDA_VRAM_LIMIT_GIB must be a finite non-negative GiB value");
            candidate->limit = static_cast<std::size_t>(bytes);
        }
#ifdef _WIN32
        {
            Microsoft::WRL::ComPtr<IDXGIFactory1> factory;
            cudaDeviceProp properties{};
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGetDeviceProperties(&properties, device));
            if (SUCCEEDED(CreateDXGIFactory1(IID_PPV_ARGS(&factory)))) {
                for (UINT index = 0;; ++index) {
                    Microsoft::WRL::ComPtr<IDXGIAdapter1> item;
                    if (factory->EnumAdapters1(index, &item) == DXGI_ERROR_NOT_FOUND)
                        break;
                    DXGI_ADAPTER_DESC1 description{};
                    if (SUCCEEDED(item->GetDesc1(&description)) &&
                        !std::memcmp(properties.luid, &description.AdapterLuid, 8)) {
                        item.As(&candidate->adapter);
                        break;
                    }
                }
            }
            if (candidate->limit && !candidate->adapter)
                throw Error("CUDA VRAM limit requires the matching WDDM adapter");
        }
#endif
        budget = std::move(candidate);
    }
    return budget;
}

thread_local ContextSet fallback_contexts;
thread_local ContextSet* active_contexts = &fallback_contexts;
thread_local std::unordered_map<int, StreamHandle> active_streams;

} // namespace

ContextGuard::ContextGuard(ContextSet& contexts) : previous_(active_contexts), changed_(previous_ != &contexts) {
    if (changed_)
        streams_.swap(active_streams);
    active_contexts = &contexts;
}

ContextGuard::~ContextGuard() noexcept {
    if (changed_)
        streams_.swap(active_streams);
    active_contexts = previous_;
}

std::shared_ptr<Context> default_context(int device) {
    auto& context = (*active_contexts)[device];
    if (!context)
        context = std::make_shared<Context>(device);
    return context;
}

StreamHandle current_stream(int device) {
    if (device < 0) {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetDevice(&device));
    }
    if (const auto found = active_streams.find(device); found != active_streams.end())
        return found->second;
    auto context = default_context(device);
    auto* stream = &context->stream();
    auto owner = std::shared_ptr<Stream>(context, stream);
    return StreamHandle(device, stream->get(), std::move(owner));
}

StreamHandle stream_from_pool(bool high_priority, int device) {
    if (device < 0) {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetDevice(&device));
    }
    // Register auxiliary-only devices so the load owner can fence their work.
    (void)default_context(device);
    DeviceGuard guard(device);
    int least = 0;
    int greatest = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetStreamPriorityRange(&least, &greatest));
    const int priority = high_priority ? greatest : 0;
    auto owner = std::make_shared<Stream>(device, cudaStreamNonBlocking, priority);
    auto raw = owner->get();
    return StreamHandle(device, raw, std::move(owner));
}

StreamGuard::StreamGuard(StreamHandle stream) : device_(stream.device_index()) {
    if (const auto found = active_streams.find(device_); found != active_streams.end()) {
        previous_ = found->second;
    }
    active_streams[device_] = std::move(stream);
}

StreamGuard::~StreamGuard() noexcept {
    if (previous_.has_value()) {
        active_streams[device_] = std::move(*previous_);
    } else {
        active_streams.erase(device_);
    }
}

BlasHandle::BlasHandle(int device) : device_(device) {
    DeviceGuard guard(device_);
    TYLOINFER_NATIVE_CUDA_CHECK(cublasCreate(&handle_));
    // Match the established runtime's explicit setAllowTF32CuBLAS(false).
    // Individual GEMM launchers select their exact accumulation type.
    TYLOINFER_NATIVE_CUDA_CHECK(cublasSetMathMode(handle_, CUBLAS_DEFAULT_MATH));
}

BlasHandle::~BlasHandle() noexcept {
    if (handle_ != nullptr) {
        internal::on_device_noexcept(device_, [&] { (void)cublasDestroy(handle_); });
    }
}

BlasHandle::BlasHandle(BlasHandle&& other) noexcept
    : device_(other.device_), handle_(std::exchange(other.handle_, nullptr)) {}

BlasHandle& BlasHandle::operator=(BlasHandle&& other) noexcept {
    if (this != &other) {
        if (handle_ != nullptr) {
            internal::on_device_noexcept(device_, [&] { (void)cublasDestroy(handle_); });
        }
        device_ = other.device_;
        handle_ = std::exchange(other.handle_, nullptr);
    }
    return *this;
}

void BlasHandle::set_stream(cudaStream_t stream) { TYLOINFER_NATIVE_CUDA_CHECK(cublasSetStream(handle_, stream)); }

struct Context::RoutedSegments {
    struct Segment {
        vmm::VmmRange address;
        std::optional<Event> retired;
        bool retiring = false;
        std::uint64_t unfenced_ticket = 0;
    };
    std::mutex mutex;
    std::unordered_map<void*, std::unique_ptr<Segment>> blocks;
    std::atomic_uint64_t unfenced_issued{0};
    std::atomic_uint64_t unfenced_synchronized{0};
};

Context::Context(int device)
    : device_(device), stream_(device), blas_(device), routed_segments_(std::make_unique<RoutedSegments>()) {
    DeviceGuard guard(device_);
    allocation_budget_ = device_allocation_budget(device_);
    blas_.set_stream(stream_.get());
    int pools_supported = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&pools_supported, cudaDevAttrMemoryPoolsSupported, device_));
    async_allocations_ = pools_supported != 0;
    if (async_allocations_) {
        cudaMemPoolProps properties{};
        properties.allocType = cudaMemAllocationTypePinned;
        properties.location = {cudaMemLocationTypeDevice, device_};
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolCreate(&pool_, &properties));
        try {
            std::uint64_t threshold = allocation_budget_->limit ? 0 : std::numeric_limits<std::uint64_t>::max();
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolSetAttribute(pool_, cudaMemPoolAttrReleaseThreshold, &threshold));
            int devices = 0;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGetDeviceCount(&devices));
            for (int peer = 0; peer < devices; ++peer) {
                if (peer == device_)
                    continue;
                int accessible = 0;
                TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceCanAccessPeer(&accessible, peer, device_));
                if (accessible) {
                    cudaMemAccessDesc access{};
                    access.location = {cudaMemLocationTypeDevice, peer};
                    access.flags = cudaMemAccessFlagsProtReadWrite;
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolSetAccess(pool_, &access, 1));
                }
            }
            // The VRAM limit remains process-wide while each Engine owns its pools.
            std::lock_guard lock(allocation_budget_->graph_memory_mutex);
            allocation_budget_->graph_memory_pools.insert(pool_);
        } catch (...) {
            (void)cudaMemPoolDestroy(pool_);
            throw;
        }
    }
}

Context::~Context() noexcept {
    if (!graph_pools_.empty() || failed_.load(std::memory_order_acquire)) {
        try {
            drain_graph_retirements();
        } catch (...) {
        }
        // Unknown completion must not release pools or their charge. The CUDA
        // context still owns these allocations; destruction cannot resume GPU
        // execution or turn failed cleanup into process termination.
        if (!graph_pools_.empty() || !failed_releases_.empty() || !failed_release_retirement_.allocations.empty() ||
            untracked_retirement_.load(std::memory_order_relaxed)) {
            abandon_unconfirmed();
            return;
        }
    }
    if (failed_graphs_ || failed_owners_) {
        abandon_unconfirmed();
        return;
    }
    if (failed_.load(std::memory_order_acquire)) {
        try {
            DeviceGuard guard(device_);
            if (cudaDeviceSynchronize() != cudaSuccess) {
                abandon_unconfirmed();
                return;
            }
        } catch (...) {
            abandon_unconfirmed();
            return;
        }
    }
    internal::on_device_noexcept(device_, [&] {
        (void)cudaStreamSynchronize(stream_.get());
        if (!routed_segments_->blocks.empty() && cudaDeviceSynchronize() == cudaSuccess)
            reclaim_routed_segments(true);
        parallel_blas.reset();
        std::lock_guard lock(allocation_budget_->graph_memory_mutex);
        for (auto memory : {resident_pool_, pool_}) {
            if (!memory)
                continue;
            allocation_budget_->graph_memory_pools.erase(memory);
            (void)cudaMemPoolDestroy(memory);
        }
    });
}

void Context::abandon_unconfirmed() noexcept {
    // A failed final fence cannot be followed by automatic VMM unmap or
    // library workspace destruction. Keep the existing objects and charge;
    // only the process/CUDA-context teardown may reclaim unknown consumers.
    (void)failed_graphs_.release();
    (void)workspace_loan_.release();
    (void)failed_workspace_loans_.release();
    (void)routed_segments_.release();
    for (auto& [stream, handle] : stream_blas_)
        (void)handle.release();
    blas_.abandon();
    if (parallel_blas && abandon_parallel_blas)
        abandon_parallel_blas(parallel_blas.get());
}

BlasHandle& Context::blas(cudaStream_t stream) {
    check_failure();
    if (stream == stream_.get())
        return blas_;
    std::lock_guard lock(stream_blas_mutex_);
    auto& handle = stream_blas_[stream];
    if (!handle) {
        DeviceGuard guard(device_);
        cudaStreamCaptureStatus capture;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone)
            throw Error("cuBLAS stream was not prepared before capture");
        auto candidate = std::make_unique<BlasHandle>(device_);
        candidate->set_stream(stream);
        handle = std::move(candidate);
    }
    return *handle;
}

void Context::charge_allocation(std::size_t bytes) {
    allocation_budget_->acquire(bytes);
    owned_allocated_.fetch_add(bytes, std::memory_order_relaxed);
}

void Context::uncharge_allocation(std::size_t bytes) noexcept {
    owned_allocated_.fetch_sub(bytes, std::memory_order_relaxed);
    allocation_budget_->release(bytes);
}

std::size_t Context::owned_memory_usage() const {
    DeviceGuard guard(device_);
    auto bytes = owned_allocated_.load(std::memory_order_relaxed);
    const auto add_idle = [&](cudaMemPool_t pool) {
        if (!pool)
            return;
        std::uint64_t used = 0, reserved = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
        if (reserved > used)
            bytes += reserved - used;
    };
    std::lock_guard lock(graph_pool_mutex_);
    add_idle(pool_);
    add_idle(resident_pool_);
    // Spare pages in the shared graph pool belong to the process, not each engine.
    for (const auto& [stream, pool] : graph_pools_)
        if (pool.private_memory)
            add_idle(pool.memory);
    return bytes;
}

DeviceMemoryStats Context::memory_stats() const noexcept {
    return {allocation_budget_->limit, allocation_budget_->allocated.load(std::memory_order_relaxed),
            allocation_budget_->peak.load(std::memory_order_relaxed)};
}

std::size_t Context::local_memory_usage() const {
#ifdef _WIN32
    if (allocation_budget_->adapter) {
        DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
        if (FAILED(allocation_budget_->adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory)))
            throw Error("Cannot read WDDM process VRAM usage for the configured limit");
        return static_cast<std::size_t>(memory.CurrentUsage);
    }
#endif
    return memory_stats().allocated;
}

std::optional<ProcessDeviceMemoryStats> process_device_memory_stats(int device) {
#ifdef _WIN32
    const auto allocation = device_allocation_budget(device);
    if (allocation->adapter) {
        DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
        if (SUCCEEDED(allocation->adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory))) {
            ProcessDeviceMemoryStats result{std::size_t(memory.Budget), std::size_t(memory.CurrentUsage),
                                            std::size_t(memory.CurrentReservation)};
            DXGI_QUERY_VIDEO_MEMORY_INFO shared{};
            if (SUCCEEDED(allocation->adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &shared))) {
                result.shared_budget = std::size_t(shared.Budget);
                result.shared_usage = std::size_t(shared.CurrentUsage);
            }
            return result;
        }
    }
#else
    (void)device;
#endif
    return {};
}

std::size_t Context::resident_memory_usage() const {
    DeviceGuard guard(device_);
    auto bytes = memory_stats().allocated;
    const auto [used, reserved] = pool_memory_stats();
    // Allocated bytes already include live pool and graph allocations.
    // Add only unused pages, never device-wide usage from other processes.
    if (reserved > used)
        bytes += reserved - used;
    return std::max(bytes, local_memory_usage());
}

std::optional<std::size_t> shared_memory_available(int device) {
#ifdef _WIN32
    const auto budget = device_allocation_budget(device);
    if (budget->adapter) {
        DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
        if (SUCCEEDED(budget->adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_NON_LOCAL, &memory)))
            return memory.Budget > memory.CurrentUsage ? std::size_t(memory.Budget - memory.CurrentUsage) : 0;
    }
#endif
    return std::nullopt;
}

std::size_t routed_host_pinning_room(int device, std::size_t host_headroom, std::size_t reserve) {
    const auto room = std::min(host_headroom, shared_memory_available(device).value_or(host_headroom));
    return room - std::min(room, reserve);
}

std::pair<std::uint64_t, std::uint64_t> Context::pool_memory_stats() const {
    DeviceGuard guard(device_);
    std::uint64_t used = 0, reserved = 0;
    const auto add = [&](cudaMemPool_t memory) {
        if (!memory)
            return;
        std::uint64_t current_used = 0, current_reserved = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(memory, cudaMemPoolAttrUsedMemCurrent, &current_used));
        TYLOINFER_NATIVE_CUDA_CHECK(
            cudaMemPoolGetAttribute(memory, cudaMemPoolAttrReservedMemCurrent, &current_reserved));
        used += current_used;
        reserved += current_reserved;
    };
    std::lock_guard lock(allocation_budget_->graph_memory_mutex);
    for (const auto memory : allocation_budget_->graph_memory_pools)
        add(memory);
    return {used, reserved};
}

std::size_t Context::reusable_workspace_bytes() const {
    if (!pool_)
        return 0;
    DeviceGuard guard(device_);
    std::uint64_t used = 0, reserved = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrUsedMemCurrent, &used));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool_, cudaMemPoolAttrReservedMemCurrent, &reserved));
    return reserved > used ? std::size_t(reserved - used) : 0;
}

void Context::trim_pool_pages() const {
    std::lock_guard lock(allocation_budget_->graph_memory_mutex);
    for (const auto memory : allocation_budget_->graph_memory_pools)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolTrimTo(memory, 0));
}

std::size_t reusable_dense_weight_bytes(int device) {
    DeviceGuard guard(device);
    const auto budget = device_allocation_budget(device);
    std::lock_guard lock(budget->graph_memory_mutex);
    const auto pool = budget->dense_weight_memory_pool;
    if (!pool)
        return 0;
    std::uint64_t used = 0, reserved = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
    return reserved > used ? std::size_t(reserved - used) : 0;
}

std::size_t Context::available_memory() const {
    DeviceGuard guard(device_);
    std::size_t free = 0, total = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemGetInfo(&free, &total));
    return available_memory(free, memory_stats().limit ? resident_memory_usage() : 0);
}

std::size_t Context::available_memory(std::size_t free, std::size_t resident) const {
    DeviceGuard guard(device_);
    if (const auto physical = physical_device_memory_stats(device_))
        free = std::min(free, physical->free);
#ifdef _WIN32
    // CUDA may allocate beyond WDDM's current local-memory budget and let the
    // driver page live weights through system RAM. Price revocable caches and
    // new workspace against physical residency, before that silent slowdown.
    if (allocation_budget_->adapter) {
        DXGI_QUERY_VIDEO_MEMORY_INFO memory{};
        if (SUCCEEDED(allocation_budget_->adapter->QueryVideoMemoryInfo(0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &memory))) {
            const auto available =
                memory.Budget > memory.CurrentUsage ? std::size_t(memory.Budget - memory.CurrentUsage) : 0;
            if (available < free) {
                static std::atomic<bool> reported{false};
                if (tyloi::cuda::env_lookup("TYLOINFER_PROFILE_SSD_EXPERTS") &&
                    !reported.exchange(true, std::memory_order_relaxed))
                    std::fprintf(stderr,
                                 "cuda_residency_budget scope=first_limit cuda_free_bytes=%zu budget_bytes=%llu "
                                 "usage_bytes=%llu available_bytes=%zu\n",
                                 free, static_cast<unsigned long long>(memory.Budget),
                                 static_cast<unsigned long long>(memory.CurrentUsage), available);
                free = available;
            }
        }
    }
#endif
    const auto budget = memory_stats();
    if (budget.limit) {
        free = std::min(free, resident < budget.limit ? budget.limit - resident : 0);
    }
    return free;
}

AllocationHeadroom Context::allocation_headroom() const {
    DeviceGuard guard(device_);
    AllocationHeadroom result;
    // available_memory already bounds physical free space by the process
    // budget, including all pools' reserved pages. Read it outside the pool
    // mutex because resident_memory_usage also queries those pools.
    result.free = available_memory();
    result.free += transient_workspace_available();
    if (!async_allocations_)
        return result;
    std::lock_guard lock(allocation_budget_->graph_memory_mutex);
    const auto idle = [](cudaMemPool_t memory) -> std::size_t {
        if (!memory)
            return 0;
        std::uint64_t used = 0, reserved = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(memory, cudaMemPoolAttrUsedMemCurrent, &used));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(memory, cudaMemPoolAttrReservedMemCurrent, &reserved));
        return reserved > used ? std::size_t(std::min<std::uint64_t>(reserved - used, SIZE_MAX)) : 0;
    };
    // Match allocate's non-graph pool selection. A resident allocation cannot
    // spend idle pages belonging to the default or prefill workspace pool.
    const auto resident = routed_weight_allocations  ? allocation_budget_->routed_weight_memory_pool
                          : dense_weight_allocations ? allocation_budget_->dense_weight_memory_pool
                                                     : allocation_budget_->resident_memory_pool;
    const auto workspace = prefill_allocations ? allocation_budget_->prefill_memory_pool : pool_;
    result.resident_reusable = idle(resident);
    result.workspace_reusable = idle(workspace);
    // CUDA can still grow a fragmented pool despite enough aggregate idle
    // bytes. allocate's post-malloc check_memory_limit then rejects growth
    // beyond the actual budget; this snapshot does not waive that check.
    return result;
}

std::size_t Context::available_routed_weight_memory(std::size_t workspace_reserve) const {
    const auto available = available_memory();
    const auto headroom = available - std::min(available, workspace_reserve);
    if (!async_allocations_)
        return headroom;
    DeviceGuard guard(device_);
    std::uint64_t used = 0, reserved = 0;
    {
        std::lock_guard lock(allocation_budget_->graph_memory_mutex);
        const auto pool = allocation_budget_->routed_weight_memory_pool;
        if (!pool)
            return headroom;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrUsedMemCurrent, &used));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolGetAttribute(pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
    }
    // An existing routed pool page can be reused by another routed image
    // without consuming the separate space left for compute or graphs.
    const auto idle = reserved - std::min(reserved, used);
    return headroom + std::min<std::uint64_t>(idle, SIZE_MAX - headroom);
}

void* Context::try_allocate_routed_segment(std::size_t bytes, cudaStream_t stream) {
    check_failure();
    if (!bytes)
        return nullptr;
    DeviceGuard guard(device_);
    cudaStreamCaptureStatus capture;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone)
        return nullptr;

    reclaim_routed_segments(false);
    auto segment = std::make_unique<RoutedSegments::Segment>();
    if (!segment->address.reserve(bytes, bytes))
        return nullptr;
    const auto capacity = segment->address.granularity();
    if (capacity > available_memory())
        return nullptr;
    check_memory_limit(capacity);
    charge_allocation(capacity);
    try {
        if (!segment->address.map_range(0, 1, [] { return vmm::VmmChunk(0); })) {
            segment.reset();
            uncharge_allocation(capacity);
            return nullptr;
        }
        check_memory_limit();
        auto* pointer = segment->address.base();
        std::lock_guard lock(routed_segments_->mutex);
        routed_segments_->blocks.emplace(pointer, std::move(segment));
        if (tyloi::cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false) && routed_segments_->blocks.size() == 1)
            std::cerr << "runtime_routed_segment active=1 capacity=" << capacity << '\n';
        return pointer;
    } catch (...) {
        segment.reset();
        uncharge_allocation(capacity);
        throw;
    }
}

std::size_t Context::routed_segment_bytes(void* base) const {
    std::lock_guard lock(routed_segments_->mutex);
    const auto segment = routed_segments_->blocks.find(base);
    if (segment == routed_segments_->blocks.end() || segment->second->retiring)
        return 0;
    return segment->second->address.granularity();
}

void Context::retire_routed_segment(void* pointer, cudaStream_t stream) noexcept {
    internal::on_device_noexcept(device_, [&] {
        std::lock_guard lock(routed_segments_->mutex);
        auto& segment = *routed_segments_->blocks.at(pointer);
        segment.retiring = true;
        try {
            segment.retired.emplace();
            segment.retired->record(stream);
        } catch (...) {
            // Keep the mapping until an explicit device synchronization.
            try {
                std::rethrow_exception(std::current_exception());
            } catch (const std::exception& error) {
                std::fprintf(stderr, "runtime_routed_segment_retirement error=%s\n", error.what());
            } catch (...) {
                std::fputs("runtime_routed_segment_retirement error=unknown\n", stderr);
            }
            segment.retired.reset();
            segment.unfenced_ticket = routed_segments_->unfenced_issued.fetch_add(1, std::memory_order_release) + 1;
        }
    });
}

void Context::reclaim_routed_segments(bool shutting_down) {
    std::lock_guard lock(routed_segments_->mutex);
    const auto fenced = routed_segments_->unfenced_synchronized.load(std::memory_order_acquire);
    for (auto entry = routed_segments_->blocks.begin(); entry != routed_segments_->blocks.end();) {
        auto& segment = *entry->second;
        if (segment.retiring && (shutting_down || (segment.retired && segment.retired->ready()) ||
                                 (segment.unfenced_ticket && segment.unfenced_ticket <= fenced))) {
            const auto capacity = segment.address.granularity();
            entry = routed_segments_->blocks.erase(entry);
            uncharge_allocation(capacity);
        } else {
            ++entry;
        }
    }
}

void Context::reclaim_idle_memory() {
    const engine::memory_timing::Scope timing(engine::memory_timing::Operation::device_reclaim);
    DeviceGuard guard(device_);
    // Phase transitions must retire frees on all compute/transfer streams.
    // Trimming unused pages leaves live graph-pool allocations untouched.
    const auto unfenced = routed_segments_->unfenced_issued.load(std::memory_order_acquire);
    {
        const engine::memory_timing::Scope wait(engine::memory_timing::Operation::device_reclaim_wait);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
    }
    auto synchronized = routed_segments_->unfenced_synchronized.load(std::memory_order_relaxed);
    while (synchronized < unfenced &&
           !routed_segments_->unfenced_synchronized.compare_exchange_weak(
               synchronized, unfenced, std::memory_order_release, std::memory_order_relaxed)) {
    }
    {
        const engine::memory_timing::Scope segments(engine::memory_timing::Operation::device_reclaim_segments);
        reclaim_routed_segments(false);
    }
    {
        const engine::memory_timing::Scope trim(engine::memory_timing::Operation::device_reclaim_trim);
        trim_pool_pages();
    }
    if (tyloi::cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false)) {
        const auto ordinary = reusable_workspace_bytes();
        const auto routed = available_routed_weight_memory(SIZE_MAX);
        const auto [used, reserved] = pool_memory_stats();
        std::fprintf(stderr,
                     "cuda_pool_memory used=%llu reserved=%llu ordinary_idle=%zu routed_idle=%zu local_usage=%zu\n",
                     static_cast<unsigned long long>(used), static_cast<unsigned long long>(reserved), ordinary, routed,
                     local_memory_usage());
    }
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_RESIDENCY_MEMORY"); trace && trace[0] == '1') {
        std::lock_guard lock(graph_pool_mutex_);
        std::size_t cached = 0, blocks = 0;
        for (const auto& [stream, pool] : graph_pools_)
            for (const auto& [bytes, pointers] : pool.available) {
                cached += bytes * pointers.size();
                blocks += pointers.size();
            }
        std::fprintf(stderr, "graph_workspace_memory cached_bytes=%zu cached_blocks=%zu\n", cached, blocks);
    }
}

void Context::set_memory_limit(std::size_t bytes) {
    // Called by the engine only while no requests or expert transfers are active.
    reclaim_idle_memory();
    if (bytes && bytes < std::max(memory_stats().allocated, local_memory_usage()))
        throw Error("resident memory budget is below live CUDA allocations");
    allocation_budget_->limit = bytes;
}

void Context::check_memory_limit(std::size_t additional) const {
    check_failure();
    if (!allocation_budget_->limit)
        return;
    auto usage = local_memory_usage();
    // Completed asynchronous frees can leave reusable pool pages charged to
    // WDDM. Release those pages before pricing a new allocation against the
    // process limit; the logical allocation budget remains checked separately.
    if (allocation_retry && async_allocations_ && pool_ &&
        (usage > allocation_budget_->limit || additional > allocation_budget_->limit - usage)) {
        trim_pool_pages();
        usage = local_memory_usage();
    }
    if (allocation_retry && (usage > allocation_budget_->limit || additional > allocation_budget_->limit - usage)) {
        // A layer transition may still have frees pending on transfer/compute
        // streams. Retire them before rejecting a request against physical use.
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
        trim_pool_pages();
        usage = local_memory_usage();
    }
    if (usage > allocation_budget_->limit || additional > allocation_budget_->limit - usage) {
        const auto [pool_used, pool_reserved] = pool_memory_stats();
        throw ResourceExhausted(
            "CUDA process VRAM limit exceeded: local_usage=" + std::to_string(usage) +
            " requested=" + std::to_string(additional) + " limit=" + std::to_string(allocation_budget_->limit) +
            " owned=" + std::to_string(memory_stats().allocated) + " pool_used=" + std::to_string(pool_used) +
            " pool_reserved=" + std::to_string(pool_reserved));
    }
}

Context::WorkspaceLoan::~WorkspaceLoan() {
    if (alias)
        internal::on_device_noexcept(device, [&] { alias->release(); });
}

void Context::begin_workspace_loan(const std::vector<std::pair<void*, std::size_t>>& regions, cudaStream_t stream,
                                   std::shared_ptr<void> backing) {
    check_failure();
    std::lock_guard lock(graph_pool_mutex_);
    if (workspace_loan_)
        throw Error("CUDA workspace loan is already active");
    auto loan = std::make_unique<WorkspaceLoan>();
    loan->device = device_;
    loan->stream = stream;
    loan->thread = std::this_thread::get_id();
    for (const auto& [pointer, bytes] : regions) {
        const auto raw = reinterpret_cast<std::uintptr_t>(pointer);
        const auto begin = (raw + 255) & ~std::uintptr_t(255);
        if (begin - raw >= bytes)
            continue;
        const auto size = (bytes - (begin - raw)) & ~std::size_t(255);
        if (size && !loan->free.emplace(begin, size).second)
            throw Error("duplicate CUDA workspace loan region");
    }
    for (auto it = loan->free.begin(); it != loan->free.end(); ++it) {
        const auto next = std::next(it);
        if (next == loan->free.end())
            break;
        if (it->first + it->second > next->first)
            throw Error("overlapping CUDA workspace loan regions");
    }
    if (backing && loan->free.size() > 1) {
        // Independent live allocations cannot be joined by their addresses.
        // Registered VMM segments can share a new contiguous virtual range.
        std::lock_guard segments(routed_segments_->mutex);
        std::map<std::size_t, std::vector<const vmm::VmmRange*>> groups;
        for (const auto& [base, bytes] : loan->free) {
            const auto segment = routed_segments_->blocks.find(reinterpret_cast<void*>(base));
            if (segment == routed_segments_->blocks.end() || segment->second->retiring)
                continue;
            const auto& address = segment->second->address;
            if (address.granularity() == bytes)
                groups[bytes].push_back(&address);
        }
        const auto largest = std::ranges::max_element(groups, {}, [](const auto& group) {
            return group.second.size() > 1 ? group.first * group.second.size() : 0;
        });
        if (largest != groups.end() && largest->second.size() > 1) {
            const DeviceGuard guard(device_);
            auto alias = std::make_unique<vmm::VmmRange>();
            if (alias->alias(largest->second)) {
                loan->alias_origins.reserve(largest->second.size());
                for (const auto* origin : largest->second) {
                    const auto base = reinterpret_cast<std::uintptr_t>(origin->base());
                    loan->alias_origins.push_back(base);
                    loan->free.erase(base);
                }
                loan->free.emplace(reinterpret_cast<std::uintptr_t>(alias->base()),
                                   largest->first * largest->second.size());
                loan->alias = std::move(alias);
            }
        }
    }
    for (auto it = loan->free.begin(); it != loan->free.end(); ++it) {
        const auto next = std::next(it);
        if (next == loan->free.end())
            break;
        // Keep a gap between distinct allocations even when the allocator
        // happened to place them adjacently. Never coalesce across their bounds.
        if (it->first + it->second == next->first)
            it->second -= 256;
    }
    loan->backing = std::move(backing);
    workspace_loan_ = std::move(loan);
}
void Context::suspend_workspace_loan() {
    std::lock_guard lock(graph_pool_mutex_);
    if (workspace_loan_)
        workspace_loan_->enabled = false;
}
bool Context::resume_workspace_loan(cudaStream_t stream) {
    std::lock_guard lock(graph_pool_mutex_);
    if (!workspace_loan_ || workspace_loan_->retiring || workspace_loan_->stream != stream ||
        workspace_loan_->thread != std::this_thread::get_id() || !workspace_loan_->live.empty())
        return false;
    workspace_loan_->enabled = true;
    return true;
}
void Context::end_workspace_loan() {
    check_failure();
    std::unique_ptr<WorkspaceLoan> released;
    {
        std::lock_guard lock(graph_pool_mutex_);
        if (workspace_loan_ && !workspace_loan_->live.empty()) {
            std::size_t bytes = 0;
            for (const auto& [p, n] : workspace_loan_->live)
                bytes += n;
            throw Error("CUDA workspace loan still has live tensors: count=" +
                        std::to_string(workspace_loan_->live.size()) + " bytes=" + std::to_string(bytes));
        }
        released = std::move(workspace_loan_);
    }
    // Backing tensors can release through this Context; destroy them outside the lock.
}
void Context::transfer_workspace_loan(Context& target, cudaStream_t stream, bool transient_resident) {
    check_failure();
    target.check_failure();
    if (&target == this)
        return;
    if (target.device_ != device_)
        throw Error("workspace loan cannot cross CUDA devices");
    std::scoped_lock lock(graph_pool_mutex_, target.graph_pool_mutex_);
    if (!workspace_loan_)
        throw Error("workspace loan transfer has no active loan");
    if (workspace_loan_->retiring)
        throw Error("workspace loan transfer is retiring");
    if (!workspace_loan_->live.empty()) {
        std::size_t bytes = 0;
        for (const auto& [pointer, size] : workspace_loan_->live)
            bytes += size;
        throw Error("workspace loan transfer still has live tensors: count=" +
                    std::to_string(workspace_loan_->live.size()) + " bytes=" + std::to_string(bytes));
    }
    if (target.workspace_loan_)
        throw Error("workspace loan target already owns a loan");
    workspace_loan_->stream = stream;
    workspace_loan_->thread = std::this_thread::get_id();
    workspace_loan_->enabled = true;
    workspace_loan_->transient_resident = transient_resident;
    target.workspace_loan_ = std::move(workspace_loan_);
}

std::size_t Context::transient_workspace_available() const {
    std::lock_guard lock(graph_pool_mutex_);
    if (!workspace_loan_ || !workspace_loan_->transient_resident || !workspace_loan_->enabled ||
        workspace_loan_->thread != std::this_thread::get_id())
        return 0;
    std::size_t bytes = 0;
    for (const auto& [pointer, size] : workspace_loan_->free)
        bytes += size;
    return bytes;
}
void Context::retire_workspace_loan() noexcept {
    std::unique_ptr<WorkspaceLoan> released;
    try {
        {
            std::lock_guard lock(graph_pool_mutex_);
            if (!workspace_loan_)
                return;
            workspace_loan_->enabled = false;
            workspace_loan_->retiring = true;
            if (workspace_loan_->live.empty())
                released = std::move(workspace_loan_);
        }
        if (released) {
            const auto stream = released->stream;
            retire_loan_backing(std::move(released), stream);
        }
    } catch (...) {
        // Tensor destruction is noexcept. Keeping the loan attached preserves
        // its backing and lets the final live allocation retry retirement.
    }
}

void Context::retire_loan_backing(std::unique_ptr<WorkspaceLoan> loan, cudaStream_t stream) noexcept {
    std::exception_ptr failure;
    try {
        if (!failed_.load(std::memory_order_acquire)) {
            DeviceGuard guard(device_);
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
            return;
        }
    } catch (...) {
        failure = std::current_exception();
    }
    remember_failure(failure);
    try {
        std::lock_guard lock(graph_pool_mutex_);
        loan->next = std::move(failed_workspace_loans_);
        failed_workspace_loans_ = std::move(loan);
    } catch (...) {
        untracked_retirement_.store(true, std::memory_order_relaxed);
        (void)loan.release();
    }
}
bool Context::workspace_loan_active() const {
    std::lock_guard lock(graph_pool_mutex_);
    return bool(workspace_loan_);
}
bool Context::owns_workspace_allocation(void* pointer) const {
    std::lock_guard lock(graph_pool_mutex_);
    return workspace_loan_ && workspace_loan_->live.contains(pointer);
}
std::size_t Context::workspace_available() const {
    std::lock_guard lock(graph_pool_mutex_);
    std::size_t bytes = 0;
    if (workspace_loan_ && workspace_loan_->enabled && workspace_loan_->thread == std::this_thread::get_id())
        for (const auto& [p, n] : workspace_loan_->free)
            bytes += n;
    return bytes;
}

std::size_t Context::workspace_largest_available(cudaStream_t stream) const {
    if (!stream)
        stream = current_stream(device_).stream();
    std::lock_guard lock(graph_pool_mutex_);
    if (!workspace_loan_ || !workspace_loan_->enabled || workspace_loan_->thread != std::this_thread::get_id() ||
        workspace_loan_->stream != stream)
        return 0;
    std::size_t result = 0;
    for (const auto& [pointer, bytes] : workspace_loan_->free)
        result = std::max(result, bytes);
    return result;
}

bool Context::workspace_allocations_fit(const std::vector<std::size_t>& allocations, std::size_t ordinary,
                                        cudaStream_t stream) const {
    if (!stream)
        stream = current_stream(device_).stream();
    std::vector<std::size_t> intervals;
    {
        std::lock_guard lock(graph_pool_mutex_);
        if (workspace_loan_ && workspace_loan_->enabled && workspace_loan_->thread == std::this_thread::get_id() &&
            workspace_loan_->stream == stream)
            for (const auto& [pointer, bytes] : workspace_loan_->free)
                intervals.push_back(bytes);
    }
    for (const auto bytes : allocations) {
        if (!bytes)
            continue;
        if (bytes <= SIZE_MAX - 255) {
            const auto aligned = (bytes + 255) & ~std::size_t(255);
            auto best = intervals.end();
            for (auto it = intervals.begin(); it != intervals.end(); ++it)
                if (*it >= aligned && (best == intervals.end() || *it < *best))
                    best = it;
            if (best != intervals.end()) {
                *best -= aligned;
                continue;
            }
        }
        if (bytes > ordinary)
            return false;
        ordinary -= bytes;
    }
    return true;
}

std::vector<std::pair<void*, std::size_t>> Context::workspace_touched_regions() const {
    std::lock_guard lock(graph_pool_mutex_);
    std::vector<std::pair<void*, std::size_t>> result;
    if (!workspace_loan_)
        return result;
    const auto& loan = *workspace_loan_;
    auto ranges = loan.touched;
    if (loan.alias) {
        ranges.clear();
        const auto base = reinterpret_cast<std::uintptr_t>(loan.alias->base());
        const auto gran = loan.alias->granularity();
        for (const auto& [begin, size] : loan.touched) {
            if (begin < base || begin - base >= gran * loan.alias_origins.size()) {
                ranges.emplace_back(begin, size);
                continue;
            }
            for (std::size_t offset = begin - base, remaining = size; remaining;) {
                const auto within = offset % gran;
                const auto part = std::min<std::size_t>(remaining, gran - within);
                ranges.emplace_back(loan.alias_origins.at(offset / gran) + within, part);
                offset += part;
                remaining -= part;
            }
        }
    }
    std::sort(ranges.begin(), ranges.end());
    for (const auto& [begin, size] : ranges) {
        if (!result.empty()) {
            auto& last = result.back();
            const auto previous = reinterpret_cast<std::uintptr_t>(last.first);
            if (begin <= previous + last.second) {
                last.second = std::max(previous + last.second, begin + size) - previous;
                continue;
            }
        }
        result.emplace_back(reinterpret_cast<void*>(begin), size);
    }
    return result;
}

namespace {
thread_local GraphAllocationPlan* graph_allocation_plan = nullptr;
thread_local GraphAllocationPlan* graph_warmup_plan = nullptr;
StreamHandle graph_stream(const std::shared_ptr<Context>& context, cudaStream_t stream) {
    const auto device = context->device();
    if (const auto active = active_streams.find(device);
        active != active_streams.end() && active->second.stream() == stream && active->second.lifetime())
        return active->second;
    auto& primary = context->stream();
    if (primary.get() == stream)
        return StreamHandle(device, stream, std::shared_ptr<Stream>(context, &primary));
    return StreamHandle(device, stream);
}
std::size_t graph_size_class(std::size_t bytes) {
    if (bytes < 4096)
        return bytes;
    std::size_t capacity = 4096;
    while (capacity < bytes) {
        if (capacity > SIZE_MAX / 2)
            throw Error("CUDA graph workspace size overflows");
        capacity *= 2;
    }
    return capacity;
}
} // namespace
GraphAllocationPlan* GraphAllocationPlan::current() noexcept { return graph_allocation_plan; }
GraphAllocationPlan* GraphAllocationPlan::warming() noexcept { return graph_warmup_plan; }
GraphAllocationPlan::~GraphAllocationPlan() {
    end();
    end_warmup();
    discard_sizes();
}
void GraphAllocationPlan::discard_sizes() noexcept {
    for (const auto& [key, context] : owned_pools_) {
        internal::on_device_noexcept(key.first, [&] { (void)cudaStreamSynchronize(key.second); });
        context->end_graph_pool(key.second);
    }
    owned_pools_.clear();
    buckets_.clear();
    streams_.clear();
}
void GraphAllocationPlan::ensure_pool(const std::shared_ptr<Context>& context, const StreamHandle& participant) {
    const auto stream = participant.stream();
    const auto key = std::make_pair(context->device(), stream);
    auto [owner, inserted] = streams_.try_emplace(key, participant);
    if (!inserted && !owner->second.lifetime())
        owner->second = participant;
    if (context->has_graph_pool(stream))
        return;
    context->begin_graph_pool(stream);
    try {
        owned_pools_.emplace(key, context);
    } catch (...) {
        context->end_graph_pool(stream);
        throw;
    }
}
void GraphAllocationPlan::begin_warmup() {
    if (graph_warmup_plan)
        throw Error("nested CUDA graph warmup plan");
    graph_warmup_plan = this;
}
void GraphAllocationPlan::end_warmup() noexcept {
    if (graph_warmup_plan == this)
        graph_warmup_plan = nullptr;
}
std::vector<std::pair<std::shared_ptr<Context>, StreamHandle>> GraphAllocationPlan::participants() const {
    std::vector<std::pair<std::shared_ptr<Context>, StreamHandle>> result;
    for (const auto& [key, bucket] : buckets_) {
        const auto [device, stream, size] = key;
        if (std::none_of(result.begin(), result.end(), [&](const auto& value) {
                return value.second.device_index() == device && value.second.stream() == stream;
            }))
            result.emplace_back(bucket.context, streams_.at({device, stream}));
    }
    return result;
}
void GraphAllocationPlan::begin() {
    if (graph_allocation_plan)
        throw Error("nested CUDA graph allocation observation");
    graph_allocation_plan = this;
}
void GraphAllocationPlan::end() noexcept {
    if (graph_allocation_plan == this)
        graph_allocation_plan = nullptr;
}
void GraphAllocationPlan::freeze() {
    if (conservative_) {
        live_.clear();
        events_.clear();
        for (auto& [key, bucket] : buckets_)
            bucket.live = 0;
        return;
    }
    for (const auto& [pointer, lifetime] : live_)
        events_[lifetime.event].persistent = true;
    for (auto& [key, bucket] : buckets_)
        bucket.live = bucket.peak = 0;
    for (const auto& event : events_) {
        if (events_[event.first].persistent)
            continue;
        auto& bucket = buckets_.at(event.key);
        if (event.allocate) {
            ++bucket.live;
            bucket.peak = std::max(bucket.peak, bucket.live);
        } else
            --bucket.live;
    }
    live_.clear();
    events_.clear();
    for (auto& [key, bucket] : buckets_)
        bucket.live = 0;
}
void GraphAllocationPlan::observe(Context& context, cudaStream_t stream, void* pointer, std::size_t bytes) {
    if (!pointer)
        return;
    auto owner = context.shared_from_this();
    ensure_pool(owner, graph_stream(owner, stream));
    Key key{context.device(), stream, graph_size_class(bytes)};
    auto& bucket = buckets_[key];
    if (!bucket.context)
        bucket.context = std::move(owner);
    const auto first = events_.size();
    events_.push_back({key, first, true});
    try {
        if (!live_
                 .emplace(std::make_pair(context.device(), reinterpret_cast<std::uintptr_t>(pointer)),
                          Lifetime{key, first})
                 .second)
            throw Error("CUDA graph preparation reused a live allocation");
    } catch (...) {
        events_.pop_back();
        throw;
    }
    ++bucket.live;
    bucket.peak = std::max(bucket.peak, bucket.live);
}
void GraphAllocationPlan::release(int device, void* pointer) noexcept {
    const auto it = live_.find({device, reinterpret_cast<std::uintptr_t>(pointer)});
    if (it == live_.end())
        return;
    const auto lifetime = it->second;
    try {
        events_.push_back({lifetime.key, lifetime.event, false});
    } catch (...) {
        conservative_ = true;
    }
    auto bucket = buckets_.find(lifetime.key);
    if (bucket != buckets_.end() && bucket->second.live)
        --bucket->second.live;
    live_.erase(it);
}
bool GraphAllocationPlan::release_pool(int device, cudaStream_t stream) noexcept {
    return owned_pools_.erase({device, stream}) != 0;
}
void GraphAllocationPlan::add(const Miss& miss) {
    Key key{miss.stream.device_index(), miss.stream.stream(), miss.bytes};
    auto& bucket = buckets_[key];
    if (!bucket.context)
        bucket.context = miss.context;
    ensure_pool(bucket.context, miss.stream);
    bucket.peak = std::max(bucket.peak, miss.required);
}
GraphAllocationPlan::Sizes GraphAllocationPlan::sizes_for(const StreamHandle& participant) const {
    Sizes sizes;
    for (const auto& [key, bucket] : buckets_) {
        const auto [device, stream, bytes] = key;
        if (device == participant.device_index() && stream == participant.stream() && bucket.peak)
            sizes.emplace_back(bytes, bucket.peak);
    }
    return sizes;
}
void GraphAllocationPlan::seed(std::span<const Sizes::value_type> sizes, const std::shared_ptr<Context>& context,
                               const StreamHandle& stream) {
    if (sizes.empty())
        return;
    // Admission may retire the previous window before this plan can bind its
    // branch. Hold a pool reference through that admission boundary.
    const auto key = std::make_pair(context->device(), stream.stream());
    if (!owned_pools_.contains(key) && context->retain_graph_pool(stream.stream())) {
        try {
            owned_pools_.emplace(key, context);
        } catch (...) {
            context->end_graph_pool(stream.stream());
            throw;
        }
    }
    for (const auto& [bytes, count] : sizes)
        add(Miss{context, stream, bytes, count});
}
std::vector<std::pair<tyloi::Device, std::size_t>> GraphAllocationPlan::growth() const {
    std::map<int, std::size_t> bytes;
    for (const auto& [key, bucket] : buckets_) {
        const auto [device, stream, size] = key;
        const auto available = bucket.context->graph_available(stream, size);
        const auto count = bucket.peak > available ? bucket.peak - available : 0;
        if (count && (size > SIZE_MAX / count || bytes[device] > SIZE_MAX - size * count))
            throw Error("CUDA graph workspace growth overflows");
        bytes[device] += size * count;
    }
    std::vector<std::pair<tyloi::Device, std::size_t>> result;
    for (const auto& [device, size] : bytes)
        if (size)
            result.emplace_back(tyloi::Device{tyloi::kCUDA, device}, size);
    return result;
}
void GraphAllocationPlan::materialize() {
    for (const auto& [key, bucket] : buckets_) {
        const auto [device, stream, size] = key;
        const auto available = bucket.context->graph_available(stream, size);
        if (available >= bucket.peak)
            continue;
        const auto count = bucket.peak;
        std::vector<void*> blocks;
        blocks.reserve(count);
        try {
            bucket.context->graph_strict_warmup(stream, false);
            bucket.context->begin_graph_warmup(stream);
            try {
                for (std::size_t i = 0; i < count; ++i)
                    blocks.push_back(bucket.context->allocate(size, stream));
            } catch (...) {
                bucket.context->end_graph_warmup(stream);
                throw;
            }
            bucket.context->end_graph_warmup(stream);
            for (auto* block : blocks)
                bucket.context->release(block, size, stream);
        } catch (...) {
            for (auto* block : blocks)
                bucket.context->release(block, size, stream);
            throw;
        }
    }
}
std::size_t Context::graph_available(cudaStream_t stream, std::size_t bytes) const {
    std::lock_guard lock(graph_pool_mutex_);
    const auto pool = graph_pools_.find(stream);
    if (pool == graph_pools_.end())
        throw Error("CUDA graph allocation plan lost its pool");
    const auto it = pool->second.available.find(bytes);
    return it == pool->second.available.end() ? 0 : it->second.size();
}
void Context::graph_strict_warmup(cudaStream_t stream, bool enabled) {
    std::lock_guard lock(graph_pool_mutex_);
    const auto pool = graph_pools_.find(stream);
    if (pool == graph_pools_.end()) {
        if (enabled)
            throw Error("CUDA graph allocation plan lost its pool");
        return;
    }
    pool->second.strict_warmup = enabled;
}

void* Context::allocate(std::size_t bytes, cudaStream_t stream) {
    check_failure();
    if (bytes == 0) {
        return nullptr;
    }
    DeviceGuard guard(device_);
    const auto allocation_stream = stream != nullptr ? stream : stream_.get();
    bool capture_pool_miss = false, strict_warmup_miss = false, pooled_allocation = false;
    void* reused = nullptr;
    std::size_t required_blocks = 0;
    const auto requested_bytes = bytes;
    cudaMemPool_t allocation_pool = pool_;
    {
        std::lock_guard lock(graph_pool_mutex_);
        if (auto pool = graph_pools_.find(allocation_stream);
            pool != graph_pools_.end() && (pool->second.capturing || (pool->second.warming && !resident_allocations))) {
            if (pool->second.memory)
                allocation_pool = pool->second.memory;
            pooled_allocation = true;
            // Stable size classes let serial graph shapes share scratch. The
            // same request must use the same class in warmup and capture; a
            // free-form best-fit choice can consume a later operation's slot.
            bytes = graph_size_class(bytes);
            auto available = pool->second.available.find(bytes);
            if (available != pool->second.available.end() && !available->second.empty()) {
                reused = available->second.back();
                available->second.pop_back();
            } else {
                capture_pool_miss = pool->second.capturing;
                strict_warmup_miss = pool->second.warming && pool->second.strict_warmup;
                if (strict_warmup_miss) {
                    for (const auto pointer : pool->second.owned) {
                        const auto found = graph_allocation_sizes_.find(pointer);
                        if (found != graph_allocation_sizes_.end() && found->second == bytes)
                            ++required_blocks;
                    }
                    if (required_blocks == SIZE_MAX)
                        throw Error("CUDA graph workspace count overflows");
                    ++required_blocks;
                }
            }
        }
        if (!pooled_allocation && !GraphAllocationPlan::warming() && workspace_loan_ &&
            (!resident_allocations || workspace_loan_->transient_resident) && workspace_loan_->enabled &&
            workspace_loan_->stream == allocation_stream && workspace_loan_->thread == std::this_thread::get_id() &&
            bytes <= SIZE_MAX - 255) {
            auto& loan = *workspace_loan_;
            const auto aligned = (bytes + 255) & ~std::size_t(255);
            // Best fit keeps the large regions available for transfer images.
            auto best = loan.free.end();
            for (auto it = loan.free.begin(); it != loan.free.end(); ++it)
                if (it->second >= aligned && (best == loan.free.end() || it->second < best->second))
                    best = it;
            if (best != loan.free.end()) {
                const auto base = best->first, size = best->second;
                auto* result = reinterpret_cast<void*>(base);
                // Record conservatively before publishing the allocation.
                // A failed bookkeeping allocation can only cause extra restore.
                loan.touched.emplace_back(base, aligned);
                loan.live.emplace(result, aligned);
                auto interval = loan.free.extract(best);
                if (size > aligned) {
                    interval.key() = base + aligned;
                    interval.mapped() = size - aligned;
                    loan.free.insert(std::move(interval));
                }
                reused = result;
            }
        }
    }
    if (reused) {
        try {
            if (auto* plan = GraphAllocationPlan::current(); plan && !resident_allocations)
                plan->observe(*this, allocation_stream, reused, requested_bytes);
        } catch (...) {
            release(reused, bytes, allocation_stream);
            throw;
        }
        return reused;
    }
    if (capture_pool_miss)
        throw Error("CUDA graph capture requested an un-warmed allocation of " + std::to_string(bytes) + " bytes");
    if (strict_warmup_miss || (GraphAllocationPlan::warming() && !resident_allocations && !pooled_allocation)) {
        auto owner = shared_from_this();
        const auto size = strict_warmup_miss ? bytes : graph_size_class(bytes);
        const auto count = strict_warmup_miss ? required_blocks : 1;
        throw GraphAllocationPlan::Miss(owner, graph_stream(owner, allocation_stream), size, count);
    }
    void* pointer = nullptr;
    const bool async = async_allocations_;
    if (!allocation_retry && !async)
        throw ResourceExhausted("opportunistic CUDA allocation needs an asynchronous allocator");
    if (async && (resident_allocations || prefill_allocations) && !pooled_allocation) {
        // Pack the many small recurrent tensors into their own pages instead
        // of paying cudaMalloc's WDDM allocation granularity for every layer.
        std::lock_guard lock(allocation_budget_->graph_memory_mutex);
        auto& memory = !resident_allocations       ? allocation_budget_->prefill_memory_pool
                       : routed_weight_allocations ? allocation_budget_->routed_weight_memory_pool
                       : dense_weight_allocations  ? allocation_budget_->dense_weight_memory_pool
                                                   : allocation_budget_->resident_memory_pool;
        if (!memory) {
            cudaMemPoolProps properties{};
            properties.allocType = cudaMemAllocationTypePinned;
            properties.location.type = cudaMemLocationTypeDevice;
            properties.location.id = device_;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolCreate(&memory, &properties));
            try {
                std::uint64_t threshold = std::numeric_limits<std::uint64_t>::max();
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaMemPoolSetAttribute(memory, cudaMemPoolAttrReleaseThreshold, &threshold));
                if (resident_allocations && routed_weight_allocations) {
                    // Expert admission must not wait for a graph that is
                    // itself waiting for this cache to supply the weights.
                    int dependencies = 0;
                    TYLOINFER_NATIVE_CUDA_CHECK(
                        cudaMemPoolSetAttribute(memory, cudaMemPoolReuseAllowInternalDependencies, &dependencies));
                }
                allocation_budget_->graph_memory_pools.insert(memory);
            } catch (...) {
                (void)cudaMemPoolDestroy(memory);
                memory = nullptr;
                throw;
            }
        }
        allocation_pool = memory;
    }
    bool verify_pool_reuse = false;
    if (allocation_budget_->limit) {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(allocation_stream, &capture));
        if (capture == cudaStreamCaptureStatusNone) {
            const auto usage = local_memory_usage();
            if (async && allocation_pool && usage <= allocation_budget_->limit &&
                bytes > allocation_budget_->limit - usage) {
                std::uint64_t used = 0, reserved = 0;
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaMemPoolGetAttribute(allocation_pool, cudaMemPoolAttrUsedMemCurrent, &used));
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaMemPoolGetAttribute(allocation_pool, cudaMemPoolAttrReservedMemCurrent, &reserved));
                // Reusing existing pages need not increase WDDM's charge.
                // Check the actual charge after malloc and roll back if the
                // allocator had to grow the pool instead.
                verify_pool_reuse = reserved >= used && bytes <= reserved - used;
            }
            if (!verify_pool_reuse && (usage > allocation_budget_->limit || bytes > allocation_budget_->limit - usage))
                check_memory_limit(bytes);
        }
    }
    charge_allocation(bytes);
    try {
        auto result = async ? cudaMallocFromPoolAsync(&pointer, bytes, allocation_pool, allocation_stream)
                            : cudaMalloc(&pointer, bytes);
        if (result == cudaErrorMemoryAllocation && allocation_retry) {
            (void)cudaGetLastError();
            reclaim_idle_memory();
            result = async ? cudaMallocFromPoolAsync(&pointer, bytes, allocation_pool, allocation_stream)
                           : cudaMalloc(&pointer, bytes);
        }
        if (result == cudaErrorMemoryAllocation) {
            // A caller may continue with a smaller allocation or a different
            // staging path. Do not report the failed retry on its next launch.
            (void)cudaGetLastError();
            throw ResourceExhausted("CUDA allocation failed: requested=" + std::to_string(bytes) +
                                    " allocated=" + std::to_string(memory_stats().allocated));
        }
        TYLOINFER_NATIVE_CUDA_CHECK(result);
        if (verify_pool_reuse)
            check_memory_limit();
        if (pooled_allocation) {
            std::lock_guard lock(graph_pool_mutex_);
            graph_allocation_sizes_.emplace(pointer, bytes);
            graph_pools_.at(allocation_stream).owned.insert(pointer);
        }
    } catch (...) {
        if (pooled_allocation && pointer) {
            std::lock_guard lock(graph_pool_mutex_);
            graph_allocation_sizes_.erase(pointer);
            graph_pools_.at(allocation_stream).owned.erase(pointer);
        }
        if (pointer) {
            if (async_allocations_)
                (void)cudaFreeAsync(pointer, allocation_stream);
            else
                (void)cudaFree(pointer);
        }
        uncharge_allocation(bytes);
        throw;
    }
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_LARGE_ALLOCATIONS");
        trace && trace[0] == '1' && bytes >= (std::size_t(1) << 20))
        std::cerr << "cuda_large_allocate pointer=" << pointer << " bytes=" << bytes << " graph=" << pooled_allocation
                  << " resident=" << resident_allocations << '\n';
    try {
        if (auto* plan = GraphAllocationPlan::current(); plan && !resident_allocations)
            plan->observe(*this, allocation_stream, pointer, requested_bytes);
    } catch (...) {
        release(pointer, bytes, allocation_stream);
        throw;
    }
    return pointer;
}

void Context::release(void* pointer, std::size_t bytes, cudaStream_t stream) noexcept {
    if (pointer == nullptr) {
        return;
    }
    if (auto* plan = GraphAllocationPlan::current())
        plan->release(device_, pointer);
    const auto allocation_stream = stream != nullptr ? stream : stream_.get();
    std::unique_ptr<WorkspaceLoan> retired_loan;
    try {
        std::lock_guard lock(graph_pool_mutex_);
        if (workspace_loan_) {
            auto& loan = *workspace_loan_;
            if (auto it = loan.live.find(pointer); it != loan.live.end()) {
                if (loan.retiring) {
                    loan.live.erase(it);
                    if (loan.live.empty())
                        retired_loan = std::move(workspace_loan_);
                    else
                        return;
                } else {
                    const auto base = reinterpret_cast<std::uintptr_t>(pointer), size = it->second;
                    loan.live.erase(it);
                    decltype(loan.free.begin()) entry;
                    try {
                        entry = loan.free.emplace(base, size).first;
                    } catch (...) {
                        // Keep the dirty interval and return the backing with
                        // the lease even when this slice cannot be reused.
                        return;
                    }
                    if (entry != loan.free.begin()) {
                        auto before = std::prev(entry);
                        if (before->first + before->second == entry->first) {
                            before->second += entry->second;
                            loan.free.erase(entry);
                            entry = before;
                        }
                    }
                    auto after = std::next(entry);
                    if (after != loan.free.end() && entry->first + entry->second == after->first) {
                        entry->second += after->second;
                        loan.free.erase(after);
                    }
                    return;
                }
            }
        }
        if (!retired_loan) {
            if (auto capacity = graph_allocation_sizes_.find(pointer); capacity != graph_allocation_sizes_.end())
                bytes = capacity->second;
            if (auto pool = graph_pools_.find(allocation_stream);
                pool != graph_pools_.end() && pool->second.owned.count(pointer)) {
                pool->second.available[bytes].push_back(pointer);
                return;
            }
            if (failed_.load(std::memory_order_acquire)) {
                failed_releases_[bytes].push_back(pointer);
                return;
            }
            graph_allocation_sizes_.erase(pointer);
        }
    } catch (...) {
        // Tensor destruction is noexcept. A warm-up bookkeeping allocation
        // failure must release the CUDA allocation instead of terminating or
        // leaking it. During capture the size bucket already exists and the
        // preceding pop leaves enough vector capacity for this push.
        std::lock_guard lock(graph_pool_mutex_);
        // A host bookkeeping failure must never cudaFree an expert-cache
        // suballocation. Keeping the live record makes return fail safely.
        if (workspace_loan_ && workspace_loan_->live.count(pointer))
            return;
        if (failed_.load(std::memory_order_acquire)) {
            untracked_retirement_.store(true, std::memory_order_relaxed);
            return;
        }
        if (auto pool = graph_pools_.find(allocation_stream); pool != graph_pools_.end())
            pool->second.owned.erase(pointer);
        graph_allocation_sizes_.erase(pointer);
    }
    if (retired_loan) {
        // The backing owner can release storage through this Context. Wait for
        // the final allocation stream before dropping it, outside the lock.
        retire_loan_backing(std::move(retired_loan), allocation_stream);
        return;
    }
    internal::on_device_noexcept(device_, [&] {
        if (async_allocations_) {
            (void)cudaFreeAsync(pointer, allocation_stream);
        } else {
            (void)cudaFree(pointer);
        }
    });
    if (const auto* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_LARGE_ALLOCATIONS");
        trace && trace[0] == '1' && bytes >= (std::size_t(1) << 20))
        std::cerr << "cuda_large_release pointer=" << pointer << " bytes=" << bytes << '\n';
    uncharge_allocation(bytes);
}

bool Context::has_graph_pool(cudaStream_t stream) const {
    std::lock_guard lock(graph_pool_mutex_);
    return graph_pools_.count(stream) != 0;
}
bool Context::retain_graph_pool(cudaStream_t stream) {
    check_failure();
    std::lock_guard lock(graph_pool_mutex_);
    const auto found = graph_pools_.find(stream);
    if (found == graph_pools_.end() || found->second.retiring)
        return false;
    ++found->second.owners;
    return true;
}
void Context::begin_graph_pool(cudaStream_t stream) {
    check_failure();
    if (stream == nullptr) {
        throw std::invalid_argument("CUDA graph memory pool requires a stream");
    }
    std::lock_guard lock(graph_pool_mutex_);
    const auto [_, inserted] = graph_pools_.try_emplace(stream);
    if (!inserted) {
        throw Error("CUDA graph memory pool is already active on this stream");
    }
    if (async_allocations_) {
        try {
            // Graph scratch has a short lifetime compared with resident model
            // weights. Keep its backing pages separate so retiring a window can
            // return all of them despite live allocations in the default pool.
            DeviceGuard guard(device_);
            cudaMemPoolProps properties{};
            properties.allocType = cudaMemAllocationTypePinned;
            properties.location.type = cudaMemLocationTypeDevice;
            properties.location.id = device_;
            cudaMemPool_t memory = nullptr;
            bool created = false;
            std::lock_guard shared_lock(allocation_budget_->graph_memory_mutex);
            try {
                auto& pool = graph_pools_.at(stream);
                if (const auto shared = allocation_budget_->shared_graph_memory_pool) {
                    if (!allocation_budget_->shared_graph_pool_users) {
                        std::uint64_t threshold = std::numeric_limits<std::uint64_t>::max();
                        TYLOINFER_NATIVE_CUDA_CHECK(
                            cudaMemPoolSetAttribute(shared, cudaMemPoolAttrReleaseThreshold, &threshold));
                    }
                    ++allocation_budget_->shared_graph_pool_users;
                    pool.memory = shared;
                    return;
                }
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolCreate(&memory, &properties));
                created = true;
                std::uint64_t threshold = std::numeric_limits<std::uint64_t>::max();
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaMemPoolSetAttribute(memory, cudaMemPoolAttrReleaseThreshold, &threshold));
                allocation_budget_->graph_memory_pools.insert(memory);
                allocation_budget_->shared_graph_memory_pool = memory;
                ++allocation_budget_->shared_graph_pool_users;
                pool.memory = memory;
            } catch (...) {
                const auto original = std::current_exception();
                if (created) {
                    const auto result = cudaMemPoolDestroy(memory);
                    if (result != cudaSuccess) {
                        auto& failed = graph_pools_.at(stream);
                        failed.memory = memory;
                        failed.private_memory = true;
                        failed.retiring = true;
                        failed.owners = 0;
                        try {
                            TYLOINFER_NATIVE_CUDA_CHECK(result);
                        } catch (...) {
                            remember_failure(original, std::current_exception());
                        }
                    }
                }
                throw;
            }
        } catch (...) {
            if (!graph_pools_.at(stream).private_memory)
                graph_pools_.erase(stream);
            throw;
        }
    }
}

void Context::begin_graph_capture(cudaStream_t stream) {
    check_failure();
    std::lock_guard lock(graph_pool_mutex_);
    const auto pool = graph_pools_.find(stream);
    if (pool == graph_pools_.end()) {
        throw Error("CUDA graph capture requires a prepared memory pool");
    }
    if (pool->second.capturing) {
        throw Error("CUDA graph memory pool is already capturing");
    }
    pool->second.capturing = true;
}
void Context::begin_graph_warmup(cudaStream_t stream) {
    check_failure();
    std::lock_guard lock(graph_pool_mutex_);
    auto& pool = graph_pools_.at(stream);
    if (pool.warming || pool.capturing)
        throw Error("nested CUDA graph warmup");
    pool.warming = true;
}
void Context::end_graph_warmup(cudaStream_t stream) noexcept {
    std::lock_guard lock(graph_pool_mutex_);
    const auto pool = graph_pools_.find(stream);
    if (pool != graph_pools_.end())
        pool->second.warming = false;
}

void Context::end_graph_capture(cudaStream_t stream) noexcept {
    std::lock_guard lock(graph_pool_mutex_);
    if (const auto pool = graph_pools_.find(stream); pool != graph_pools_.end()) {
        pool->second.capturing = false;
        pool->second.warming = false;
    }
}

void Context::end_graph_pool(cudaStream_t stream) noexcept { retire_graph_pool(stream, false); }

void Context::retire_graph_pool(cudaStream_t stream, bool cleanup) noexcept {
    const auto original = std::current_exception();
    try {
        std::lock_guard retirement(retirement_mutex_);
        GraphPool* pool = nullptr;
        {
            std::lock_guard lock(graph_pool_mutex_);
            const auto found = graph_pools_.find(stream);
            if (found == graph_pools_.end())
                return;
            pool = &found->second;
            if (!pool->retiring) {
                if (--pool->owners)
                    return;
                pool->retiring = true;
                pool->retirement.allocations.swap(pool->available);
            }
        }
        if (failed_.load(std::memory_order_acquire) && !cleanup)
            return;
        DeviceGuard guard(device_);
    retire_blocks:
        for (;;) {
            const bool done = detail::retire_graph_pool(
                pool->retirement,
                [&](void* pointer) {
                    if (async_allocations_)
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaFreeAsync(pointer, stream));
                    else
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaFree(pointer));
                },
                [&] {
                    if (async_allocations_)
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
                },
                [&](const auto& allocations) {
                    std::lock_guard lock(graph_pool_mutex_);
                    for (const auto& [bytes, pointers] : allocations)
                        for (void* pointer : pointers) {
                            graph_allocation_sizes_.erase(pointer);
                            pool->owned.erase(pointer);
                            uncharge_allocation(bytes);
                        }
                },
                [&](std::exception_ptr failure) {
                    remember_failure(original ? original : failure, original ? failure : std::exception_ptr{});
                });
            if (!done)
                return;
            std::lock_guard lock(graph_pool_mutex_);
            // Tensor owners may return other blocks while the fence waits.
            // Keep those separate from the immutable submitted-free journal.
            if (pool->available.empty())
                break;
            pool->retirement = {};
            pool->retirement.allocations.swap(pool->available);
        }
        if (pool->memory && pool->private_memory) {
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolDestroy(pool->memory));
            pool->memory = nullptr;
        } else if (pool->memory) {
            std::lock_guard lock(allocation_budget_->graph_memory_mutex);
            if (!pool->shared_user_released) {
                pool->trim_required = !--allocation_budget_->shared_graph_pool_users;
                pool->shared_user_released = true;
            }
            if (pool->trim_required && !allocation_budget_->shared_graph_pool_users) {
                std::uint64_t threshold = 0;
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaMemPoolSetAttribute(pool->memory, cudaMemPoolAttrReleaseThreshold, &threshold));
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemPoolTrimTo(pool->memory, 0));
            }
        }
        std::lock_guard lock(graph_pool_mutex_);
        if (!pool->available.empty()) {
            pool->retirement = {};
            pool->retirement.allocations.swap(pool->available);
            goto retire_blocks;
        }
        graph_pools_.erase(stream);
    } catch (...) {
        const auto cleanup = std::current_exception();
        remember_failure(original ? original : cleanup, original ? cleanup : std::exception_ptr{});
    }
}

void Context::remember_failure(std::exception_ptr failure, std::exception_ptr cleanup) noexcept {
    try {
        std::lock_guard lock(failure_mutex_);
        if (!failure_)
            failure_ = std::move(failure);
        if (!cleanup_failure_)
            cleanup_failure_ = std::move(cleanup);
        failed_.store(true, std::memory_order_release);
    } catch (...) {
        failed_.store(true, std::memory_order_release);
    }
}

std::exception_ptr Context::retirement_cleanup_failure() const {
    std::lock_guard lock(failure_mutex_);
    return cleanup_failure_;
}

bool Context::has_failed_retirements() const noexcept {
    if (!failed_.load(std::memory_order_acquire))
        return false;
    try {
        std::lock_guard retirement(retirement_mutex_);
        std::lock_guard lock(graph_pool_mutex_);
        if (failed_graphs_ || failed_owners_ || retirements_in_progress_ || !failed_releases_.empty() ||
            !failed_release_retirement_.allocations.empty() || workspace_loan_ || failed_workspace_loans_ ||
            untracked_retirement_.load(std::memory_order_relaxed))
            return true;
        return !graph_pools_.empty();
    } catch (...) {
        return true;
    }
}

void Context::check_failure() const {
    if (!failed_.load(std::memory_order_acquire))
        return;
    std::exception_ptr failure;
    {
        std::lock_guard lock(failure_mutex_);
        failure = failure_;
    }
    if (failure)
        std::rethrow_exception(failure);
    throw Error("CUDA Context is unavailable after failed resource retirement");
}

void Context::retain_failed_graph(std::unique_ptr<FailedGraphRetirement> graph, std::exception_ptr failure) noexcept {
    remember_failure(std::move(failure));
    if (!graph)
        return;
    try {
        std::lock_guard lock(graph_pool_mutex_);
        graph->next = std::move(failed_graphs_);
        failed_graphs_ = std::move(graph);
    } catch (...) {
        // Native handles remain CUDA-owned, with no unconfirmed destruction.
        // Even a host bookkeeping failure must preserve the original error.
        untracked_retirement_.store(true, std::memory_order_relaxed);
        (void)graph.release();
    }
}

void Context::retain_failed_owner(std::unique_ptr<FailedContextOwner> owner, std::exception_ptr failure) noexcept {
    remember_failure(std::move(failure));
    if (!owner)
        return;
    try {
        std::lock_guard lock(graph_pool_mutex_);
        owner->next_ = failed_owners_;
        failed_owners_ = owner.release();
    } catch (...) {
        // Completion is unknown; even a bookkeeping failure cannot destroy
        // the host/device owners still consumed by the failed submission.
        (void)owner.release();
        untracked_retirement_.store(true, std::memory_order_relaxed);
    }
}

void Context::drain_graph_retirements() {
    // This is explicit cleanup, not permission to execute on a failed Context.
    // Keep the first failure even if a later cleanup succeeds.
    std::vector<cudaStream_t> pending;
    std::vector<int> devices{device_};
    std::unique_lock retirement(retirement_mutex_);
    FailedGraphRetirement* captured = nullptr;
    FailedContextOwner* owners = nullptr;
    {
        std::lock_guard lock(graph_pool_mutex_);
        captured = failed_graphs_.get();
        owners = failed_owners_;
        for (auto* graph = failed_graphs_.get(); graph; graph = graph->next.get())
            for (int device : graph->devices)
                if (std::find(devices.begin(), devices.end(), device) == devices.end())
                    devices.push_back(device);
    }
    // Ending our own failed capture must precede every device fence. A later
    // capture on the same stream belongs to somebody else and cannot be ended.
    for (auto* graph = captured; graph; graph = graph->next.get())
        if (graph->capturing) {
            DeviceGuard guard(device_);
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            unsigned long long id = 0;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamGetCaptureInfo(graph->capture_stream, &status, &id));
            if (status == cudaStreamCaptureStatusNone) {
                graph->capturing = false;
                continue;
            }
            if (!graph->capture_id || id != graph->capture_id)
                throw Error("cannot retire a CUDA capture owned by another graph");
            cudaGraph_t abandoned = nullptr;
            const auto ended = cudaStreamEndCapture(graph->capture_stream, &abandoned);
            if (abandoned)
                graph->graph = abandoned;
            if (ended == cudaSuccess || ended == cudaErrorStreamCaptureInvalidated) {
                graph->capturing = false;
                if (ended == cudaErrorStreamCaptureInvalidated)
                    (void)cudaGetLastError();
            } else {
                if (cudaStreamGetCaptureInfo(graph->capture_stream, &status, &id) == cudaSuccess &&
                    status == cudaStreamCaptureStatusNone)
                    graph->capturing = false;
                TYLOINFER_NATIVE_CUDA_CHECK(ended);
            }
        }
    for (auto* owner = owners; owner; owner = owner->next_)
        owner->fence();
    // No failed-context resource is released until every participating device
    // has confirmed completion, including the older graphs of this request.
    for (int device : devices) {
        DeviceGuard guard(device);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
    }
    for (;;) {
        FailedGraphRetirement* graph;
        {
            std::lock_guard lock(graph_pool_mutex_);
            graph = failed_graphs_.get();
        }
        if (!graph)
            break;
        if (graph->capturing)
            throw Error("another failed CUDA capture requires retirement before fencing");
        for (int device : graph->devices) {
            DeviceGuard guard(device);
            TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
        }
        DeviceGuard guard(device_);
        if (graph->executable) {
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphExecDestroy(graph->executable));
            graph->executable = nullptr;
        }
        if (graph->graph) {
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphDestroy(graph->graph));
            graph->graph = nullptr;
        }
        std::unique_ptr<FailedGraphRetirement> retired;
        {
            std::lock_guard lock(graph_pool_mutex_);
            retired = detail::extract_retired_record(failed_graphs_, graph);
            if (!retired)
                throw Error("failed CUDA graph retirement lost its completed record");
        }
        // Dropping retained streams/events may reenter Context bookkeeping.
        // A concurrently prepended record remains queued for its own fences.
    }
    DeviceGuard guard(device_);
    auto* fenced_owners = owners;
    for (;;) {
        if (!fenced_owners) {
            {
                std::lock_guard lock(graph_pool_mutex_);
                fenced_owners = failed_owners_;
            }
            if (!fenced_owners)
                break;
            // Concurrent returns form a separate wave. Check all of their
            // actual consumers/foreign captures before another device fence.
            for (auto* owner = fenced_owners; owner; owner = owner->next_)
                owner->fence();
            TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceSynchronize());
        }
        {
            std::lock_guard lock(graph_pool_mutex_);
            auto** link = &failed_owners_;
            while (*link && *link != fenced_owners)
                link = &(*link)->next_;
            if (!*link)
                throw Error("failed CUDA owner retirement lost its fenced wave");
            *link = nullptr;
            ++retirements_in_progress_;
        }
        // Only this detached, already-fenced wave can be destroyed. Newly
        // prepended owners remain queued and must pass their own fences.
        retirement.unlock();
        while (fenced_owners) {
            std::unique_ptr<FailedContextOwner> owner(fenced_owners);
            fenced_owners = fenced_owners->next_;
            owner->next_ = nullptr;
            owner.reset();
        }
        retirement.lock();
        {
            std::lock_guard lock(graph_pool_mutex_);
            --retirements_in_progress_;
        }
    }
    for (;;) {
        std::unique_ptr<WorkspaceLoan> loan;
        {
            std::lock_guard lock(graph_pool_mutex_);
            if (workspace_loan_ && workspace_loan_->retiring && workspace_loan_->live.empty())
                loan = std::move(workspace_loan_);
            else if (failed_workspace_loans_) {
                loan = std::move(failed_workspace_loans_);
                failed_workspace_loans_ = std::move(loan->next);
            }
        }
        if (!loan)
            break;
        {
            std::lock_guard lock(graph_pool_mutex_);
            ++retirements_in_progress_;
        }
        retirement.unlock();
        loan.reset();
        retirement.lock();
        {
            std::lock_guard lock(graph_pool_mutex_);
            --retirements_in_progress_;
        }
    }
    // Owners above can release graph-pool leases or their final live tensors.
    // Retire those pools in this same explicit drain, after every consumer and
    // before settling the ordinary failed-release journal.
    {
        std::lock_guard lock(graph_pool_mutex_);
        for (const auto& [stream, pool] : graph_pools_)
            if (pool.retiring)
                pending.push_back(stream);
    }
    retirement.unlock();
    for (auto stream : pending)
        retire_graph_pool(stream, true);
    retirement.lock();
    for (;;) {
        {
            std::lock_guard lock(graph_pool_mutex_);
            if (failed_release_retirement_.allocations.empty())
                failed_release_retirement_.allocations.swap(failed_releases_);
        }
        if (failed_release_retirement_.allocations.empty())
            break;
        const bool done = detail::retire_graph_pool(
            failed_release_retirement_,
            [&](void* pointer) {
                if (async_allocations_)
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaFreeAsync(pointer, stream_.get()));
                else
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaFree(pointer));
            },
            [&] {
                if (async_allocations_)
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream_.get()));
            },
            [&](const auto& allocations) {
                std::lock_guard lock(graph_pool_mutex_);
                for (const auto& [bytes, pointers] : allocations)
                    for (void* pointer : pointers) {
                        graph_allocation_sizes_.erase(pointer);
                        uncharge_allocation(bytes);
                    }
            },
            [&](std::exception_ptr error) { remember_failure(error); });
        if (!done)
            break;
        failed_release_retirement_ = {};
    }
    check_failure();
}

void Context::trim() {
    {
        std::lock_guard lock(graph_pool_mutex_);
        if (!graph_pools_.empty()) {
            throw Error("cannot trim CUDA memory while a graph pool is active");
        }
    }
    stream_.synchronize();
    if (async_allocations_) {
        DeviceGuard guard(device_);
        trim_pool_pages();
    }
    check_memory_limit();
}

} // namespace tyloi::cuda
