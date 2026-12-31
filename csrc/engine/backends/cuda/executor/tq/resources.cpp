#include "engine/backends/cuda/executor/tq/resources.h"

#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/error.h"

#include <algorithm>
#include <bit>
#include <exception>
#include <limits>
#include <stdexcept>

TqPrefillPlan::~TqPrefillPlan() noexcept {
    try {
        done.synchronize();
    } catch (...) {
    }
}

TqPrefillPlanLease::~TqPrefillPlanLease() noexcept {
    if (!plan)
        return;
    if (cudaEventRecord(plan->done.get(), stream) != cudaSuccess) {
        (void)cudaStreamSynchronize(stream);
    }
}

namespace {
void prefill_resource(cudaError_t status) {
    if (status == cudaErrorMemoryAllocation) {
        (void)cudaGetLastError();
        throw tyloi::engine::ResourceExhausted("TQ parallel prefill CUDA resource allocation failed");
    }
    TYLOINFER_NATIVE_CUDA_CHECK(status);
}
void prefill_resource(cublasStatus_t status) {
    if (status == CUBLAS_STATUS_ALLOC_FAILED)
        throw tyloi::engine::ResourceExhausted("TQ parallel prefill cuBLAS allocation failed");
    TYLOINFER_NATIVE_CUDA_CHECK(status);
}
} // namespace

TqParallelPrefill::TqParallelPrefill(int device) : device_(device) {
    const tyloi::cuda::DeviceGuard guard(device_);
    try {
        prefill_resource(cudaEventCreateWithFlags(&ready, cudaEventDisableTiming));
        for (std::size_t i = 0; i < streams.size(); ++i) {
            prefill_resource(cudaStreamCreateWithFlags(&streams[i], cudaStreamNonBlocking));
            cublasHandle_t handle = nullptr;
            const auto status = cublasCreate(&handle);
            handles[i] = handle;
            prefill_resource(status);
            prefill_resource(cublasSetStream(handle, streams[i]));
            prefill_resource(cublasSetMathMode(handle, CUBLAS_DEFAULT_MATH));
            prefill_resource(cublasSetPointerMode(handle, CUBLAS_POINTER_MODE_HOST));
            prefill_resource(cudaEventCreateWithFlags(&done[i], cudaEventDisableTiming));
        }
    } catch (...) {
        release();
        throw;
    }
}

void TqParallelPrefill::release() noexcept {
    try {
        const tyloi::cuda::DeviceGuard guard(device_);
        for (auto stream : streams)
            if (stream)
                (void)cudaStreamSynchronize(stream);
        for (std::size_t i = 0; i < streams.size(); ++i) {
            if (handles[i])
                (void)cublasDestroy(static_cast<cublasHandle_t>(handles[i]));
            if (done[i])
                (void)cudaEventDestroy(done[i]);
            if (streams[i])
                (void)cudaStreamDestroy(streams[i]);
            handles[i] = nullptr;
            done[i] = nullptr;
            streams[i] = nullptr;
        }
        if (ready)
            (void)cudaEventDestroy(ready);
        ready = nullptr;
    } catch (...) {
    }
}
TqParallelPrefill::~TqParallelPrefill() noexcept { release(); }

std::shared_ptr<TqParallelPrefill> TqGemmResources::parallel_prefill() {
    std::lock_guard<std::mutex> guard(mutex_);
    if (parallel_prefill_unavailable_)
        return {};
    if (!parallel_prefill_) {
        try {
            parallel_prefill_ = std::make_shared<TqParallelPrefill>(device_);
        } catch (const tyloi::engine::ResourceExhausted&) {
            parallel_prefill_unavailable_ = true;
            return {};
        }
    }
    return parallel_prefill_;
}

void TqGemmResources::disable_parallel_prefill() {
    std::shared_ptr<TqParallelPrefill> release;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        parallel_prefill_unavailable_ = true;
        release = std::move(parallel_prefill_);
    }
    // Destruction may wait for outstanding GPU work; never hold the owner
    // registry mutex during that wait. Other leases retain their own lifetime.
}

TqGemmResources::TqGemmResources(int device) : device_(device), blas_(device) {
    int major = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&major, cudaDevAttrComputeCapabilityMajor, device));
    indexed_mma_ = major >= 8;
    prefill_mma_ = major >= 7;
}

TqGemmResources::~TqGemmResources() noexcept = default;

bool TqGemmResources::indexed_mma() const noexcept { return indexed_mma_; }

TqProjectionGroup TqGemmResources::group(std::vector<::tyloi::encoding::TqTensor> weights) {
    std::lock_guard<std::mutex> guard(mutex_);
    for (auto at = plans_.begin(); at != plans_.end();) {
        if (TqProjectionGroup::expired(**at))
            at = plans_.erase(at);
        else if (TqProjectionGroup::matches(**at, weights))
            return TqProjectionGroup(std::move(weights), *at);
        else
            ++at;
    }
    TqProjectionGroup group(std::move(weights));
    plans_.push_back(group.plan_);
    return group;
}

bool TqGemmResources::prefill_mma() const noexcept { return prefill_mma_; }
int TqGemmResources::device() const noexcept { return device_; }

std::shared_ptr<TqPrefillPlan> TqGemmResources::prefill_plan(std::int64_t bytes) {
    if (bytes <= 0)
        throw std::invalid_argument("TQ prefill plan requires a positive capacity");
    std::lock_guard<std::mutex> guard(mutex_);
    for (const auto& plan : prefill_plans_) {
        if (plan.use_count() == 1 && plan->host.numel() >= bytes && plan->done.ready()) {
            mfq_cuda_record_stream(plan->device, mfq_get_current_cuda_stream(device_));
            return plan;
        }
    }
    std::erase_if(prefill_plans_, [](const auto& plan) { return plan.use_count() == 1 && plan->done.ready(); });
    auto plan = std::make_shared<TqPrefillPlan>();
    // Row descriptors vary with each expert wave. Keep geometric capacity
    // so slightly larger waves do not repeatedly register pinned memory.
    const auto rounded = std::bit_ceil(static_cast<std::uint64_t>(bytes));
    const auto capacity =
        rounded <= std::uint64_t(std::numeric_limits<std::int64_t>::max()) ? static_cast<std::int64_t>(rounded) : bytes;
    plan->host = ::tyloi::cuda::empty({capacity},
                                      tyloi::tensor::TensorOptions().dtype(tyloi::tensor::kUInt8).pinned_memory(true));
    // The executor keeps the plan after the request returns its workspace.
    const tyloi::cuda::ResidentAllocationScope resident;
    plan->device = ::tyloi::cuda::empty({capacity}, tyloi::tensor::TensorOptions()
                                                        .dtype(tyloi::tensor::kUInt8)
                                                        .device(tyloi::tensor::Device(tyloi::tensor::kCUDA, device_)));
    prefill_plans_.push_back(plan);
    return plan;
}

void TqGemmResources::retain(const MfqCudaStream& stream) {
    std::lock_guard<std::mutex> guard(mutex_);
    blas_.retain(stream);
}

cublasHandle_t TqGemmResources::get() { return blas_.get(); }

TqExec::~TqExec() noexcept {
    try {
        drain();
    } catch (...) {
    }
}

std::shared_ptr<TqGemmResources> TqExec::get(int device) {
    std::lock_guard<std::mutex> guard(mutex_);
    auto found = resources_.find(device);
    if (found != resources_.end())
        return found->second;
    auto resources = std::make_shared<TqGemmResources>(device);
    resources_.emplace(device, resources);
    return resources;
}

bool TqExec::empty() const noexcept {
    std::lock_guard<std::mutex> guard(mutex_);
    return resources_.empty();
}

void TqExec::clear() {
    std::lock_guard<std::mutex> guard(mutex_);
    resources_.clear();
}

void TqExec::drain() {
    std::vector<std::shared_ptr<TqGemmResources>> resources;
    {
        std::lock_guard<std::mutex> guard(mutex_);
        resources.reserve(resources_.size());
        for (auto& [_, resource] : resources_)
            resources.push_back(resource);
    }
    std::exception_ptr failure;
    for (const auto& resource : resources) {
        try {
            MfqCudaGuard guard(resource->device());
            TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    }
    if (failure)
        std::rethrow_exception(failure);
}
