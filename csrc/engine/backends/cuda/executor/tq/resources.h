#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/blas.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"

#include <array>
#include <cstdint>
#include <memory>
#include <mutex>
#include <unordered_map>
#include <vector>

// Execution-owned CUDA resources for TQ.  Constructing the pool is deliberately
// device-free; a device is touched only when its first resource is requested.
struct TqPrefillPlan {
    tyloi::tensor::DenseTensor host, device;
    tyloi::cuda::Event done;
    ~TqPrefillPlan() noexcept;
};

struct TqPrefillPlanLease {
    std::shared_ptr<TqPrefillPlan> plan;
    cudaStream_t stream = nullptr;
    ~TqPrefillPlanLease() noexcept;
};

// Executor-owned resources for exact, independent TQ FP32 prefill tiles.
// One host lease serializes event/handle updates; each worker retains its own
// cuBLAS state. Destruction drains workers before releasing their resources.
struct TqParallelPrefill {
    explicit TqParallelPrefill(int device);
    ~TqParallelPrefill() noexcept;
    TqParallelPrefill(const TqParallelPrefill&) = delete;
    TqParallelPrefill& operator=(const TqParallelPrefill&) = delete;

    std::mutex mutex;
    std::array<cudaStream_t, 8> streams{};
    std::array<void*, 8> handles{};
    std::array<cudaEvent_t, 8> done{};
    cudaEvent_t ready = nullptr;

  private:
    int device_;
    void release() noexcept;
};

class TqGemmResources {
  public:
    explicit TqGemmResources(int device);
    ~TqGemmResources() noexcept;

    TqGemmResources(const TqGemmResources&) = delete;
    TqGemmResources& operator=(const TqGemmResources&) = delete;

    bool indexed_mma() const noexcept;
    bool prefill_mma() const noexcept;
    int device() const noexcept;
    std::shared_ptr<TqPrefillPlan> prefill_plan(std::int64_t bytes);
    std::shared_ptr<TqParallelPrefill> parallel_prefill();
    void disable_parallel_prefill();
    void retain(const MfqCudaStream& stream);
    cublasHandle_t get();
    TqProjectionGroup group(std::vector<::tyloi::encoding::TqTensor> weights);
    tyloi::cuda::BlasResources& blas() noexcept { return blas_; }

  private:
    int device_;
    bool indexed_mma_ = false;
    bool prefill_mma_ = false;
    mutable std::mutex mutex_;
    tyloi::cuda::BlasResources blas_;
    std::shared_ptr<TqParallelPrefill> parallel_prefill_;
    bool parallel_prefill_unavailable_ = false;
    std::vector<std::shared_ptr<TqPrefillPlan>> prefill_plans_;
    std::vector<std::shared_ptr<const TqProjectionGroup::Plan>> plans_;
};

class TqExec {
  public:
    TqExec() = default;
    ~TqExec() noexcept;

    TqExec(const TqExec&) = delete;
    TqExec& operator=(const TqExec&) = delete;

    std::shared_ptr<TqGemmResources> get(int device);
    bool empty() const noexcept;
    void drain();
    // The caller drains before clearing resources.
    void clear();

  private:
    mutable std::mutex mutex_;
    std::unordered_map<int, std::shared_ptr<TqGemmResources>> resources_;
};
