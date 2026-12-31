#pragma once

#include "engine/tensor/tensor.h"
#include "engine/backends/cuda/native/stream.h"

#include <memory>
#include <mutex>
#include <vector>

namespace tyloi::cuda {

// One lease retains the route packet and any subsequent index upload until its
// consumer completes. Encoding-specific operators only consume the returned IDs.
class RouteReadback final : public std::enable_shared_from_this<RouteReadback> {
  public:
    explicit RouteReadback(StreamHandle stream);
    ~RouteReadback();
    bool matches(const StreamHandle& stream) const noexcept;
    // Deferred callers can overlap a copy with other work. Immediate callers
    // use mapped publication when supported, without a copy-engine round trip.
    // If pinned allocation is exhausted, immediate callers use pageable storage
    // with the same completion event; a later submission retries pinned memory.
    void submit(const tensor::DenseTensor& ids, bool deferred = false);
    void wait();
    void drain() noexcept;
    tensor::DenseTensor host_ids();
    tensor::DenseTensor host_indices(std::int64_t count);
    void begin_use();
    void record_use();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

class RouteReadbacks final {
  public:
    std::shared_ptr<RouteReadback> acquire(const StreamHandle& stream);
    // An optional ticket is already submitted for these IDs by the producer.
    std::vector<std::int64_t> read(const tensor::DenseTensor& ids, RouteReadback* submitted = nullptr);
    void drain();
    void clear();

  private:
    std::mutex mutex_;
    std::vector<std::shared_ptr<RouteReadback>> buffers_;
};

} // namespace tyloi::cuda
