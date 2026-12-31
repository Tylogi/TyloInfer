#pragma once
#include <cstddef>
#include <optional>

namespace tyloi {
namespace tensor {
class DenseTensor;
}
namespace tensor {
struct Device;
}
} // namespace tyloi

namespace tyloi::cuda {
tensor::DenseTensor allocate_routed_segment(tensor::Device device, std::size_t bytes);
tensor::DenseTensor allocate_pinned_upload(std::size_t bytes);
// Remaining WDDM shared-memory budget; absent on platforms without WDDM.
std::optional<std::size_t> shared_memory_available(int device);
std::size_t routed_host_pinning_room(int device, std::size_t host_headroom, std::size_t reserve);
// Keep long-lived request state out of the temporary async allocator pool.
class ResidentAllocationScope {
  public:
    explicit ResidentAllocationScope(bool enabled = true) noexcept;
    ~ResidentAllocationScope() noexcept { finish(); }
    ResidentAllocationScope(const ResidentAllocationScope&) = delete;
    ResidentAllocationScope& operator=(const ResidentAllocationScope&) = delete;
    void finish() noexcept;

  private:
    bool previous_, active_ = true;
};
// Evictable routed images must not share allocator pages with model weights.
class RoutedWeightAllocationScope {
  public:
    // Opportunistic admission must not wait for unrelated work to free memory.
    // A nested scope cannot re-enable retries disabled by its outer owner.
    explicit RoutedWeightAllocationScope(bool enabled = true, bool retry = true) noexcept;
    ~RoutedWeightAllocationScope() noexcept;
    static bool retry_enabled() noexcept;
    RoutedWeightAllocationScope(const RoutedWeightAllocationScope&) = delete;
    RoutedWeightAllocationScope& operator=(const RoutedWeightAllocationScope&) = delete;

  private:
    ResidentAllocationScope resident_;
    bool previous_, previous_retry_;
};
class DenseWeightAllocationScope {
  public:
    explicit DenseWeightAllocationScope(bool enabled = true) noexcept;
    ~DenseWeightAllocationScope() noexcept;
    DenseWeightAllocationScope(const DenseWeightAllocationScope&) = delete;
    DenseWeightAllocationScope& operator=(const DenseWeightAllocationScope&) = delete;

  private:
    ResidentAllocationScope resident_;
    bool previous_;
};
std::size_t reusable_dense_weight_bytes(int device);
} // namespace tyloi::cuda
