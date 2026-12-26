#pragma once

namespace tyloi::cuda {

// Keep temporary prompt allocations separate from reusable decode storage.
class PrefillAllocationScope {
  public:
    explicit PrefillAllocationScope(bool enabled) noexcept;
    ~PrefillAllocationScope() noexcept;
    PrefillAllocationScope(const PrefillAllocationScope&) = delete;
    PrefillAllocationScope& operator=(const PrefillAllocationScope&) = delete;

  private:
    bool previous_;
};

} // namespace tyloi::cuda
