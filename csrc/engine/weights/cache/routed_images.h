#pragma once

#include "engine/tensor/tensor.h"
#include "engine/backends/cpu/native/host_copy.h"
#include <memory>
#include <span>
#include <unordered_set>
#include <vector>

namespace tyloi::cuda {
class Event;
}
namespace tyloi::weights {
class RoutedExpertCache;
class RoutedUploadSlots;
struct RoutedLayerUpload;

struct RoutedUpload {
    std::span<std::byte> host, device;
    std::span<std::uint64_t> addresses;
    const std::byte* mapped_host;
    std::vector<HostCopy>& packing;
    RoutedUploadSlots* slots = nullptr;
    std::size_t arena_offset = 0;
    DenseTensor backing;
};

struct RoutedGraphCopy {
    const std::byte* source;
    const std::byte* mapped;
    std::byte* destination;
    std::size_t bytes;
    bool staged = false;
};

// Byte images and their asynchronous lifetime. Encoding-specific matrix views
// are attached by the operator adapter after storage preparation.
struct RoutedImages {
    std::vector<DenseTensor> images;
    Device device;
    std::size_t upload_bytes = 0;
    std::vector<RoutedGraphCopy> graph_copies;
    RoutedImages() = default;
    RoutedImages(RoutedImages&&) noexcept = default;
    RoutedImages& operator=(RoutedImages&&) noexcept = default;
    RoutedImages(const RoutedImages&) = delete;
    RoutedImages& operator=(const RoutedImages&) = delete;
    bool uploads_pending() const noexcept { return !ready_.empty() || !exchanges_.empty(); }
    void clear() noexcept;
    void wait() const;
    void wait_for_uploads() const;
    void retire();

  protected:
    bool retired_ = false;

  private:
    friend class RoutedExpertCache;
    std::vector<DenseTensor> graph_images_;
    std::vector<std::shared_ptr<const void>> graph_host_images_;
    std::unordered_set<std::shared_ptr<cuda::Event>> ready_;
    std::unordered_set<std::shared_ptr<const RoutedLayerUpload>> exchanges_;
};
} // namespace tyloi::weights
