#pragma once
#include "engine/weights/moe/spec.h"

#include "engine/tensor/tensor.h"
#include "engine/memory/parallel.h"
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
    std::vector<memory::HostCopy>& packing;
    RoutedUploadSlots* slots = nullptr;
    std::size_t arena_offset = 0;
    tensor::DenseTensor backing;
};

struct RoutedImages::Fences {
    std::unordered_set<std::shared_ptr<cuda::Event>> ready;
    std::unordered_set<std::shared_ptr<const RoutedLayerUpload>> exchanges;
};
} // namespace tyloi::weights
