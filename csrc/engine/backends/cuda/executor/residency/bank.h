#pragma once

#include "engine/tensor/tensor.h"

#include <array>
#include <algorithm>
#include <cstdint>
#include <limits>
#include <memory>
#include <span>
#include <stdexcept>
#include <string>
#include <vector>

namespace tyloi::weights {

class RoutedExpertCache;

enum class RoutedSourcePlacement { automatic, host_only };

inline std::size_t routed_upload_stride(std::size_t bytes) {
    if (bytes > std::size_t(INT64_MAX) - 255)
        throw std::overflow_error("expert image alignment overflows");
    return (bytes + 255) / 256 * 256;
}

// Storage identity and byte extents only. Matrix decoding belongs to the view
// supplied by the weight representation, outside the residency manager.
struct RoutedExpertBank {
    std::shared_ptr<RoutedExpertCache> cache;
    tensor::Device target;
    std::string name;
    int layer = -1;
    std::uint32_t source_id = 0;
    RoutedSourcePlacement placement = RoutedSourcePlacement::automatic;
    std::int64_t experts = 0;
    std::int64_t expert_bytes = 0;
    std::vector<std::uint64_t> image_offsets;
    tensor::DenseTensor resident, resident_addresses;

    bool host_only() const noexcept { return placement == RoutedSourcePlacement::host_only; }

    bool valid() const noexcept {
        return source_id && experts > 0 && (expert_bytes > 0 || image_offsets.size() == std::size_t(experts) + 1);
    }
    std::size_t bytes(std::int64_t expert) const {
        if (expert < 0 || expert >= experts)
            throw std::out_of_range("expert image ID is out of bounds");
        return image_offsets.empty() ? static_cast<std::size_t>(expert_bytes)
                                     : static_cast<std::size_t>(image_offsets[expert + 1] - image_offsets[expert]);
    }
    std::uint64_t offset(std::int64_t expert) const {
        if (expert < 0 || expert >= experts)
            throw std::out_of_range("expert image ID is out of bounds");
        return image_offsets.empty() ? static_cast<std::uint64_t>(expert) * expert_bytes : image_offsets[expert];
    }
    std::size_t total_bytes() const {
        return image_offsets.empty() ? static_cast<std::size_t>(experts) * expert_bytes : image_offsets.back();
    }
    std::size_t peak_bytes() const {
        if (image_offsets.empty())
            return static_cast<std::size_t>(expert_bytes);
        std::size_t peak = 0;
        for (std::int64_t i = 0; i < experts; ++i)
            peak = std::max(peak, bytes(i));
        return peak;
    }
    void validate() const {
        if (host_only() && (resident.defined() || resident_addresses.defined()))
            throw std::invalid_argument("host-only expert sources cannot own resident device images");
        if (experts <= 0 || experts > UINT32_MAX)
            throw std::invalid_argument("invalid expert image count");
        if (image_offsets.empty()) {
            if (expert_bytes <= 0 || static_cast<std::uint64_t>(expert_bytes) >
                                         std::uint64_t(INT64_MAX) / static_cast<std::uint64_t>(experts))
                throw std::invalid_argument("invalid uniform expert image size");
        } else {
            if (image_offsets.size() != std::size_t(experts) + 1 || image_offsets.front() != 0 ||
                image_offsets.back() > INT64_MAX)
                throw std::invalid_argument("invalid expert image offsets");
            for (std::size_t i = 1; i < image_offsets.size(); ++i)
                if (image_offsets[i] <= image_offsets[i - 1])
                    throw std::invalid_argument("expert images must have positive byte extents");
        }
        if (resident.defined() &&
            (resident.device() != target || resident.scalar_type() != tensor::kUInt8 || resident.dim() != 1 ||
             !resident.is_contiguous() || resident.nbytes() != total_bytes()))
            throw std::invalid_argument("invalid resident expert image storage");
    }
};

// Projection banks share expert identities; their payloads need not share an
// encoding or byte size. This conversion does not regroup the selected routes.
class RoutedBanks {
  public:
    template <class Range> RoutedBanks(const Range& banks) {
        if (banks.size() > banks_.size())
            throw std::invalid_argument("too many expert projection banks");
        count_ = banks.size();
        for (std::size_t i = 0; i < count_; ++i)
            banks_[i] = banks[i];
    }
    std::size_t size() const noexcept { return count_; }
    bool empty() const noexcept { return !count_; }
    const RoutedExpertBank* operator[](std::size_t i) const { return banks_[i]; }
    const RoutedExpertBank* front() const { return banks_[0]; }
    const RoutedExpertBank* back() const { return banks_[count_ - 1]; }
    auto begin() const { return banks_.begin(); }
    auto end() const { return banks_.begin() + count_; }

  private:
    std::array<const RoutedExpertBank*, 3> banks_{};
    std::size_t count_ = 0;
};

inline std::array<std::size_t, 3> routed_upload_strides(RoutedBanks banks, std::span<const std::int64_t> experts = {}) {
    std::array<std::size_t, 3> strides{};
    for (std::size_t role = 0; role < banks.size(); ++role) {
        if (experts.empty())
            strides[role] = routed_upload_stride(banks[role]->peak_bytes());
        else
            for (const auto expert : experts)
                strides[role] = std::max(strides[role], routed_upload_stride(banks[role]->bytes(expert)));
    }
    return strides;
}

inline std::size_t routed_upload_row_bytes(std::span<const std::size_t> strides) {
    std::size_t total = 0;
    for (const auto bytes : strides) {
        if (bytes > std::size_t(INT64_MAX) - total)
            throw std::overflow_error("routed upload row overflows");
        total += bytes;
    }
    return total;
}

// Stable projection intervals let consecutive route tiles reuse uploaded
// images even when their selected experts have different payload sizes.
inline std::array<std::size_t, 3> routed_upload_partitions(RoutedBanks banks, std::size_t capacity) {
    auto strides = routed_upload_strides(banks);
    const auto row_bytes = routed_upload_row_bytes(strides);
    if (!row_bytes)
        throw std::invalid_argument("empty routed upload row");
    const auto rows = capacity / row_bytes;
    for (auto& bytes : strides)
        bytes *= rows;
    return strides;
}

} // namespace tyloi::weights
