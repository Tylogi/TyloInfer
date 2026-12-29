#pragma once

#include "engine/backends/cuda/executor/residency/image_provider.h"

#include <array>
#include <utility>

namespace tyloi {

class FloatingExpertBank final : public TensorImpl,
                                 public weights::RoutedExpertBank,
                                 public weights::ExpertImageProvider {
  public:
    std::int64_t out = 0;
    std::int64_t input = 0;
    ScalarType dtype = kFloat16;

    const weights::RoutedExpertBank* expert_images(Device device) const override {
        return device == target ? this : nullptr;
    }
    DenseTensor view_image(const DenseTensor& image) const {
        if (!image.defined() || image.device() != target || image.scalar_type() != kUInt8 || image.dim() != 1 ||
            !image.is_contiguous() || image.nbytes() != bytes(0))
            throw std::invalid_argument("invalid floating expert matrix image");
        const std::array shape{out, input};
        return image.alias(make_contiguous_view(nullptr, shape, dtype, target), image.byte_offset());
    }

    bool defined() const noexcept override { return source_id && experts > 0; }
    std::int64_t dim() const noexcept override { return 3; }
    std::int64_t size(std::int64_t axis) const override {
        const std::array shape{experts, out, input};
        if (axis < 0)
            axis += 3;
        if (axis < 0 || axis >= 3)
            throw std::out_of_range("floating expert bank dimension is out of range");
        return shape[axis];
    }
    std::int64_t numel() const override { return static_cast<std::int64_t>(total_bytes() / scalar_size(dtype)); }
    std::size_t nbytes() const override { return total_bytes(); }
    std::size_t backing_nbytes() const override { return backing_bytes(buffers()); }
    ScalarType scalar_type() const noexcept override { return dtype; }
    const Device& device() const noexcept override { return target; }
    bool is_contiguous() const noexcept override { return false; }
    bool is_encoded() const noexcept override { return true; }
    std::vector<const DenseTensor*> buffers() const override {
        std::vector<const DenseTensor*> result;
        if (resident.defined())
            result.push_back(&resident);
        if (resident_addresses.defined())
            result.push_back(&resident_addresses);
        return result;
    }
    void record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime = {}) const override {
        if (resident.defined())
            resident.record_stream(stream, lifetime);
        if (resident_addresses.defined())
            resident_addresses.record_stream(stream, std::move(lifetime));
    }
};

} // namespace tyloi
