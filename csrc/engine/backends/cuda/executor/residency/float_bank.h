#pragma once

#include "engine/backends/cuda/executor/residency/image_provider.h"

#include <array>
#include <utility>

namespace tyloi {

class FloatingExpertBank final : public tensor::TensorImpl,
                                 public weights::RoutedExpertBank,
                                 public weights::ExpertImageProvider {
  public:
    std::int64_t out = 0;
    std::int64_t input = 0;
    tensor::ScalarType dtype = tensor::kFloat16;

    const weights::RoutedExpertBank* expert_images(tensor::Device device) const override {
        return device == target ? this : nullptr;
    }
    tensor::DenseTensor view_image(const tensor::DenseTensor& image) const {
        if (!image.defined() || image.device() != target || image.scalar_type() != tensor::kUInt8 || image.dim() != 1 ||
            !image.is_contiguous() || image.nbytes() != bytes(0))
            throw std::invalid_argument("invalid floating expert matrix image");
        const std::array shape{out, input};
        return image.alias(tensor::make_contiguous_view(nullptr, shape, dtype, target), image.byte_offset());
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
    std::int64_t numel() const override {
        return static_cast<std::int64_t>(total_bytes() / tensor::scalar_size(dtype));
    }
    std::size_t nbytes() const override { return total_bytes(); }
    std::size_t backing_nbytes() const override { return tensor::backing_bytes(buffers()); }
    tensor::ScalarType scalar_type() const noexcept override { return dtype; }
    const tensor::Device& device() const noexcept override { return target; }
    bool is_contiguous() const noexcept override { return false; }
    bool is_encoded() const noexcept override { return true; }
    std::vector<const tensor::DenseTensor*> buffers() const override {
        std::vector<const tensor::DenseTensor*> result;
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
