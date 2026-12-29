#pragma once

#include "engine/backends/cuda/executor/residency/image_provider.h"

#include <array>
#include <functional>

namespace tyloi {

// Matrix representations own decoding; the shared cache sees immutable images.
class MatrixExpertBank final : public TensorImpl,
                               public weights::RoutedExpertBank,
                               public weights::ExpertImageProvider {
  public:
    struct Image {
        std::uint64_t source_offset = 0;
        std::function<Tensor(const DenseTensor&)> view;
        std::vector<DenseTensor> descriptors;
    };
    std::int64_t out = 0;
    std::int64_t input = 0;
    std::vector<Image> images;

    const weights::RoutedExpertBank* expert_images(Device device) const override {
        return device == target ? this : nullptr;
    }
    Tensor view_image(std::int64_t expert, const DenseTensor& image) const {
        if (!image.defined() || image.device() != target || image.scalar_type() != kUInt8 || image.dim() != 1 ||
            !image.is_contiguous() || image.nbytes() != bytes(expert))
            throw std::invalid_argument("invalid routed matrix image");
        return images.at(static_cast<std::size_t>(expert)).view(image);
    }
    bool defined() const noexcept override { return source_id && experts > 0; }
    std::int64_t dim() const noexcept override { return 3; }
    std::int64_t size(std::int64_t axis) const override {
        const std::array shape{experts, out, input};
        if (axis < 0)
            axis += 3;
        if (axis < 0 || axis >= 3)
            throw std::out_of_range("matrix expert dimension is out of range");
        return shape[axis];
    }
    std::int64_t numel() const override { return experts * out * input; }
    std::size_t nbytes() const override { return total_bytes(); }
    std::size_t backing_nbytes() const override { return backing_bytes(buffers()); }
    ScalarType scalar_type() const noexcept override { return kUInt8; }
    const Device& device() const noexcept override { return target; }
    bool is_contiguous() const noexcept override { return false; }
    bool is_encoded() const noexcept override { return true; }
    std::vector<const DenseTensor*> buffers() const override {
        std::vector<const DenseTensor*> result;
        if (resident.defined())
            result.push_back(&resident);
        if (resident_addresses.defined())
            result.push_back(&resident_addresses);
        for (const auto& image : images)
            for (const auto& descriptor : image.descriptors)
                result.push_back(&descriptor);
        return result;
    }
    void record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime = {}) const override {
        for (const auto* buffer : buffers())
            buffer->record_stream(stream, lifetime);
    }
};

} // namespace tyloi
