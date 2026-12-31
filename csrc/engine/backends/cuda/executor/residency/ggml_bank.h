#pragma once

#include "engine/tensor/encoding/ggml/tensor.h"
#include "engine/backends/cuda/executor/residency/bank.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"

#include <string>

namespace tyloi::weights {
class RoutedExpertCache;
}

namespace tyloi {

// Rank-three routed weights publish one quantized matrix per selected expert.
class GgmlExpertBank final : public tensor::TensorImpl,
                             public weights::RoutedExpertBank,
                             public weights::ExpertImageProvider {
  public:
    encoding::GgmlQuantizedTensor image;

    const weights::RoutedExpertBank* expert_images(tensor::Device device) const override {
        return device == target ? this : nullptr;
    }

    bool defined() const noexcept override { return source_id && experts > 0; }
    std::int64_t dim() const noexcept override { return 3; }
    std::int64_t size(std::int64_t axis) const override {
        if (axis < 0)
            axis += 3;
        switch (axis) {
        case 0:
            return experts;
        case 1:
            return image.out;
        case 2:
            return image.neuron_len;
        default:
            throw std::out_of_range("GGUF expert bank dimension is out of range");
        }
    }
    std::int64_t numel() const override {
        tensor::TensorView view;
        view.rank = 3;
        view.sizes[0] = experts;
        view.sizes[1] = image.out;
        view.sizes[2] = image.neuron_len;
        return view.numel();
    }
    std::size_t nbytes() const override { return static_cast<std::size_t>(numel()) * sizeof(std::uint16_t); }
    std::size_t backing_nbytes() const override { return tensor::backing_bytes(buffers()); }
    tensor::ScalarType scalar_type() const noexcept override { return tensor::kFloat16; }
    const tensor::Device& device() const noexcept override { return target; }
    bool is_contiguous() const noexcept override { return false; }
    bool is_encoded() const noexcept override { return true; }
    std::vector<const tensor::DenseTensor*> buffers() const override {
        auto result = image.buffers();
        if (resident_addresses.defined())
            result.push_back(&resident_addresses);
        return result;
    }
    void record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime = {}) const override {
        image.record_stream(stream, lifetime);
        if (resident_addresses.defined())
            resident_addresses.record_stream(stream, std::move(lifetime));
    }
    std::shared_ptr<tensor::TensorImpl> relocated(tensor::Device) const override {
        throw std::invalid_argument("GGUF expert bank relocation is unsupported");
    }
};

} // namespace tyloi
