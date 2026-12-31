#pragma once

#include "engine/tensor/tensor.h"

#include <memory>
#include <string>
#include <vector>

namespace tyloi::metal {
class MlxLinear;
class MlxEmbedding;
struct PreparedProjectionGroup;
} // namespace tyloi::metal
namespace tyloi::weights {
class Source;
}

namespace tyloi::encoding {

// A packed Metal weight. Both operations share the underlying format buffers.
class MetalTensor final : public tensor::TensorImpl {
  public:
    MetalTensor(std::shared_ptr<const metal::MlxLinear> linear, std::shared_ptr<const metal::MlxEmbedding> embedding,
                std::vector<std::int64_t> shape);

    const metal::MlxLinear& linear() const noexcept { return *linear_; }
    const metal::MlxEmbedding& embedding() const {
        if (!embedding_)
            throw std::invalid_argument("Metal projection format does not support row lookup");
        return *embedding_;
    }
    const std::shared_ptr<const metal::PreparedProjectionGroup>& projection_group() const noexcept { return group_; }
    std::shared_ptr<MetalTensor>
    with_projection_group(std::shared_ptr<const metal::PreparedProjectionGroup> group) const {
        auto result = std::make_shared<MetalTensor>(linear_, embedding_, shape_);
        result->group_ = std::move(group);
        return result;
    }
    bool defined() const noexcept override { return bool(linear_); }
    std::int64_t dim() const noexcept override { return shape_.size(); }
    std::int64_t numel() const override;
    std::size_t nbytes() const override { return std::size_t(numel()) * tensor::scalar_size(scalar_type()); }
    std::size_t backing_nbytes() const override;
    std::int64_t size(std::int64_t dimension) const override;
    tensor::ScalarType scalar_type() const noexcept override { return tensor::kFloat16; }
    const tensor::Device& device() const noexcept override { return device_; }
    bool is_contiguous() const noexcept override { return false; }
    bool is_encoded() const noexcept override { return true; }
    std::vector<const tensor::DenseTensor*> buffers() const override { return {}; }
    std::vector<std::shared_ptr<tensor::TensorStorage>> backings() const override;
    void record_stream(std::uintptr_t, std::shared_ptr<void> = {}) const override {
        throw std::runtime_error("Metal tensor stream recording is not supported");
    }

  private:
    std::shared_ptr<const metal::MlxLinear> linear_;
    std::shared_ptr<const metal::MlxEmbedding> embedding_;
    std::shared_ptr<const metal::PreparedProjectionGroup> group_;
    std::vector<std::int64_t> shape_;
    tensor::Device device_{tensor::DeviceType::metal};
};

tensor::Tensor load_metal_encoded(const weights::Source& source, const std::string& name,
                                  bool native_projection = true);

} // namespace tyloi::encoding
