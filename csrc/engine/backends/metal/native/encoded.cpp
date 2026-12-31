#include "engine/backends/metal/native/encoded.h"

#include "engine/tensor/encoding/mx/affine.h"
#include "engine/tensor/encoding/fp8/channel.h"
#include "engine/weights/source/source.h"
#include "engine/weights/tables/tq.h"
#include "mlx_tensor.h"
#include "engine/backends/metal/native/kernel_prepare.h"

#include <climits>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tyloi::encoding {

MetalTensor::MetalTensor(std::shared_ptr<const metal::MlxLinear> linear,
                         std::shared_ptr<const metal::MlxEmbedding> embedding, std::vector<std::int64_t> shape)
    : linear_(std::move(linear)), embedding_(std::move(embedding)), shape_(std::move(shape)) {}

std::vector<std::shared_ptr<tensor::TensorStorage>> MetalTensor::backings() const { return linear_->backings(); }
std::size_t MetalTensor::backing_nbytes() const { return tensor::backing_bytes(backings()); }

std::int64_t MetalTensor::numel() const {
    std::int64_t result = 1;
    for (const auto extent : shape_) {
        if (extent < 0 || (extent && result > std::numeric_limits<std::int64_t>::max() / extent))
            throw std::overflow_error("Metal weight element count overflow");
        result *= extent;
    }
    return result;
}
std::int64_t MetalTensor::size(std::int64_t dimension) const {
    if (dimension < 0)
        dimension += static_cast<std::int64_t>(shape_.size());
    return shape_.at(static_cast<std::size_t>(dimension));
}

namespace {
template <class Weight> tensor::Tensor make_weight(Weight weight, std::vector<std::int64_t> shape = {}) {
    if (shape.empty())
        shape = {weight.output_size(), weight.input_size()};
    if ((shape.size() != 2 && shape.size() != 3) || shape[shape.size() - 2] != weight.output_size() ||
        shape.back() != weight.input_size())
        throw std::invalid_argument("Metal encoded weight shape differs from payload");
    auto linear = std::make_shared<metal::MlxLinear>(weight);
    auto embedding = std::make_shared<metal::MlxEmbedding>(std::move(weight));
    if (auto* preparation = metal::MlxKernelPreparation::current(); preparation && shape.size() == 2)
        preparation->collect([&] {
            for (const auto dtype : {mlx::core::float16, mlx::core::bfloat16})
                for (const auto rows : preparation->row_buckets())
                    preparation->add((*linear)(mlx::core::zeros({rows, int(shape.back())}, dtype)));
        });
    return std::make_shared<MetalTensor>(std::move(linear), std::move(embedding), std::move(shape));
}

metal::MlxAffineWeight affine(const std::vector<std::uint8_t>& blob) {
    using namespace mlx::core;
    const auto layout = MlxAffineLayout::parse(reinterpret_cast<const std::byte*>(blob.data()), blob.size());
    if (layout.total_bytes() != blob.size())
        throw std::invalid_argument("MLX affine payload size mismatch");
    Shape shape;
    for (auto d : layout.shape) {
        if (d <= 0 || d > INT_MAX)
            throw std::invalid_argument("MLX affine dimension out of range");
        shape.push_back(static_cast<int>(d));
    }
    auto packed_shape = shape;
    packed_shape.back() = shape.back() / 32 * layout.bits;
    auto scale_shape = shape;
    scale_shape.back() /= layout.group_size;
    const auto dtype = layout.scale_dtype == "BF16" ? bfloat16 : layout.scale_dtype == "F16" ? float16 : float32;
    auto copy = [&](Shape dimensions, Dtype type, std::size_t offset, std::size_t bytes) {
        array value(allocator::malloc(bytes), std::move(dimensions), type);
        std::memcpy(value.data<std::uint8_t>(), blob.data() + offset, bytes);
        return value;
    };
    return metal::MlxAffineWeight::from_arrays(copy(packed_shape, uint32, layout.prefix_bytes, layout.values_bytes),
                                               copy(scale_shape, dtype, layout.scales_offset(), layout.scales_bytes),
                                               copy(scale_shape, dtype, layout.biases_offset(), layout.scales_bytes),
                                               layout.bits, layout.group_size);
}
} // namespace

tensor::Tensor load_metal_encoded(const weights::Source& source, const std::string& name, bool native_projection) {
    const auto* record = source.find_tensor(name);
    const bool tq = (!record && weights::is_tq_table(source, name)) || (record && record->dtype == "TQ");
    if (tq) {
        const auto shape = weights::tq_shape(source, name);
        if (shape.back() > INT_MAX || shape.front() > INT_MAX)
            throw std::invalid_argument("TQ weight dimension out of range");
        std::vector<std::uint8_t> blob;
        if (record)
            blob = weights::read_tensor(source, name);
        else {
            auto table = weights::tq_table(source, name);
            blob = table->slice_rows(0, table->rows());
        }
        return make_weight(metal::MlxTqWeight::from_blob(blob, static_cast<int>(shape.back()),
                                                         shape.size() == 3 ? static_cast<int>(shape.front()) : 1),
                           shape);
    }
    const auto& entry = weights::require_tensor(source, name);
    const auto blob = weights::read_tensor(source, name);
    const auto& dtype = entry.dtype;
    if (dtype == channel_fp8::dtype) {
        auto weight = metal::MlxChannelFp8Weight::from_blob(blob);
        std::vector<std::int64_t> shape{weight.output_size(), weight.input_size()};
        if (entry.shape && *entry.shape != shape)
            throw std::invalid_argument("channel FP8 weight shape differs from payload");
        return std::make_shared<MetalTensor>(std::make_shared<metal::MlxLinear>(std::move(weight)), nullptr,
                                             std::move(shape));
    }
    if (dtype == "MLX-AFFINE") {
        auto weight = affine(blob);
        const auto layout = MlxAffineLayout::parse(reinterpret_cast<const std::byte*>(blob.data()), blob.size());
        return make_weight(std::move(weight), layout.shape);
    }
    if (metal::is_mx_dtype(dtype))
        return make_weight(metal::MlxMxWeight::from_blob(dtype, blob));
    if (metal::is_gguf_dtype(dtype)) {
        if (!entry.shape)
            throw std::invalid_argument("GGUF weight has no shape: " + name);
        mlx::core::Shape shape;
        for (const auto extent : *entry.shape) {
            if (extent <= 0 || extent > INT_MAX)
                throw std::invalid_argument("GGUF weight dimension out of range");
            shape.push_back(static_cast<int>(extent));
        }
        auto weight = metal::MlxGgufWeight::from_bytes(dtype, blob, std::move(shape), source, name, native_projection);
        return make_weight(std::move(weight), *entry.shape);
    }
    throw std::invalid_argument("unsupported Metal encoded weight: " + dtype);
}

} // namespace tyloi::encoding
