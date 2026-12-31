#include "engine/backends/cuda/executor/residency/prepare/load.h"

#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/tensor/encoding/fp8/channel.h"
#include "engine/weights/source/source.h"

#include <cuda_fp16.h>

#include <cmath>
#include <array>
#include <algorithm>
#include <cstdint>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace {

float decode_scale(const std::uint8_t* source, tyloi::encoding::fp8::ScaleKind kind) {
    if (kind == tyloi::encoding::fp8::ScaleKind::F32) {
        float value = 0.0f;
        std::memcpy(&value, source, sizeof(value));
        return value;
    }
    std::uint16_t raw = 0;
    std::memcpy(&raw, source, sizeof(raw));
    if (kind == tyloi::encoding::fp8::ScaleKind::Bf16) {
        const auto bits = std::uint32_t(raw) << 16;
        float value = 0.0f;
        std::memcpy(&value, &bits, sizeof(value));
        return value;
    }
    __half half;
    std::memcpy(&half, &raw, sizeof(raw));
    return static_cast<float>(half);
}

tyloi::encoding::ChannelFp8Tensor prepare(tyloi::encoding::fp8::Layout image, const std::uint8_t* values,
                                          const std::uint8_t* scales, std::shared_ptr<const std::byte> file = {}) {
    namespace fp = tyloi::encoding::fp8;
    const auto value_bytes = image.scales - fp::header_bytes;
    if (std::any_of(values, values + value_bytes, [](auto value) { return (value & 127u) == 127u; }))
        throw std::invalid_argument("channel FP8 weights contain NaN codes");
    tyloi::encoding::ChannelFp8Tensor result;
    result.out = image.outputs;
    result.neuron_len = image.width;
    result.dynamic_activations = image.dynamic_activations;
    auto* address = const_cast<std::uint8_t*>(values);
    if (file) {
        auto storage = std::make_shared<tyloi::tensor::TensorStorage>();
        storage->owner = std::shared_ptr<void>(std::move(file), address);
        storage->base = address;
        storage->bytes = value_bytes;
        const std::array shape{image.outputs, image.width};
        result.values = tyloi::tensor::DenseTensor(
            storage, tyloi::tensor::make_contiguous_view(address, shape, tyloi::tensor::kUInt8, storage->device));
    } else {
        result.values = tyloi::cuda::from_blob(
                            address, {image.outputs, image.width},
                            tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kUInt8))
                            .clone();
    }
    result.scales = ::tyloi::cuda::empty(
        {image.outputs}, tyloi::tensor::TensorOptions().device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kFloat32));

    auto* decoded = result.scales.data_ptr<float>();
    for (std::int64_t row = 0; row < image.outputs; ++row) {
        const auto* source = scales + static_cast<std::size_t>(row) * fp::scale_bytes(image.scale_kind);
        const auto value = decode_scale(source, image.scale_kind);
        if (!(value >= 0) || !std::isfinite(value)) {
            throw std::invalid_argument("channel FP8 scales must be finite and nonnegative");
        }
        decoded[row] = value;
    }
    return result;
}
} // namespace

tyloi::encoding::ChannelFp8Tensor tyloi::weights::load_channel_fp8(const std::vector<std::uint8_t>& payload,
                                                                   tyloi::tensor::Device target) {
    namespace fp = tyloi::encoding::fp8;
    if ((!target.is_cpu() && !target.is_cuda()) || (target.is_cpu() && target.index != 0))
        throw std::invalid_argument("channel FP8 weights require CPU:0 or CUDA");
    const auto image = fp::parse(reinterpret_cast<const std::byte*>(payload.data()), payload.size());
    auto result = prepare(image, payload.data() + fp::header_bytes, payload.data() + image.scales);
    if (target.is_cuda()) {
        ::tyloi::cuda::DeviceGuard guard(target.index);
        result.values = result.values.to(target).contiguous();
        result.scales = result.scales.to(target).contiguous();
    }
    return result;
}

std::optional<tyloi::weights::TensorFileRange>
tyloi::weights::channel_fp8_file_values(const weights::Source& source, const weights::TensorMetadata& record) {
    namespace fp = tyloi::encoding::fp8;
    if (record.dtype != fp::dtype || !record.shape || record.shape->size() != 2 ||
        record.nbytes > std::numeric_limits<std::size_t>::max())
        return std::nullopt;
    const auto image = fp::layout((*record.shape)[0], (*record.shape)[1], fp::ScaleKind::Bf16, false);
    if (image.bytes > record.nbytes)
        return std::nullopt;
    return source.tensor_file_range_at(record.name, fp::header_bytes, image.scales - fp::header_bytes);
}

tyloi::encoding::ChannelFp8Tensor tyloi::weights::load_mapped_channel_fp8(const weights::Source& source,
                                                                          const weights::TensorMetadata& record,
                                                                          const weights::TensorFileRange& range) {
    namespace fp = tyloi::encoding::fp8;
    std::array<std::byte, fp::header_bytes> header{};
    source.read_range_into(record.name, 0, header.data(), header.size());
    const auto image = fp::parse(header.data(), static_cast<std::size_t>(record.nbytes));
    if (!record.shape || *record.shape != std::vector<std::int64_t>{image.outputs, image.width} ||
        range.nbytes != image.scales - header.size())
        throw std::invalid_argument("mapped channel FP8 layout disagrees with tensor metadata");
    auto values = weights::mapped_tensor_data(range.path, range.offset, range.nbytes);
    const auto scales = source.read(record.name, image.scales, image.bytes - image.scales);
    const auto* data = reinterpret_cast<const std::uint8_t*>(values.get());
    return prepare(image, data, reinterpret_cast<const std::uint8_t*>(scales.data()), std::move(values));
}
