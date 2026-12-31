#include "engine/tensor/tensor.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace tyloi::tensor {

DenseTensor::DenseTensor(std::shared_ptr<TensorStorage> storage, TensorView view, std::size_t byte_offset)
    : storage_(std::move(storage)), view_(view), byte_offset_(byte_offset) {
    if (storage_ && storage_->base != nullptr)
        view_.data = static_cast<std::byte*>(storage_->base) + byte_offset_;
}

bool DenseTensor::defined() const noexcept { return storage_ != nullptr; }
std::int64_t DenseTensor::dim() const noexcept { return defined() ? view_.rank : 0; }
std::int64_t DenseTensor::numel() const { return defined() ? view_.numel() : 0; }
std::size_t DenseTensor::nbytes() const { return defined() ? view_.nbytes() : 0; }
std::size_t DenseTensor::backing_nbytes() const { return storage_ ? storage_->bytes : 0; }
std::int64_t DenseTensor::size(std::int64_t dimension) const { return view_.size(dimension); }
std::int64_t DenseTensor::stride(std::int64_t dimension) const { return view_.stride(dimension); }
ScalarType DenseTensor::scalar_type() const noexcept { return view_.scalar_type; }
const Device& DenseTensor::device() const noexcept { return view_.device; }
bool DenseTensor::is_contiguous() const noexcept { return defined() && view_.is_contiguous(); }
bool DenseTensor::is_pinned() const noexcept { return storage_ && storage_->pinned; }
std::vector<const DenseTensor*> DenseTensor::buffers() const { return {this}; }
void DenseTensor::record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime) const {
    if (storage_ && storage_->record_stream)
        storage_->record_stream(stream, std::move(lifetime));
}
IntArrayRef DenseTensor::sizes() const {
    return IntArrayRef(std::span<const std::int64_t>(view_.sizes).first(view_.rank));
}

DenseTensor DenseTensor::alias(TensorView view, std::size_t byte_offset) const {
    return DenseTensor(storage_, view, byte_offset);
}
double DenseTensor::item_value() const {
    const void* pointer = data_ptr();
    switch (scalar_type()) {
    case ScalarType::boolean:
        return *static_cast<const bool*>(pointer) ? 1.0 : 0.0;
    case ScalarType::uint8:
        return *static_cast<const std::uint8_t*>(pointer);
    case ScalarType::uint16:
        return *static_cast<const std::uint16_t*>(pointer);
    case ScalarType::uint32:
        return *static_cast<const std::uint32_t*>(pointer);
    case ScalarType::int8:
        return *static_cast<const std::int8_t*>(pointer);
    case ScalarType::int16:
        return *static_cast<const std::int16_t*>(pointer);
    case ScalarType::int32:
        return *static_cast<const std::int32_t*>(pointer);
    case ScalarType::int64:
    case ScalarType::uint64:
        throw std::logic_error("64-bit integer requires exact scalar conversion");
    case ScalarType::float32:
        return *static_cast<const float*>(pointer);
    case ScalarType::float64:
        return *static_cast<const double*>(pointer);
    case ScalarType::bfloat16: {
        const auto bits = static_cast<std::uint32_t>(*static_cast<const std::uint16_t*>(pointer)) << 16;
        float decoded = 0.0f;
        std::memcpy(&decoded, &bits, sizeof(decoded));
        return decoded;
    }
    case ScalarType::float16: {
        const auto bits = *static_cast<const std::uint16_t*>(pointer);
        const auto sign = static_cast<std::uint32_t>(bits & 0x8000u) << 16;
        auto exponent = static_cast<std::uint32_t>((bits >> 10) & 0x1fu);
        auto mantissa = static_cast<std::uint32_t>(bits & 0x03ffu);
        std::uint32_t value = 0;
        if (exponent == 0) {
            if (mantissa != 0) {
                exponent = 127 - 15 + 1;
                while ((mantissa & 0x0400u) == 0) {
                    mantissa <<= 1;
                    --exponent;
                }
                mantissa &= 0x03ffu;
                value = sign | (exponent << 23) | (mantissa << 13);
            } else {
                value = sign;
            }
        } else if (exponent == 0x1fu) {
            value = sign | 0x7f800000u | (mantissa << 13);
        } else {
            value = sign | ((exponent + 127 - 15) << 23) | (mantissa << 13);
        }
        float decoded = 0.0f;
        std::memcpy(&decoded, &value, sizeof(decoded));
        return decoded;
    }
    case ScalarType::float8_e4m3fn: {
        const auto bits = *static_cast<const std::uint8_t*>(pointer);
        const double sign = (bits & 0x80u) != 0 ? -1.0 : 1.0;
        const auto exponent = static_cast<int>((bits >> 3) & 0x0fu);
        const auto mantissa = static_cast<int>(bits & 0x07u);
        if (exponent == 0)
            return sign * std::ldexp(static_cast<double>(mantissa) / 8.0, -6);
        if (exponent == 0x0f && mantissa == 0x07)
            return std::numeric_limits<double>::quiet_NaN();
        return sign * std::ldexp(1.0 + static_cast<double>(mantissa) / 8.0, exponent - 7);
    }
    }
    throw std::invalid_argument("unknown tensor scalar type");
}

} // namespace tyloi::tensor
