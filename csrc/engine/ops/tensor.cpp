#include "engine/ops/ops.h"
#include "engine/tensor/indexing.h"

#include <cmath>
#include <cstdlib>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <vector>

namespace tyloi {
namespace {

DenseTensor dense_result(const Tensor& result) {
    if (!result.defined())
        throw std::invalid_argument("operation returned an undefined tensor");
    return result.dense();
}

} // namespace

DenseTensor reshape(const DenseTensor& source, std::span<const std::int64_t> shape) {
    const auto& view = source.view_descriptor();
    if (!source.defined())
        throw std::invalid_argument("cannot reshape an undefined tensor");
    if (!source.is_contiguous()) {
        const auto* option = std::getenv("TYLOINFER_TENSOR_VIEW_RESHAPE");
        if (option && option[0] == '0')
            return reshape(dense_result(ops::contiguous(source)), shape);
        auto packed = view;
        packed.rank = 1;
        packed.sizes[0] = source.numel();
        packed.strides[0] = 1;
        auto result = reshape_view(packed, shape);
        if (try_reshape_strides(view, result))
            return source.alias(result, source.byte_offset());
        return reshape(dense_result(ops::contiguous(source)), shape);
    }
    return source.alias(reshape_view(view, shape), source.byte_offset());
}

DenseTensor flatten(const DenseTensor& source, std::int64_t start, std::int64_t end) {
    const auto& view = source.view_descriptor();
    if (!source.defined())
        throw std::invalid_argument("flatten requires a defined tensor");
    if (!source.is_contiguous())
        return flatten(dense_result(ops::contiguous(source)), start, end);
    return source.alias(flatten_view(view, start, end), source.byte_offset());
}

TensorIndex::TensorIndex(std::int64_t value) : kind_(Kind::integer), integer_(value) {}
TensorIndex::TensorIndex(int value) : TensorIndex(static_cast<std::int64_t>(value)) {}
TensorIndex::TensorIndex(const indexing::Slice& value) : kind_(Kind::slice), slice_(value) {}
TensorIndex::TensorIndex(const DenseTensor& value)
    : kind_(Kind::tensor), tensor_(std::make_shared<DenseTensor>(value)) {}
const DenseTensor& TensorIndex::tensor() const { return *tensor_; }

DenseTensor index(const DenseTensor& source, std::initializer_list<TensorIndex> indices) {
    source.require_dense();
    for (const auto& item : indices)
        if (item.kind() == TensorIndex::Kind::tensor)
            item.tensor().require_dense();
    DenseTensor result = source;
    std::int64_t dimension = 0;
    for (const auto& item : indices) {
        if (item.kind() == TensorIndex::Kind::integer) {
            result = select(result, dimension, item.integer());
            continue;
        }
        if (item.kind() == TensorIndex::Kind::tensor) {
            result = dense_result(ops::index_select(result, dimension, item.tensor()));
            ++dimension;
            continue;
        }
        const auto& selected = item.slice();
        const auto extent = result.size(dimension);
        const auto start = selected.has_start() ? selected.start() : 0;
        const auto end = selected.has_end() ? selected.end() : extent;
        result = slice(result, dimension, start, end, selected.step());
        ++dimension;
    }
    return result;
}

DenseTensor DenseTensor::reshape(std::span<const std::int64_t> shape) const { return tyloi::reshape(*this, shape); }
DenseTensor DenseTensor::reshape(std::initializer_list<std::int64_t> shape) const {
    return reshape(std::span<const std::int64_t>(shape.begin(), shape.size()));
}
DenseTensor DenseTensor::view(std::span<const std::int64_t> shape) const { return reshape(shape); }
DenseTensor DenseTensor::view(std::initializer_list<std::int64_t> shape) const { return reshape(shape); }
DenseTensor DenseTensor::flatten(std::int64_t start, std::int64_t end) const {
    return tyloi::flatten(*this, start, end);
}
DenseTensor DenseTensor::index(std::initializer_list<TensorIndex> indices) const {
    return tyloi::index(*this, indices);
}
DenseTensor DenseTensor::reshape_as(const DenseTensor& other) const { return reshape(other.sizes()); }
DenseTensor DenseTensor::repeat(std::initializer_list<std::int64_t> repeats) const {
    return repeat(std::span<const std::int64_t>(repeats.begin(), repeats.size()));
}

DenseTensor DenseTensor::scalar_host() const {
    if (!defined() || numel() != 1)
        throw std::invalid_argument("item() requires a defined scalar tensor");
    return is_cpu() && is_contiguous() ? *this : cpu().contiguous();
}

DenseTensor DenseTensor::index_select(std::int64_t dimension, const DenseTensor& indices) const {
    return dense_result(ops::index_select(*this, dimension, indices));
}

DenseTensor DenseTensor::gather(std::int64_t dimension, const DenseTensor& indices) const {
    return dense_result(ops::gather(*this, dimension, indices));
}

DenseTensor DenseTensor::repeat(std::span<const std::int64_t> repeats) const {
    return dense_result(ops::repeat(*this, repeats));
}

DenseTensor DenseTensor::repeat_interleave(std::int64_t repeats, std::int64_t dimension) const {
    return dense_result(ops::repeat_interleave(*this, repeats, dimension));
}

DenseTensor DenseTensor::mean(std::int64_t dimension, bool keep_dimension) const {
    return dense_result(ops::mean(*this, dimension, keep_dimension));
}
DenseTensor DenseTensor::mean() const { return reshape({-1}).mean(0, false); }
DenseTensor DenseTensor::sum(std::int64_t dimension, bool keep_dimension) const {
    return dense_result(ops::sum(*this, dimension, keep_dimension));
}
DenseTensor DenseTensor::sum() const { return reshape({-1}).sum(0, false); }
DenseTensor DenseTensor::max() const { return reshape({-1}).amax(0, false); }
DenseTensor DenseTensor::amax(std::int64_t dimension, bool keep_dimension) const {
    return dense_result(ops::amax(*this, dimension, keep_dimension));
}
DenseTensor DenseTensor::norm() const { return square().sum().sqrt(); }
DenseTensor DenseTensor::abs() const { return dense_result(ops::abs(*this)); }
DenseTensor DenseTensor::square() const { return dense_result(ops::square(*this)); }
DenseTensor DenseTensor::exp() const { return dense_result(ops::exp(*this)); }
DenseTensor DenseTensor::sqrt() const { return dense_result(ops::sqrt(*this)); }
DenseTensor DenseTensor::clamp(double minimum, double maximum) const {
    return dense_result(ops::clamp(*this, minimum, maximum));
}
DenseTensor DenseTensor::clamp_min(double minimum) const { return dense_result(ops::clamp_min(*this, minimum)); }
DenseTensor DenseTensor::clamp_max(double maximum) const { return dense_result(ops::clamp_max(*this, maximum)); }
DenseTensor DenseTensor::remainder(double divisor) const { return dense_result(ops::remainder(*this, divisor)); }
DenseTensor DenseTensor::argmax(std::int64_t dimension, bool keep_dimension) const {
    return dense_result(ops::argmax(*this, dimension, keep_dimension));
}
DenseTensor DenseTensor::eq(const DenseTensor& other) const { return dense_result(ops::eq(*this, other)); }
DenseTensor DenseTensor::eq(double other) const { return dense_result(ops::eq(*this, other)); }
DenseTensor DenseTensor::ne(const DenseTensor& other) const { return dense_result(ops::ne(*this, other)); }
DenseTensor DenseTensor::ne(double other) const { return dense_result(ops::ne(*this, other)); }
DenseTensor DenseTensor::all() const { return reshape({-1}).all(0, false); }
DenseTensor DenseTensor::all(std::int64_t dimension, bool keep_dimension) const {
    return dense_result(ops::all(*this, dimension, keep_dimension));
}
DenseTensor DenseTensor::any(std::int64_t dimension, bool keep_dimension) const {
    return dense_result(ops::any(*this, dimension, keep_dimension));
}
DenseTensor DenseTensor::logical_not() const { return dense_result(ops::logical_not(*this)); }
bool DenseTensor::equal(const DenseTensor& other) const { return ops::equal(*this, other); }
DenseTensor DenseTensor::masked_select(const DenseTensor& mask) const {
    return dense_result(ops::masked_select(*this, mask));
}
DenseTensor DenseTensor::tril(std::int64_t diagonal) const { return dense_result(ops::tril(*this, diagonal)); }
DenseTensor DenseTensor::masked_fill(const DenseTensor& mask, double value) const {
    return dense_result(ops::masked_fill(*this, mask, value));
}
DenseTensor& DenseTensor::masked_fill_(const DenseTensor& mask, double value) {
    Tensor self{*this};
    ops::masked_fill_inplace(self, mask, value);
    return *this;
}

DenseTensor DenseTensor::contiguous() const { return dense_result(ops::contiguous(*this)); }
DenseTensor DenseTensor::clone() const { return dense_result(ops::clone(*this)); }
DenseTensor DenseTensor::to(ScalarType type) const { return dense_result(ops::cast(*this, type)); }
DenseTensor DenseTensor::to(Device target_device) const { return dense_result(ops::copy(*this, target_device)); }
DenseTensor DenseTensor::to(DeviceType device) const { return to(Device{device, 0}); }
DenseTensor DenseTensor::to(Device device, bool, bool) const { return to(device); }
DenseTensor DenseTensor::to(const TensorOptions& options, bool, bool) const {
    const auto destination = options.has_device() ? options.target_device() : device();
    const auto type = options.has_dtype() ? options.scalar_type() : scalar_type();
    auto moved = destination == device() ? *this : to(destination);
    return type == moved.scalar_type() ? moved : moved.to(type);
}
DenseTensor DenseTensor::to(DeviceType device, ScalarType type) const { return to(Device{device, 0}, type); }
DenseTensor DenseTensor::to(Device device, ScalarType type) const {
    if (device != this->device() && type != scalar_type())
        return to(type).to(device);
    auto moved = device == this->device() ? *this : to(device);
    return type == moved.scalar_type() ? moved : moved.to(type);
}
DenseTensor DenseTensor::cpu() const { return to(Device{DeviceType::cpu, 0}); }

DenseTensor& DenseTensor::copy_(const DenseTensor& source, bool) {
    Tensor self{*this};
    ops::copy_into(self, source);
    return *this;
}
DenseTensor& DenseTensor::zero_() { return fill_(0.0); }
DenseTensor& DenseTensor::fill_(double value) {
    Tensor self{*this};
    ops::fill(self, value);
    return *this;
}
DenseTensor& DenseTensor::add_(const DenseTensor& value) {
    auto result = ops::add(*this, value);
    Tensor self{*this};
    ops::copy_into(self, result);
    return *this;
}
DenseTensor& DenseTensor::scatter_add_(std::int64_t dimension, const DenseTensor& index, const DenseTensor& source) {
    Tensor self{*this};
    ops::scatter_add(self, dimension, index, source);
    return *this;
}
DenseTensor& DenseTensor::scatter_(std::int64_t dimension, const DenseTensor& index, const DenseTensor& source) {
    Tensor self{*this};
    ops::scatter(self, dimension, index, source);
    return *this;
}
DenseTensor& DenseTensor::index_copy_(std::int64_t dimension, const DenseTensor& index, const DenseTensor& source) {
    Tensor self{*this};
    ops::index_copy(self, dimension, index, source);
    return *this;
}
DenseTensor& DenseTensor::index_fill_(std::int64_t dimension, const DenseTensor& index, double value) {
    Tensor self{*this};
    ops::index_fill(self, dimension, index, value);
    return *this;
}
DenseTensor& DenseTensor::index_put_(std::initializer_list<TensorIndex> indices, const DenseTensor& value) {
    value.require_dense();
    Tensor view{index(indices)};
    ops::copy_into(view, value);
    return *this;
}
DenseTensor& DenseTensor::index_put_(std::initializer_list<TensorIndex> indices, double value) {
    index(indices).fill_(value);
    return *this;
}

} // namespace tyloi
