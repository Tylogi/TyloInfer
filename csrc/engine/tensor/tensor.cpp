#include "engine/tensor/tensor.h"

#include <cmath>
#include <cstring>
#include <limits>
#include <ostream>
#include <stdexcept>
#include <unordered_set>

namespace tyloi::tensor {
namespace {

void count_storage(const std::shared_ptr<TensorStorage>& storage, std::unordered_set<const void*>& seen,
                   std::size_t& total) {
    if (!storage)
        return;
    const void* identity = storage->owner ? storage->owner.get() : storage->base;
    if (!identity || !seen.insert(identity).second)
        return;
    total += storage->bytes;
}

} // namespace

TensorOptions& TensorOptions::dtype(ScalarType value) & noexcept {
    scalar_type_ = value;
    has_scalar_type_ = true;
    return *this;
}

TensorOptions TensorOptions::dtype(ScalarType value) const& noexcept {
    auto result = *this;
    result.scalar_type_ = value;
    result.has_scalar_type_ = true;
    return result;
}

TensorOptions&& TensorOptions::dtype(ScalarType value) && noexcept {
    scalar_type_ = value;
    has_scalar_type_ = true;
    return static_cast<TensorOptions&&>(*this);
}

TensorOptions& TensorOptions::device(Device value) & noexcept {
    device_ = value;
    has_device_ = true;
    return *this;
}

TensorOptions TensorOptions::device(Device value) const& noexcept {
    auto result = *this;
    result.device_ = value;
    result.has_device_ = true;
    return result;
}

TensorOptions&& TensorOptions::device(Device value) && noexcept {
    device_ = value;
    has_device_ = true;
    return static_cast<TensorOptions&&>(*this);
}

TensorOptions& TensorOptions::device(DeviceType value) & noexcept { return device(Device{value, 0}); }
TensorOptions TensorOptions::device(DeviceType value) const& noexcept { return device(Device{value, 0}); }

TensorOptions&& TensorOptions::device(DeviceType value) && noexcept {
    device_ = Device{value, 0};
    has_device_ = true;
    return static_cast<TensorOptions&&>(*this);
}

TensorOptions& TensorOptions::pinned_memory(bool value) & noexcept {
    pinned_ = value;
    has_pinned_ = true;
    return *this;
}

TensorOptions TensorOptions::pinned_memory(bool value) const& noexcept {
    auto result = *this;
    result.pinned_ = value;
    result.has_pinned_ = true;
    return result;
}

TensorOptions&& TensorOptions::pinned_memory(bool value) && noexcept {
    pinned_ = value;
    has_pinned_ = true;
    return static_cast<TensorOptions&&>(*this);
}

ScalarType TensorOptions::scalar_type() const noexcept { return scalar_type_; }
const Device& TensorOptions::target_device() const noexcept { return device_; }
bool TensorOptions::pinned() const noexcept { return pinned_; }
bool TensorOptions::has_dtype() const noexcept { return has_scalar_type_; }
bool TensorOptions::has_device() const noexcept { return has_device_; }
bool TensorOptions::has_pinned_memory() const noexcept { return has_pinned_; }

std::vector<std::shared_ptr<TensorStorage>> TensorImpl::backings() const {
    std::vector<std::shared_ptr<TensorStorage>> result;
    for (const auto* buffer : buffers())
        if (buffer && buffer->defined())
            result.push_back(buffer->storage());
    return result;
}

bool TensorImpl::is_pinned() const noexcept {
    const auto storages = backings();
    return !storages.empty() && storages.front()->pinned;
}

std::shared_ptr<TensorImpl> TensorImpl::relocated(Device) const {
    throw std::invalid_argument("tensor representation relocation is not supported");
}

ScalarType TensorImpl::dtype() const noexcept { return scalar_type(); }
int TensorImpl::get_device() const noexcept { return device().index; }
bool TensorImpl::is_cpu() const noexcept { return defined() && device().is_cpu(); }
bool TensorImpl::is_cuda() const noexcept { return defined() && device().is_cuda(); }
bool TensorImpl::is_metal() const noexcept { return defined() && device().is_metal(); }
std::size_t TensorImpl::element_size() const noexcept { return scalar_size(scalar_type()); }
TensorOptions TensorImpl::options() const noexcept {
    return TensorOptions{}.dtype(scalar_type()).device(device()).pinned_memory(is_pinned());
}
void TensorImpl::require_dense() const {
    if (is_encoded())
        throw std::invalid_argument("operation requires a dense tensor");
}

Tensor::Tensor(DenseTensor value) : impl_(std::make_shared<DenseTensor>(std::move(value))) {}

std::int64_t Tensor::numel() const { return impl_ ? impl_->numel() : 0; }
std::size_t Tensor::nbytes() const { return impl_ ? impl_->nbytes() : 0; }
std::size_t Tensor::backing_nbytes() const { return impl_ ? impl_->backing_nbytes() : 0; }
std::int64_t Tensor::size(std::int64_t dimension) const {
    if (!impl_)
        throw std::out_of_range("tensor dimension is out of range");
    return impl_->size(dimension);
}
std::vector<const DenseTensor*> Tensor::buffers() const {
    return impl_ ? impl_->buffers() : std::vector<const DenseTensor*>{};
}
std::vector<std::shared_ptr<TensorStorage>> Tensor::backings() const {
    return impl_ ? impl_->backings() : std::vector<std::shared_ptr<TensorStorage>>{};
}
void Tensor::record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime) const {
    if (impl_)
        impl_->record_stream(stream, std::move(lifetime));
}
TensorOptions Tensor::options() const noexcept {
    return impl_ ? impl_->options() : TensorOptions{}.dtype(scalar_type()).device(device()).pinned_memory(false);
}
void Tensor::require_dense() const {
    if (impl_)
        impl_->require_dense();
}

IntArrayRef IntArrayRef::slice(std::size_t start, std::size_t length) const {
    if (start > values_.size() || length > values_.size() - start)
        throw std::out_of_range("shape slice is out of range");
    return IntArrayRef(std::span<const std::int64_t>(values_).subspan(start, length));
}

std::ostream& operator<<(std::ostream& stream, const Device& device) {
    stream << (device.is_cuda() ? "cuda" : device.is_metal() ? "metal" : "cpu");
    if (device.is_cuda() || device.is_metal() || device.index != 0)
        stream << ':' << device.index;
    return stream;
}

std::ostream& operator<<(std::ostream& stream, const IntArrayRef& values) {
    stream << '[';
    for (std::size_t index = 0; index < values.size(); ++index) {
        if (index != 0)
            stream << ", ";
        stream << values[index];
    }
    return stream << ']';
}

bool Tensor::same_view(const Tensor& other) const {
    if (impl_ == other.impl_)
        return true;
    const auto* first = representation<DenseTensor>();
    const auto* second = other.representation<DenseTensor>();
    if (!first || !second || !first->defined() || !second->defined() || first->device() != second->device() ||
        first->scalar_type() != second->scalar_type() || first->data_ptr() != second->data_ptr() ||
        first->dim() != second->dim())
        return false;
    for (std::int64_t axis = 0; axis < first->dim(); ++axis)
        if (first->size(axis) != second->size(axis) || first->stride(axis) != second->stride(axis))
            return false;
    return true;
}

const DenseTensor& Tensor::dense() const {
    const auto* value = dynamic_cast<const DenseTensor*>(impl_.get());
    if (!value)
        throw std::invalid_argument("operation requires a dense tensor");
    return *value;
}

DenseTensor& Tensor::dense() {
    auto* value = dynamic_cast<DenseTensor*>(impl_.get());
    if (!value)
        throw std::invalid_argument("operation requires a dense tensor");
    return *value;
}

std::size_t backing_bytes(std::span<const DenseTensor* const> buffers) {
    std::size_t total = 0;
    std::unordered_set<const void*> seen;
    for (const auto* buffer : buffers) {
        if (!buffer || !buffer->defined())
            continue;
        count_storage(buffer->storage(), seen, total);
    }
    return total;
}

std::size_t backing_bytes(std::span<const std::shared_ptr<TensorStorage>> storages) {
    std::size_t total = 0;
    std::unordered_set<const void*> seen;
    for (const auto& storage : storages) {
        count_storage(storage, seen, total);
    }
    return total;
}

} // namespace tyloi::tensor
