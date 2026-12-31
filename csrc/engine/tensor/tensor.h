#pragma once

#include "engine/tensor/types.h"

#include <cstddef>
#include <cstdint>
#include <functional>
#include <initializer_list>
#include <iosfwd>
#include <memory>
#include <span>
#include <type_traits>
#include <utility>
#include <vector>

namespace tyloi::tensor {

class TensorIndex;
class DenseTensor;

struct TensorStorage {
    std::shared_ptr<void> owner;
    void* base = nullptr;
    std::size_t bytes = 0;
    Device device{};
    bool pinned = false;
    std::function<void(std::uintptr_t, std::shared_ptr<void>)> record_stream;
};

class IntArrayRef {
  public:
    IntArrayRef() = default;
    IntArrayRef(std::span<const std::int64_t> values) : values_(values.begin(), values.end()) {}
    IntArrayRef(std::initializer_list<std::int64_t> values) : values_(values) {}
    explicit IntArrayRef(std::vector<std::int64_t> values) : values_(std::move(values)) {}
    std::size_t size() const noexcept { return values_.size(); }
    bool empty() const noexcept { return values_.empty(); }
    const std::int64_t* data() const noexcept { return values_.data(); }
    const std::int64_t& operator[](std::size_t index) const { return values_.at(index); }
    auto begin() const noexcept { return values_.begin(); }
    auto end() const noexcept { return values_.end(); }
    std::vector<std::int64_t> vec() const { return values_; }
    operator std::span<const std::int64_t>() const noexcept { return values_; }
    IntArrayRef slice(std::size_t start, std::size_t length) const;
    bool operator==(const IntArrayRef&) const noexcept = default;

  private:
    std::vector<std::int64_t> values_;
};

std::ostream& operator<<(std::ostream& stream, const Device& device);
std::ostream& operator<<(std::ostream& stream, const IntArrayRef& values);

class TensorImpl {
  public:
    virtual ~TensorImpl() = default;
    virtual bool defined() const noexcept = 0;
    virtual std::int64_t dim() const noexcept = 0;
    virtual std::int64_t numel() const = 0;
    virtual std::size_t nbytes() const = 0;
    virtual std::size_t backing_nbytes() const = 0;
    virtual std::int64_t size(std::int64_t dimension) const = 0;
    virtual ScalarType scalar_type() const noexcept = 0;
    virtual const Device& device() const noexcept = 0;
    virtual bool is_contiguous() const noexcept = 0;
    virtual bool is_encoded() const noexcept = 0;
    virtual std::vector<const DenseTensor*> buffers() const = 0;
    virtual void record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime = {}) const = 0;
    virtual std::vector<std::shared_ptr<TensorStorage>> backings() const;
    virtual bool is_pinned() const noexcept;
    virtual std::shared_ptr<TensorImpl> relocated(Device) const;
    ScalarType dtype() const noexcept;
    int get_device() const noexcept;
    bool is_cpu() const noexcept;
    bool is_cuda() const noexcept;
    bool is_metal() const noexcept;
    std::size_t element_size() const noexcept;
    TensorOptions options() const noexcept;
    void require_dense() const;
};

class DenseTensor final : public TensorImpl {
  public:
    DenseTensor() = default;
    DenseTensor(std::shared_ptr<TensorStorage> storage, TensorView view, std::size_t byte_offset = 0);
    bool defined() const noexcept override;
    std::int64_t dim() const noexcept override;
    std::int64_t numel() const override;
    std::size_t nbytes() const override;
    std::size_t backing_nbytes() const override;
    std::int64_t size(std::int64_t dimension) const override;
    std::int64_t stride(std::int64_t dimension) const;
    ScalarType scalar_type() const noexcept override;
    const Device& device() const noexcept override;
    bool is_contiguous() const noexcept override;
    bool is_encoded() const noexcept override { return false; }
    bool is_pinned() const noexcept override;
    const DenseTensor& dense() const noexcept { return *this; }
    DenseTensor& dense() noexcept { return *this; }
    std::vector<const DenseTensor*> buffers() const override;
    std::weak_ptr<void> weak_storage_owner() const noexcept { return storage_; }
    const std::shared_ptr<TensorStorage>& storage() const noexcept { return storage_; }
    std::size_t byte_offset() const noexcept { return byte_offset_; }
    void record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime = {}) const override;
    IntArrayRef sizes() const;
    const TensorView& view_descriptor() const noexcept { return view_; }
    DenseTensor alias(TensorView view, std::size_t byte_offset) const;
    template <typename T> T* data_ptr() const { return static_cast<T*>(view_.data); }
    void* data_ptr() const { return view_.data; }
    DenseTensor reshape(std::span<const std::int64_t> shape) const;
    DenseTensor reshape(std::initializer_list<std::int64_t>) const;
    DenseTensor view(std::span<const std::int64_t> shape) const;
    DenseTensor view(std::initializer_list<std::int64_t>) const;
    DenseTensor transpose(std::int64_t first, std::int64_t second) const;
    DenseTensor permute(std::span<const std::int64_t> order) const;
    DenseTensor permute(std::initializer_list<std::int64_t>) const;
    DenseTensor unsqueeze(std::int64_t dimension) const;
    DenseTensor squeeze(std::int64_t dimension) const;
    DenseTensor squeeze() const;
    DenseTensor flatten(std::int64_t start = 0, std::int64_t end = -1) const;
    DenseTensor narrow(std::int64_t dimension, std::int64_t start, std::int64_t length) const;
    DenseTensor select(std::int64_t dimension, std::int64_t index) const;
    DenseTensor slice(std::int64_t dimension, std::int64_t start, std::int64_t end, std::int64_t step = 1) const;
    DenseTensor index(std::initializer_list<TensorIndex> indices) const;
    DenseTensor operator[](std::int64_t index) const { return select(0, index); }
    DenseTensor index_select(std::int64_t dimension, const DenseTensor& indices) const;
    DenseTensor gather(std::int64_t dimension, const DenseTensor& indices) const;
    DenseTensor expand(std::span<const std::int64_t> shape) const;
    DenseTensor expand(std::initializer_list<std::int64_t>) const;
    DenseTensor repeat(std::span<const std::int64_t> repeats) const;
    DenseTensor repeat(std::initializer_list<std::int64_t>) const;
    DenseTensor repeat_interleave(std::int64_t repeats, std::int64_t dimension) const;
    DenseTensor unfold(std::int64_t, std::int64_t size, std::int64_t step) const;
    std::vector<DenseTensor> split_with_sizes(std::span<const std::int64_t> sections, std::int64_t dimension = 0) const;
    std::vector<DenseTensor> split_with_sizes(std::initializer_list<std::int64_t> sections,
                                              std::int64_t dimension = 0) const;
    std::vector<DenseTensor> chunk(std::int64_t chunks, std::int64_t dimension = 0) const;
    DenseTensor mean(std::int64_t dimension, bool keep_dimension = false) const;
    DenseTensor mean() const;
    DenseTensor sum(std::int64_t dimension, bool keep_dimension = false) const;
    DenseTensor sum() const;
    DenseTensor max() const;
    DenseTensor amax(std::int64_t dimension, bool keep_dimension = false) const;
    DenseTensor norm() const;
    DenseTensor abs() const;
    DenseTensor square() const;
    DenseTensor exp() const;
    DenseTensor sqrt() const;
    DenseTensor clamp(double minimum, double maximum) const;
    DenseTensor clamp_min(double minimum) const;
    DenseTensor clamp_max(double maximum) const;
    DenseTensor remainder(double divisor) const;
    DenseTensor argmax(std::int64_t dimension, bool keep_dimension = false) const;
    DenseTensor eq(const DenseTensor& other) const;
    DenseTensor eq(double other) const;
    DenseTensor ne(const DenseTensor& other) const;
    DenseTensor ne(double other) const;
    DenseTensor all() const;
    DenseTensor all(std::int64_t dimension, bool keep_dimension = false) const;
    DenseTensor any(std::int64_t dimension, bool keep_dimension = false) const;
    DenseTensor logical_not() const;
    DenseTensor detach() const { return *this; }
    bool equal(const DenseTensor& other) const;
    DenseTensor masked_select(const DenseTensor& mask) const;
    DenseTensor tril(std::int64_t diagonal = 0) const;
    DenseTensor masked_fill(const DenseTensor& mask, double value) const;
    DenseTensor& masked_fill_(const DenseTensor& mask, double value);
    DenseTensor reshape_as(const DenseTensor& other) const;
    DenseTensor contiguous() const;
    DenseTensor clone() const;
    DenseTensor to(ScalarType type) const;
    DenseTensor to(Device device) const;
    DenseTensor to(DeviceType device) const;
    DenseTensor to(Device device, bool, bool) const;
    DenseTensor to(const TensorOptions& options, bool = false, bool = false) const;
    DenseTensor to(DeviceType, ScalarType) const;
    DenseTensor to(Device device, ScalarType type) const;
    DenseTensor cpu() const;
    DenseTensor& copy_(const DenseTensor& source, bool non_blocking = false);
    DenseTensor& zero_();
    DenseTensor& fill_(double value);
    DenseTensor& add_(const DenseTensor& value);
    DenseTensor& scatter_add_(std::int64_t dimension, const DenseTensor& index, const DenseTensor& source);
    DenseTensor& scatter_(std::int64_t dimension, const DenseTensor& index, const DenseTensor& source);
    DenseTensor& index_copy_(std::int64_t dimension, const DenseTensor& index, const DenseTensor& source);
    DenseTensor& index_fill_(std::int64_t dimension, const DenseTensor& index, double value);
    DenseTensor& index_put_(std::initializer_list<TensorIndex> indices, const DenseTensor& value);
    DenseTensor& index_put_(std::initializer_list<TensorIndex>, double);
    template <typename T> T item() const {
        const auto host = scalar_host();
        if (host.scalar_type() == kInt64)
            return static_cast<T>(*host.data_ptr<std::int64_t>());
        if (host.scalar_type() == ScalarType::uint64)
            return static_cast<T>(*host.data_ptr<std::uint64_t>());
        return static_cast<T>(host.item_value());
    }

  private:
    DenseTensor scalar_host() const;
    double item_value() const;
    std::shared_ptr<TensorStorage> storage_;
    TensorView view_{};
    std::size_t byte_offset_ = 0;
};

class Tensor {
  public:
    Tensor() = default;
    Tensor(std::shared_ptr<TensorImpl> implementation) noexcept : impl_(std::move(implementation)) {}
    Tensor(DenseTensor value);
    template <typename Impl, typename = std::enable_if_t<std::is_base_of_v<TensorImpl, Impl>>>
    Tensor(std::shared_ptr<Impl> implementation) : impl_(std::move(implementation)) {}
    template <typename Impl, typename = std::enable_if_t<std::is_base_of<TensorImpl, Impl>::value>>
    Tensor(std::shared_ptr<const Impl> implementation)
        : impl_(std::const_pointer_cast<TensorImpl>(std::shared_ptr<const TensorImpl>(std::move(implementation)))) {}
    bool defined() const noexcept { return impl_ != nullptr && impl_->defined(); }
    explicit operator bool() const noexcept { return defined(); }
    bool same_view(const Tensor& other) const;
    const DenseTensor& dense() const;
    DenseTensor& dense();
    template <typename T> const T* representation() const noexcept { return dynamic_cast<const T*>(impl_.get()); }
    template <typename Impl> Impl* representation() noexcept { return dynamic_cast<Impl*>(impl_.get()); }
    const std::shared_ptr<TensorImpl>& implementation() const noexcept { return impl_; }
    std::int64_t dim() const noexcept { return impl_ ? impl_->dim() : 0; }
    std::int64_t numel() const;
    std::size_t nbytes() const;
    std::size_t backing_nbytes() const;
    std::int64_t size(std::int64_t dimension) const;
    ScalarType scalar_type() const noexcept { return impl_ ? impl_->scalar_type() : ScalarType::float32; }
    const Device& device() const noexcept { return impl_ ? impl_->device() : empty_device_; }
    bool is_contiguous() const noexcept { return impl_ && impl_->is_contiguous(); }
    bool is_encoded() const noexcept { return impl_ && impl_->is_encoded(); }
    std::vector<const DenseTensor*> buffers() const;
    std::vector<std::shared_ptr<TensorStorage>> backings() const;
    void record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime = {}) const;
    Tensor relocated(Device device) const;
    ScalarType dtype() const noexcept { return scalar_type(); }
    int get_device() const noexcept { return device().index; }
    bool is_cpu() const noexcept { return defined() && device().is_cpu(); }
    bool is_cuda() const noexcept { return defined() && device().is_cuda(); }
    bool is_metal() const noexcept { return defined() && device().is_metal(); }
    std::size_t element_size() const noexcept { return scalar_size(scalar_type()); }
    TensorOptions options() const noexcept;
    void require_dense() const;

  private:
    inline static constexpr Device empty_device_{};
    std::shared_ptr<TensorImpl> impl_;
};

DenseTensor reshape(const DenseTensor& source, std::span<const std::int64_t> shape);
DenseTensor transpose(const DenseTensor&, std::int64_t, std::int64_t);
DenseTensor permute(const DenseTensor& source, std::span<const std::int64_t> order);
DenseTensor unsqueeze(const DenseTensor&, std::int64_t);
DenseTensor squeeze(const DenseTensor&, std::int64_t);
DenseTensor squeeze(const DenseTensor&);
DenseTensor flatten(const DenseTensor&, std::int64_t, std::int64_t);
DenseTensor narrow(const DenseTensor&, std::int64_t, std::int64_t, std::int64_t);
DenseTensor select(const DenseTensor&, std::int64_t, std::int64_t);
DenseTensor slice(const DenseTensor& source, std::int64_t dimension, std::int64_t start, std::int64_t end,
                  std::int64_t step);
DenseTensor index(const DenseTensor&, std::initializer_list<TensorIndex>);
DenseTensor expand(const DenseTensor&, std::span<const std::int64_t>);
DenseTensor unfold(const DenseTensor&, std::int64_t, std::int64_t, std::int64_t);
std::vector<DenseTensor> split_with_sizes(const DenseTensor& source, std::span<const std::int64_t> sections,
                                          std::int64_t dimension);
std::vector<DenseTensor> chunk(const DenseTensor& source, std::int64_t chunks, std::int64_t dimension);
std::size_t backing_bytes(std::span<const DenseTensor* const> buffers);
std::size_t backing_bytes(std::span<const std::shared_ptr<TensorStorage>> storages);

DenseTensor operator+(const DenseTensor&, const DenseTensor&);
DenseTensor operator+(const DenseTensor&, double);
DenseTensor operator+(double, const DenseTensor&);
DenseTensor operator-(const DenseTensor&, const DenseTensor&);
DenseTensor operator-(const DenseTensor&, double);
DenseTensor operator-(double, const DenseTensor&);
DenseTensor operator-(const DenseTensor&);
DenseTensor operator*(const DenseTensor&, const DenseTensor&);
DenseTensor operator*(const DenseTensor&, double);
DenseTensor operator*(double, const DenseTensor&);
DenseTensor operator/(const DenseTensor&, const DenseTensor&);
DenseTensor operator/(const DenseTensor&, double);
DenseTensor operator/(double, const DenseTensor&);
DenseTensor operator<(const DenseTensor&, const DenseTensor&);
DenseTensor operator<(const DenseTensor&, double);
DenseTensor operator<=(const DenseTensor&, const DenseTensor&);
DenseTensor operator<=(const DenseTensor&, double);
DenseTensor operator>(const DenseTensor&, const DenseTensor&);
DenseTensor operator>(const DenseTensor&, double);
DenseTensor operator>=(const DenseTensor&, const DenseTensor&);
DenseTensor operator>=(const DenseTensor&, double);
DenseTensor operator&(const DenseTensor&, const DenseTensor&);
DenseTensor operator|(const DenseTensor&, const DenseTensor&);
DenseTensor operator~(const DenseTensor&);
DenseTensor operator==(const DenseTensor&, const DenseTensor&);
DenseTensor operator==(const DenseTensor&, double);
DenseTensor operator!=(const DenseTensor&, const DenseTensor&);
DenseTensor operator!=(const DenseTensor&, double);

} // namespace tyloi::tensor
