#pragma once

#include "engine/tensor/encoding/encoded.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>

namespace tyloi::encoding {

struct Tq {
    std::size_t words = 0, words_bytes = 0;
    std::size_t scales = 0, scales_bytes = 0;
    std::size_t relative = 0, bytes = 0;
    std::int64_t stored_columns = 0;
    int gslog = 0;
    bool columns = false;
};

// TQ-encoded representation: logical [rows, columns] F16 over a packed uint8
// payload. The format fields and their validation live here; the backing
// buffer and its identity stay in the shared TensorStorage.
class TqTensor final : public EncodedTensor {
  public:
    TqTensor() = default;

    TqTensor(const tensor::DenseTensor& image, std::int64_t rows, std::int64_t columns, Tq layout);

    const Tq& layout() const noexcept { return layout_; }
    // Dense uint8 view of the packed payload sharing the backing storage.
    const tensor::DenseTensor& image() const noexcept { return image_; }

    std::int64_t numel() const override { return defined() ? rows_ * columns_ : 0; }
    std::size_t backing_nbytes() const override { return image_.backing_nbytes(); }
    std::vector<const tensor::DenseTensor*> buffers() const override { return {&image_}; }
    const std::shared_ptr<tensor::TensorStorage>& storage() const noexcept { return image_.storage(); }
    std::size_t byte_offset() const noexcept { return image_.byte_offset(); }
    void record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime = {}) const override {
        image_.record_stream(stream, std::move(lifetime));
    }
    std::shared_ptr<tensor::TensorImpl> relocated(tensor::Device target) const override {
        auto moved = std::make_shared<TqTensor>(*this);
        if (image_.device() != target)
            moved->image_ = image_.to(target);
        return moved;
    }
    std::shared_ptr<tensor::TensorImpl> with_buffers(std::span<const tensor::DenseTensor> replacements) const override {
        if (replacements.size() != 1)
            throw std::invalid_argument("TQ weight requires one image");
        return std::make_shared<TqTensor>(replacements.front(), rows_, columns_, layout_);
    }

  private:
    std::shared_ptr<EncodedTensor> cloned() const override { return std::make_shared<TqTensor>(*this); }
    const tensor::DenseTensor& primary() const override { return image_; }
    std::int64_t logical_rows() const override { return rows_; }
    std::int64_t logical_columns() const override { return columns_; }
    tensor::ScalarType logical_type() const noexcept override { return tensor::kFloat16; }

    tensor::DenseTensor image_;
    std::int64_t rows_ = 0, columns_ = 0;
    Tq layout_{};
};

inline TqTensor::TqTensor(const tensor::DenseTensor& image, std::int64_t rows, std::int64_t columns, Tq layout) {
    if (!image.defined() || image.is_encoded() || image.scalar_type() != tensor::kUInt8 || image.dim() != 1 ||
        !image.is_contiguous() || rows < 1 || columns < 1 || layout.stored_columns < columns ||
        layout.stored_columns > INT32_MAX || rows > INT32_MAX ||
        layout.bytes > static_cast<std::size_t>(image.numel()) || image.byte_offset() > image.storage()->bytes ||
        layout.bytes > image.storage()->bytes - image.byte_offset() || layout.bytes < 64 ||
        static_cast<std::size_t>(rows) > (layout.bytes - 64) / 8 ||
        layout.scales < 64 + static_cast<std::size_t>(rows) * 8 || layout.scales > layout.bytes ||
        layout.scales_bytes > layout.bytes - layout.scales || layout.words > layout.bytes ||
        layout.words_bytes > layout.bytes - layout.words || layout.words < layout.scales + layout.scales_bytes ||
        layout.relative != layout.words + layout.words_bytes || layout.relative > layout.bytes ||
        layout.bytes - layout.relative != 32 || layout.gslog < 0 || layout.gslog > 31)
        throw std::invalid_argument("invalid TQ tensor image or geometry");
    const auto base = reinterpret_cast<std::uintptr_t>(image.data_ptr());
    if (!base || base > std::numeric_limits<std::uintptr_t>::max() - layout.bytes || (base + 64) % 8 ||
        (base + layout.words) % 4)
        throw std::invalid_argument("unaligned TQ tensor image");
    image_ = image;
    rows_ = rows;
    columns_ = columns;
    layout_ = std::move(layout);
}

inline TqTensor tq_tensor(const tensor::DenseTensor& image, std::int64_t rows, std::int64_t columns, Tq layout) {
    return TqTensor(image, rows, columns, std::move(layout));
}

inline const Tq& tq_layout(const TqTensor& tensor) { return tensor.layout(); }
inline tensor::DenseTensor tq_image(const TqTensor& tensor) { return tensor.image(); }

} // namespace tyloi::encoding
