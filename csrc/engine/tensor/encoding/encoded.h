#pragma once

#include "engine/tensor/tensor.h"

#include <cstdint>
#include <memory>
#include <span>
#include <stdexcept>
#include <vector>

namespace tyloi::encoding {

// Shared plumbing for encoded weight representations: logical [rows, columns]
// shape, the declared logical dtype, and the buffer list that keeps every
// backing alive. Format fields and their validation stay in each representation.
class EncodedTensor : public tensor::TensorImpl {
  public:
    bool defined() const noexcept override { return primary().defined(); }
    std::int64_t dim() const noexcept override { return defined() ? 2 : 0; }
    std::int64_t numel() const override { return logical_rows() * logical_columns(); }
    // Logical expansion bytes; the physical payload comes from backing_nbytes().
    std::size_t nbytes() const override {
        return static_cast<std::size_t>(numel()) * tensor::scalar_size(logical_type());
    }
    std::size_t backing_nbytes() const override { return tensor::backing_bytes(buffers()); }
    std::int64_t size(std::int64_t dimension) const override {
        if (dimension == 0)
            return logical_rows();
        if (dimension == 1)
            return logical_columns();
        throw std::out_of_range("tensor dimension is out of range");
    }
    tensor::ScalarType scalar_type() const noexcept override { return logical_type(); }
    const tensor::Device& device() const noexcept override { return primary().device(); }
    bool is_contiguous() const noexcept override { return false; }
    bool is_encoded() const noexcept override { return true; }
    void record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime = {}) const override {
        for (const auto* buffer : buffers())
            if (buffer && buffer->defined())
                buffer->record_stream(stream, lifetime);
    }

    std::shared_ptr<tensor::TensorImpl> relocated(tensor::Device target) const override {
        auto moved = cloned();
        // The copy belongs to the preparation step, so its buffers may move.
        for (const auto* buffer : moved->buffers()) {
            auto& writable = const_cast<tensor::DenseTensor&>(*buffer);
            if (writable.defined() && writable.device() != target)
                writable = writable.to(target);
        }
        return moved;
    }

    virtual std::shared_ptr<tensor::TensorImpl> with_buffers(std::span<const tensor::DenseTensor> replacements) const {
        auto result = cloned();
        const auto fields = result->buffers();
        if (fields.size() != replacements.size())
            throw std::invalid_argument("encoded weight buffer count changed");
        for (std::size_t i = 0; i < fields.size(); ++i)
            const_cast<tensor::DenseTensor&>(*fields[i]) = replacements[i];
        return result;
    }

  protected:
    // A copy of the concrete representation, before its buffers move.
    virtual std::shared_ptr<EncodedTensor> cloned() const = 0;

    // Payload buffer: it carries the device and the stored code domain.
    virtual const tensor::DenseTensor& primary() const = 0;
    virtual std::int64_t logical_rows() const = 0;
    virtual std::int64_t logical_columns() const = 0;
    // Encoded payloads store codes, not the numeric type the projection math
    // produces; the representation declares it. Codes stay one byte wide.
    virtual tensor::ScalarType logical_type() const { return primary().scalar_type(); }
};

} // namespace tyloi::encoding
