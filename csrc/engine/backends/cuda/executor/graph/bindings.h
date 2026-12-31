#pragma once

#include "engine/tensor/tensor.h"
#include <optional>
#include <span>
#include <vector>

namespace tyloi::cuda {

// A contiguous binding snapshot keeps ownership and view checks together.
// Contents may change in place; backing, offsets and geometry may not.
class DenseGraphBindings {
  public:
    static std::optional<DenseGraphBindings> capture(std::span<const tensor::Tensor> tensors) {
        DenseGraphBindings result;
        result.entries_.reserve(tensors.size());
        for (const auto& tensor : tensors) {
            const auto* dense = tensor.representation<tensor::DenseTensor>();
            if (!dense && tensor.defined())
                return {};
            Entry entry;
            if (dense && dense->defined()) {
                const auto& view = dense->view_descriptor();
                entry.storage = dense->storage();
                entry.data = view.data;
                entry.device = view.device;
                entry.dtype = view.scalar_type;
                entry.rank = view.rank;
                entry.geometry = result.geometry_.size();
                for (std::size_t axis = 0; axis < view.rank; ++axis) {
                    result.geometry_.push_back(view.sizes[axis]);
                    result.geometry_.push_back(view.strides[axis]);
                }
            }
            result.entries_.push_back(std::move(entry));
        }
        return result;
    }
    std::size_t size() const noexcept { return entries_.size(); }
    bool matches(std::size_t index, const tensor::DenseTensor& tensor) const noexcept {
        if (index >= entries_.size())
            return false;
        const auto& expected = entries_[index];
        if (bool(expected.storage) != tensor.defined())
            return false;
        if (!expected.storage)
            return true;
        const auto& owner = tensor.storage();
        const auto& view = tensor.view_descriptor();
        if (expected.storage.get() != owner.get() || expected.storage.owner_before(owner) ||
            owner.owner_before(expected.storage) || expected.data != view.data || expected.device != view.device ||
            expected.dtype != view.scalar_type || expected.rank != view.rank)
            return false;
        if (!view.rank)
            return true;
        const auto* geometry = geometry_.data() + expected.geometry;
        for (std::size_t axis = 0; axis < view.rank; ++axis)
            if (geometry[2 * axis] != view.sizes[axis] || geometry[2 * axis + 1] != view.strides[axis])
                return false;
        return true;
    }
    bool matches(std::size_t index, const tensor::Tensor& tensor) const noexcept {
        if (const auto* dense = tensor.representation<tensor::DenseTensor>())
            return matches(index, *dense);
        return index < entries_.size() && !entries_[index].storage && !tensor.defined();
    }

  private:
    struct Entry {
        std::shared_ptr<tensor::TensorStorage> storage;
        void* data = nullptr;
        tensor::Device device{};
        tensor::ScalarType dtype{};
        std::size_t geometry = 0, rank = 0;
    };
    std::vector<Entry> entries_;
    std::vector<std::int64_t> geometry_;
};

} // namespace tyloi::cuda
