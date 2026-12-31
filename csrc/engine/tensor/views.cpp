#include "engine/tensor/tensor.h"

#include <algorithm>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <vector>

namespace tyloi::tensor {
namespace {

bool checked_multiply(std::int64_t left, std::int64_t right, std::int64_t& result) {
    if (left < 0 || right < 0 || (right != 0 && left > std::numeric_limits<std::int64_t>::max() / right))
        return false;
    result = left * right;
    return true;
}

bool checked_add(std::int64_t left, std::int64_t right, std::int64_t& result) {
    if (left < 0 || right < 0 || left > std::numeric_limits<std::int64_t>::max() - right)
        return false;
    result = left + right;
    return true;
}

std::size_t normalize_dimension(std::int64_t dimension, std::size_t rank, bool allow_end = false) {
    if (rank > kMaximumTensorRank)
        throw std::invalid_argument("invalid tensor rank");
    const auto upper = static_cast<std::int64_t>(rank) + (allow_end ? 1 : 0);
    auto normalized = dimension;
    if (normalized < 0) {
        normalized += upper;
    }
    if (normalized < 0 || normalized >= upper) {
        throw std::out_of_range("tensor dimension is out of range");
    }
    return static_cast<std::size_t>(normalized);
}

} // namespace

std::int64_t TensorView::size(std::int64_t dimension) const { return sizes[normalize_dimension(dimension, rank)]; }
std::int64_t TensorView::stride(std::int64_t dimension) const { return strides[normalize_dimension(dimension, rank)]; }

std::int64_t TensorView::numel() const {
    if (rank > kMaximumTensorRank)
        throw std::invalid_argument("invalid tensor rank");
    if (rank == 0)
        return defined() ? 1 : 0;
    std::int64_t result = 1;
    for (std::size_t index = 0; index < rank; ++index) {
        if (sizes[index] < 0 || !checked_multiply(result, sizes[index], result))
            throw std::overflow_error("tensor element count overflow");
    }
    return result;
}

std::size_t TensorView::nbytes() const {
    const auto elements = numel();
    const auto width = scalar_size(scalar_type);
    if (width == 0 || elements < 0 ||
        static_cast<std::uint64_t>(elements) > std::numeric_limits<std::size_t>::max() / width)
        throw std::overflow_error("tensor byte count overflow");
    return static_cast<std::size_t>(elements) * width;
}

bool TensorView::is_contiguous() const noexcept {
    if (rank > kMaximumTensorRank)
        return false;
    std::int64_t expected = 1;
    for (std::size_t reverse = rank; reverse > 0; --reverse) {
        const auto index = reverse - 1;
        if (sizes[index] < 0 || (sizes[index] > 1 && strides[index] != expected))
            return false;
        if (sizes[index] != 0 && expected > std::numeric_limits<std::int64_t>::max() / sizes[index])
            return false;
        expected *= sizes[index];
    }
    return true;
}

TensorView make_contiguous_view_impl(void* data, const std::int64_t* shape, std::size_t rank, ScalarType scalar_type,
                                     Device device) {
    if (rank > kMaximumTensorRank || (rank != 0 && shape == nullptr))
        throw std::invalid_argument("tensor rank exceeds the native CUDA ABI limit");
    TensorView result;
    result.data = data;
    result.rank = static_cast<std::uint8_t>(rank);
    result.scalar_type = scalar_type;
    result.device = device;
    std::int64_t stride = 1;
    for (std::size_t reverse = rank; reverse > 0; --reverse) {
        const auto index = reverse - 1;
        if (shape[index] < 0)
            throw std::invalid_argument("tensor shape cannot contain a negative extent");
        result.sizes[index] = shape[index];
        result.strides[index] = stride;
        if (shape[index] != 0 && stride > std::numeric_limits<std::int64_t>::max() / shape[index])
            throw std::overflow_error("tensor stride overflow");
        stride *= shape[index];
    }
    return result;
}

TensorView reshape_view_impl(const TensorView& source, const std::int64_t* shape, std::size_t rank) {
    if (!source.is_contiguous())
        throw std::invalid_argument("reshape_view requires contiguous storage");
    if (rank > kMaximumTensorRank || (rank != 0 && shape == nullptr))
        throw std::invalid_argument("tensor rank exceeds the native CUDA ABI limit");
    std::array<std::int64_t, kMaximumTensorRank> resolved{};
    std::copy_n(shape, rank, resolved.begin());
    std::int64_t inferred_index = -1;
    std::int64_t known_elements = 1;
    for (std::size_t index = 0; index < rank; ++index) {
        const auto extent = resolved[index];
        if (extent == -1) {
            if (inferred_index >= 0)
                throw std::invalid_argument("reshape can infer only one dimension");
            inferred_index = static_cast<std::int64_t>(index);
            continue;
        }
        if (extent < 0)
            throw std::invalid_argument("reshape extent must be non-negative or -1");
        if (!checked_multiply(known_elements, extent, known_elements))
            throw std::overflow_error("reshape element count overflow");
    }
    const auto source_elements = source.numel();
    if (inferred_index >= 0) {
        if (known_elements == 0 || source_elements % known_elements != 0)
            throw std::invalid_argument("reshape cannot infer a compatible extent");
        resolved[static_cast<std::size_t>(inferred_index)] = source_elements / known_elements;
    } else if (known_elements != source_elements) {
        throw std::invalid_argument("reshape changes the tensor element count");
    }
    return make_contiguous_view_impl(source.data, resolved.data(), rank, source.scalar_type, source.device);
}

// Contiguous chunks may be split or joined, but a reshape across a stride gap needs a copy.
bool try_reshape_strides(const TensorView& source, TensorView& result) {
    if (!source.rank || source.numel() == 0)
        return true;
    int output_axis = int(result.rank) - 1;
    std::int64_t source_count = 1, output_count = 1, chunk_stride = source.strides[source.rank - 1];
    for (int axis = int(source.rank) - 1; axis >= 0; --axis) {
        std::int64_t chunk_span;
        if (!checked_multiply(source_count, source.sizes[axis], source_count) ||
            !checked_multiply(source_count, chunk_stride, chunk_span))
            return false;
        if (axis && (source.sizes[axis - 1] == 1 || source.strides[axis - 1] == chunk_span))
            continue;
        while (output_axis >= 0 && (output_count < source_count || result.sizes[output_axis] == 1)) {
            if (!checked_multiply(output_count, chunk_stride, result.strides[output_axis]) ||
                !checked_multiply(output_count, result.sizes[output_axis], output_count))
                return false;
            --output_axis;
        }
        if (output_count != source_count)
            return false;
        if (axis > 0) {
            chunk_stride = source.strides[axis - 1];
            source_count = output_count = 1;
        }
    }
    return output_axis == -1;
}

TensorView flatten_view(const TensorView& source, std::int64_t start, std::int64_t end) {
    const auto first = normalize_dimension(start, source.rank);
    const auto last = normalize_dimension(end, source.rank);
    if (first > last)
        throw std::invalid_argument("flatten start must not exceed end");
    auto shape = source.sizes;
    for (auto axis = first + 1; axis <= last; ++axis)
        if (!checked_multiply(shape[first], shape[axis], shape[first]))
            throw std::overflow_error("flatten element count overflow");
    for (auto axis = last + 1; axis < source.rank; ++axis)
        shape[axis - (last - first)] = shape[axis];
    return reshape_view_impl(source, shape.data(), source.rank - (last - first));
}

TensorView transpose_view(const TensorView& source, std::int64_t first_dimension, std::int64_t second_dimension) {
    auto result = source;
    const auto first = normalize_dimension(first_dimension, source.rank);
    const auto second = normalize_dimension(second_dimension, source.rank);
    std::swap(result.sizes[first], result.sizes[second]);
    std::swap(result.strides[first], result.strides[second]);
    return result;
}

DenseTensor transpose(const DenseTensor& source, std::int64_t first, std::int64_t second) {
    const auto& view = source.view_descriptor();
    if (!source.defined()) {
        throw std::invalid_argument("cannot transpose an undefined tensor");
    }
    return source.alias(transpose_view(view, first, second), source.byte_offset());
}

DenseTensor permute(const DenseTensor& source, std::span<const std::int64_t> order) {
    const auto& view = source.view_descriptor();
    if (!source.defined() || order.size() != view.rank) {
        throw std::invalid_argument("permute order must contain every tensor dimension");
    }
    TensorView result = view;
    std::unordered_set<std::size_t> seen;
    for (std::size_t output = 0; output < order.size(); ++output) {
        const auto input = normalize_dimension(order[output], view.rank);
        if (!seen.insert(input).second) {
            throw std::invalid_argument("permute order contains a duplicate dimension");
        }
        result.sizes[output] = view.sizes[input];
        result.strides[output] = view.strides[input];
    }
    return source.alias(result, source.byte_offset());
}

DenseTensor unsqueeze(const DenseTensor& source, std::int64_t dimension) {
    const auto& view = source.view_descriptor();
    if (!source.defined() || view.rank == kMaximumTensorRank) {
        throw std::invalid_argument("cannot unsqueeze this tensor");
    }
    const auto inserted = normalize_dimension(dimension, view.rank, true);
    TensorView result = view;
    for (std::size_t index = result.rank; index > inserted; --index) {
        result.sizes[index] = result.sizes[index - 1];
        result.strides[index] = result.strides[index - 1];
    }
    result.sizes[inserted] = 1;
    if (inserted < result.rank &&
        !checked_multiply(result.strides[inserted + 1], result.sizes[inserted + 1], result.strides[inserted]))
        throw std::overflow_error("unsqueeze stride overflow");
    if (inserted == result.rank)
        result.strides[inserted] = 1;
    ++result.rank;
    return source.alias(result, source.byte_offset());
}

DenseTensor squeeze(const DenseTensor& source, std::int64_t dimension) {
    const auto& view = source.view_descriptor();
    if (!source.defined()) {
        throw std::invalid_argument("cannot squeeze an undefined tensor");
    }
    const auto removed = normalize_dimension(dimension, view.rank);
    if (view.sizes[removed] != 1) {
        return source;
    }
    TensorView result = view;
    for (std::size_t index = removed; index + 1 < result.rank; ++index) {
        result.sizes[index] = result.sizes[index + 1];
        result.strides[index] = result.strides[index + 1];
    }
    --result.rank;
    return source.alias(result, source.byte_offset());
}

DenseTensor squeeze(const DenseTensor& source) {
    source.require_dense();
    if (!source.defined()) {
        throw std::invalid_argument("cannot squeeze an undefined tensor");
    }
    auto result = source;
    for (std::int64_t dimension = result.dim() - 1; dimension >= 0; --dimension) {
        if (result.size(dimension) == 1) {
            result = squeeze(result, dimension);
        }
    }
    return result;
}

DenseTensor select(const DenseTensor& source, std::int64_t dimension, std::int64_t index) {
    const auto& view = source.view_descriptor();
    const auto selected = normalize_dimension(dimension, view.rank);
    const auto narrowed = narrow(source, dimension, index, 1);
    TensorView result = narrowed.view_descriptor();
    for (std::size_t position = selected; position + 1 < result.rank; ++position) {
        result.sizes[position] = result.sizes[position + 1];
        result.strides[position] = result.strides[position + 1];
    }
    --result.rank;
    return narrowed.alias(result, narrowed.byte_offset());
}

DenseTensor expand(const DenseTensor& source, std::span<const std::int64_t> shape) {
    const auto& view = source.view_descriptor();
    if (shape.size() < view.rank || shape.size() > kMaximumTensorRank) {
        throw std::invalid_argument("expand rank is incompatible with tensor rank");
    }
    TensorView result = view;
    std::array<std::int64_t, kMaximumTensorRank> sizes{};
    std::array<std::int64_t, kMaximumTensorRank> strides{};
    const auto offset = shape.size() - view.rank;
    for (std::size_t output = 0; output < shape.size(); ++output) {
        const auto requested = shape[output];
        if (output < offset) {
            if (requested < 0)
                throw std::invalid_argument("new expand dimensions must be explicit");
            sizes[output] = requested;
            strides[output] = 0;
            continue;
        }
        const auto input = output - offset;
        const auto extent = view.sizes[input];
        const auto resolved = requested == -1 ? extent : requested;
        if (resolved != extent && extent != 1) {
            throw std::invalid_argument("cannot expand a non-singleton dimension");
        }
        sizes[output] = resolved;
        strides[output] = resolved == extent ? view.strides[input] : 0;
    }
    result.rank = static_cast<std::uint8_t>(shape.size());
    result.sizes = sizes;
    result.strides = strides;
    return source.alias(result, source.byte_offset());
}

DenseTensor unfold(const DenseTensor& source, std::int64_t dimension, std::int64_t window, std::int64_t step) {
    const auto& view = source.view_descriptor();
    if (window <= 0 || step <= 0 || view.rank == kMaximumTensorRank) {
        throw std::invalid_argument("invalid unfold geometry");
    }
    const auto selected = normalize_dimension(dimension, view.rank);
    const auto extent = view.sizes[selected];
    if (window > extent)
        throw std::invalid_argument("unfold window exceeds dimension");
    TensorView result = view;
    result.sizes[selected] = (extent - window) / step + 1;
    if (!checked_multiply(result.strides[selected], step, result.strides[selected]))
        throw std::overflow_error("unfold stride overflow");
    result.sizes[result.rank] = window;
    result.strides[result.rank] = view.strides[selected];
    ++result.rank;
    return source.alias(result, source.byte_offset());
}

std::vector<DenseTensor> split_with_sizes(const DenseTensor& source, std::span<const std::int64_t> sections,
                                          std::int64_t dimension) {
    source.require_dense();
    std::vector<DenseTensor> result;
    result.reserve(sections.size());
    std::int64_t offset = 0;
    for (const auto length : sections) {
        result.push_back(narrow(source, dimension, offset, length));
        if (!checked_add(offset, length, offset))
            throw std::overflow_error("split offset overflow");
    }
    if (offset != source.size(dimension)) {
        throw std::invalid_argument("split sizes do not cover the selected dimension");
    }
    return result;
}

std::vector<DenseTensor> chunk(const DenseTensor& source, std::int64_t chunks, std::int64_t dimension) {
    source.require_dense();
    if (chunks <= 0)
        throw std::invalid_argument("chunk count must be positive");
    const auto extent = source.size(dimension);
    const auto width = extent / chunks + (extent % chunks == 0 ? 0 : 1);
    if (width <= 0)
        return {};
    std::vector<DenseTensor> result;
    for (std::int64_t start = 0; start < extent; start += width) {
        result.push_back(narrow(source, dimension, start, std::min(width, extent - start)));
    }
    return result;
}

DenseTensor narrow(const DenseTensor& source, std::int64_t dimension, std::int64_t start, std::int64_t length) {
    const auto& view = source.view_descriptor();
    if (!source.defined()) {
        throw std::invalid_argument("cannot narrow an undefined tensor");
    }
    const auto selected = normalize_dimension(dimension, view.rank);
    const auto extent = view.sizes[selected];
    auto normalized_start = start < 0 ? start + extent : start;
    std::int64_t end = 0;
    if (normalized_start < 0 || length < 0 || !checked_add(normalized_start, length, end) || end > extent) {
        throw std::out_of_range("narrow range is out of bounds");
    }
    auto result = view;
    result.sizes[selected] = length;
    std::int64_t offset_elements = 0;
    if (!checked_multiply(normalized_start, view.strides[selected], offset_elements))
        throw std::overflow_error("narrow offset overflow");
    const auto element_size = source.element_size();
    if (element_size != 0 &&
        static_cast<std::uint64_t>(offset_elements) > std::numeric_limits<std::size_t>::max() / element_size)
        throw std::overflow_error("narrow byte offset overflow");
    const auto offset_bytes = static_cast<std::size_t>(offset_elements) * element_size;
    if (source.byte_offset() > std::numeric_limits<std::size_t>::max() - offset_bytes)
        throw std::overflow_error("narrow backing offset overflow");
    result.data = static_cast<std::byte*>(view.data) + offset_bytes;
    return source.alias(result, source.byte_offset() + offset_bytes);
}

DenseTensor slice(const DenseTensor& source, std::int64_t dimension, std::int64_t start, std::int64_t end,
                  std::int64_t step) {
    const auto& view = source.view_descriptor();
    if (step <= 0) {
        throw std::invalid_argument("native slice requires a positive step");
    }
    const auto selected = normalize_dimension(dimension, view.rank);
    const auto extent = view.sizes[selected];
    auto first = start < 0 ? start + extent : start;
    auto last = end < 0 ? end + extent : end;
    first = std::clamp<std::int64_t>(first, 0, extent);
    last = std::clamp<std::int64_t>(last, 0, extent);
    const auto distance = last <= first ? 0 : last - first;
    const auto length = distance == 0 ? 0 : (distance - 1) / step + 1;
    auto narrowed = narrow(source, dimension, first, std::max<std::int64_t>(0, last - first));
    auto result = narrowed.view_descriptor();
    result.sizes[selected] = length;
    if (!checked_multiply(result.strides[selected], step, result.strides[selected]))
        throw std::overflow_error("slice stride overflow");
    return narrowed.alias(result, narrowed.byte_offset());
}

DenseTensor DenseTensor::transpose(std::int64_t first, std::int64_t second) const {
    return tensor::transpose(*this, first, second);
}

DenseTensor DenseTensor::permute(std::span<const std::int64_t> order) const { return tensor::permute(*this, order); }
DenseTensor DenseTensor::permute(std::initializer_list<std::int64_t> order) const {
    return permute(std::span<const std::int64_t>(order.begin(), order.size()));
}

DenseTensor DenseTensor::unsqueeze(std::int64_t dimension) const { return tensor::unsqueeze(*this, dimension); }

DenseTensor DenseTensor::squeeze(std::int64_t dimension) const { return tensor::squeeze(*this, dimension); }

DenseTensor DenseTensor::squeeze() const { return tensor::squeeze(*this); }

DenseTensor DenseTensor::narrow(std::int64_t dimension, std::int64_t start, std::int64_t length) const {
    return tensor::narrow(*this, dimension, start, length);
}

DenseTensor DenseTensor::select(std::int64_t dimension, std::int64_t index) const {
    return tensor::select(*this, dimension, index);
}

DenseTensor DenseTensor::slice(std::int64_t dimension, std::int64_t start, std::int64_t end, std::int64_t step) const {
    return tensor::slice(*this, dimension, start, end, step);
}

DenseTensor DenseTensor::expand(std::span<const std::int64_t> shape) const { return tensor::expand(*this, shape); }
DenseTensor DenseTensor::expand(std::initializer_list<std::int64_t> shape) const {
    return expand(std::span<const std::int64_t>(shape.begin(), shape.size()));
}

DenseTensor DenseTensor::unfold(std::int64_t dimension, std::int64_t window, std::int64_t step) const {
    return tensor::unfold(*this, dimension, window, step);
}

std::vector<DenseTensor> DenseTensor::split_with_sizes(std::span<const std::int64_t> sections,
                                                       std::int64_t dimension) const {
    return tensor::split_with_sizes(*this, sections, dimension);
}

std::vector<DenseTensor> DenseTensor::split_with_sizes(std::initializer_list<std::int64_t> sections,
                                                       std::int64_t dimension) const {
    return split_with_sizes(std::span<const std::int64_t>(sections.begin(), sections.size()), dimension);
}

std::vector<DenseTensor> DenseTensor::chunk(std::int64_t chunks, std::int64_t dimension) const {
    return tensor::chunk(*this, chunks, dimension);
}

} // namespace tyloi::tensor
