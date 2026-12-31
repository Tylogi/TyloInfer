#include "tensor.h"

#include "engine/backends/metal/native/stream.h"

#include <mlx/backend/metal/device.h>
#include <mlx/primitives.h>
#include <mlx/ops.h>

#include <cstring>
#include <limits>
#include <set>
#include <stdexcept>
#include <unordered_map>
#include <unordered_set>
#include <utility>

namespace tyloi::metal {

mlx::core::array detached_copy(const mlx::core::array& source) {
    if (source.size() >= static_cast<std::size_t>(std::numeric_limits<int>::max())) {
        throw std::overflow_error("Metal clone tensor element count exceeds int32 limit");
    }
    // MLX may elide copy() when the result is otherwise identical to its input.
    // Cache snapshots must own a distinct allocation because live cache updates
    // can write through aliases. Appending and then slicing off one sentinel forces
    // a new backing allocation without applying arithmetic to the tensor values.
    auto flat = mlx::core::reshape(source, {-1});
    auto storage = mlx::core::concatenate({flat, mlx::core::zeros({1}, source.dtype())}, 0);
    return mlx::core::reshape(mlx::core::slice(storage, {0}, {static_cast<int>(source.size())}), source.shape());
}

tensor::ScalarType scalar_type(mlx::core::Dtype dtype) {
    namespace mx = mlx::core;
    if (dtype == mx::bool_)
        return tensor::ScalarType::boolean;
    if (dtype == mx::uint8)
        return tensor::ScalarType::uint8;
    if (dtype == mx::uint16)
        return tensor::ScalarType::uint16;
    if (dtype == mx::uint32)
        return tensor::ScalarType::uint32;
    if (dtype == mx::uint64)
        return tensor::ScalarType::uint64;
    if (dtype == mx::int8)
        return tensor::ScalarType::int8;
    if (dtype == mx::int16)
        return tensor::ScalarType::int16;
    if (dtype == mx::int32)
        return tensor::ScalarType::int32;
    if (dtype == mx::int64)
        return tensor::ScalarType::int64;
    if (dtype == mx::float16)
        return tensor::ScalarType::float16;
    if (dtype == mx::bfloat16)
        return tensor::ScalarType::bfloat16;
    if (dtype == mx::float32)
        return tensor::ScalarType::float32;
    throw std::invalid_argument("unsupported MLX tensor dtype");
}

namespace {

template <typename Data> auto allocation_buffer(Data& data) {
    if constexpr (requires { data.buffer(); })
        return data.buffer();
    else
        return data.buffer;
}

class Array final : public tensor::TensorImpl {
  public:
    explicit Array(mlx::core::array value) : value_(std::move(value)), dtype_(metal::scalar_type(value_.dtype())) {}

    bool defined() const noexcept override { return true; }
    std::int64_t dim() const noexcept override { return value_.ndim(); }
    std::int64_t numel() const override {
        if (value_.size() > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()))
            throw std::overflow_error("MLX tensor element count overflow");
        return static_cast<std::int64_t>(value_.size());
    }
    std::size_t nbytes() const override { return value_.nbytes(); }
    std::size_t backing_nbytes() const override { return tensor::backing_bytes(backings()); }
    std::int64_t size(std::int64_t dimension) const override {
        if (dimension < 0)
            dimension += dim();
        if (dimension < 0 || dimension >= dim())
            throw std::out_of_range("tensor dimension is out of range");
        return value_.shape(static_cast<int>(dimension));
    }
    tensor::ScalarType scalar_type() const noexcept override { return dtype_; }
    const tensor::Device& device() const noexcept override { return device_; }
    bool is_contiguous() const noexcept override { return value_.flags().row_contiguous; }
    bool is_encoded() const noexcept override { return false; }
    bool is_pinned() const noexcept override { return false; }
    std::vector<const tensor::DenseTensor*> buffers() const override { return {}; }
    std::vector<std::shared_ptr<tensor::TensorStorage>> backings() const override { return metal::backings(value_); }
    void record_stream(std::uintptr_t, std::shared_ptr<void>) const override {
        throw std::runtime_error("Metal tensor stream recording is not supported");
    }
    std::shared_ptr<tensor::TensorImpl> relocated(tensor::Device device) const override {
        if (device == device_)
            return std::make_shared<Array>(value_);
        return metal::copy(metal::tensor(value_), device).implementation();
    }

    const mlx::core::array& value() const noexcept { return value_; }
    std::shared_ptr<const PreparedProjectionGroup> group;
    std::shared_ptr<const RecurrentRows> rows;
    std::int64_t topk_experts = 0;
    void replace(mlx::core::array value) {
        if (value.shape() != value_.shape() || value.dtype() != value_.dtype())
            throw std::invalid_argument("Metal tensor replacement metadata differs");
        topk_experts = 0;
        value_ = std::move(value);
    }

  private:
    mlx::core::array value_;
    tensor::ScalarType dtype_;
    tensor::Device device_{tensor::DeviceType::metal, 0};
};

} // namespace

std::vector<std::shared_ptr<tensor::TensorStorage>> backings(const mlx::core::array& value) {
    return backings(std::span(&value, 1));
}

std::vector<std::shared_ptr<tensor::TensorStorage>> backings(std::span<const mlx::core::array> values,
                                                             std::vector<mlx::core::Stream>* streams) {
    std::vector<std::shared_ptr<tensor::TensorStorage>> storages;
    constexpr unsigned storage_path = 1, stream_path = 2;
    std::vector<std::pair<mlx::core::array, unsigned>> worklist;
    for (const auto& value : values)
        worklist.emplace_back(value, streams ? storage_path | stream_path : storage_path);
    std::unordered_map<std::uintptr_t, unsigned> visited;
    std::unordered_set<void*> retained;
    std::set<mlx::core::Stream> selected_streams;
    while (!worklist.empty()) {
        auto [node, paths] = std::move(worklist.back());
        worklist.pop_back();
        auto& seen = visited[node.id()];
        paths &= ~seen;
        if (!paths)
            continue;
        seen |= paths;
        if (paths & stream_path) {
            if (node.has_primitive())
                selected_streams.insert(node.primitive().stream());
            // Scheduled arrays detach their primitive graph. Their completion
            // event still identifies the stream that owns the in-flight work.
            if (node.event().valid())
                selected_streams.insert(node.event().stream());
        }
        if (paths & storage_path) {
            auto data = node.data_shared_ptr();
            if (data) {
                auto buffer = allocation_buffer(*data);
                if (buffer.ptr()) {
                    if (retained.insert(buffer.ptr()).second) {
                        auto storage = std::make_shared<tensor::TensorStorage>();
                        storage->owner = std::shared_ptr<void>(data, buffer.ptr());
                        storage->bytes = static_cast<MTL::Buffer*>(buffer.ptr())->allocatedSize();
                        storage->device = tensor::Device{tensor::DeviceType::metal, 0};
                        storages.push_back(std::move(storage));
                    }
                    // Retain the allocated frontier, but still discover upstream streams.
                    paths &= ~storage_path;
                }
            }
        }
        if (!paths)
            continue;
        const auto& inputs = node.inputs();
        for (auto it = inputs.rbegin(); it != inputs.rend(); ++it)
            worklist.emplace_back(*it, paths);
    }
    if (streams)
        streams->assign(selected_streams.begin(), selected_streams.end());
    return storages;
}

mlx::core::Dtype dtype(tensor::ScalarType type) {
    namespace mx = mlx::core;
    switch (type) {
    case tensor::ScalarType::boolean:
        return mx::bool_;
    case tensor::ScalarType::uint8:
        return mx::uint8;
    case tensor::ScalarType::uint16:
        return mx::uint16;
    case tensor::ScalarType::uint32:
        return mx::uint32;
    case tensor::ScalarType::uint64:
        return mx::uint64;
    case tensor::ScalarType::int8:
        return mx::int8;
    case tensor::ScalarType::int16:
        return mx::int16;
    case tensor::ScalarType::int32:
        return mx::int32;
    case tensor::ScalarType::int64:
        return mx::int64;
    case tensor::ScalarType::float16:
        return mx::float16;
    case tensor::ScalarType::bfloat16:
        return mx::bfloat16;
    case tensor::ScalarType::float32:
        return mx::float32;
    default:
        throw std::invalid_argument("unsupported Metal tensor dtype");
    }
}

namespace {

struct Layout {
    mlx::core::Shape shape;
    std::size_t elements;
    std::size_t bytes;
};

Layout layout(std::span<const std::int64_t> shape, tensor::ScalarType type) {
    (void)dtype(type);
    if (shape.size() > tensor::kMaximumTensorRank)
        throw std::invalid_argument("tensor rank exceeds maximum");
    Layout result{{}, 1, 0};
    bool empty = false;
    for (auto extent : shape) {
        if (extent < 0 || extent > std::numeric_limits<int>::max())
            throw std::invalid_argument("invalid Metal tensor extent");
        result.shape.push_back(static_cast<int>(extent));
        empty |= extent == 0;
    }
    if (empty)
        result.elements = 0;
    else
        for (auto extent : shape) {
            if (result.elements > static_cast<std::size_t>(std::numeric_limits<std::int64_t>::max()) / extent)
                throw std::overflow_error("tensor element count overflow");
            result.elements *= static_cast<std::size_t>(extent);
        }
    const auto width = tensor::scalar_size(type);
    if (result.elements > std::numeric_limits<std::size_t>::max() / width)
        throw std::overflow_error("tensor byte count overflow");
    result.bytes = result.elements * width;
    return result;
}

} // namespace

tensor::Tensor allocate(std::span<const std::int64_t> shape, tensor::ScalarType type) {
    auto dimensions = layout(shape, type);
    return tensor(
        mlx::core::array(mlx::core::allocator::malloc(dimensions.bytes), std::move(dimensions.shape), dtype(type)));
}

tensor::Tensor copy_from_host(const void* data, std::span<const std::int64_t> shape, tensor::ScalarType type) {
    auto dimensions = layout(shape, type);
    if (dimensions.bytes && !data)
        throw std::invalid_argument("null tensor data");
    auto result =
        mlx::core::array(mlx::core::allocator::malloc(dimensions.bytes), std::move(dimensions.shape), dtype(type));
    if (dimensions.bytes)
        std::memcpy(result.data<std::byte>(), data, dimensions.bytes);
    return tensor(std::move(result));
}

tensor::Tensor copy(const tensor::Tensor& value, tensor::Device target) {
    const tensor::Device cpu{tensor::DeviceType::cpu, 0};
    const tensor::Device gpu{tensor::DeviceType::metal, 0};
    if (!value.defined() || value.is_encoded() || (target != cpu && target != gpu) ||
        (value.device() != cpu && value.device() != gpu))
        throw std::invalid_argument("copy requires CPU 0 or Metal 0 dense tensors");
    const auto* dense = value.representation<tensor::DenseTensor>();
    const auto* metal_array = value.representation<Array>();
    if ((value.device() == cpu && !dense) || (value.device() == gpu && !metal_array))
        throw std::invalid_argument("unsupported tensor representation");
    if (value.device() == target)
        return value;

    if (dense) {
        const auto& view = dense->view_descriptor();
        if (view.rank > tensor::kMaximumTensorRank)
            throw std::invalid_argument("tensor rank exceeds maximum");
        const auto shape = std::span(view.sizes.data(), view.rank);
        const auto dimensions = layout(shape, view.scalar_type);
        if (dimensions.bytes && !view.data)
            throw std::invalid_argument("null tensor data");
        if (!dimensions.bytes || view.is_contiguous())
            return copy_from_host(view.data, shape, view.scalar_type);
        auto result =
            mlx::core::array(mlx::core::allocator::malloc(dimensions.bytes), dimensions.shape, dtype(view.scalar_type));
        auto* output = result.data<std::byte>();
        const auto* input = static_cast<const std::byte*>(view.data);
        const auto width = tensor::scalar_size(view.scalar_type);
        for (std::size_t index = 0; index < dimensions.elements; ++index) {
            auto remaining = index;
            __int128 offset = 0;
            for (std::size_t axis = view.rank; axis > 0; --axis) {
                const auto extent = static_cast<std::size_t>(view.sizes[axis - 1]);
                offset += static_cast<__int128>(remaining % extent) * view.strides[axis - 1];
                remaining /= extent;
            }
            offset *= width;
            if (offset < std::numeric_limits<std::ptrdiff_t>::min() ||
                offset > std::numeric_limits<std::ptrdiff_t>::max())
                throw std::overflow_error("tensor stride offset overflow");
            std::memcpy(output + index * width, input + static_cast<std::ptrdiff_t>(offset), width);
        }
        return tensor(std::move(result));
    }

    const auto& input = metal_array->value();
    std::vector<std::int64_t> shape(input.shape().begin(), input.shape().end());
    const auto dimensions = layout(shape, value.scalar_type());
    const auto view = tensor::make_contiguous_view(nullptr, shape, value.scalar_type(), cpu);
    auto source = mlx::core::contiguous(input);
    metal::eval(source);
    auto storage = std::make_shared<tensor::TensorStorage>();
    if (dimensions.bytes) {
        storage->owner =
            std::shared_ptr<void>(::operator new(dimensions.bytes), [](void* data) { ::operator delete(data); });
        storage->base = storage->owner.get();
        std::memcpy(storage->base, source.data<std::byte>(), dimensions.bytes);
    }
    storage->bytes = dimensions.bytes;
    storage->device = cpu;
    return tensor::DenseTensor(storage, view);
}

tensor::Tensor tensor(mlx::core::array value) { return tensor::Tensor{std::make_shared<Array>(std::move(value))}; }

tensor::Tensor topk_ids(mlx::core::array ids, std::int64_t experts) {
    auto result = std::make_shared<Array>(std::move(ids));
    result->topk_experts = experts;
    return result;
}

bool is_topk_ids(const tensor::Tensor& ids, std::int64_t experts) {
    const auto* array = ids.representation<Array>();
    return array && experts > 0 && array->topk_experts == experts;
}

std::shared_ptr<const PreparedProjectionGroup> projection_group(const tensor::Tensor& value) {
    const auto* array = value.representation<Array>();
    return array ? array->group : nullptr;
}

tensor::Tensor with_projection_group(const tensor::Tensor& value,
                                     std::shared_ptr<const PreparedProjectionGroup> group) {
    auto result = std::make_shared<Array>(as_array(value));
    result->group = std::move(group);
    return result;
}

tensor::Tensor recurrent_rows(std::shared_ptr<const RecurrentRows> rows) {
    auto result = std::make_shared<Array>(mlx::core::zeros({int(rows->convolution.size()), 2}, mlx::core::uint64));
    result->rows = std::move(rows);
    return result;
}

std::shared_ptr<const RecurrentRows> recurrent_rows(const tensor::Tensor& value) {
    const auto* array = value.representation<Array>();
    return array ? array->rows : nullptr;
}

const mlx::core::array& as_array(const tensor::Tensor& value) {
    const auto* representation = value.representation<Array>();
    if (!representation)
        throw std::invalid_argument("tensor is not an MLX array");
    return representation->value();
}

void replace(tensor::Tensor& value, mlx::core::array replacement) {
    auto* representation = value.representation<Array>();
    if (!representation)
        throw std::invalid_argument("tensor is not an MLX array");
    representation->replace(std::move(replacement));
}

} // namespace tyloi::metal
