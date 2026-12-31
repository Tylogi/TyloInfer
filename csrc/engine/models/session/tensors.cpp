#include "engine/models/session/state.h"
#include "engine/ops/ops.h"

#include <algorithm>
#include <limits>
#include <numeric>
#include <stdexcept>
#include <utility>
#include <vector>

size_t session_tensor_bytes(const tyloi::tensor::Tensor& tensor) {
    if (!tensor.defined())
        return 0;
    return static_cast<size_t>(tensor.numel()) * tensor.element_size();
}

bool session_tensor_layout_matches(const tyloi::tensor::Tensor& target, const tyloi::tensor::Tensor& source) {
    if (!target.defined() || !source.defined() || target.dim() != source.dim() ||
        target.scalar_type() != source.scalar_type() || target.device() != source.device())
        return false;
    for (int64_t i = 0; i < target.dim(); ++i)
        if (target.size(i) != source.size(i))
            return false;
    return true;
}

std::size_t restore_tensor_bytes(const tyloi::tensor::Tensor& target, const tyloi::tensor::Tensor& source) {
    if (!source.defined())
        return 0;
    if (!source.device().is_metal() && session_tensor_layout_matches(target, source))
        return 0;
    return session_tensor_bytes(source);
}

std::size_t restore_prefix_bytes(const tyloi::tensor::Tensor& target, const tyloi::tensor::Tensor& source,
                                 std::int64_t dimension, std::int64_t capacity) {
    if (!source.defined() || source.is_encoded() || dimension < 0 || dimension >= source.dim() || capacity <= 0 ||
        source.size(dimension) > capacity)
        throw CudaSessionStateError("session prefix tensor layout is invalid");
    bool compatible = target.defined() && !source.device().is_metal() && target.scalar_type() == source.scalar_type() &&
                      target.device() == source.device() && target.dim() == source.dim();
    std::size_t elements = 1;
    for (std::int64_t i = 0; i < source.dim(); ++i) {
        const auto size = i == dimension ? capacity : source.size(i);
        if (size < 0 || (size && elements > std::numeric_limits<std::size_t>::max() / std::size_t(size)))
            throw std::overflow_error("session prefix allocation overflow");
        elements *= std::size_t(size);
        compatible = compatible && target.size(i) == size;
    }
    if (compatible)
        return 0;
    if (source.element_size() && elements > std::numeric_limits<std::size_t>::max() / source.element_size())
        throw std::overflow_error("session prefix allocation overflow");
    return elements * source.element_size();
}

void add_kv_restore_growth(std::vector<std::pair<tyloi::tensor::Device, std::size_t>>& growth,
                           const KvSnapshot& state) {
    const auto add = [&](tyloi::tensor::Device device, std::size_t bytes) {
        auto it =
            std::find_if(growth.begin(), growth.end(), [device](const auto& entry) { return entry.first == device; });
        if (it == growth.end())
            growth.emplace_back(device, bytes);
        else {
            if (it->second > std::numeric_limits<std::size_t>::max() - bytes)
                throw std::overflow_error("session KV allocation overflow");
            it->second += bytes;
        }
    };
    for (const auto& tensor : {state.k, state.v}) {
        const auto bytes = restore_prefix_bytes({}, tensor, 2, state.capacity);
        add(state.target_device(), bytes);
        // Metal copies a padded host buffer into its destination synchronously.
        if (state.target_device().is_metal() && tensor.device().is_cpu())
            add(tensor.device(), bytes);
        // A Metal slice update can retain both its initialized input and output.
        else if (state.target_device().is_metal())
            add(state.target_device(), bytes);
    }
}

tyloi::tensor::Tensor restore_session_tensor(tyloi::tensor::Tensor target, const tyloi::tensor::Tensor& source) {
    if (!source.defined()) {
        return {};
    }
    if (source.device().is_metal()) {
        if (source.is_encoded())
            throw CudaSessionStateError("session tensor is not dense");
        return tyloi::ops::clone(source);
    }
    const auto* dense = source.representation<tyloi::tensor::DenseTensor>();
    if (!dense)
        throw CudaSessionStateError("session tensor is not dense");
    const auto* current = target.representation<tyloi::tensor::DenseTensor>();
    if (!current || !session_tensor_layout_matches(target, source)) {
        target = tyloi::ops::empty(dense->sizes(), source.options());
    }
    tyloi::ops::copy_into(target, source);
    return target;
}

tyloi::tensor::Tensor restore_session_prefix_tensor(tyloi::tensor::Tensor target, const tyloi::tensor::Tensor& tensor,
                                                    int64_t dimension, int64_t capacity) {
    if (tensor.device().is_metal()) {
        if (!tensor.defined() || tensor.is_encoded() || dimension < 0 || dimension >= tensor.dim() || capacity <= 0 ||
            tensor.size(dimension) > capacity)
            throw CudaSessionStateError("session prefix tensor layout is invalid");
        std::vector<int64_t> shape;
        shape.reserve(static_cast<size_t>(tensor.dim()));
        for (int64_t i = 0; i < tensor.dim(); ++i)
            shape.push_back(tensor.size(i));
        shape[static_cast<size_t>(dimension)] = capacity;
        auto result = tyloi::ops::zeros(shape, tensor.options());
        if (tensor.size(dimension) > 0)
            result = tyloi::ops::update_slice(result, tensor, dimension, 0);
        return result;
    }
    const auto* dense = tensor.representation<tyloi::tensor::DenseTensor>();
    if (!dense)
        throw CudaSessionStateError("session prefix tensor is not dense");
    const auto& source = tensor;
    if (!source.defined() || dimension < 0 || dimension >= source.dim() || capacity <= 0 ||
        source.size(dimension) > capacity) {
        throw CudaSessionStateError("session prefix tensor layout is invalid");
    }
    auto target_shape = dense->sizes().vec();
    target_shape.at(static_cast<size_t>(dimension)) = capacity;
    const auto* current = target.representation<tyloi::tensor::DenseTensor>();
    const bool compatible = current && current->defined() &&
                            current->sizes() == tyloi::tensor::IntArrayRef(target_shape) &&
                            current->scalar_type() == source.scalar_type() && current->device() == source.device();
    if (!compatible) {
        target = tyloi::ops::empty(target_shape, source.options());
    }
    if (source.size(dimension) > 0) {
        auto prefix = tyloi::ops::slice(target, dimension, 0, source.size(dimension));
        tyloi::ops::copy_into(prefix, source);
    }
    return target;
}

namespace {
// Put contiguous physical axes together before copying their slabs. This
// handles transposed recurrent matrices and sliced KV without allocating a
// contiguous device image merely to archive it on the host.
tyloi::tensor::Tensor capture_strided_host(const tyloi::tensor::DenseTensor& source) {
    namespace ops = tyloi::ops;
    std::vector<std::int64_t> order(source.dim()), inverse(source.dim());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](auto a, auto b) { return source.stride(a) > source.stride(b); });
    for (std::size_t i = 0; i < order.size(); ++i)
        inverse[order[i]] = i;
    const auto physical = source.permute(order);
    auto host = ops::empty(physical.sizes(), physical.options().device(tyloi::tensor::kCPU).pinned_memory(false));
    const auto copy = [&](const auto& self, const tyloi::tensor::Tensor& target,
                          const tyloi::tensor::Tensor& input) -> void {
        if (input.dense().is_contiguous()) {
            ops::copy_into(target, input);
            return;
        }
        for (std::int64_t i = 0; i < input.size(0); ++i)
            self(self, ops::select(target, 0, i), ops::select(input, 0, i));
    };
    copy(copy, host, physical);
    return ops::contiguous(host.dense().permute(inverse));
}
} // namespace

tyloi::tensor::Tensor capture_session_tensor(const tyloi::tensor::Tensor& tensor, bool host,
                                             std::optional<tyloi::tensor::Device>* destination) {
    if (destination)
        *destination = host && !tensor.device().is_cpu() ? std::optional(tensor.device()) : std::nullopt;
    const auto* dense = tensor.representation<tyloi::tensor::DenseTensor>();
    if (host && !tensor.device().is_cpu()) {
        if (dense && tensor.device().is_cuda() && !dense->is_contiguous())
            return capture_strided_host(*dense);
        return tyloi::ops::copy(tyloi::ops::contiguous(tensor), tyloi::tensor::Device(tyloi::tensor::kCPU));
    }
    if (host && dense && dense->options().pinned()) {
        auto snapshot = tyloi::ops::empty(dense->sizes(), dense->options().pinned_memory(false));
        tyloi::ops::copy_into(snapshot, tensor);
        return snapshot;
    }
    return tyloi::ops::clone(tensor);
}

tyloi::tensor::Tensor capture_token_major_kv(const tyloi::tensor::DenseTensor& tensor, std::int64_t rows,
                                             tyloi::tensor::Device placement) {
    namespace ops = tyloi::ops;
    const auto prefix = ops::copy(tensor.narrow(0, 0, rows), placement);
    return ops::clone(ops::transpose(ops::reshape(prefix, {1, rows, tensor.size(1), tensor.size(2)}), 1, 2));
}

tyloi::tensor::DenseTensor stage_token_major_kv(const tyloi::tensor::Tensor& source, std::int64_t capacity,
                                                tyloi::tensor::Device device, tyloi::tensor::ScalarType dtype,
                                                std::vector<tyloi::tensor::Tensor>& staging) {
    namespace ops = tyloi::ops;
    const auto rows = source.size(2), heads = source.size(1), width = source.size(3);
    const auto options = tyloi::tensor::TensorOptions().device(device);
    auto backing = ops::empty({capacity, heads, width}, options.dtype(dtype)).dense();
    auto target = ops::transpose(ops::reshape(backing.narrow(0, 0, rows), {1, rows, heads, width}), 1, 2);
    if (source.device() == device)
        ops::copy_into(target, source);
    else {
        auto& temporary = staging.emplace_back(ops::empty(source.dense().sizes(), options.dtype(source.scalar_type())));
        ops::copy_into(temporary, source);
        ops::copy_into(target, temporary);
    }
    return backing;
}

KvSnapshot capture_kv(const tyloi::state::KvView& cache, int64_t cache_pos, size_t& bytes, bool host) {
    if (cache.physical_key.device().is_metal() || cache.physical_value.device().is_metal()) {
        const auto& key = cache.physical_key;
        const auto& value = cache.physical_value;
        const tyloi::tensor::Device device{tyloi::tensor::DeviceType::metal, 0};
        if (cache.paged() || !key.defined() || !value.defined() || key.is_encoded() || value.is_encoded() ||
            key.device() != device || value.device() != device || key.dim() != 4 || value.dim() != 4 ||
            key.size(0) != cache.batch || value.size(0) != cache.batch || cache.batch <= 0 ||
            key.size(1) != cache.heads || value.size(1) != cache.heads || key.size(2) != value.size(2) ||
            key.size(2) <= 0 || cache_pos <= 0 || (!cache.ring && cache_pos > key.size(2)))
            throw std::runtime_error("full-attention KV cache is unavailable");
        const auto capacity = key.size(2);
        if (cache.dtype != tyloi::tensor::kFloat16 && cache.dtype != tyloi::tensor::kBFloat16 &&
            cache.dtype != tyloi::tensor::kFloat32)
            throw std::runtime_error("full-attention KV cache is unavailable");
        const auto layout = tyloi::state::kv_layout(cache.batch, cache.heads, capacity, cache.head_dim, cache.ring,
                                                    cache.dtype, cache.quantization);
        const auto physical_dtype =
            cache.quantization.enabled() ? tyloi::tensor::ScalarType::uint32 : layout.storage_dtype;
        if (key.scalar_type() != physical_dtype || value.scalar_type() != physical_dtype ||
            key.size(3) != layout.key_width || value.size(3) != layout.value_width)
            throw std::runtime_error("full-attention KV cache is unavailable");
        const auto saved_tokens = cache.ring ? capacity : std::min(cache_pos, capacity);
        KvSnapshot state{capture_session_tensor(tyloi::ops::slice(key, 2, 0, saved_tokens), host),
                         capture_session_tensor(tyloi::ops::slice(value, 2, 0, saved_tokens), host), capacity,
                         cache.ring};
        if (state.k.device() != key.device())
            state.destination = key.device();
        bytes += session_tensor_bytes(state.k);
        bytes += session_tensor_bytes(state.v);
        return state;
    }
    if (!cache.physical_key.representation<tyloi::tensor::DenseTensor>() ||
        !cache.physical_value.representation<tyloi::tensor::DenseTensor>() || !cache.physical_key.defined() ||
        !cache.physical_value.defined() || cache.physical_key.dim() != 4 ||
        !session_kv_geometry_matches(cache.physical_key, cache.physical_value) || cache.physical_key.size(0) != 1) {
        throw std::runtime_error("full-attention KV cache is unavailable");
    }
    KvSnapshot state;
    state.capacity = cache.physical_key.size(2);
    state.ring = cache.ring;
    const int64_t saved_tokens = state.ring ? state.capacity : std::min<int64_t>(cache_pos, state.capacity);
    state.k = capture_session_tensor(tyloi::ops::slice(cache.physical_key, 2, 0, saved_tokens), host);
    state.v = capture_session_tensor(tyloi::ops::slice(cache.physical_value, 2, 0, saved_tokens), host);
    if (state.k.device() != cache.physical_key.device())
        state.destination = cache.physical_key.device();
    bytes += session_tensor_bytes(state.k);
    bytes += session_tensor_bytes(state.v);
    return state;
}

void validate_kv(const KvSnapshot& state) {
    if (!state.k.defined() || !state.v.defined() || state.k.device() != state.v.device() ||
        (state.destination && state.k.device() != *state.destination && !state.k.device().is_cpu()))
        throw CudaSessionStateError("full-attention session KV device is invalid");
    if (state.target_device().is_metal()) {
        const tyloi::tensor::Device device{tyloi::tensor::DeviceType::metal, 0};
        const auto dtype = state.k.scalar_type();
        if (!state.k.defined() || !state.v.defined() || state.k.is_encoded() || state.v.is_encoded() ||
            state.target_device() != device || !session_kv_geometry_matches(state.k, state.v) || state.k.size(0) <= 0 ||
            state.k.size(1) <= 0 || state.k.size(3) <= 0 || state.v.size(3) <= 0 || state.capacity <= 0 ||
            state.k.size(2) <= 0 || state.k.size(2) > state.capacity ||
            (state.ring && state.k.size(2) != state.capacity) ||
            (dtype != tyloi::tensor::kFloat16 && dtype != tyloi::tensor::kBFloat16 &&
             dtype != tyloi::tensor::kFloat32 && dtype != tyloi::tensor::ScalarType::uint32) ||
            (state.ring && dtype == tyloi::tensor::ScalarType::uint32))
            throw CudaSessionStateError("full-attention session KV layout is invalid");
        return;
    }
    if (!state.k.representation<tyloi::tensor::DenseTensor>() ||
        !state.v.representation<tyloi::tensor::DenseTensor>() || state.capacity <= 0 || state.k.dim() != 4 ||
        !session_kv_geometry_matches(state.k, state.v) || state.k.size(0) != 1 || state.k.size(2) > state.capacity) {
        throw CudaSessionStateError("full-attention session KV layout is invalid");
    }
}

void restore_kv(tyloi::state::KvView& cache, const KvSnapshot& state, int64_t head_dim, tyloi::tensor::ScalarType dtype,
                tyloi::state::KvQuantization quantization) {
    validate_kv(state);
    if (state.target_device().is_metal()) {
        const auto layout = tyloi::state::kv_layout(state.k.size(0), state.k.size(1), state.capacity, head_dim,
                                                    state.ring, dtype, quantization);
        const auto physical_dtype = quantization.enabled() ? tyloi::tensor::ScalarType::uint32 : layout.storage_dtype;
        if ((dtype != tyloi::tensor::kFloat16 && dtype != tyloi::tensor::kBFloat16 &&
             dtype != tyloi::tensor::kFloat32) ||
            state.k.scalar_type() != physical_dtype || state.v.scalar_type() != physical_dtype ||
            state.k.size(3) != layout.key_width || state.v.size(3) != layout.value_width)
            throw CudaSessionStateError("full-attention session KV layout is invalid");
        const auto restore = [&](const tyloi::tensor::Tensor& source) {
            if (!source.device().is_cpu())
                return restore_session_prefix_tensor({}, source, 2, state.capacity);
            auto padded = restore_session_prefix_tensor({}, source, 2, state.capacity);
            return tyloi::ops::copy(padded, state.target_device());
        };
        auto key = restore(state.k);
        auto value = restore(state.v);
        tyloi::state::KvView restored;
        restored.physical_key = std::move(key);
        restored.physical_value = std::move(value);
        restored.ring = state.ring;
        restored.quantization = quantization;
        restored.batch = state.k.size(0);
        restored.heads = state.k.size(1);
        restored.head_dim = head_dim;
        restored.dtype = dtype;
        cache = std::move(restored);
        return;
    }
    const auto restore = [&](tyloi::tensor::Tensor target, const tyloi::tensor::Tensor& source) {
        if (source.device() == state.target_device())
            return restore_session_prefix_tensor(std::move(target), source, 2, state.capacity);
        std::vector<std::int64_t> shape;
        for (std::int64_t i = 0; i < source.dim(); ++i)
            shape.push_back(i == 2 ? state.capacity : source.size(i));
        bool compatible = target.defined() && target.device() == state.target_device() &&
                          target.scalar_type() == source.scalar_type() && target.dim() == source.dim();
        for (std::int64_t i = 0; compatible && i < source.dim(); ++i)
            compatible = target.size(i) == shape[static_cast<std::size_t>(i)];
        if (!compatible)
            target = tyloi::ops::empty(
                shape, tyloi::tensor::TensorOptions().dtype(source.scalar_type()).device(state.target_device()));
        const auto live = tyloi::ops::slice(target, 2, 0, source.size(2));
        if (live.is_contiguous())
            tyloi::ops::copy_into(live, source);
        else {
            // Each head is a contiguous range even when its reserved capacity
            // exceeds the committed host prefix.
            for (std::int64_t head = 0; head < source.size(1); ++head)
                tyloi::ops::copy_into(tyloi::ops::slice(live, 1, head, head + 1),
                                      tyloi::ops::slice(source, 1, head, head + 1));
        }
        return target;
    };
    cache.physical_key = restore(cache.physical_key, state.k);
    cache.physical_value = restore(cache.physical_value, state.v);
    cache.visible_key = {};
    cache.visible_value = {};
    cache.ring = state.ring;
    cache.quantization = quantization;
    cache.batch = state.k.size(0);
    cache.heads = state.k.size(1);
    cache.head_dim = head_dim;
    cache.dtype = dtype;
    cache.key_chunk_ptrs = {};
    cache.value_chunk_ptrs = {};
    cache.page_table = {};
    cache.page_size = 0;
    cache.pages_per_chunk = 0;
}

void stage_kv(tyloi::state::KvView& cache, const KvSnapshot& state, int64_t head_dim, tyloi::tensor::ScalarType dtype,
              tyloi::state::KvQuantization quantization, bool pinned) {
    validate_kv(state);
    if (!state.target_device().is_metal()) {
        const auto prepare = [&](tyloi::tensor::Tensor& target, const tyloi::tensor::Tensor& source) {
            if (source.device() == state.target_device() && !restore_prefix_bytes(target, source, 2, state.capacity) &&
                (!pinned || target.dense().options().pinned()))
                return;
            auto shape = source.dense().sizes().vec();
            shape[2] = state.capacity;
            const auto options = tyloi::tensor::TensorOptions()
                                     .dtype(source.scalar_type())
                                     .device(state.target_device())
                                     .pinned_memory(pinned);
            target = tyloi::ops::empty(shape, options);
        };
        prepare(cache.physical_key, state.k);
        prepare(cache.physical_value, state.v);
    }
    restore_kv(cache, state, head_dim, dtype, quantization);
}
