#include "engine/state/kv/view.h"
#include "engine/state/kv/ring.h"
#include "engine/ops/ops.h"

#include <algorithm>
#include <stdexcept>
#include <utility>

tyloi::state::KvView tyloi::state::allocate_kv(
        int64_t B, int64_t H, int64_t max_seq, int64_t D, bool ring,
        tyloi::Device device, tyloi::ScalarType dtype, KvQuantization quantization, bool pinned) {
    if (max_seq < 0 || (max_seq == 0 && !device.is_metal()))
        throw std::invalid_argument("invalid KV tensor dimensions");
    const auto layout = kv_layout(B, H, max_seq, D, ring, dtype, quantization);
    // Metal TurboQuant kernels interpret packed words as unsigned integers.
    const auto storage_dtype = device.is_metal() && quantization.enabled()
        ? ScalarType::uint32 : layout.storage_dtype;
    auto opts = ::tyloi::TensorOptions().device(device).dtype(storage_dtype).pinned_memory(pinned);
    KvView result;
    result.physical_key = tyloi::ops::zeros({B,H,max_seq,layout.key_width},opts);
    result.physical_value = tyloi::ops::zeros({B,H,max_seq,layout.value_width},opts);
    result.quantization = quantization;
    result.ring = ring;
    result.batch = B;
    result.heads = H;
    result.head_dim = D;
    result.dtype = dtype;
    return result;
}

tyloi::Tensor tyloi::state::copy_ring_rows(Tensor destination, const Tensor& source,
        std::int64_t axis, std::int64_t end, std::int64_t keep) {
    const auto from_capacity = source.size(axis), to_capacity = destination.size(axis);
    if (from_capacity <= 0 || to_capacity <= 0 || keep < 0 || end < keep ||
            keep > std::min(from_capacity, to_capacity))
        throw std::invalid_argument("invalid KV ring copy");
    for (auto row = end - keep; row < end;) {
        const auto from = row % from_capacity, to = row % to_capacity;
        const auto count = std::min({end - row, from_capacity - from, to_capacity - to});
        destination = ops::update_slice(destination, ops::slice(source, axis, from, from + count), axis, to);
        row += count;
    }
    return destination;
}

tyloi::state::KvView tyloi::state::resize_ring_kv(
        const KvView& cache, std::int64_t capacity, std::int64_t end, std::int64_t keep) {
    if (!cache.defined() || !cache.ring || cache.paged() || cache.quantization.enabled() ||
            cache.physical_key.is_encoded() || cache.physical_value.is_encoded())
        throw std::invalid_argument("ring resize requires an unpaged dense KV cache");
    const auto& key = cache.physical_key;
    const auto& value = cache.physical_value;
    if (key.dim() != 4 || value.dim() != 4 || key.device() != value.device() ||
            key.size(0) != cache.batch || value.size(0) != cache.batch ||
            key.size(1) != cache.heads || value.size(1) != cache.heads || value.size(2) != key.size(2) ||
            key.size(3) != cache.head_dim || value.size(3) != cache.head_dim ||
            key.scalar_type() != cache.dtype || value.scalar_type() != cache.dtype)
        throw std::invalid_argument("invalid KV ring geometry");
    const auto old_capacity = key.size(2);
    if (old_capacity <= 0 || capacity <= 0 || keep < 0 || end < keep ||
            keep > std::min(old_capacity, capacity))
        throw std::invalid_argument("invalid KV ring resize");
    if (capacity == old_capacity) return cache;
    auto result = allocate_kv(cache.batch, cache.heads, capacity, cache.head_dim, true, key.device(), cache.dtype,
        {}, key.is_cpu() && key.dense().options().pinned());
    result.physical_key = copy_ring_rows(std::move(result.physical_key), key, 2, end, keep);
    result.physical_value = copy_ring_rows(std::move(result.physical_value), value, 2, end, keep);
    return result;
}

tyloi::state::KvView tyloi::state::grow_kv(
        const KvView& cache, std::int64_t capacity, std::int64_t keep) {
    if (!cache.defined() || cache.paged() || cache.ring ||
        cache.physical_key.is_encoded() || cache.physical_value.is_encoded())
        throw std::invalid_argument("KV growth requires an unpaged dense cache");
    const auto& key = cache.physical_key;
    const auto& value = cache.physical_value;
    if (key.dim() != 4 || value.dim() != 4 || key.device() != value.device() ||
        key.size(0) != cache.batch || value.size(0) != cache.batch ||
        key.size(1) != cache.heads || value.size(1) != cache.heads ||
        key.size(2) != value.size(2))
        throw std::invalid_argument("invalid KV cache geometry");
    const auto old_capacity = key.size(2);
    const auto layout = kv_layout(cache.batch, cache.heads, old_capacity, cache.head_dim,
                                  false, cache.dtype, cache.quantization);
    const auto storage_dtype = key.device().is_metal() && cache.quantization.enabled()
        ? ScalarType::uint32 : layout.storage_dtype;
    if (key.size(3) != layout.key_width || value.size(3) != layout.value_width ||
        key.scalar_type() != storage_dtype || value.scalar_type() != storage_dtype ||
        capacity <= old_capacity || keep < 0 || keep > old_capacity)
        throw std::invalid_argument("invalid KV cache growth");
    auto result = allocate_kv(cache.batch, cache.heads, capacity, cache.head_dim,
        false, key.device(), cache.dtype, cache.quantization, key.is_cpu() && key.dense().options().pinned());
    if (keep) {
        auto next_key = ops::update_slice(result.physical_key, ops::slice(key, 2, 0, keep), 2, 0);
        auto next_value = ops::update_slice(result.physical_value, ops::slice(value, 2, 0, keep), 2, 0);
        result.physical_key = std::move(next_key);
        result.physical_value = std::move(next_value);
    }
    return result;
}
