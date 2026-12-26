#include "engine/state/kv/layout.h"

#include <limits>

namespace tyloi::state {
namespace {
std::size_t checked_multiply(std::size_t a, std::size_t b) {
    if (b != 0 && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("KV tensor size overflow");
    return a * b;
}

std::size_t positive_size(std::int64_t value) {
    if (value <= 0)
        throw std::invalid_argument("invalid QSA KV dimensions");
    if (static_cast<std::uint64_t>(value) > std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("KV tensor size overflow");
    return static_cast<std::size_t>(value);
}

} // namespace

std::size_t QsaLayout::row_bytes() const {
    const auto head_count = positive_size(heads);
    const auto keys = positive_size(key_width);
    const auto values = positive_size(value_width);
    if (dtype != kFloat16 && dtype != kBFloat16 && dtype != kInt32)
        throw std::invalid_argument("invalid QSA KV dtype");
    if (keys > std::numeric_limits<std::size_t>::max() - values)
        throw std::overflow_error("KV tensor size overflow");
    return checked_multiply(checked_multiply(head_count, keys + values), scalar_size(dtype));
}

std::size_t QsaLayout::raw_bytes() const { return checked_multiply(positive_size(maximum), row_bytes()); }

std::int64_t QsaLayout::pooled_rows() const {
    if (maximum <= 0 || pool <= 0)
        throw std::invalid_argument("invalid QSA KV dimensions");
    return maximum / pool + (maximum % pool != 0);
}

std::size_t QsaLayout::index_bytes() const {
    const auto rows = positive_size(maximum);
    const auto pooled = positive_size(pooled_rows());
    if (rows > std::numeric_limits<std::size_t>::max() - pooled)
        throw std::overflow_error("KV tensor size overflow");
    return checked_multiply(checked_multiply(rows + pooled, positive_size(index_width)), 2);
}

std::int64_t kv_capacity(std::int64_t current, std::int64_t required, std::int64_t maximum) {
    if (maximum <= 0 || current < 0 || current > maximum || required < 0 || required > maximum)
        throw std::invalid_argument("invalid KV cache capacity");
    if (required <= current)
        return current;
    auto capacity = current > 0 ? current : 1;
    while (capacity < required) {
        if (capacity > maximum / 2)
            return maximum;
        capacity *= 2;
    }
    return capacity;
}

std::int64_t round_kv_capacity(int64_t rows, int64_t maximum, int64_t chunk) {
    if (rows < 0 || maximum <= 0 || chunk <= 0)
        throw std::invalid_argument("invalid KV capacity alignment");
    rows = std::min(maximum, std::max<std::int64_t>(rows, 1));
    const auto tail = rows % chunk;
    return rows + (tail ? std::min(maximum - rows, chunk - tail) : 0);
}

std::int64_t kv_pass_capacity(int64_t cursor, int64_t tokens, int64_t reserve, int64_t maximum, int64_t window) {
    if (maximum <= 0 || cursor < 0 || cursor > maximum || tokens <= 0 || window < 0)
        throw std::invalid_argument("invalid KV forward extent");
    if (window) {
        const auto base = std::min(window, maximum);
        return base + std::min(tokens - 1, maximum - base);
    }
    const auto end = cursor + std::min(tokens, maximum - cursor);
    return round_kv_capacity(std::max(end, reserve), maximum, 1024);
}

std::int64_t kv_window_history(int64_t cursor, int64_t window) {
    if (cursor < 0 || window <= 0)
        throw std::invalid_argument("invalid KV window history");
    // The next write consumes one row of the window.
    return std::min(cursor, window - 1);
}

KvLayout kv_layout(int64_t batch, int64_t heads, int64_t capacity, int64_t head_dim, bool ring, ScalarType dtype,
                   KvQuantization quantization) {
    if (batch <= 0 || heads <= 0 || capacity < 0 || head_dim <= 0)
        throw std::invalid_argument("invalid KV tensor dimensions");
    for (auto dimension : {batch, heads, capacity, head_dim})
        if (static_cast<std::uint64_t>(dimension) > std::numeric_limits<std::size_t>::max())
            throw std::overflow_error("KV tensor size overflow");
    if (ring && quantization.enabled())
        throw std::runtime_error("TurboQuant ring cache is unsupported");
    int64_t key_width = head_dim, value_width = head_dim;
    auto storage_dtype = dtype;
    if (quantization.enabled()) {
        if (!std::isfinite(quantization.bits) || quantization.bits < 2 || quantization.bits > 8 ||
            head_dim > std::numeric_limits<int>::max())
            throw std::invalid_argument("invalid TurboQuant KV layout");
        key_width = tyloi::state::kv_packed_width(int(head_dim), quantization.key_bits());
        value_width = tyloi::state::kv_packed_width(int(head_dim), quantization.value_bits());
        storage_dtype = tyloi::kInt32;
    }
    const auto item_size = tyloi::scalar_size(storage_dtype);
    if (item_size == 0)
        throw std::invalid_argument("invalid KV tensor dtype");
    const auto rows =
        checked_multiply(checked_multiply(static_cast<std::size_t>(batch), static_cast<std::size_t>(heads)),
                         static_cast<std::size_t>(capacity));
    const auto key_bytes = checked_multiply(checked_multiply(rows, static_cast<std::size_t>(key_width)), item_size);
    const auto value_bytes = checked_multiply(checked_multiply(rows, static_cast<std::size_t>(value_width)), item_size);
    if (key_bytes > std::numeric_limits<std::size_t>::max() - value_bytes)
        throw std::overflow_error("KV tensor size overflow");
    return {key_width, value_width, storage_dtype, key_bytes + value_bytes};
}

std::size_t kv_bytes(int64_t batch, int64_t heads, int64_t capacity, int64_t head_dim, bool ring, ScalarType dtype,
                     KvQuantization quantization) {
    if (capacity <= 0)
        throw std::invalid_argument("invalid KV tensor dimensions");
    return kv_layout(batch, heads, capacity, head_dim, ring, dtype, quantization).bytes;
}

} // namespace tyloi::state
