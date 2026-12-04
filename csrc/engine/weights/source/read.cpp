#include "read.h"
#include "engine/weights/encoding/fp8/channel.h"

#include <cstring>

bool is_quant_dtype(const std::string& dtype) {
    return dtype == "TQ" || dtype == tyloi::channel_fp8::dtype ||
        dtype == "FP8-E4M3-BLOCK128" || dtype == "MXFP4" || dtype == "MXFP8" ||
        dtype == "MLX-AFFINE" || dtype.compare(0, 5, "GGUF_") == 0;
}

namespace tyloi {

const tyloi::TensorMetadata& require_tensor(
        const tyloi::source::Source& source,
        std::string_view name) {
    const auto* tensor = source.find_tensor(name);
    if (tensor == nullptr) {
        throw std::runtime_error("missing tensor: " + std::string(name));
    }
    return *tensor;
}

bool has_tensor(
        const tyloi::source::Source& source,
        std::string_view name) noexcept {
    return source.find_tensor(name) != nullptr;
}

bool has_tensor_prefix(
        const tyloi::source::Source& source,
        std::string_view prefix) {
    for (const auto& tensor : source.tensors()) {
        if (tensor.name == prefix ||
            (tensor.name.size() > prefix.size() &&
             tensor.name.compare(0, prefix.size(), prefix) == 0 &&
             tensor.name[prefix.size()] == '.')) {
            return true;
        }
    }
    return false;
}

std::vector<std::uint8_t> read_tensor(
        const tyloi::source::Source& source,
        std::string_view name) {
    const auto& tensor = require_tensor(source, name);
    if (tensor.nbytes > std::numeric_limits<std::size_t>::max()) {
        throw std::overflow_error("model tensor is too large to read");
    }
    std::vector<std::uint8_t> result(
        static_cast<std::size_t>(tensor.nbytes));
    source.read_range_into(
        name, 0, reinterpret_cast<std::byte*>(result.data()), result.size());
    return result;
}

dense::Layout read_dense_layout(const source::Source& source, const TensorMetadata& record,
        std::size_t item_size, std::optional<std::size_t> expected_rank) {
    if (record.nbytes > std::numeric_limits<std::size_t>::max())
        throw std::overflow_error("dense tensor payload is too large: " + record.name);
    const auto bytes = static_cast<std::size_t>(record.nbytes);
    constexpr auto rank_bytes = sizeof(std::uint32_t);
    if (bytes < rank_bytes) throw std::runtime_error("truncated dense tensor header: " + record.name);

    const auto known_rank = record.shape ? std::optional{record.shape->size()} : expected_rank;
    std::uint32_t rank = 0;
    if (!known_rank)
        source.read_range_into(record.name, 0, reinterpret_cast<std::byte*>(&rank), rank_bytes);
    const auto header_rank = known_rank.value_or(rank);
    if (header_rank > (bytes - rank_bytes) / sizeof(std::int64_t))
        throw std::runtime_error("truncated dense tensor shape: " + record.name);
    std::vector<std::uint8_t> header(rank_bytes + header_rank * sizeof(std::int64_t));
    if (known_rank) {
        source.read_range_into(record.name, 0, reinterpret_cast<std::byte*>(header.data()), header.size());
    } else {
        std::memcpy(header.data(), &rank, rank_bytes);
        if (rank)
            source.read_range_into(record.name, rank_bytes,
                reinterpret_cast<std::byte*>(header.data() + rank_bytes), header.size() - rank_bytes);
    }
    try {
        auto layout = dense::parse(header, item_size, record.shape, bytes);
        if (expected_rank && layout.shape.size() != *expected_rank)
            throw std::runtime_error("unexpected dense tensor rank");
        return layout;
    } catch (const std::runtime_error& error) {
        throw std::runtime_error(std::string(error.what()) + ": " + record.name);
    }
}

std::vector<std::uint8_t> read_asset(
        const tyloi::source::Source& source,
        std::string_view name) {
    const auto bytes = source.read_asset(name);
    std::vector<std::uint8_t> result(bytes.size());
    if (!bytes.empty()) {
        std::memcpy(result.data(), bytes.data(), bytes.size());
    }
    return result;
}

std::string read_asset_text(
        const tyloi::source::Source& source,
        std::string_view name) {
    const auto bytes = source.read_asset(name);
    return {
        reinterpret_cast<const char*>(bytes.data()), bytes.size()};
}

} // namespace tyloi
