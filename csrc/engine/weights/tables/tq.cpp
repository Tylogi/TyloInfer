#include "engine/weights/source/meta.h"
#include "engine/weights/tables/tq.h"

#include <climits>
#include <cstring>
#include <limits>
#include <stdexcept>
#include <unordered_set>
#include <utility>

namespace tyloi::weights {
namespace {

std::vector<std::string> row_parts(const Source& source, std::string_view name) {
    const auto tensor_name = std::string(name);
    for (const auto* key : {"tq_row_shards", "tq.segments"}) {
        const auto entry = source.metadata().find(key);
        if (entry == source.metadata().end())
            continue;
        const auto tables = Metadata::parse(entry->second);
        if (!tables.is_object()) {
            throw std::invalid_argument("invalid TQ row-shard manifest");
        }
        if (!tables.contains(tensor_name))
            continue;
        if (std::string_view(key) == "tq_row_shards" && source.find_tensor(name)) {
            throw std::invalid_argument("ambiguous TQ row table: " + tensor_name);
        }
        const auto names = tables.at(tensor_name).get<std::vector<std::string>>();
        if (names.empty()) {
            throw std::invalid_argument("empty TQ row table: " + tensor_name);
        }
        return names;
    }
    return {tensor_name};
}

std::uint64_t expected_rows(const std::vector<std::int64_t>& shape, std::string_view name) {
    std::uint64_t rows = 1;
    for (std::size_t index = 0; index + 1 < shape.size(); ++index) {
        const auto dimension = static_cast<std::uint64_t>(shape[index]);
        if (rows > UINT64_MAX / dimension) {
            throw std::overflow_error("TQ logical row count exceeds bounds: " + std::string(name));
        }
        rows *= dimension;
    }
    return rows;
}

} // namespace

std::vector<std::int64_t> tq_shape(const Source& source, std::string_view name) {
    const auto* record = source.find_tensor(name);
    const auto tensor_name = std::string(name);
    if (record && record->dtype != "TQ") {
        throw std::invalid_argument("expected TQ tensor: " + std::string(name));
    }
    std::vector<std::int64_t> shape;
    bool found = false;
    for (const auto* key : {"tq_shapes", "tensor_shapes"}) {
        const auto metadata = source.metadata().find(key);
        if (metadata == source.metadata().end())
            continue;
        const auto shapes = Metadata::parse(metadata->second);
        if (!shapes.is_object()) {
            throw std::invalid_argument("invalid TQ shape metadata");
        }
        if (shapes.contains(tensor_name)) {
            shape = shapes.at(tensor_name).get<std::vector<std::int64_t>>();
            found = true;
            break;
        }
    }
    if (!found && record && record->shape)
        shape = *record->shape;
    if (shape.empty() && record) {
        return encoding::tq_tensor_shape(record->nbytes, source.tensor_reader(name));
    }
    if (shape.size() != 2 && shape.size() != 3) {
        throw std::invalid_argument("TQ logical tensor shape must have rank 2 or 3: " + std::string(name));
    }
    std::uint64_t count = 1;
    for (const auto dimension : shape) {
        if (dimension < 1 || count > UINT64_MAX / std::uint64_t(dimension)) {
            throw std::invalid_argument("invalid TQ logical tensor shape: " + std::string(name));
        }
        count *= std::uint64_t(dimension);
    }
    return shape;
}

std::shared_ptr<encoding::TqTable> tq_table(const Source& source, std::string_view name) {
    const auto shape = tq_shape(source, name);
    const auto columns = shape.back();
    const auto names = row_parts(source, name);
    std::unordered_set<std::string> unique;
    std::vector<std::shared_ptr<encoding::TqRows>> segments;
    std::vector<encoding::TqOrigin> readers;
    std::vector<std::size_t> origins;
    std::uint64_t storage_bytes = 0;
    bool parallel_reads = true;
    for (const auto& part : names) {
        const auto* record = source.find_tensor(part);
        if (!unique.insert(part).second || !record || record->dtype != "TQ") {
            throw std::invalid_argument("invalid TQ row segment: " + part);
        }
        auto reader = shape.size() == 2 ? source.mapped_tensor_reader(part) : Source::TensorReader{};
        parallel_reads = parallel_reads && (bool(reader) || source.supports_parallel_tensor_reads());
        auto batch = reader ? source.mapped_tensor_batch_reader(part) : source.tensor_batch_reader(part);
        if (!reader)
            reader = source.tensor_reader(part);
        auto physical = encoding::tq_row_segments(record->nbytes, reader, columns);
        const auto origin = readers.size();
        readers.push_back({std::move(reader), std::move(batch)});
        if (storage_bytes > UINT64_MAX - record->nbytes) {
            throw std::overflow_error("TQ row table size exceeds bounds");
        }
        storage_bytes += record->nbytes;
        for (auto& rows : physical) {
            segments.push_back(std::move(rows));
            origins.push_back(origin);
        }
    }
    auto table =
        std::make_shared<encoding::TqTable>(std::move(segments), columns, expected_rows(shape, name), storage_bytes,
                                            std::move(readers), std::move(origins), parallel_reads);
    if (table->paired_rows() && shape.size() != 2)
        throw std::invalid_argument("paired TQ rows require a logical matrix: " + std::string(name));
    return table;
}

bool is_tq_table(const Source& source, std::string_view name) {
    const auto* record = source.find_tensor(name);
    const auto tensor_name = std::string(name);
    for (const auto* key : {"tq_row_shards", "tq.segments"}) {
        const auto entry = source.metadata().find(key);
        if (entry == source.metadata().end())
            continue;
        const auto tables = Metadata::parse(entry->second);
        if (!tables.is_object()) {
            throw std::invalid_argument("invalid TQ row-shard manifest");
        }
        if (tables.contains(tensor_name)) {
            if (std::string_view(key) == "tq_row_shards" && record) {
                throw std::invalid_argument("ambiguous TQ row table: " + std::string(name));
            }
            return true;
        }
    }
    return record && record->dtype == "TQ";
}

std::array<std::int64_t, 2> tq_projection_shape(const Source& source, std::string_view name) {
    const auto shape = tq_shape(source, name);
    if (shape.size() != 2) {
        throw std::invalid_argument("ordinary TQ projection must be a matrix: " + std::string(name));
    }
    const auto* record = source.find_tensor(name);
    if (!record) {
        if (!is_tq_table(source, name))
            throw std::invalid_argument("missing TQ projection: " + std::string(name));
        (void)tq_table(source, name);
        return {shape[0], shape[1]};
    }
    (void)encoding::tq_tensor_shape(record->nbytes, source.tensor_reader(name), shape);
    return {shape[0], shape[1]};
}

namespace {
std::pair<std::size_t, std::size_t> image_offsets(const encoding::TqLayout& layout) {
    const auto limit = std::numeric_limits<std::size_t>::max();
    if (layout.packed > limit - 3)
        throw std::overflow_error("TQ image offset overflow");
    const auto words = (layout.packed + 3) & ~std::size_t(3);
    if (layout.packed_bytes > limit - words || words + layout.packed_bytes > limit - 32)
        throw std::overflow_error("TQ image size overflow");
    return {words, words + layout.packed_bytes};
}
} // namespace

std::size_t tq_image_bytes(const encoding::TqLayout& layout) { return image_offsets(layout).second + 32; }

void write_tq_image(std::span<std::uint8_t> image, std::span<const std::uint8_t> blob,
                    const encoding::TqLayout& layout) {
    const auto [words_offset, relative_offset] = image_offsets(layout);
    if (layout.packed > blob.size() || layout.packed_bytes > blob.size() - layout.packed)
        throw std::invalid_argument("TQ image source is too short");
    if (image.size() < relative_offset + 32)
        throw std::invalid_argument("TQ image destination is too short");
    std::memcpy(image.data(), blob.data(), layout.packed);
    std::memset(image.data() + layout.packed, 0, words_offset - layout.packed);
    std::memcpy(image.data() + words_offset, blob.data() + layout.packed, layout.packed_bytes);
    std::memcpy(image.data() + relative_offset, encoding::kTqRelative, sizeof(encoding::kTqRelative));
}

std::vector<std::uint8_t> tq_image(const std::vector<std::uint8_t>& blob, const encoding::TqLayout& layout) {
    std::vector<std::uint8_t> image(tq_image_bytes(layout));
    write_tq_image(image, blob, layout);
    return image;
}

tyloi::encoding::Tq tq_image_layout(const encoding::TqLayout& layout) {
    const auto [words_offset, relative_offset] = image_offsets(layout);
    int gslog = 0;
    for (auto gs = layout.gs; gs > 1; gs >>= 1)
        ++gslog;
    return {words_offset,         layout.packed_bytes, layout.scales, layout.scale_bytes, relative_offset,
            relative_offset + 32, layout.width,        gslog,         layout.columns};
}

} // namespace tyloi::weights
