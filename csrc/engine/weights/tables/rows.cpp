#include "engine/memory/host.h"
#include "engine/memory/parallel.h"
#include "engine/tensor/encoding/ggml/decode.h"
#include "engine/tensor/encoding/ggml/quant.h"
#include "engine/tensor/encoding/readers/nint_rows.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/weights/memory.h"
#include "engine/weights/source/source.h"
#include "engine/weights/tables/rows.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <iterator>
#include <limits>
#include <list>
#include <mutex>
#include <stdexcept>
#include <string>
#include <unordered_map>
#include <utility>
#include <vector>

namespace tyloi::weights {

void append_nint_rows(const NintRows& table, const std::int64_t* rows, std::size_t count, NintRowBatch& batch,
                      int threads) {
    if (!count)
        return;
    if (!rows)
        throw std::invalid_argument("null NINT row IDs");
    if ((batch.width() && batch.width() != table.width()) || batch.rows() > std::numeric_limits<int>::max() / 6 ||
        count > std::numeric_limits<int>::max() / 6 - batch.rows() ||
        (batch.rows() + count) > std::numeric_limits<std::uint32_t>::max() / table.width())
        throw std::runtime_error("NINT selected row batch exceeds bounds");
    for (std::size_t i = 0; i < count; ++i)
        if (rows[i] < 0 || rows[i] >= table.rows())
            throw std::out_of_range("mapped NINT row ID");
    const auto workers = table.parallel_reads() ? std::min<std::size_t>(count, std::max(threads, 1)) : 1;
    NintRowBatch selected;
    if (workers == 1) {
        selected = table.read_rows(rows, count);
    } else {
        std::vector<NintRowBatch> pieces(workers);
        host_parallel_for(0, workers, 1, static_cast<int>(workers), [&](std::int64_t first, std::int64_t last) {
            for (auto part = first; part < last; ++part) {
                const auto begin = count * static_cast<std::size_t>(part) / workers;
                const auto end = count * static_cast<std::size_t>(part + 1) / workers;
                pieces[part] = table.read_rows(rows + begin, end - begin);
            }
        });
        selected = std::move(pieces.front());
        for (std::size_t i = 1; i < workers; ++i)
            selected.append_batch(pieces[i]);
    }
    if (batch.rows())
        batch.append_batch(selected);
    else
        batch = std::move(selected);
}

namespace {
constexpr std::size_t kCacheBytes = 8u << 20;

struct Image {
    std::vector<std::byte> bytes;
    Image(const std::byte* source, std::size_t size) : bytes(source, source + size) {
        charge_tensor_host_bytes(bytes.capacity());
    }
    ~Image() {
        const auto size = bytes.capacity();
        {
            std::vector<std::byte> released;
            bytes.swap(released);
        }
        tensor_host_bytes.fetch_sub(size);
    }
};
} // namespace

struct RowCache::Impl {
    using Entry = std::pair<std::uint64_t, std::shared_ptr<const Image>>;
    std::mutex mutex;
    std::list<Entry> lru;
    std::unordered_map<std::uint64_t, std::list<Entry>::iterator> entries;
    std::size_t used = 0;
    const std::size_t maximum_bytes, maximum_rows;

    explicit Impl(std::optional<std::size_t> rows)
        : maximum_bytes(rows ? std::numeric_limits<std::size_t>::max() : kCacheBytes),
          maximum_rows(rows.value_or(std::numeric_limits<std::size_t>::max())) {}

    std::size_t evict() {
        auto it = std::prev(lru.end());
        const auto bytes = it->second->bytes.capacity();
        const std::weak_ptr<const Image> owner = it->second;
        entries.erase(it->first);
        used -= bytes + 128;
        lru.erase(it);
        return owner.expired() ? bytes : 0;
    }

    std::shared_ptr<const Image> find(std::uint64_t key) {
        const auto found = entries.find(key);
        if (found == entries.end())
            return {};
        lru.splice(lru.begin(), lru, found->second);
        return found->second->second;
    }
};

RowCache::RowCache(std::optional<std::size_t> maximum_rows) : impl_(std::make_unique<Impl>(maximum_rows)) {}
RowCache::~RowCache() = default;

std::size_t RowCache::copy(std::uint64_t key, std::byte* out, std::size_t capacity) {
    std::shared_ptr<const Image> image;
    {
        std::lock_guard lock(impl_->mutex);
        image = impl_->find(key);
    }
    if (!image)
        return 0;
    const auto size = image->bytes.size();
    if (capacity < size || (size && !out))
        throw std::invalid_argument("row cache output is too small");
    std::memcpy(out, image->bytes.data(), size);
    return size;
}

void RowCache::insert(std::uint64_t key, const std::byte* source, std::size_t bytes) {
    if (!bytes || !impl_->maximum_rows || bytes > impl_->maximum_bytes - 128)
        return;
    {
        std::lock_guard lock(impl_->mutex);
        if (impl_->find(key))
            return;
    }
    auto data = std::make_shared<Image>(source, bytes);
    std::lock_guard lock(impl_->mutex);
    if (impl_->find(key))
        return;
    const auto backing = data->bytes.capacity();
    if (backing > impl_->maximum_bytes - 128)
        return;
    const auto cost = backing + 128;
    while (impl_->used > impl_->maximum_bytes - cost || impl_->lru.size() >= impl_->maximum_rows)
        impl_->evict();
    impl_->lru.emplace_front(key, std::move(data));
    try {
        impl_->entries.emplace(key, impl_->lru.begin());
    } catch (...) {
        impl_->lru.pop_front();
        throw;
    }
    impl_->used += cost;
}

std::size_t RowCache::reclaim(std::size_t bytes) {
    std::lock_guard lock(impl_->mutex);
    std::size_t released = 0;
    while (released < bytes && !impl_->lru.empty())
        released += impl_->evict();
    return released;
}

std::shared_ptr<RowCache> make_row_cache(std::optional<std::size_t> maximum_rows) {
    auto cache = std::shared_ptr<RowCache>(new RowCache(maximum_rows));
    register_host_cache(cache);
    return cache;
}

namespace {} // namespace

struct GgufRows::Cache {
    std::mutex read_mutex;
    std::shared_ptr<RowCache> rows;
    source::Source::TensorReader read;
    source::Source::TensorBatchReader batch;
    std::shared_ptr<const RowResidualFile> correction;
    bool parallel_mapped = false;
};

GgufRows::GgufRows(const source::Source& source, const std::string& name, bool prefer_mapping)
    : cache_(std::make_unique<Cache>()) {
    const auto* record = source.find_tensor(name);
    if (!record)
        throw std::invalid_argument("missing row table: " + name);
    auto shape = record->shape;
    std::uint64_t payload_offset = 0;
    const bool floating = record->dtype == "F16" || record->dtype == "BF16" || record->dtype == "F32";
    if (!shape && floating) {
        std::array<std::byte, 20> header{};
        if (record->nbytes < header.size())
            throw std::invalid_argument("truncated floating row table: " + name);
        source.read_range_into(name, 0, header.data(), header.size());
        const auto integer = [&](std::size_t start, std::size_t bytes) {
            std::uint64_t value = 0;
            for (std::size_t i = 0; i < bytes; ++i)
                value |= std::uint64_t(std::to_integer<unsigned char>(header[start + i])) << (8 * i);
            return value;
        };
        if (integer(0, 4) != 2 || integer(4, 8) > INT64_MAX || integer(12, 8) > INT64_MAX)
            throw std::invalid_argument("floating row table requires a matrix: " + name);
        shape = std::vector<std::int64_t>{std::int64_t(integer(4, 8)), std::int64_t(integer(12, 8))};
        payload_offset = header.size();
    }
    if (!shape || shape->size() != 2)
        throw std::invalid_argument("row table requires a matrix: " + name);
    type_ = record->dtype == "F16"    ? GGML_TYPE_F16
            : record->dtype == "BF16" ? GGML_TYPE_BF16
            : record->dtype == "F32"  ? GGML_TYPE_F32
                                      : gguf::quant_type(record->dtype);
    rows_ = shape->at(0);
    width_ = shape->at(1);
    if (const auto transform = source::hadamard(source, name)) {
        if ((!transform->signs.empty() && std::uint64_t(width_) != transform->signs.size()) ||
            transform->block_size < 1 || width_ <= 0 || width_ % transform->block_size ||
            std::any_of(
                transform->signs.begin(), transform->signs.end(), [](int sign) { return sign != 1 && sign != -1; }))
            throw std::invalid_argument("GGUF Hadamard basis is incompatible with the row table");
        if (transform->block_size != 1 ||
            std::any_of(transform->signs.begin(), transform->signs.end(), [](int sign) { return sign != 1; }))
            throw std::invalid_argument("GGUF streaming row tables do not yet support an inverse Hadamard transform");
    }
    row_bytes_ = gguf::row_bytes(type_, width_);
    if (rows_ <= 0 || row_bytes_ > SIZE_MAX || std::uint64_t(rows_) > UINT64_MAX / row_bytes_ ||
        record->nbytes - payload_offset != std::uint64_t(rows_) * row_bytes_)
        throw std::invalid_argument("invalid GGUF row table payload: " + name);

    auto batch = source.tensor_batch_reader(name);
    auto reader = (!batch || prefer_mapping) ? source.mapped_tensor_reader(name) : source::Source::TensorReader{};
    const bool mapped = bool(reader);
    if (!batch && !reader)
        reader = source.tensor_reader(name);
    if (!batch && !reader)
        throw std::invalid_argument("GGUF row table has no retained reader: " + name);
    if (mapped) {
        batch = source.mapped_tensor_batch_reader(name);
    }
    if (reader)
        cache_->read = [reader = std::move(reader), payload_offset](std::uint64_t offset, std::byte* out,
                                                                    std::size_t bytes) {
            reader(payload_offset + offset, out, bytes);
        };
    if (batch)
        cache_->batch = [batch = std::move(batch), payload_offset](const std::vector<ReadSpan>& spans) {
            auto adjusted = spans;
            for (auto& span : adjusted)
                span.offset += payload_offset;
            batch(adjusted);
        };
    cache_->correction = source.row_residual(name);
    if (cache_->correction && !cache_->correction->payload_bytes())
        cache_->correction.reset();
    if (cache_->correction && (cache_->correction->row_count() != std::uint64_t(rows_) ||
                               cache_->correction->columns() != std::uint64_t(width_) || width_ > INT64_MAX - 127))
        throw std::invalid_argument("invalid GGUF row correction shape: " + name);
    staged_type_ = cache_->correction ? GGML_TYPE_F16 : type_;
    staged_row_bytes_ = cache_->correction ? gguf::row_bytes(GGML_TYPE_F16, width_) : row_bytes_;
    if (staged_row_bytes_ > SIZE_MAX)
        throw std::invalid_argument("GGUF staged row is too large");
    parallel_ = source.supports_parallel_tensor_reads() || (mapped && !cache_->correction);
    cache_->parallel_mapped = prefer_mapping && mapped && !cache_->correction;
    cache_->rows = make_row_cache();
}

GgufRows::~GgufRows() = default;

void GgufRows::decode_row(std::int64_t id, float* output) const {
    if (id < 0 || id >= rows_ || !output)
        throw std::out_of_range("GGUF table row id");
    std::vector<std::byte> base(static_cast<std::size_t>(row_bytes_));
    read_rows({{std::uint64_t(id) * row_bytes_, base.data(), base.size()}});
    gguf::decode_row(type_, base.data(), output, width_);
    if (cache_->correction) {
        const auto& row = cache_->correction->rows().at(static_cast<std::size_t>(id));
        if (row.type) {
            auto packed = cache_->correction->read_row(id);
            std::vector<float> values(static_cast<std::size_t>((width_ + 127) / 128 * 128));
            gguf::decode_row(ggml_type(row.type), packed.data(), values.data(), std::int64_t(values.size()));
            for (std::int64_t col = 0; col < width_; ++col)
                output[col] += values[col];
        }
    }
}

void GgufRows::read_staged_rows(const std::vector<ReadSpan>& rows) const {
    if (!cache_->correction) {
        read_rows(rows);
        return;
    }
    std::vector<float> values(static_cast<std::size_t>(width_));
    for (const auto& row : rows) {
        if (row.offset % row_bytes_ || row.offset / row_bytes_ >= std::uint64_t(rows_) ||
            row.size != staged_row_bytes_ || !row.destination)
            throw std::invalid_argument("invalid corrected GGUF row request");
        decode_row(std::int64_t(row.offset / row_bytes_), values.data());
        for (std::int64_t col = 0; col < width_; ++col) {
            const auto value = ggml_fp32_to_fp16(values[col]);
            std::memcpy(row.destination + col * sizeof(value), &value, sizeof(value));
        }
    }
}

void GgufRows::read_rows(const std::vector<ReadSpan>& requests) const {
    std::unique_lock lock(cache_->read_mutex, std::defer_lock);
    if (!cache_->parallel_mapped)
        lock.lock();
    std::vector<ReadSpan> missing;
    std::unordered_map<std::uint64_t, std::byte*> unique;
    std::vector<std::pair<std::byte*, const std::byte*>> repeated;
    for (const auto& row : requests) {
        if (row.size != row_bytes_ || row.offset % row_bytes_ || row.offset / row_bytes_ >= std::uint64_t(rows_) ||
            !row.destination)
            throw std::out_of_range("invalid GGUF table row range");
        if (!cache_->rows->copy(row.offset, row.destination, row.size)) {
            if (auto [first, inserted] = unique.emplace(row.offset, row.destination); inserted)
                missing.push_back(row);
            else
                repeated.emplace_back(row.destination, first->second);
        }
    }
    std::sort(missing.begin(), missing.end(), [](const auto& a, const auto& b) { return a.offset < b.offset; });
    const MappedPrefetchScope copied(missing.size() > 128, true);
    std::vector<ReadSpan> batch;
    std::size_t batch_bytes = 0;
    const auto flush = [&] {
        if (batch.empty())
            return;
        if (cache_->parallel_mapped && batch.size() > 1 && batch.size() <= 128) {
            // Sparse decode rows fault independently. Keep their I/O workers
            // separate from CPU expert computation and bound the fan-out.
            static HostParallelPool reads;
            reads.run(0, std::int64_t(batch.size()), 1, 8, [&](std::int64_t begin, std::int64_t end) {
                const MappedPrefetchScope copied(false, true);
                for (auto i = begin; i < end; ++i) {
                    const auto& span = batch[std::size_t(i)];
                    cache_->read(span.offset, span.destination, span.size);
                }
            });
        } else if (cache_->batch)
            cache_->batch(batch);
        else
            for (const auto& span : batch)
                cache_->read(span.offset, span.destination, span.size);
        batch.clear();
        batch_bytes = 0;
    };
    for (const auto& row : missing) {
        std::size_t pos = 0;
        while (pos < row.size) {
            const auto size = std::min(row.size - pos, kCacheBytes - batch_bytes);
            batch.push_back({row.offset + pos, row.destination + pos, size});
            pos += size;
            batch_bytes += size;
            if (batch.size() == 256 || batch_bytes == kCacheBytes)
                flush();
        }
    }
    flush();
    for (const auto& [destination, source] : repeated)
        std::memcpy(destination, source, row_bytes_);
    for (const auto& row : requests) {
        cache_->rows->insert(row.offset, row.destination, row.size);
    }
}

Rows::Rows(std::shared_ptr<TqTable> table) : tq_(std::move(table)) {
    if (tq_ && tq_->rows() > std::uint64_t(std::numeric_limits<std::int64_t>::max()))
        throw std::overflow_error("row table size overflow");
}
Rows::Rows(std::shared_ptr<NintRows> table) : nint_(std::move(table)) {}
Rows::Rows(std::shared_ptr<GgufRows> table) : gguf_(std::move(table)) {}
Rows::Rows(std::int64_t rows, std::int64_t width, ScalarType dtype, Read read, bool parallel)
    : shape_{rows, width}, dtype_(dtype), read_(std::move(read)),
      read_mutex_(parallel ? nullptr : std::make_shared<std::mutex>()), parallel_(parallel) {
    if (rows <= 0 || width <= 0 || !read_ || (dtype != kFloat16 && dtype != kBFloat16 && dtype != kFloat32))
        throw std::invalid_argument("invalid dense row table");
    (void)nbytes();
}
void Rows::read_rows(const std::vector<Row>& rows) const {
    if (!read_)
        throw std::invalid_argument("row table has no dense reader");
    const auto bytes = static_cast<std::size_t>(shape_[1]) * scalar_size(dtype_);
    std::vector<ReadSpan> ranges;
    ranges.reserve(rows.size());
    for (const auto& [row, output] : rows) {
        if (row < 0 || row >= shape_[0] || !output)
            throw std::out_of_range("invalid dense table row read");
        ranges.push_back({static_cast<std::uint64_t>(row) * bytes, output, bytes});
    }
    if (!ranges.empty()) {
        std::unique_lock<std::mutex> serial;
        if (read_mutex_)
            serial = std::unique_lock<std::mutex>(*read_mutex_);
        read_(ranges);
    }
}
bool Rows::defined() const noexcept { return bool(tq_) || bool(nint_) || bool(gguf_) || bool(read_); }
std::int64_t Rows::size(std::int64_t dimension) const {
    if (dimension < 0)
        dimension += 2;
    if (dimension < 0 || dimension >= 2 || !defined())
        throw std::out_of_range("invalid row table dimension");
    if (tq_)
        return dimension == 0 ? static_cast<std::int64_t>(tq_->rows()) : tq_->width();
    if (gguf_)
        return dimension == 0 ? gguf_->rows() : gguf_->width();
    if (read_)
        return shape_[dimension];
    throw std::logic_error("NINT rows require compatibility support");
}
std::int64_t Rows::numel() const {
    const auto rows = size(0), width = size(1);
    if (width && rows > std::numeric_limits<std::int64_t>::max() / width)
        throw std::overflow_error("row table size overflow");
    return rows * width;
}
std::size_t Rows::nbytes() const {
    const auto count = static_cast<std::size_t>(numel());
    const auto bytes = scalar_size(dtype_);
    if (count > std::numeric_limits<std::size_t>::max() / bytes)
        throw std::overflow_error("row table size overflow");
    return count * bytes;
}
std::size_t Rows::backing_nbytes() const { return 0; }
std::shared_ptr<TensorImpl> Rows::relocated(Device device) const {
    if (!device.is_cpu())
        throw std::invalid_argument("streamed rows cannot be relocated");
    return std::make_shared<Rows>(*this);
}
} // namespace tyloi::weights

std::shared_ptr<tyloi::weights::Rows> tyloi::weights::load_gguf_rows(const source::Source& source,
                                                                     const std::string& name, bool prefer_mapping) {
    auto table = std::make_shared<GgufRows>(source, name, prefer_mapping);
    observe_streamed_ple(table, static_cast<std::size_t>(require_tensor(source, name).nbytes));
    return std::make_shared<Rows>(std::move(table));
}

tyloi::weights::RetainedRowReader tyloi::weights::retain_row_reader(const source::Source& source,
                                                                    const std::string& name, bool prefer_mapping) {
    auto batch = source.tensor_batch_reader(name);
    bool parallel = source.supports_parallel_tensor_reads();
    if (prefer_mapping || !parallel || !batch) {
        if (auto mapped = source.mapped_tensor_batch_reader(name)) {
            batch = std::move(mapped);
            parallel = true;
        } else if (auto mapped = source.mapped_tensor_reader(name)) {
            batch = [mapped = std::move(mapped)](const std::vector<ReadSpan>& ranges) {
                for (const auto& range : ranges)
                    mapped(range.offset, range.destination, range.size);
            };
            parallel = true;
        }
    }
    if (!batch) {
        auto read = source.tensor_reader(name);
        if (!read)
            throw std::invalid_argument("row table has no retained reader: " + name);
        batch = [read = std::move(read)](const std::vector<ReadSpan>& ranges) {
            for (const auto& range : ranges)
                read(range.offset, range.destination, range.size);
        };
    }
    return {std::move(batch), parallel};
}

std::shared_ptr<tyloi::weights::Rows> tyloi::weights::load_dense_rows(const source::Source& source,
                                                                      const std::string& name) {
    const auto& record = tyloi::require_tensor(source, name);
    ScalarType dtype;
    if (record.dtype == "BF16")
        dtype = kBFloat16;
    else if (record.dtype == "F16")
        dtype = kFloat16;
    else if (record.dtype == "F32")
        dtype = kFloat32;
    else
        throw std::invalid_argument("dense row table requires floating storage: " + name);
    const auto layout = read_dense_layout(source, record, scalar_size(dtype), 2);
    auto [batch, parallel] = retain_row_reader(source, name);
    auto table = std::make_shared<Rows>(
        layout.shape[0], layout.shape[1], dtype,
        [batch = std::move(batch), offset = layout.offset](const std::vector<ReadSpan>& ranges) {
            auto source_ranges = ranges;
            for (auto& range : source_ranges)
                range.offset += offset;
            batch(source_ranges);
        },
        parallel);
    observe_streamed_ple(table, table->nbytes());
    return table;
}

namespace tyloi::weights {

Tensor read_rows(const source::Source& source, std::string_view name, std::int64_t first, std::int64_t count) {
    const auto* record = source.find_tensor(name);
    if (!record || !record->shape || record->shape->size() != 2)
        throw std::runtime_error("reference requires a matrix: " + std::string(name));
    const auto& shape = *record->shape;
    if (first < 0 || count < 1 || shape[0] < count || first > shape[0] - count || shape[1] < 1)
        throw std::runtime_error("reference matrix row range is invalid");
    ScalarType dtype;
    if (record->dtype == "F16")
        dtype = kFloat16;
    else if (record->dtype == "BF16")
        dtype = kBFloat16;
    else if (record->dtype == "F32")
        dtype = kFloat32;
    else
        throw std::runtime_error("reference embedding/output matrix requires a floating source: " + std::string(name));
    constexpr auto header = sizeof(std::uint32_t) + 2 * sizeof(std::int64_t);
    const auto element = scalar_size(dtype);
    if (std::uint64_t(shape[1]) > (std::numeric_limits<std::uint64_t>::max() - header) / element)
        throw std::overflow_error("reference matrix row byte count overflows");
    const auto row_bytes = std::uint64_t(shape[1]) * element;
    if (std::uint64_t(first) > (std::numeric_limits<std::uint64_t>::max() - header) / row_bytes ||
        std::uint64_t(count) > std::numeric_limits<std::size_t>::max() / row_bytes)
        throw std::overflow_error("reference matrix range overflows");
    const auto offset = header + std::uint64_t(first) * row_bytes;
    const auto bytes = std::size_t(count) * row_bytes;
    if (offset > record->nbytes || bytes > record->nbytes - offset)
        throw std::runtime_error("reference matrix row range is truncated");
    auto payload = std::make_shared<std::vector<std::byte>>(bytes);
    source.read_range_into(name, offset, payload->data(), bytes);
    auto storage = std::make_shared<TensorStorage>();
    storage->owner = payload;
    storage->bytes = bytes;
    storage->base = payload->data();
    return Tensor(
        DenseTensor(storage, make_contiguous_view(storage->base, std::array{count, shape[1]}, dtype, Device{})));
}

} // namespace tyloi::weights
