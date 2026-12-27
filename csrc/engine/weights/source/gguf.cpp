#include "engine/weights/source/gguf.h"

#include "engine/tensor/encoding/ggml/include/gguf.h"
#include "engine/io/file_range_reader.h"
#include "engine/io/path.h"
#include <nlohmann/json.hpp>

#include <algorithm>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <fstream>
#include <iomanip>
#include <limits>
#include <regex>
#include <string>
#include <stdexcept>
#include <sstream>
#include <unordered_map>
#include <utility>

namespace tyloi {
namespace {

std::vector<std::filesystem::path> raw_part_paths(const std::filesystem::path& path) {
    const auto filename = path.filename().u8string();
    if (filename.find(u8".gguf.part-") == decltype(filename)::npos)
        return {};
    static const std::regex pattern(R"((.+\.gguf)\.part-([0-9]{1,5})-of-([0-9]{1,5}))");
    const std::string name(filename.begin(), filename.end());
    std::smatch match;
    if (!std::regex_match(name, match, pattern))
        throw std::runtime_error("invalid GGUF raw part filename");
    const auto index = std::stoi(match[2]), count = std::stoi(match[3]);
    if (index < 1 || index > count)
        throw std::runtime_error("invalid GGUF raw part number");
    const auto stem = match[1].str() + ".part-", suffix = "-of-" + match[3].str();
    const auto part_path = [&](int i, int width) {
        std::ostringstream name;
        name << stem << std::setfill('0') << std::setw(width) << i << suffix;
        return path.parent_path() / path_from_utf8(name.str());
    };
    auto width = static_cast<int>(match[2].length());
    std::error_code error;
    if (width > 1 && match[2].str().front() != '0' && !std::filesystem::is_regular_file(part_path(1, width), error) &&
        std::filesystem::is_regular_file(part_path(1, 1), error))
        width = 1;
    std::vector<std::filesystem::path> parts;
    parts.reserve(count);
    for (int i = 1; i <= count; ++i)
        parts.push_back(std::filesystem::absolute(part_path(i, width)));
    return parts;
}

} // namespace

bool is_gguf_file(const std::filesystem::path& requested) {
    try {
        const auto path = native_path(requested);
        const auto parts = raw_part_paths(path);
        if (!parts.empty() && !std::filesystem::is_regular_file(path))
            return false;
        char magic[4]{};
        std::size_t bytes = 0;
        const auto read = [&](const std::filesystem::path& part) {
            std::ifstream file(part, std::ios::binary);
            if (!file)
                return false;
            file.read(magic + bytes, sizeof(magic) - bytes);
            bytes += static_cast<std::size_t>(file.gcount());
            return bytes == sizeof(magic);
        };
        if (parts.empty())
            return read(path) && std::memcmp(magic, "GGUF", sizeof(magic)) == 0;
        for (const auto& part : parts) {
            if (!std::filesystem::is_regular_file(part))
                return false;
            const auto previous = bytes;
            if (read(part))
                return std::memcmp(magic, "GGUF", sizeof(magic)) == 0;
            if (bytes == previous)
                return false;
        }
        return false;
    } catch (const std::exception&) {
        return false;
    }
}

namespace gguf {

using json = nlohmann::json;
using Gguf = std::unique_ptr<gguf_context, decltype(&gguf_free)>;
using Ggml = std::unique_ptr<ggml_context, decltype(&ggml_free)>;

namespace {
bool sparse_row_table(std::string_view name) {
    return name == "per_layer_token_embd.weight" || name == "model.associative_memory.embedding.weight" ||
           name.find(".position_embedding.ngram.shard.") != std::string_view::npos;
}
} // namespace

class File {
  public:
    File(std::vector<std::filesystem::path> paths, FileReadMode mode) : paths_(std::move(paths)) {
        parts_.reserve(paths_.size());
        for (const auto& path : paths_) {
            if (!std::filesystem::is_regular_file(path))
                throw std::runtime_error("missing GGUF file part: " + path_to_utf8(path.filename()));
            auto reader = std::make_unique<FileRangeReader>(path, mode);
            const auto bytes = reader->size();
            if (!bytes || bytes > std::numeric_limits<std::uint64_t>::max() - size_)
                throw std::runtime_error("invalid GGUF file part size");
            parts_.push_back({size_, std::move(reader)});
            size_ += bytes;
        }
    }

    const auto& paths() const noexcept { return paths_; }
    std::uint64_t size() const noexcept { return size_; }
    FileReadStats stats() const noexcept {
        FileReadStats result;
        for (const auto& part : parts_)
            add_file_read_stats(result, part.reader->stats());
        return result;
    }

    void read(std::uint64_t offset, std::byte* destination, std::size_t size) const {
        if (parts_.size() == 1) {
            parts_.front().reader->read(offset, destination, size);
            return;
        }
        visit({offset, destination, size}, [](const auto& reader, const ReadSpan& piece) {
            reader.read(piece.offset, piece.destination, piece.size);
        });
    }

    enum class SpanMode { contiguous, coalesced, independent };
    void read_spans(const std::vector<ReadSpan>& spans, SpanMode mode) const {
        const auto read = [mode](const FileRangeReader& reader, const std::vector<ReadSpan>& group) {
            switch (mode) {
            case SpanMode::contiguous:
                reader.read_contiguous(group);
                break;
            case SpanMode::coalesced:
                reader.read_coalesced(group);
                break;
            case SpanMode::independent:
                reader.read_batch(group);
                break;
            }
        };
        if (parts_.size() == 1) {
            read(*parts_.front().reader, spans);
            return;
        }
        const FileRangeReader* previous = nullptr;
        std::vector<ReadSpan> group;
        for (const auto& span : spans)
            visit(span, [&](const FileRangeReader& reader, const ReadSpan& piece) {
                if (previous != &reader && !group.empty()) {
                    read(*previous, group);
                    group.clear();
                }
                previous = &reader;
                group.push_back(piece);
            });
        if (!group.empty())
            read(*previous, group);
    }

    Gguf parse(ggml_context** tensors) const {
        struct HeaderReader {
            const File& file;
            std::exception_ptr error;
            std::uint64_t begin = 0;
            std::vector<std::byte> cache;
        } reader{*this, {}, 0, {}};
        const auto callback = [](void* state, void* output, std::uint64_t offset, std::size_t bytes) -> std::size_t {
            auto& reader = *static_cast<HeaderReader*>(state);
            constexpr std::size_t cache_bytes = 64 * 1024;
            try {
                if (offset > reader.file.size() || bytes > reader.file.size() - offset || !bytes)
                    return 0;
                if (bytes > cache_bytes) {
                    reader.file.read(offset, static_cast<std::byte*>(output), bytes);
                } else {
                    if (offset < reader.begin || offset - reader.begin > reader.cache.size() ||
                        bytes > reader.cache.size() - (offset - reader.begin)) {
                        reader.begin = offset;
                        reader.cache.resize(std::min<std::uint64_t>(cache_bytes, reader.file.size() - offset));
                        reader.file.read(offset, reader.cache.data(), reader.cache.size());
                    }
                    std::memcpy(output, reader.cache.data() + (offset - reader.begin), bytes);
                }
                return bytes;
            } catch (...) {
                reader.error = std::current_exception();
                return 0;
            }
        };
        Gguf result(gguf_init_from_callback(callback, &reader, 1 << 20, size_, {true, tensors}), gguf_free);
        if (reader.error)
            std::rethrow_exception(reader.error);
        return result;
    }

  private:
    struct Part {
        std::uint64_t begin;
        std::unique_ptr<FileRangeReader> reader;
    };

    template <typename Apply> void visit(ReadSpan span, Apply apply) const {
        if (span.offset > size_ || span.size > size_ - span.offset)
            throw std::out_of_range("GGUF part read exceeds file size");
        if (!span.size)
            return;
        if (!span.destination)
            throw std::invalid_argument("GGUF part destination is null");
        auto part = std::upper_bound(parts_.begin(), parts_.end(), span.offset,
                                     [](std::uint64_t offset, const Part& part) { return offset < part.begin; }) -
                    1;
        while (span.size) {
            const auto local = span.offset - part->begin;
            const auto size =
                static_cast<std::size_t>(std::min<std::uint64_t>(span.size, part->reader->size() - local));
            apply(*part->reader, ReadSpan{local, span.destination, size});
            span.offset += size;
            span.destination += size;
            span.size -= size;
            ++part;
        }
    }

    std::vector<std::filesystem::path> paths_;
    std::vector<Part> parts_;
    std::uint64_t size_ = 0;
};

namespace {

template <class Read> void visit_pieces(const Record& record, ReadSpan span, Read read) {
    if (!span.size)
        return;
    auto piece = std::upper_bound(record.pieces.begin(), record.pieces.end(), span.offset,
                                  [](auto offset, const auto& entry) { return offset < entry.begin; }) -
                 1;
    while (span.size) {
        const auto within = span.offset - piece->begin;
        const auto bytes = static_cast<std::size_t>(std::min<std::uint64_t>(span.size, piece->nbytes - within));
        read(*piece->file, ReadSpan{piece->offset + within, span.destination, bytes});
        span.offset += bytes;
        span.destination += bytes;
        span.size -= bytes;
        ++piece;
    }
}

bool disjoint_destinations(const std::vector<ReadSpan>& spans) {
    std::uintptr_t previous_end = 0;
    bool ordered = true;
    for (const auto& span : spans)
        if (span.size) {
            const auto begin = reinterpret_cast<std::uintptr_t>(span.destination);
            if (span.size > UINTPTR_MAX - begin)
                throw std::invalid_argument("GGUF tensor destination range overflow");
            ordered &= begin >= previous_end;
            previous_end = begin + span.size;
        }
    if (ordered)
        return true;
    std::vector<std::pair<std::uintptr_t, std::uintptr_t>> destinations;
    destinations.reserve(spans.size());
    for (const auto& span : spans)
        if (span.size) {
            const auto begin = reinterpret_cast<std::uintptr_t>(span.destination);
            destinations.emplace_back(begin, begin + span.size);
        }
    std::sort(destinations.begin(), destinations.end());
    for (std::size_t i = 1; i < destinations.size(); ++i)
        if (destinations[i].first < destinations[i - 1].second)
            return false;
    return true;
}

} // namespace

void Record::read(std::uint64_t relative_offset, std::byte* destination, std::size_t size) const {
    if (relative_offset > tensor.nbytes || size > tensor.nbytes - relative_offset)
        throw std::out_of_range("GGUF tensor read exceeds its byte range");
    if (!size)
        return;
    if (!destination)
        throw std::invalid_argument("GGUF tensor destination is null");
    if (!pieces.empty()) {
        visit_pieces(*this, {relative_offset, destination, size},
                     [](const File& file, ReadSpan range) { file.read(range.offset, range.destination, range.size); });
        return;
    }
    if (!inline_bytes.empty()) {
        std::memcpy(destination, inline_bytes.data() + relative_offset, size);
        return;
    }
    if (relative_offset < prefix.size()) {
        const auto count = std::min<std::size_t>(size, prefix.size() - relative_offset);
        std::memcpy(destination, prefix.data() + relative_offset, count);
        relative_offset += count;
        destination += count;
        size -= count;
    }
    if (size)
        file->read(offset + relative_offset - prefix.size(), destination, size);
}

void Record::read(const std::vector<ReadSpan>& spans) const {
    for (const auto& span : spans) {
        if (span.offset > tensor.nbytes || span.size > tensor.nbytes - span.offset)
            throw std::out_of_range("GGUF tensor read exceeds its byte range");
        if (span.size && !span.destination)
            throw std::invalid_argument("GGUF tensor destination is null");
    }
    const bool sparse = sparse_row_table(tensor.name);
    const bool expert_bank = tensor.shape && tensor.shape->size() == 3;
    const bool parallel_read = spans.size() > 1 && (sparse || expert_bank || !pieces.empty());
    if (!prefix.empty() || !inline_bytes.empty() || (parallel_read && !disjoint_destinations(spans))) {
        for (const auto& span : spans)
            read(span.offset, span.destination, span.size);
        return;
    }
    if (!pieces.empty()) {
        std::unordered_map<const File*, std::vector<ReadSpan>> files;
        for (const auto& span : spans)
            visit_pieces(*this, span, [&](const File& source, ReadSpan range) { files[&source].push_back(range); });
        for (auto& [source, ranges] : files)
            source->read_spans(ranges, File::SpanMode::independent);
        return;
    }
    if (parallel_read) {
        std::vector<ReadSpan> ranges = spans;
        for (auto& range : ranges)
            range.offset += offset;
        // Expert selections are large independent ranges. Submit the whole
        // packet to the reader without a second coalescing buffer.
        if (expert_bank && !sparse)
            std::stable_sort(ranges.begin(), ranges.end(),
                             [](const auto& a, const auto& b) { return a.offset < b.offset; });
        file->read_spans(ranges, sparse ? File::SpanMode::coalesced : File::SpanMode::independent);
        return;
    }
    std::vector<ReadSpan> destinations;
    for (std::size_t begin = 0; begin < spans.size();) {
        destinations.clear();
        auto end = begin;
        auto next = spans[begin].offset;
        while (end < spans.size() && spans[end].offset == next) {
            destinations.push_back({offset + spans[end].offset, spans[end].destination, spans[end].size});
            next += spans[end++].size;
        }
        file->read_spans(destinations, File::SpanMode::contiguous);
        begin = end;
    }
}

std::optional<TensorFileRange> Record::file_range() const {
    if (!file || file->paths().size() != 1 || !prefix.empty() || !inline_bytes.empty())
        return std::nullopt;
    return TensorFileRange{file->paths().front(), offset, tensor.nbytes};
}

namespace {

json scalar_value(const gguf_context* ctx, int64_t id) {
    switch (gguf_get_kv_type(ctx, id)) {
    case GGUF_TYPE_UINT8:
        return gguf_get_val_u8(ctx, id);
    case GGUF_TYPE_INT8:
        return gguf_get_val_i8(ctx, id);
    case GGUF_TYPE_UINT16:
        return gguf_get_val_u16(ctx, id);
    case GGUF_TYPE_INT16:
        return gguf_get_val_i16(ctx, id);
    case GGUF_TYPE_UINT32:
        return gguf_get_val_u32(ctx, id);
    case GGUF_TYPE_INT32:
        return gguf_get_val_i32(ctx, id);
    case GGUF_TYPE_UINT64:
        return gguf_get_val_u64(ctx, id);
    case GGUF_TYPE_INT64:
        return gguf_get_val_i64(ctx, id);
    case GGUF_TYPE_FLOAT32:
        return gguf_get_val_f32(ctx, id);
    case GGUF_TYPE_FLOAT64:
        return gguf_get_val_f64(ctx, id);
    case GGUF_TYPE_BOOL:
        return gguf_get_val_bool(ctx, id);
    case GGUF_TYPE_STRING:
        return gguf_get_val_str(ctx, id);
    default:
        return nullptr;
    }
}

json metadata_value(const gguf_context* ctx, int64_t id) {
    if (gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY)
        return scalar_value(ctx, id);
    const auto count = gguf_get_arr_n(ctx, id);
    const auto* data = gguf_get_arr_type(ctx, id) == GGUF_TYPE_STRING ? nullptr : gguf_get_arr_data(ctx, id);
    json result = json::array();
    for (std::size_t i = 0; i < count; ++i) {
        switch (gguf_get_arr_type(ctx, id)) {
        case GGUF_TYPE_UINT8:
            result.push_back(static_cast<const uint8_t*>(data)[i]);
            break;
        case GGUF_TYPE_INT8:
            result.push_back(static_cast<const int8_t*>(data)[i]);
            break;
        case GGUF_TYPE_UINT16:
            result.push_back(static_cast<const uint16_t*>(data)[i]);
            break;
        case GGUF_TYPE_INT16:
            result.push_back(static_cast<const int16_t*>(data)[i]);
            break;
        case GGUF_TYPE_UINT32:
            result.push_back(static_cast<const uint32_t*>(data)[i]);
            break;
        case GGUF_TYPE_INT32:
            result.push_back(static_cast<const int32_t*>(data)[i]);
            break;
        case GGUF_TYPE_UINT64:
            result.push_back(static_cast<const uint64_t*>(data)[i]);
            break;
        case GGUF_TYPE_INT64:
            result.push_back(static_cast<const int64_t*>(data)[i]);
            break;
        case GGUF_TYPE_FLOAT32:
            result.push_back(static_cast<const float*>(data)[i]);
            break;
        case GGUF_TYPE_FLOAT64:
            result.push_back(static_cast<const double*>(data)[i]);
            break;
        case GGUF_TYPE_BOOL:
            result.push_back(static_cast<const uint8_t*>(data)[i] != 0);
            break;
        case GGUF_TYPE_STRING:
            result.push_back(gguf_get_arr_str(ctx, id, i));
            break;
        default:
            throw std::runtime_error("unsupported GGUF metadata array");
        }
    }
    return result;
}

} // namespace

struct Shard::Impl {
    Gguf context;
    Ggml tensors;
    std::shared_ptr<const File> file;

    Impl(Gguf context, Ggml tensors, std::shared_ptr<const File> file)
        : context(std::move(context)), tensors(std::move(tensors)), file(std::move(file)) {}
};

std::vector<std::filesystem::path> physical_paths(const std::filesystem::path& path) {
    auto parts = raw_part_paths(path);
    if (parts.empty())
        parts.push_back(std::filesystem::absolute(path));
    return parts;
}

Shard::Shard(const std::filesystem::path& path, int split_count, std::size_t split_no,
             std::optional<source::ModelReadPolicy> requested) {
    auto parts = raw_part_paths(path);
    const auto policy = requested ? *requested : source::ModelReadPolicy{model_file_read_mode()};
    auto mode = policy.mode;
    const auto open = [&] {
        try {
            return std::make_shared<File>(parts, mode);
        } catch (const std::runtime_error&) {
            if (!policy.buffered_fallback || mode != FileReadMode::Direct)
                throw;
            mode = FileReadMode::Buffered;
            return std::make_shared<File>(parts, mode);
        }
    };
    std::shared_ptr<const File> file;
    if (!parts.empty())
        file = open();
    else
        parts.push_back(std::filesystem::absolute(path));
    ggml_context* raw = nullptr;
    auto context =
        file ? file->parse(&raw) : Gguf(gguf_init_from_file(path_to_utf8(path).c_str(), {true, &raw}), gguf_free);
    Ggml tensors(raw, ggml_free);
    if (!context)
        throw std::runtime_error("invalid GGUF file: " + path_to_utf8(path.filename()));
    if (gguf_get_n_tensors(context.get()) > (1 << 20))
        throw std::runtime_error("GGUF has too many tensor records");
    const auto split_count_key = gguf_find_key(context.get(), "split.count");
    if (file && split_count_key >= 0 && scalar_value(context.get(), split_count_key) != 1)
        throw std::runtime_error("raw GGUF parts must contain one complete GGUF file");
    if (split_count > 1) {
        const auto split_no_key = gguf_find_key(context.get(), "split.no");
        if (split_no_key < 0 || split_count_key < 0 || scalar_value(context.get(), split_no_key) != split_no ||
            scalar_value(context.get(), split_count_key) != split_count)
            throw std::runtime_error("inconsistent GGUF shard metadata");
    }
    const auto* configured = std::getenv("TYLOINFER_MODEL_FILE_IO");
    const bool standalone_rows =
        gguf_get_n_tensors(context.get()) == 1 && sparse_row_table(gguf_get_tensor_name(context.get(), 0));
    if (standalone_rows && (!configured || !*configured)) {
        // Standalone sparse tables issue independent, coalesced sector reads.
        try {
            file = std::make_shared<File>(parts, FileReadMode::Direct);
        } catch (const std::runtime_error&) {
            // Keep buffered I/O on filesystems without direct read support.
        }
    }
    if (!file)
        file = open();
    impl_ = std::make_unique<Impl>(std::move(context), std::move(tensors), std::move(file));
}

Shard::~Shard() = default;

std::int64_t Shard::count() const { return gguf_get_n_tensors(impl_->context.get()); }

json Shard::scalar(std::string_view key) const {
    const auto id = gguf_find_key(impl_->context.get(), std::string(key).c_str());
    return id < 0 ? json(nullptr) : scalar_value(impl_->context.get(), id);
}

json Shard::metadata() const {
    json result = json::object();
    for (std::int64_t i = 0; i < gguf_get_n_kv(impl_->context.get()); ++i) {
        const std::string name = gguf_get_key(impl_->context.get(), i);
        if (name.rfind("tokenizer.", 0) == 0 && gguf_get_kv_type(impl_->context.get(), i) == GGUF_TYPE_ARRAY)
            continue;
        const auto value = metadata_value(impl_->context.get(), i);
        if (!value.is_null())
            result[name] = value;
    }
    return result;
}

std::optional<std::int64_t> Shard::token_id(std::string_view token) const {
    const auto* ctx = impl_->context.get();
    const auto id = gguf_find_key(ctx, "tokenizer.ggml.tokens");
    if (id < 0 || gguf_get_kv_type(ctx, id) != GGUF_TYPE_ARRAY || gguf_get_arr_type(ctx, id) != GGUF_TYPE_STRING)
        return {};
    for (std::size_t i = 0; i < gguf_get_arr_n(ctx, id); ++i)
        if (token == gguf_get_arr_str(ctx, id, i))
            return i;
    return {};
}

std::vector<std::byte> Shard::tokenizer() const {
    Gguf tokenizer(gguf_init_empty(), gguf_free);
    gguf_set_kv(tokenizer.get(), impl_->context.get());
    std::vector<std::byte> result(gguf_get_meta_size(tokenizer.get()));
    gguf_get_meta_data(tokenizer.get(), result.data());
    return result;
}

std::vector<std::string> Shard::names() const {
    std::vector<std::string> result;
    result.reserve(gguf_get_n_tensors(impl_->context.get()));
    for (std::int64_t i = 0; i < gguf_get_n_tensors(impl_->context.get()); ++i)
        result.emplace_back(gguf_get_tensor_name(impl_->context.get(), i));
    return result;
}

ShardTensorInfo Shard::tensor(std::int64_t index) const {
    const auto* name = gguf_get_tensor_name(impl_->context.get(), index);
    const auto* tensor = ggml_get_tensor(impl_->tensors.get(), name);
    if (!tensor)
        throw std::runtime_error("GGUF tensor shape is missing");
    std::vector<std::int64_t> shape;
    for (int d = ggml_n_dims(tensor) - 1; d >= 0; --d)
        shape.push_back(tensor->ne[d]);
    return {name,
            std::move(shape),
            static_cast<int>(gguf_get_tensor_type(impl_->context.get(), index)),
            ggml_nelements(tensor),
            gguf_get_data_offset(impl_->context.get()),
            gguf_get_tensor_offset(impl_->context.get(), index),
            gguf_get_tensor_size(impl_->context.get(), index),
            impl_->file->size(),
            impl_->file};
}

const std::vector<std::filesystem::path>& Shard::source_paths() const noexcept { return impl_->file->paths(); }
std::shared_ptr<const File> Shard::retain_file() const noexcept { return impl_->file; }

FileReadStats file_read_stats(const File& file) noexcept { return file.stats(); }

int splits(const std::filesystem::path& path) {
    if (!raw_part_paths(path).empty())
        return 1;
    Gguf context(gguf_init_from_file(path_to_utf8(path).c_str(), {true, nullptr}), gguf_free);
    if (!context)
        throw std::runtime_error("invalid GGUF file: " + path_to_utf8(path.filename()));
    const auto key = gguf_find_key(context.get(), "split.count");
    return key < 0 ? 1 : scalar_value(context.get(), key).get<int>();
}

std::vector<std::filesystem::path> paths(const std::filesystem::path& path, int splits) {
    if (splits < 1 || splits > 99999)
        throw std::runtime_error("invalid GGUF split count");
    std::vector<std::filesystem::path> result;
    if (splits > 1) {
        const auto filename = path_to_utf8(path.filename());
        const auto marker = filename.rfind("-of-");
        if (marker == std::string::npos || marker < 6 || filename.substr(filename.size() - 5) != ".gguf")
            throw std::runtime_error("split GGUF requires a -00001-of-000NN.gguf filename");
        const auto stem = filename.substr(0, marker - 6);
        for (int i = 1; i <= splits; ++i) {
            std::ostringstream name;
            name << stem << '-' << std::setfill('0') << std::setw(5) << i << "-of-" << std::setw(5) << splits
                 << ".gguf";
            const auto shard = path.parent_path() / path_from_utf8(name.str());
            if (!std::filesystem::is_regular_file(shard))
                throw std::runtime_error("missing GGUF shard: " + name.str());
            result.push_back(std::filesystem::absolute(shard));
        }
    } else
        result.push_back(std::filesystem::absolute(path));
    return result;
}

} // namespace gguf
} // namespace tyloi
