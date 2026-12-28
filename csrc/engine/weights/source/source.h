#pragma once

#include "engine/io/reader.h"
#include "engine/tensor/encoding/dense/blob.h"
#include "engine/tensor/encoding/readers/span.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <functional>
#include <limits>
#include <memory>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tyloi {

struct TensorMetadata {
    std::string name;
    std::string dtype;
    std::string stored_dtype;
    std::optional<std::vector<std::int64_t>> shape;
    std::uint64_t nbytes = 0;
};

struct TensorFileRange {
    std::filesystem::path path;
    std::uint64_t offset = 0;
    std::uint64_t nbytes = 0;
    // Encoded sources may provide bounded reads without an intermediate file.
    std::function<void(std::uint64_t, std::byte*, std::size_t)> read;
};

namespace weights {
// Exact checkpoint intervals keyed by the temporary host buffer's base address.
using LayerFileRanges = std::unordered_map<const void*, TensorFileRange>;
} // namespace weights

// A capability refusal, distinct from invalid metadata or a failed read.
class TensorReaderUnsupported : public std::runtime_error {
  public:
    using std::runtime_error::runtime_error;
};

class AsyncRangeReader;

namespace source {

struct ModelReadPolicy {
    FileReadMode mode;
    bool buffered_fallback = false;
};
ModelReadPolicy model_read_policy(const std::vector<std::filesystem::path>& files,
                                  std::optional<FileReadMode> requested = {});

class Files {
  public:
    Files(std::vector<std::filesystem::path> paths, FileReadMode mode);

    const std::vector<std::filesystem::path>& paths() const noexcept;
    FileReadMode mode() const noexcept;
    void read(const std::filesystem::path& path, std::uint64_t absolute_offset, std::byte* destination,
              std::size_t size) const;
    std::function<void(std::uint64_t, std::byte*, std::size_t)> reader(const std::filesystem::path& path,
                                                                       std::uint64_t offset, std::uint64_t bytes) const;
    std::function<void(const std::vector<ReadSpan>&)> batch_reader(const std::filesystem::path& path,
                                                                   std::uint64_t offset, std::uint64_t bytes) const;
    FileReadStats stats() const noexcept;
    void drop_cache() const noexcept;

  private:
    std::vector<std::filesystem::path> paths_;
    FileReadMode mode_;
    std::unordered_map<std::filesystem::path, std::shared_ptr<FileRangeReader>> direct_;
    mutable std::mutex mutex_;
    mutable std::unordered_map<std::filesystem::path, std::shared_ptr<AsyncRangeReader>> batch_;
};

} // namespace source

class RowResidualFile;

inline constexpr const char* kTokenizerGgufAsset = "__mfq_asset__/tokenizer.gguf";

inline constexpr std::string_view kModelConfigAsset = "__mfq_asset__/model_config.json";

struct HadamardTransform {
    std::int64_t block_size = 1;
    std::vector<std::int8_t> signs;
};
using HadamardTransforms = std::unordered_map<std::string, HadamardTransform>;

namespace source {

// Read-only tensors, assets and retained byte readers; names belong to the caller.
class Source {
  public:
    using TensorBatchReader = std::function<void(const std::vector<ReadSpan>&)>;
    using TensorReader = std::function<void(std::uint64_t, std::byte*, std::size_t)>;
    virtual ~Source() = default;

    virtual const std::vector<std::filesystem::path>& source_paths() const noexcept = 0;
    virtual const std::unordered_map<std::string, std::string>& metadata() const noexcept = 0;
    // Parsed once by providers that expose normalized input transforms.
    // A null pointer retains compatibility with metadata-only providers;
    // a non-null empty map means no weight requires a transform.
    virtual const HadamardTransforms* hadamard_transforms() const noexcept { return nullptr; }
    virtual std::shared_ptr<const RowResidualFile> row_residual(std::string_view) const { return {}; }
    virtual const std::vector<TensorMetadata>& tensors() const noexcept = 0;
    virtual const TensorMetadata* find_tensor(std::string_view name) const noexcept = 0;
    virtual void read_range_into(std::string_view name, std::uint64_t relative_offset, std::byte* destination,
                                 std::size_t size) const = 0;
    virtual void drop_file_cache() const noexcept {}
    virtual FileReadStats file_read_stats() const noexcept { return {}; }
    // True when independent tensor reads can overlap without a shared seek
    // lock. Unknown callbacks must keep their serial access order.
    virtual bool supports_parallel_tensor_reads() const noexcept { return false; }
    virtual std::optional<TensorFileRange> tensor_file_range(std::string_view) const { return std::nullopt; }
    virtual std::optional<TensorFileRange> tensor_file_range_at(std::string_view name, std::uint64_t offset,
                                                                std::size_t size) const {
        auto range = tensor_file_range(name);
        if (!range)
            return std::nullopt;
        if (offset > range->nbytes || size > range->nbytes - offset)
            throw std::out_of_range("tensor file range is out of bounds");
        range->offset += offset;
        range->nbytes = size;
        return range;
    }

    // An independently owned, bounded range reader that survives this source.
    // Packed row consumers must not fall back to reading the complete tensor.
    virtual TensorReader tensor_reader(std::string_view) const {
        throw TensorReaderUnsupported("model source has no retained tensor range reader");
    }
    // Like tensor_reader, a nonempty batch reader retains its bounded source
    // independently of this Source.
    virtual TensorBatchReader tensor_batch_reader(std::string_view) const { return {}; }

    // An optional retained, bounded, concurrently readable mapping.
    // An empty reader means this source does not offer mapped access.
    virtual TensorReader mapped_tensor_reader(std::string_view) const { return {}; }
    // Optional retained mapped range batch: prefetch only the requested pages
    // before copying. An empty callback leaves the ordinary row reader available.
    virtual TensorBatchReader mapped_tensor_batch_reader(std::string_view) const { return {}; }

    virtual const std::vector<std::string>& assets() const noexcept = 0;
    virtual bool has_asset(std::string_view name) const noexcept = 0;
    virtual std::vector<std::byte> read_asset(std::string_view name) const = 0;
    std::vector<std::byte> read(std::string_view name, std::uint64_t relative_offset = 0,
                                std::optional<std::size_t> size = std::nullopt) const {
        const auto* tensor = find_tensor(name);
        if (tensor == nullptr) {
            throw std::runtime_error("model tensor not found: " + std::string(name));
        }
        if (relative_offset > tensor->nbytes) {
            throw std::out_of_range("model tensor byte range is out of bounds: " + std::string(name));
        }
        const auto available = tensor->nbytes - relative_offset;
        if (!size && available > static_cast<std::uint64_t>(std::numeric_limits<std::size_t>::max())) {
            throw std::overflow_error("model tensor is too large to read");
        }
        const auto requested = size ? *size : static_cast<std::size_t>(available);
        if (requested > available) {
            throw std::out_of_range("model tensor byte range is out of bounds: " + std::string(name));
        }
        std::vector<std::byte> result(requested);
        read_range_into(name, relative_offset, result.data(), result.size());
        return result;
    }
};

} // namespace source

// File hints follow the operation, not the reader's lifetime. Bulk prefill
// opts in on each read worker; latency-sensitive demand reads use memcpy.
class MappedPrefetchScope {
  public:
    explicit MappedPrefetchScope(bool enabled, bool release_after_read = false);
    ~MappedPrefetchScope();
    MappedPrefetchScope(const MappedPrefetchScope&) = delete;
    MappedPrefetchScope& operator=(const MappedPrefetchScope&) = delete;

  private:
    bool previous_;
    bool previous_release_;
};

// Process-local totals enabled by TYLOINFER_PROFILE_SSD_EXPERTS: prefetch ns,
// memcpy ns, bytes copied, range reads, and batch prefetch calls.
std::array<std::uint64_t, 5> mapped_tensor_read_profile();

// Advise the OS to reclaim clean mapped source pages after weights have
// been copied into their resident tier. Readers retain their mappings and
// can fault pages back in. Returns the number of live views advised.
std::size_t release_mapped_tensor_pages();

// The alias retains a read-only file view for the lifetime of the returned owner.
std::shared_ptr<const std::byte> mapped_tensor_data(const std::filesystem::path& path, std::uint64_t offset,
                                                    std::uint64_t bytes);
std::function<void(std::uint64_t, std::byte*, std::size_t)> mapped_reader(const std::filesystem::path& path,
                                                                          std::uint64_t offset, std::uint64_t bytes);
std::function<void(const std::vector<ReadSpan>&)> mapped_batch_reader(const std::filesystem::path& path,
                                                                      std::uint64_t offset, std::uint64_t bytes);

} // namespace tyloi

namespace tyloi::source {

// An immutable byte source for inputs that cannot retain their original reader.
// Appends write directly from the caller's bytes. There is no RAM cache, worker
// queue, admission policy or eviction state here; the common cache owns those.
class OwnedRanges final {
  public:
    struct Range {
        std::uint64_t offset = 0;
        std::size_t bytes = 0;
    };
    struct Stats {
        std::uint64_t backing_bytes = 0, written_bytes = 0, read_bytes = 0, reads = 0;
        std::size_t resident_payload_bytes = 0;
        bool sealed = false, failed = false;
    };
    explicit OwnedRanges(const std::filesystem::path& directory);
    ~OwnedRanges();
    OwnedRanges(const OwnedRanges&) = delete;
    OwnedRanges& operator=(const OwnedRanges&) = delete;
    Range append(const std::byte* data, std::size_t bytes);
    // Publishing is explicit. A failed append invalidates and releases all
    // unpublished bytes. No reader can observe a partially written source.
    void seal();
    // Discard an import with no published readers. Retained readers remain valid.
    void abort() noexcept;
    Source::TensorReader reader() const;
    Source::TensorBatchReader batch_reader() const;
    Stats stats() const;
    // Weak ownership is useful for joining lifetimes and observing release.
    std::weak_ptr<const void> weak_owner() const noexcept;

  private:
    struct Impl;
    std::shared_ptr<Impl> impl_;
};

} // namespace tyloi::source

namespace tyloi {

void read_buffered(const std::filesystem::path& path, std::uint64_t offset, std::byte* destination, std::size_t size);
std::function<void(std::uint64_t, std::byte*, std::size_t)> buffered_reader(const std::filesystem::path& path,
                                                                            std::uint64_t offset, std::uint64_t bytes);

} // namespace tyloi

bool is_quant_dtype(const std::string& dtype);

namespace tyloi {

const TensorMetadata& require_tensor(const source::Source& source, std::string_view name);
bool has_tensor(const source::Source& source, std::string_view name) noexcept;
bool has_tensor_prefix(const source::Source& source, std::string_view prefix);
std::vector<std::uint8_t> read_tensor(const source::Source& source, std::string_view name);
dense::Layout read_dense_layout(const source::Source& source, const TensorMetadata& record, std::size_t item_size,
                                std::optional<std::size_t> expected_rank = std::nullopt);
std::vector<std::uint8_t> read_asset(const source::Source& source, std::string_view name);
std::string read_asset_text(const source::Source& source, std::string_view name);

} // namespace tyloi

namespace tyloi::source {

std::optional<HadamardTransform> hadamard(const Source& source, std::string_view name);

} // namespace tyloi::source

namespace tyloi {

class FileRangeReader;

struct ResidualRow {
    std::uint64_t offset = 0;
    std::uint32_t type = 0;
    std::uint32_t bytes = 0;
};

class RowResidualFile {
    std::shared_ptr<FileRangeReader> reader_;
    std::uint64_t columns_ = 0;
    std::uint64_t payload_offset_ = 0;
    std::uint64_t payload_bytes_ = 0;
    std::vector<ResidualRow> rows_;

  public:
    explicit RowResidualFile(const std::filesystem::path& path);
    std::uint64_t columns() const noexcept { return columns_; }
    std::uint64_t row_count() const noexcept { return rows_.size(); }
    std::uint64_t payload_bytes() const noexcept { return payload_bytes_; }
    const std::vector<ResidualRow>& rows() const noexcept { return rows_; }
    void read_payload(std::uint64_t offset, void* output, std::size_t bytes) const;
    std::vector<std::uint8_t> read_row(std::uint64_t index) const;
};

} // namespace tyloi
