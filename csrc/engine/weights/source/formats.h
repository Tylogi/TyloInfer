#pragma once

#include "engine/io/reader.h"
#include "engine/tensor/encoding/mx/affine.h"
#include "engine/weights/source/meta.h"
#include "engine/weights/source/source.h"

#include <array>
#include <cstddef>
#include <cstdint>
#include <filesystem>
#include <map>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <unordered_map>
#include <vector>

namespace tyloi::weights::archive {

struct Header {
    std::uint32_t version = 0;
    std::string architecture;
    std::unordered_map<std::string, std::string> metadata;
    std::uint32_t record_count = 0;
};

struct Record {
    TensorMetadata tensor;
    std::filesystem::path source_path;
    std::uint64_t offset = 0;
    bool asset = false;
};

struct File {
    Header header;
    std::vector<Record> records;
    std::filesystem::path path;
};

inline constexpr char shard_pattern[] = R"(^(.*)-([0-9]{5})-of-([0-9]{5})(\.mfq|\.tq)$)";

struct Shards {
    std::filesystem::path entry;
    std::string stem;
    std::string suffix;
    std::vector<std::filesystem::path> paths;
    std::vector<bool> found;
    bool complete = false;
};

std::filesystem::path resolve(const std::filesystem::path& path);
File read(const std::filesystem::path& requested);
std::uint64_t integer(const Header& header, const std::string& key, std::uint64_t fallback);
Shards shards(const std::filesystem::path& path, std::uint64_t split_no, std::uint64_t split_count);
std::vector<std::filesystem::path> resolve(Shards parts);

struct Index {
    Header header;
    std::vector<Record> records;
    std::unordered_map<std::string, std::size_t> names;
};

class Merge {
  public:
    Merge(const Header& initial, std::uint64_t split_count);

    void add(File parsed, std::uint64_t index);
    Index finish();

  private:
    std::uint32_t initial_version_;
    std::string initial_architecture_;
    std::uint64_t split_count_;
    std::uint64_t expected_records_;
    std::uint64_t expected_tensors_;
    std::uint64_t actual_records_ = 0;
    std::uint64_t actual_tensors_ = 0;
    Index output_;
};

} // namespace tyloi::weights::archive

namespace tyloi::weights {

bool is_gguf_file(const std::filesystem::path& path);

} // namespace tyloi::weights

namespace tyloi::weights::gguf {

class File;
io::FileReadStats file_read_stats(const File& file) noexcept;

struct ShardTensorInfo {
    std::string name;
    std::vector<std::int64_t> shape;
    int type = 0;
    std::int64_t elements = 0;
    std::uint64_t data_offset = 0;
    std::uint64_t tensor_offset = 0;
    std::uint64_t nbytes = 0;
    std::uint64_t file_size = 0;
    std::shared_ptr<const File> file;
};

class Shard {
  public:
    explicit Shard(const std::filesystem::path& path, int split_count = 1, std::size_t split_no = 0,
                   std::optional<ModelReadPolicy> policy = {});
    ~Shard();

    std::int64_t count() const;
    Metadata scalar(std::string_view key) const;
    Metadata metadata() const;
    std::optional<std::int64_t> token_id(std::string_view token) const;
    std::vector<std::byte> tokenizer() const;
    std::vector<std::string> names() const;
    ShardTensorInfo tensor(std::int64_t index) const;
    const std::vector<std::filesystem::path>& source_paths() const noexcept;
    std::shared_ptr<const File> retain_file() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<std::filesystem::path> physical_paths(const std::filesystem::path& path);

struct Record {
    struct Piece {
        std::uint64_t begin, nbytes, offset;
        std::shared_ptr<const File> file;
    };

    TensorMetadata tensor;
    std::shared_ptr<const File> file;
    std::uint64_t offset = 0;
    std::vector<std::byte> prefix;
    std::vector<std::byte> inline_bytes;
    std::vector<Piece> pieces;

    void read(std::uint64_t relative_offset, std::byte* destination, std::size_t size) const;
    void read(const std::vector<encoding::ReadSpan>& spans) const;
    std::optional<TensorFileRange> file_range() const;
};

int splits(const std::filesystem::path& path);
std::vector<std::filesystem::path> paths(const std::filesystem::path& path, int splits);

} // namespace tyloi::weights::gguf

namespace tyloi::weights {

struct HfTensorLocation {
    std::size_t shard = 0;
    std::uint64_t offset = 0;
};

struct SafetensorsRecord {
    TensorMetadata metadata;
    HfTensorLocation location;
};

class Safetensors final {
  public:
    explicit Safetensors(std::filesystem::path requested_root, std::string source_prefix = {});
    ~Safetensors();

    Safetensors(Safetensors&&) noexcept;
    Safetensors& operator=(Safetensors&&) noexcept;
    Safetensors(const Safetensors&) = delete;
    Safetensors& operator=(const Safetensors&) = delete;

    const std::filesystem::path& root() const noexcept;
    const std::vector<std::filesystem::path>& paths() const noexcept;
    const std::unordered_map<std::string, SafetensorsRecord>& records() const noexcept;
    const TensorMetadata* find(std::string_view name) const noexcept;
    void read(std::size_t shard, std::uint64_t offset, std::byte* destination, std::size_t size) const;
    void drop_file_cache() const noexcept;

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::weights

namespace tyloi::weights::hf {

// Virtual GGUF_Q4_1 image synthesized from compressed-tensors INT4 fields.
// Reads transcode only the requested blocks; the packed source stays external.
struct PackedInt4 {
    std::string values;
    std::string shape;
    std::string scales;
    std::string zero_points;
    std::string scale_dtype;
    std::int64_t rows = 0;
    std::int64_t width = 0;
    std::int64_t group_size = 0;
    std::int64_t groups = 0;
    std::int64_t blocks = 0;
    std::size_t scale_bytes = 0;
    bool has_zero_points = false;
    std::uint64_t bytes = 0;
};

struct Segment {
    std::uint64_t offset = 0;
    std::vector<std::byte> inline_bytes;
    std::string source_name;
    std::uint64_t source_offset = 0;
    std::uint64_t nbytes = 0;
    std::shared_ptr<const PackedInt4> packed{};
};

struct Record {
    TensorMetadata metadata;
    std::vector<Segment> segments;

    void read(const Safetensors& files, std::uint64_t relative_offset, std::byte* destination, std::size_t size) const;
    std::optional<TensorFileRange> file_range(const Safetensors& files, std::uint64_t offset, std::size_t size) const;
};

} // namespace tyloi::weights::hf

namespace tyloi::weights {} // namespace tyloi::weights

namespace tyloi::weights::hf {

Record prepare(const Safetensors& files, const TensorMetadata& values, std::string name,
               const std::vector<std::int64_t>& dense_shape, const std::vector<std::string>& scale_names,
               const Metadata& quantization, const Metadata& quantization_config);

Record experts(std::string name, const std::map<std::size_t, const Record*>& records);

} // namespace tyloi::weights::hf

namespace tyloi::weights {

struct MlxAffineBinding {
    encoding::MlxAffineLayout layout;
    std::vector<std::byte> prefix;
    std::string scales, biases;
};

MlxAffineBinding mlx_affine_binding(const Safetensors& source, const Metadata& quantization,
                                    const TensorMetadata& values);

} // namespace tyloi::weights

namespace tyloi::weights::gguf {

Record prepare(const ShardTensorInfo& tensor, std::string name, std::vector<std::int64_t> shape,
               bool engram_rows = false);
void normalize(Record& record, const ShardTensorInfo& tensor, bool decay_log);
Record join(std::string name, const Record& query, const Record& key);
std::array<Record, 2> split_fusion(const Record& packed, int type, std::int64_t hidden,
                                   std::array<std::string, 2> names);
Record join_experts(std::string name, const std::string& bank_prefix, const Record& type_map,
                    const std::unordered_map<std::string, Record>& records, Metadata::Array& layout,
                    std::vector<std::string>& bank_names);
Record integers(std::string name, const std::vector<std::int64_t>& values);

} // namespace tyloi::weights::gguf
