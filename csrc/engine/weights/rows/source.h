#pragma once

#include "engine/weights/source/source.h"

#include <future>
#include <memory>
#include <span>
#include <string>

namespace tyloi {
class NintRows;
namespace source {
class Source;
}
} // namespace tyloi

namespace tyloi::weights {
class Rows;

struct PackedRowRead {
    std::vector<std::byte> packed;
    std::vector<std::size_t> source_rows;
};

struct RetainedRowReader {
    source::Source::TensorBatchReader read;
    bool parallel = false;
};

RetainedRowReader retain_row_reader(const source::Source& source, const std::string& name, bool prefer_mapping = false);

// Read distinct rows from a contiguous table. Negative IDs denote zero rows.
PackedRowRead read_packed_rows(const source::Source::TensorBatchReader& read, std::span<const std::int64_t> ids,
                               std::size_t width);
std::future<PackedRowRead> prefetch_packed_rows(const source::Source::TensorBatchReader& read,
                                                std::span<const std::int64_t> ids, std::size_t width);

/** Open a dense matrix as retained, bounded row reads. */
std::shared_ptr<Rows> load_dense_rows(const source::Source& source, const std::string& name);
std::shared_ptr<Rows> load_gguf_rows(const source::Source& source, const std::string& name,
                                     bool prefer_mapping = false);

/** Open a packed NINT row source and retain its reader and accounting. */
std::shared_ptr<NintRows> load_nint_rows(const source::Source& source, const std::string& name,
                                         bool prefer_mapping = false);

} // namespace tyloi::weights
