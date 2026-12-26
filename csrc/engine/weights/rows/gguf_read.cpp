#include "engine/weights/rows/gguf_read.h"
#include "engine/weights/rows/gguf.h"
#include "engine/weights/rows/packet.h"
#include <algorithm>
#include <limits>
#include <stdexcept>

namespace tyloi::weights {
struct GgufRead::Impl {
    std::unique_ptr<RowPacketRead> read;
};
GgufRead::GgufRead(std::vector<std::shared_ptr<GgufRows>> tables, std::int64_t rows) : impl_(std::make_unique<Impl>()) {
    if (tables.empty() || rows <= 0 || !tables.front())
        throw std::invalid_argument("invalid GGUF row shards");
    std::uint64_t stride = 0;
    std::vector<RowPacketRead::Shard> shards;
    for (const auto& table : tables) {
        if (!table || table->width() != tables.front()->width() || !table->row_bytes() || table->rows() <= 0 ||
            std::uint64_t(table->rows() - 1) > UINT64_MAX / table->row_bytes())
            throw std::invalid_argument("invalid GGUF row shard geometry");
        stride = std::max(stride, table->staged_row_bytes());
        shards.push_back({table->rows(),
                          std::size_t(table->staged_row_bytes()),
                          table->parallel_reads(),
                          [table](const std::vector<RowPacketRead::Row>& selected) {
                              std::vector<ReadSpan> requests;
                              requests.reserve(selected.size());
                              for (const auto& [row, target] : selected)
                                  requests.push_back({std::uint64_t(row) * table->row_bytes(), target,
                                                      std::size_t(table->staged_row_bytes())});
                              table->read_staged_rows(requests);
                          },
                          {}});
    }
    if (stride > std::uint64_t(INT64_MAX) - 7)
        throw std::overflow_error("GGUF row stride overflows");
    impl_->read = std::make_unique<RowPacketRead>(
        RowPacketRead::source(std::move(shards), rows, std::size_t((stride + 7) & ~std::uint64_t(7))));
}
GgufRead::~GgufRead() = default;
bool GgufRead::issue(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape,
                     RowPrefetchGroup* group) {
    return impl_->read->issue(ids, shape, group);
}
DenseTensor GgufRead::collect(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) {
    return impl_->read->collect(ids, shape);
}
void GgufRead::clear() { impl_->read->clear(); }
} // namespace tyloi::weights
