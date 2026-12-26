#pragma once

#include "engine/tensor/tensor.h"
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <utility>
#include <vector>

namespace tyloi::weights {
class RowCache;
class RowPrefetchGroup;

// Fixed-width selected rows share validation, request ownership and async reads.
class RowPacketRead {
  public:
    using Row = std::pair<std::int64_t, std::byte*>;
    struct Shard {
        std::int64_t rows;
        std::size_t row_bytes;
        bool parallel;
        std::function<void(const std::vector<Row>&)> read;
        std::shared_ptr<RowCache> cache;
    };
    struct Source;
    static std::shared_ptr<const Source> source(std::vector<Shard> shards, std::int64_t rows_per_shard,
                                                std::size_t stride);
    explicit RowPacketRead(std::shared_ptr<const Source> source);
    ~RowPacketRead();
    bool issue(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape,
               RowPrefetchGroup* group = nullptr);
    DenseTensor collect(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape);
    void clear();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::shared_ptr<const RowPacketRead::Source> dense_row_packet_source(const std::vector<Tensor>& tables,
                                                                     std::int64_t rows_per_shard);
} // namespace tyloi::weights
