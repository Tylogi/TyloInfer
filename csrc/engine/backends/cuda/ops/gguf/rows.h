#pragma once

#include "engine/weights/tables/rows.h"

namespace tyloi::weights {
class GgufRows;
class GgufRead;
} // namespace tyloi::weights

namespace tyloi::cuda::gguf {

class EagerRowPacket {
  public:
    EagerRowPacket();
    ~EagerRowPacket();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
    friend Tensor lookup_rows(const std::vector<std::shared_ptr<weights::GgufRows>>&, std::int64_t,
                              const std::vector<std::int64_t>&, const std::vector<std::int64_t>&, Device,
                              std::shared_ptr<weights::GgufRead>, EagerRowPacket*);
};

std::shared_ptr<RowStage> make_row_stage(const std::vector<std::shared_ptr<weights::GgufRows>>& tables,
                                         std::int64_t rows_per_shard, const std::vector<std::int64_t>& shape,
                                         Device device, std::shared_ptr<weights::GgufRead> read = {});

std::pair<std::size_t, std::size_t> row_stage_growth(const std::vector<std::shared_ptr<weights::GgufRows>>& tables,
                                                     std::int64_t rows_per_shard,
                                                     const std::vector<std::int64_t>& shape, Device device,
                                                     std::size_t* pinned_bytes = nullptr);

Tensor lookup_rows(const std::vector<std::shared_ptr<weights::GgufRows>>& tables, std::int64_t rows_per_shard,
                   const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape, Device device,
                   std::shared_ptr<weights::GgufRead> read = {}, EagerRowPacket* packet = nullptr);

} // namespace tyloi::cuda::gguf
