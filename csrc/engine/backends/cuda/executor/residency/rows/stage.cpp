#include "engine/weights/tables/rows.h"
#include "engine/backends/cuda/ops/row_stage.h"
#include "engine/backends/cuda/ops/gguf/rows.h"
#include "engine/backends/cuda/executor/working_set.h"
#include "engine/backends/cuda/ops/projection/tq/rows.h"
#include <limits>
#include <stdexcept>

namespace tyloi::weights {
struct RowReader::Source {
    std::vector<std::shared_ptr<encoding::TqTable>> tq;
    std::shared_ptr<const TqRead::Source> tq_rows;
    std::vector<std::shared_ptr<GgufRows>> gguf;
    std::vector<tensor::Tensor> dense;
    std::shared_ptr<const RowPacketRead::Source> dense_rows;
    std::int64_t rows;
    bool paired_tq = false;
};
struct RowReader::Impl {
    std::shared_ptr<const Source> source;
    std::shared_ptr<TqRead> tq;
    std::shared_ptr<GgufRead> gguf;
    std::shared_ptr<RowPacketRead> dense;
};
std::shared_ptr<const RowReader::Source> RowReader::source(std::vector<tensor::Tensor> tables,
                                                           std::int64_t rows_per_shard) {
    if (tables.empty())
        return {};
    bool tq = true, dense = true, gguf = true;
    for (const auto& table : tables) {
        const auto* rows = table.representation<Rows>();
        tq = tq && rows && bool(rows->tq());
        dense = dense && rows && rows->dense_source();
        gguf = gguf && rows && bool(rows->gguf());
    }
    if (!tq && !dense && !gguf)
        return {};
    if (rows_per_shard <= 0)
        throw std::invalid_argument("invalid row reader geometry");
    auto result = std::make_shared<Source>();
    result->rows = rows_per_shard;
    if (gguf) {
        for (std::size_t i = 0; i < tables.size(); ++i) {
            const auto& table = tables[i].representation<Rows>()->gguf();
            if (table->width() != tables.front().representation<Rows>()->gguf()->width() || table->rows() <= 0 ||
                table->rows() > rows_per_shard || (i + 1 < tables.size() && table->rows() != rows_per_shard))
                throw std::invalid_argument("GGUF row shard geometry differs");
            result->gguf.push_back(table);
        }
        return result;
    }
    if (dense) {
        for (std::size_t i = 0; i < tables.size(); ++i) {
            if (tables[i].size(1) != tables.front().size(1) ||
                tables[i].scalar_type() != tables.front().scalar_type() || tables[i].size(0) > rows_per_shard ||
                (i + 1 < tables.size() && tables[i].size(0) != rows_per_shard))
                throw std::invalid_argument("dense row shard geometry differs");
        }
        result->dense = std::move(tables);
        result->dense_rows = dense_row_packet_source(result->dense, rows_per_shard);
        return result;
    }
    for (const auto& table : tables) {
        const auto& rows = *table.representation<Rows>();
        if (rows.tq()) {
            result->paired_tq = result->paired_tq || rows.tq()->paired_rows();
            result->tq.push_back(rows.tq());
        }
    }
    if (!result->tq.empty())
        result->tq_rows = TqRead::source(result->tq, rows_per_shard);
    return result;
}
std::vector<std::pair<tensor::Device, std::size_t>> RowReader::stage_growth(const std::shared_ptr<const Source>& source,
                                                                            const std::vector<std::int64_t>& shape,
                                                                            const tensor::Device& device,
                                                                            std::size_t* pinned_bytes) {
    if (!source)
        throw std::invalid_argument("row reader requires a source");
    std::pair<std::size_t, std::size_t> bytes;
    if (!source->gguf.empty()) {
        bytes = cuda::gguf::row_stage_growth(source->gguf, source->rows, shape, device, pinned_bytes);
        return {{tensor::Device(tensor::kCPU), bytes.first}, {device, bytes.second}};
    }
    if (!source->dense.empty()) {
        auto output_shape = shape;
        output_shape.push_back(source->dense.front().size(1));
        const auto size =
            tensor::make_contiguous_view(nullptr, output_shape, source->dense.front().scalar_type(), device).nbytes();
        if (size > std::numeric_limits<std::size_t>::max() / 2)
            throw std::overflow_error("dense row stage host bytes overflow");
        // The reader's pageable packet and the stage's locked upload buffer coexist.
        if (pinned_bytes)
            *pinned_bytes = device.is_cuda() ? size : 0;
        return {{tensor::Device(tensor::kCPU), 2 * size}, {device, size}};
    }
    bytes = cuda::tq::row_stage_growth(source->tq, source->rows, shape, device, pinned_bytes);
    return {{tensor::Device(tensor::kCPU), bytes.first}, {device, bytes.second}};
}
RowReader::RowReader(std::shared_ptr<const Source> source) : impl_(std::make_unique<Impl>()) {
    if (!source)
        throw std::invalid_argument("row reader requires a source");
    impl_->source = std::move(source);
    if (impl_->source->tq_rows)
        impl_->tq = std::make_shared<TqRead>(impl_->source->tq_rows);
    if (!impl_->source->gguf.empty())
        impl_->gguf = std::make_shared<GgufRead>(impl_->source->gguf, impl_->source->rows);
    if (impl_->source->dense_rows)
        impl_->dense = std::make_shared<RowPacketRead>(impl_->source->dense_rows);
}
RowReader::~RowReader() = default;
bool RowReader::prefetch(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape, bool,
                         RowPrefetchGroup* group) {
    if (impl_->gguf)
        return impl_->gguf->issue(ids, shape, group);
    if (impl_->dense)
        return impl_->dense->issue(ids, shape, group);
    if (impl_->tq)
        return impl_->tq->issue(ids, shape, group);
    return false;
}
tensor::Tensor RowReader::collect(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape,
                                  const tensor::Device& device) {
    if (impl_->gguf) {
        auto* packet = device.is_cuda() && shape.size() > 1 && shape[1] > 8 ? cuda::eager_gguf_row_packet() : nullptr;
        return cuda::gguf::lookup_rows(impl_->source->gguf, impl_->source->rows, ids, shape, device, impl_->gguf,
                                       packet);
    }
    if (!impl_->source->dense.empty()) {
        auto transfer = stage(shape, device);
        transfer->upload(ids, shape);
        transfer->decode();
        return transfer->output();
    }
    std::size_t count = 1;
    for (auto extent : shape) {
        if (extent < 0 || (extent && count > std::numeric_limits<std::size_t>::max() / std::size_t(extent)))
            throw std::invalid_argument("invalid row reader shape");
        count *= std::size_t(extent);
    }
    if (count != ids.size())
        throw std::invalid_argument("row reader shape mismatch");
    // Paired PLE eagerly gathers all shards into one packet too. Falling back
    // to per-shard lookup creates a fresh reader/stage and synchronizes for
    // every touched shard, discarding this reader's reusable row cache.
    // Keep empty requests on the existing empty-output path.
    if (impl_->tq->matches(ids, shape) || (count && impl_->source->paired_tq)) {
        auto transfer = stage(shape, device);
        transfer->upload(ids, shape);
        transfer->decode();
        return transfer->output();
    }
    impl_->tq->clear();
    auto output = cuda::tq::lookup_rows(impl_->source->tq, impl_->source->rows, ids, device);
    auto result_shape = shape;
    result_shape.push_back(impl_->source->tq.front()->width());
    return output.dense().reshape(result_shape);
}
std::shared_ptr<RowStage> RowReader::stage(const std::vector<std::int64_t>& shape, const tensor::Device& device) {
    if (impl_->gguf)
        return cuda::gguf::make_row_stage(impl_->source->gguf, impl_->source->rows, shape, device, impl_->gguf);
    if (!impl_->source->dense.empty())
        return cuda::make_dense_row_stage(impl_->source->dense, impl_->source->rows, shape, device, impl_->dense);
    std::shared_ptr<RowStage> result;
    result = cuda::tq::make_row_stage(impl_->source->tq, impl_->source->rows, shape, device, impl_->tq);
    return result;
}
} // namespace tyloi::weights
