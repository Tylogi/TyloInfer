#include "engine/weights/tables/rows.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/backends/metal/ops/gguf/mlx_gguf.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/backends/metal/ops/tq_rows.h"
#include "engine/ops/ops.h"

#include <mlx/mlx.h>
#include <algorithm>
#include <climits>
#include <cctype>
#include <limits>
#include <stdexcept>
#include <utility>

namespace tyloi::weights {
namespace {
std::size_t multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("Metal row stage size overflow");
    return a * b;
}
std::size_t add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::overflow_error("Metal row stage size overflow");
    return a + b;
}
std::size_t count_rows(const std::vector<std::int64_t>& shape) {
    std::size_t count = 1;
    for (auto size : shape) {
        if (size <= 0)
            throw std::invalid_argument("invalid Metal row stage shape");
        count = multiply(count, std::size_t(size));
    }
    if (count > INT_MAX)
        throw std::overflow_error("Metal row stage count exceeds int32");
    return count;
}
} // namespace

struct RowReader::Source {
    enum class Kind { dense, tq, gguf } kind;
    std::vector<tensor::Tensor> tables;
    std::int64_t rows;
};

std::shared_ptr<const RowReader::Source> RowReader::source(std::vector<tensor::Tensor> tables, std::int64_t rows) {
    if (tables.empty())
        return {};
    const auto* first = tables.front().representation<Rows>();
    if (!first)
        return {};
    Source::Kind kind;
    if (first->dense_source())
        kind = Source::Kind::dense;
    else if (first->tq())
        kind = Source::Kind::tq;
    else if (first->gguf())
        kind = Source::Kind::gguf;
    else
        return {};
    if (rows <= 0 || first->size(1) <= 0 || first->size(1) > INT_MAX)
        throw std::invalid_argument("invalid row reader geometry");
    for (std::size_t i = 0; i < tables.size(); ++i) {
        const auto* table = tables[i].representation<Rows>();
        if (!table || (kind == Source::Kind::dense && !table->dense_source()) ||
            (kind == Source::Kind::tq && !table->tq()) ||
            (kind == Source::Kind::gguf &&
             (!table->gguf() || table->gguf()->staged_type() != first->gguf()->staged_type())) ||
            tables[i].dim() != 2 || tables[i].size(1) != tables.front().size(1) ||
            tables[i].scalar_type() != tables.front().scalar_type() || tables[i].size(0) > rows ||
            (i + 1 < tables.size() && tables[i].size(0) != rows))
            throw std::invalid_argument("Metal row shard geometry differs");
        if (table->tq() && table->tq()->paired_rows())
            throw std::invalid_argument("paired-row TQ PLE requires the CUDA row backend");
    }
    return std::make_shared<Source>(Source{kind, std::move(tables), rows});
}

std::vector<std::pair<tensor::Device, std::size_t>> RowReader::stage_growth(const std::shared_ptr<const Source>& source,
                                                                            const std::vector<std::int64_t>& shape,
                                                                            const tensor::Device& device,
                                                                            std::size_t* pinned_bytes) {
    if (!source || device != tensor::Device(tensor::DeviceType::metal))
        throw std::invalid_argument("invalid Metal row stage source");
    const auto count = count_rows(shape);
    const auto& first = source->tables.front();
    const auto output = multiply(multiply(count, std::size_t(first.size(1))), tensor::scalar_size(first.scalar_type()));
    std::size_t host = output, packed = 0;
    if (source->kind != Source::Kind::dense) {
        std::size_t bound = 0;
        for (const auto& table : source->tables) {
            const auto* rows = table.representation<Rows>();
            if (rows->tq())
                bound = std::max(bound, multiply(rows->tq()->row_image_bytes_bound(), 6));
            if (rows->gguf())
                bound = std::max(bound, std::size_t(rows->gguf()->staged_row_bytes()));
        }
        packed = multiply(count, bound);
        host = add(packed, bound);
    }
    // Stable destination, decoded temporary and selected packed inputs coexist.
    const auto device_bytes = add(multiply(output, 2), packed);
    if (pinned_bytes)
        *pinned_bytes = 0;
    return {{tensor::Device(tensor::kCPU), host}, {device, device_bytes}};
}

namespace {
struct HostRows {
    std::vector<std::byte> dense;
    metal::MlxTqRowBatch tq;
};
HostRows read_rows(const std::shared_ptr<const RowReader::Source>& source, const std::vector<std::int64_t>& ids) {
    const auto count = ids.size();
    const auto width = source->tables.front().size(1);
    metal::MlxTqRowBatch tq;
    std::vector<std::byte> dense;
    if (source->kind == RowReader::Source::Kind::dense)
        dense.resize(
            multiply(multiply(count, std::size_t(width)), tensor::scalar_size(source->tables.front().scalar_type())));
    if (source->kind == RowReader::Source::Kind::gguf)
        dense.resize(
            multiply(count, std::size_t(source->tables.front().representation<Rows>()->gguf()->staged_row_bytes())));
    std::vector<std::vector<Rows::Row>> reads(source->tables.size());
    std::vector<std::vector<encoding::ReadSpan>> packed_reads(source->tables.size());
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto id = ids[i];
        if (id < 0 || std::uint64_t(id / source->rows) >= source->tables.size())
            throw std::out_of_range("Metal row shard id is out of bounds");
        const auto shard = std::size_t(id / source->rows);
        const auto row = id % source->rows;
        const auto& table = source->tables[shard];
        if (row >= table.size(0))
            throw std::out_of_range("Metal row id is out of bounds");
        const auto* rows = table.representation<Rows>();
        if (source->kind == RowReader::Source::Kind::dense) {
            reads[shard].emplace_back(
                row, dense.data() + i * std::size_t(width) * tensor::scalar_size(source->tables.front().scalar_type()));
        } else if (source->kind == RowReader::Source::Kind::tq) {
            auto image = rows->tq()->slice_rows(row, row + 1);
            metal::MlxMappedTqRows(image, int(width)).append_row(0, tq);
        } else if (source->kind == RowReader::Source::Kind::gguf) {
            const auto& table = *rows->gguf();
            const auto bytes = std::size_t(table.staged_row_bytes());
            packed_reads[shard].push_back({std::uint64_t(row) * table.row_bytes(), dense.data() + i * bytes, bytes});
        }
    }
    for (std::size_t i = 0; i < reads.size(); ++i)
        if (!reads[i].empty())
            source->tables[i].representation<Rows>()->read_rows(reads[i]);
    for (std::size_t i = 0; i < packed_reads.size(); ++i)
        if (!packed_reads[i].empty())
            source->tables[i].representation<Rows>()->gguf()->read_staged_rows(packed_reads[i]);
    return {std::move(dense), std::move(tq)};
}
tensor::Tensor decode_rows(const std::shared_ptr<const RowReader::Source>& source,
                           const std::vector<std::int64_t>& shape, HostRows& packet) {
    auto dimensions = shape;
    dimensions.push_back(source->tables.front().size(1));
    tensor::Tensor values;
    if (source->kind == RowReader::Source::Kind::dense) {
        values = metal::copy_from_host(packet.dense.data(), dimensions, source->tables.front().scalar_type());
    } else {
        mlx::core::array decoded = [&] {
            if (source->kind == RowReader::Source::Kind::tq)
                return packet.tq.decode();
            const auto& table = *source->tables.front().representation<Rows>()->gguf();
            if (table.staged_type() == GGML_TYPE_F16)
                return metal::as_array(metal::copy_from_host(packet.dense.data(), dimensions, tensor::kFloat16));
            std::string dtype = "GGUF_";
            for (const auto c : std::string_view(ggml_type_name(table.staged_type())))
                dtype.push_back(char(std::toupper(static_cast<unsigned char>(c))));
            const auto bytes =
                std::span(reinterpret_cast<const std::uint8_t*>(packet.dense.data()), packet.dense.size());
            return metal::MlxGgufWeight::from_bytes(dtype, bytes, {int(count_rows(shape)), int(table.width())})
                .dequantize();
        }();
        mlx::core::Shape dimensions_mlx;
        for (auto extent : dimensions) {
            if (extent > INT_MAX)
                throw std::overflow_error("Metal row stage dimension exceeds int32");
            dimensions_mlx.push_back(int(extent));
        }
        values = metal::tensor(mlx::core::contiguous(mlx::core::reshape(decoded, dimensions_mlx)));
    }
    return values;
}

class MetalRowRead {
  public:
    explicit MetalRowRead(std::shared_ptr<const RowReader::Source> source) : source_(std::move(source)) {}
    ~MetalRowRead() { clear(); }
    bool issue(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape, RowPrefetchGroup* group) {
        if (ids.size() != count_rows(shape))
            throw std::invalid_argument("Metal row prefetch shape differs");
        if (pending_.valid() && ids == ids_ && shape == shape_)
            return true;
        if (group)
            group->require_new_reader(this);
        clear();
        const auto growth = RowReader::stage_growth(source_, shape, tensor::Device(tensor::DeviceType::metal));
        if (growth.front().second > row_prefetch_limit)
            return false;
        std::packaged_task<HostRows()> job([source = source_, ids] { return read_rows(source, ids); });
        auto pending = job.get_future();
        submit_row_prefetch(this, std::packaged_task<void()>(std::move(job)), group);
        pending_ = std::move(pending);
        ids_ = ids;
        shape_ = shape;
        return true;
    }
    HostRows collect(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) {
        if (pending_.valid() && ids == ids_ && shape == shape_) {
            auto pending = std::move(pending_);
            ids_.clear();
            shape_.clear();
            return pending.get();
        }
        clear();
        return read_rows(source_, ids);
    }

  private:
    void clear() {
        if (pending_.valid())
            pending_.wait();
        pending_ = {};
        ids_.clear();
        shape_.clear();
    }
    std::shared_ptr<const RowReader::Source> source_;
    std::vector<std::int64_t> ids_, shape_;
    std::future<HostRows> pending_;
};

class MetalRowStage final : public RowStage {
  public:
    MetalRowStage(std::shared_ptr<const RowReader::Source> source, std::vector<std::int64_t> shape,
                  tensor::Device device, std::shared_ptr<MetalRowRead> reader)
        : reader_(std::move(reader)), source_(std::move(source)), shape_(std::move(shape)), count_(count_rows(shape_)) {
        if (!source_ || device != tensor::Device(tensor::DeviceType::metal))
            throw std::invalid_argument("invalid Metal row stage");
        auto dimensions = shape_;
        dimensions.push_back(source_->tables.front().size(1));
        output_ =
            ops::zeros(dimensions, tensor::TensorOptions().device(device).dtype(source_->tables.front().scalar_type()));
    }
    const tensor::Tensor& output() const override { return output_; }
    bool mapped_rows() const override { return false; }
    void upload(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) override {
        if (shape != shape_ || ids.size() != count_)
            throw std::invalid_argument("Metal row upload shape differs");
        packet_ = reader_->collect(ids, shape);
        ready_ = true;
    }
    void decode() override {
        if (!ready_)
            throw std::logic_error("Metal row stage has no prepared rows");
        auto values = decode_rows(source_, shape_, packet_);
        // Write through the original backing so every stage-output alias remains valid.
        ops::copy_into(output_, values);
        packet_ = {};
        ready_ = false;
    }

  private:
    std::shared_ptr<MetalRowRead> reader_;
    std::shared_ptr<const RowReader::Source> source_;
    std::vector<std::int64_t> shape_;
    std::size_t count_;
    tensor::Tensor output_;
    HostRows packet_;
    bool ready_ = false;
};
} // namespace

struct RowReader::Impl {
    std::shared_ptr<const Source> source;
    std::shared_ptr<MetalRowRead> reader;
};

RowReader::RowReader(std::shared_ptr<const Source> source) : impl_(std::make_unique<Impl>()) {
    if (!source)
        throw std::invalid_argument("row reader requires a source");
    impl_->source = std::move(source);
    impl_->reader = std::make_shared<MetalRowRead>(impl_->source);
}
RowReader::~RowReader() = default;
bool RowReader::prefetch(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape, bool,
                         RowPrefetchGroup* group) {
    return impl_->reader->issue(ids, shape, group);
}
tensor::Tensor RowReader::collect(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape,
                                  const tensor::Device& device) {
    if (device != tensor::Device(tensor::DeviceType::metal) || ids.size() != count_rows(shape))
        throw std::invalid_argument("invalid Metal row lookup geometry");
    auto packet = impl_->reader->collect(ids, shape);
    return decode_rows(impl_->source, shape, packet);
}
std::shared_ptr<RowStage> RowReader::stage(const std::vector<std::int64_t>& shape, const tensor::Device& device) {
    return std::make_shared<MetalRowStage>(impl_->source, shape, device, impl_->reader);
}

} // namespace tyloi::weights
