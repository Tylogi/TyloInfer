#include "rows.h"
#include "backend.h"

#include "env.h"
#include "engine/backends/cuda/ops/row_stage.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/weights/tables/rows.h"
#include "engine/backends/cuda/executor/residency/tq/device.h"
#include "engine/backends/cuda/native/memory.h"

#include <algorithm>
#include <atomic>
#include <climits>
#include <cstring>
#include <cstdio>
#include <stdexcept>
#include <utility>

namespace tyloi::cuda::tq {

namespace {

void status(int code) {
    if (code < 0)
        throw std::invalid_argument("invalid TQ CUDA projection arguments");
    if (code >= 1000) {
        throw std::runtime_error("TQ cuBLAS status " + std::to_string(code - 1000));
    }
    TYLOINFER_CUDA_CHECK(static_cast<cudaError_t>(code));
}

std::size_t segment_for(const tyloi::TqTable& table, std::uint64_t row) {
    std::size_t segment = 0;
    while (segment + 1 < table.segment_count() && table.segment_end(segment) <= row) {
        ++segment;
    }
    return segment;
}

::tyloi::DenseTensor lookup_tq_rows(const tyloi::TqTable& table, const std::int64_t* ids, std::size_t count,
                                    const ::tyloi::Device& device) {
    if (!device.is_cuda() || !count || !ids) {
        throw std::invalid_argument("TQ table lookup requires CUDA and row IDs");
    }
    if (table.paired_rows()) {
        // Use the same complete-ring staging path for eager and prefetched
        // lookups, including odd rows and graph replay.
        // The lightweight table copy retains readers, without copying weights.
        const std::vector<std::shared_ptr<tyloi::TqTable>> tables{std::make_shared<tyloi::TqTable>(table)};
        const std::vector<std::int64_t> shape{static_cast<std::int64_t>(count)};
        const std::vector<std::int64_t> logical(ids, ids + count);
        auto reader = std::make_shared<weights::TqRead>(weights::TqRead::source(tables, table.rows()));
        auto stage = make_row_stage(tables, table.rows(), shape, device, std::move(reader));
        stage->upload(logical, shape);
        stage->decode();
        return stage->output().dense();
    }
    std::vector<std::int64_t> selected(ids, ids + count);
    std::sort(selected.begin(), selected.end());
    selected.erase(std::unique(selected.begin(), selected.end()), selected.end());
    if (selected.front() < 0 || std::uint64_t(selected.back()) >= table.rows()) {
        throw std::out_of_range("TQ table lookup row is out of bounds");
    }
    // Read each compressed row once, coalescing adjacent rows before restoring
    // the caller's order on GPU.
    const MfqCudaGuard guard(device);
    const auto gather = [&](std::size_t segment, std::size_t begin, std::size_t end) {
        const auto start = segment ? table.segment_end(segment - 1) : 0;
        std::vector<std::vector<std::uint8_t>> pieces;
        for (auto run = begin; run < end;) {
            auto next = run + 1;
            while (next < end && selected[next] == selected[next - 1] + 1)
                ++next;
            pieces.push_back(table.segment(segment).slice_rows(selected[run] - start, selected[next - 1] + 1 - start));
            run = next;
        }
        return to_device_tq(tyloi::join_rows(pieces), table.width(), device.index);
    };
    const auto first = segment_for(table, selected.front());
    const auto last = segment_for(table, selected.back());
    if (first == last) {
        const auto weight = gather(first, 0, selected.size());
        if (selected.size() != count || !std::equal(selected.begin(), selected.end(), ids)) {
            std::vector<std::int64_t> inverse;
            inverse.reserve(count);
            for (std::size_t i = 0; i < count; ++i) {
                inverse.push_back(std::lower_bound(selected.begin(), selected.end(), ids[i]) - selected.begin());
            }
            const auto index = ::tyloi::cuda::from_blob(inverse.data(), {static_cast<std::int64_t>(count)},
                                                        ::tyloi::TensorOptions().dtype(::tyloi::kInt64))
                                   .clone()
                                   .to(device, false, false);
            return tyloi::cuda::tq::embedding(weight, index);
        }
        if (count > 65535) {
            return tyloi::cuda::tq::embedding(
                weight, ::tyloi::cuda::arange(count, weight.image().options().dtype(::tyloi::kInt64)));
        }
        auto result = ::tyloi::cuda::empty({static_cast<std::int64_t>(count), table.width()},
                                           weight.image().options().dtype(::tyloi::kFloat16));
        status(mfq_tq_embedding(tyloi::cuda::tq::view(weight), nullptr, static_cast<int>(count), result.data_ptr(), 0,
                                mfq_current_cuda_stream()));
        return result;
    }
    auto result = ::tyloi::cuda::empty({static_cast<std::int64_t>(selected.size()), table.width()},
                                       ::tyloi::TensorOptions().device(device).dtype(::tyloi::kFloat16));
    std::size_t begin = 0;
    for (std::size_t segment = 0; segment < table.segment_count() && begin < selected.size(); ++segment) {
        const auto end = std::lower_bound(selected.begin() + begin, selected.end(), table.segment_end(segment),
                                          [](auto row, auto limit) { return std::cmp_less(row, limit); }) -
                         selected.begin();
        if (std::size_t(end) > begin) {
            const auto weight = gather(segment, begin, end);
            const auto rows = end - begin;
            if (rows > 65535) {
                const auto index = ::tyloi::cuda::arange(rows, weight.image().options().dtype(::tyloi::kInt64));
                result.slice(0, begin, end).copy_(tyloi::cuda::tq::embedding(weight, index));
            } else {
                status(mfq_tq_embedding(tyloi::cuda::tq::view(weight), nullptr, static_cast<int>(rows),
                                        static_cast<std::uint8_t*>(result.data_ptr()) +
                                            begin * table.width() * sizeof(std::uint16_t),
                                        0, mfq_current_cuda_stream()));
            }
        }
        begin = end;
    }
    if (selected.size() != count || !std::equal(selected.begin(), selected.end(), ids)) {
        std::vector<std::int64_t> inverse;
        inverse.reserve(count);
        for (std::size_t i = 0; i < count; ++i) {
            inverse.push_back(std::lower_bound(selected.begin(), selected.end(), ids[i]) - selected.begin());
        }
        const auto index = ::tyloi::cuda::from_blob(inverse.data(), {static_cast<std::int64_t>(count)},
                                                    ::tyloi::TensorOptions().dtype(::tyloi::kInt64))
                               .clone()
                               .to(device, false, false);
        return result.index_select(0, index);
    }
    return result;
}

} // namespace

::tyloi::Tensor lookup_rows(const tyloi::TqTable& table, const std::int64_t* ids, std::size_t count,
                            const ::tyloi::Device& device) {
    return std::make_shared<::tyloi::DenseTensor>(lookup_tq_rows(table, ids, count, device));
}

::tyloi::Tensor lookup_rows(const tyloi::TqTable& table, const ::tyloi::Tensor& input) {
    const auto& ids = input.dense();
    auto host = ids.contiguous().cpu().to(::tyloi::kInt64);
    auto shape = ids.sizes().vec();
    shape.push_back(table.width());
    if (!ids.numel())
        return std::make_shared<::tyloi::DenseTensor>(
            ::tyloi::cuda::empty(shape, ids.options().dtype(::tyloi::kFloat16)));
    return std::make_shared<::tyloi::DenseTensor>(
        lookup_tq_rows(table, host.data_ptr<std::int64_t>(), host.numel(), ids.device()).reshape(shape));
}

::tyloi::Tensor lookup_rows(const std::vector<std::shared_ptr<tyloi::TqTable>>& tables, std::int64_t rows_per_shard,
                            const std::vector<std::int64_t>& ids, const ::tyloi::Device& device) {
    if (tables.empty() || !tables.front() || rows_per_shard < 1 || !device.is_cuda()) {
        throw std::invalid_argument("invalid TQ table shard geometry");
    }
    const auto columns = tables.front()->width();
    for (const auto& table : tables) {
        if (!table || table->width() != columns) {
            throw std::invalid_argument("TQ table shard widths differ");
        }
    }
    static std::atomic<bool> reported{false};
    if (tyloi::cuda::env_lookup("TYLOINFER_TQ_PROFILE_CACHE") && !reported.exchange(true)) {
        std::fprintf(stderr, "tq_table_shards_dispatch enabled=1 shards=%zu lookups=%zu width=%lld CPU_ids=1\n",
                     tables.size(), ids.size(), static_cast<long long>(columns));
    }
    const MfqCudaGuard guard(device);
    auto result = ::tyloi::cuda::empty({static_cast<std::int64_t>(ids.size()), columns},
                                       ::tyloi::TensorOptions().device(device).dtype(::tyloi::kFloat16));
    std::vector<std::vector<std::int64_t>> local(tables.size()), positions(tables.size());
    for (std::size_t index = 0; index < ids.size(); ++index) {
        if (ids[index] < 0 || std::uint64_t(ids[index] / rows_per_shard) >= tables.size()) {
            throw std::out_of_range("TQ embedding shard ID is out of bounds");
        }
        const auto shard = ids[index] / rows_per_shard;
        local[shard].push_back(ids[index] % rows_per_shard);
        positions[shard].push_back(static_cast<std::int64_t>(index));
    }
    for (std::size_t shard = 0; shard < tables.size(); ++shard) {
        if (local[shard].empty())
            continue;
        const auto values = lookup_tq_rows(*tables[shard], local[shard].data(), local[shard].size(), device);
        const auto index =
            ::tyloi::cuda::from_blob(positions[shard].data(), {static_cast<std::int64_t>(positions[shard].size())},
                                     ::tyloi::TensorOptions().dtype(::tyloi::kInt64))
                .clone()
                .to(device, false, false);
        result.index_copy_(0, index, values);
    }
    return std::make_shared<::tyloi::DenseTensor>(std::move(result));
}

namespace {

struct TqStageLayout {
    std::int64_t count = 1, columns = 0;
    std::size_t image_stride = 0, images_offset = 0, bytes = 0;
};

TqStageLayout tq_stage_layout(const std::vector<std::shared_ptr<tyloi::TqTable>>& tables, std::int64_t rows_per_shard,
                              const std::vector<std::int64_t>& shape, const ::tyloi::Device& device) {
    if (tables.empty() || !tables[0] || rows_per_shard < 1 || !device.is_cuda())
        throw std::invalid_argument("invalid TQ row stage geometry");
    TqStageLayout layout;
    for (const auto size : shape) {
        if (size < 1 || layout.count > INT_MAX / size)
            throw std::overflow_error("TQ row stage shape exceeds bounds");
        layout.count *= size;
    }
    layout.columns = tables[0]->width();
    for (const auto& table : tables) {
        if (!table || table->width() != layout.columns)
            throw std::invalid_argument("TQ row stage table widths differ");
        layout.image_stride = std::max(layout.image_stride, table->row_image_bytes_bound());
    }
    if (layout.columns > INT_MAX || std::uint64_t(layout.count) > (SIZE_MAX - 7) / sizeof(TrellisProjectionView))
        throw std::overflow_error("TQ row stage metadata exceeds bounds");
    layout.images_offset = (std::size_t(layout.count) * sizeof(TrellisProjectionView) + 7) & ~std::size_t(7);
    if (std::uint64_t(layout.count) > (SIZE_MAX - layout.images_offset) / layout.image_stride)
        throw std::overflow_error("TQ row stage packet exceeds bounds");
    layout.bytes = layout.images_offset + std::size_t(layout.count) * layout.image_stride;
    if (layout.bytes > INT64_MAX)
        throw std::overflow_error("TQ row stage packet exceeds tensor limits");
    return layout;
}

class TqRowStage final : public RowStage {
    tyloi::cuda::RowStageFence fence_;
    std::shared_ptr<weights::TqRead> read_;
    std::vector<std::int64_t> shape_;
    std::int64_t count_ = 1, columns_ = 0;
    std::size_t image_stride_ = 0, images_offset_ = 0, bytes_ = 0;
    ::tyloi::Device device_;
    std::shared_ptr<tyloi::cuda::Context> context_;
    std::unique_ptr<tyloi::cuda::RowStageStorage> host_;
    ::tyloi::DenseTensor packet_;
    ::tyloi::Tensor output_;
    std::uint8_t* packet_address_ = nullptr;
    bool mapped_ = false;
    std::vector<MfqCudaStream> streams_;

    void retain_stream() {
        const auto stream = mfq_get_current_cuda_stream(device_.index);
        if (std::none_of(streams_.begin(), streams_.end(),
                         [&](const auto& candidate) { return candidate.stream() == stream.stream(); })) {
            streams_.push_back(stream);
        }
    }
    TrellisProjectionView pack_row(const std::vector<std::uint8_t>& wire, std::size_t slot) {
        const tyloi::TqLayout layout(wire.data(), wire.size());
        const auto image = tq_image(wire, layout);
        if (layout.rows != 1 || columns_ > layout.width || image.size() > image_stride_) {
            throw std::invalid_argument("TQ stage row exceeds its prepared layout");
        }
        const auto offset = images_offset_ + slot * image_stride_;
        std::memcpy(static_cast<std::uint8_t*>(host_->data()) + offset, image.data(), image.size());
        auto* address = packet_address_ + offset;
        const auto words = (layout.packed + 3) & ~std::size_t(3);
        int gslog = 0;
        for (auto gs = layout.gs; gs > 1; gs >>= 1)
            ++gslog;
        return {reinterpret_cast<const std::uint32_t*>(address + words),
                reinterpret_cast<const std::uint64_t*>(address + 64),
                address + layout.scales,
                address + words + layout.packed_bytes,
                nullptr,
                1,
                int(layout.width),
                int(columns_),
                gslog,
                int(layout.columns)};
    }

    TrellisProjectionView row_view(const weights::TqRow& row, std::size_t slot) const {
        auto* address = packet_address_ + images_offset_ + slot * image_stride_;
        int gslog = 0;
        for (auto gs = row.group; gs > 1; gs >>= 1)
            ++gslog;
        return {reinterpret_cast<const std::uint32_t*>(address + row.image.packed_offset),
                reinterpret_cast<const std::uint64_t*>(address + 64),
                address + 72,
                address + row.image.relative_offset,
                nullptr,
                1,
                int(row.width),
                int(columns_),
                gslog,
                int(row.column_scales),
                int(row.column_offset)};
    }

  public:
    TqRowStage(const std::vector<std::shared_ptr<tyloi::TqTable>>& tables, std::int64_t rows_per_shard,
               std::vector<std::int64_t> shape, const ::tyloi::Device& device, std::shared_ptr<weights::TqRead> read)
        : read_(std::move(read)), shape_(std::move(shape)), device_(device) {
        const auto layout = tq_stage_layout(tables, rows_per_shard, shape_, device_);
        if (!read_ || read_->stride() != layout.image_stride)
            throw std::invalid_argument("TQ stage reader layout differs");
        count_ = layout.count;
        columns_ = layout.columns;
        image_stride_ = layout.image_stride;
        images_offset_ = layout.images_offset;
        bytes_ = layout.bytes;
        const MfqCudaGuard guard(device);
        context_ = tyloi::cuda::default_context(device_.index);
        retain_stream();
        int can_map = 0;
        TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device.index));
        const auto* setting = tyloi::cuda::env_lookup("TYLOINFER_PLE_MAPPED_ROWS");
        mapped_ = can_map && (setting ? setting[0] == '1' : bytes_ <= 16u * 1024);
        host_ = std::make_unique<tyloi::cuda::RowStageStorage>(bytes_, mapped_);
        if (mapped_) {
            void* address = nullptr;
            const auto error = cudaHostGetDevicePointer(&address, host_->data(), 0);
            if (error == cudaErrorNotSupported || error == cudaErrorInvalidValue) {
                (void)cudaGetLastError();
                mapped_ = false;
            } else {
                TYLOINFER_CUDA_CHECK(error);
                packet_address_ = static_cast<std::uint8_t*>(address);
            }
        }
        const auto options = ::tyloi::TensorOptions().device(device).dtype(::tyloi::kFloat16);
        if (!mapped_) {
            packet_ = ::tyloi::cuda::empty({static_cast<std::int64_t>(bytes_)}, options.dtype(::tyloi::kUInt8));
            packet_address_ = packet_.data_ptr<std::uint8_t>();
        }
        auto output_shape = shape_;
        output_shape.push_back(columns_);
        output_ = ::tyloi::cuda::empty(output_shape, options);
        std::memset(host_->data(), 0, bytes_);
        const auto zero_width = (std::uint64_t(columns_) + 255) & ~std::uint64_t(255);
        if (zero_width > INT_MAX) {
            throw std::overflow_error("TQ row stage padding exceeds CUDA limits");
        }
        std::vector<std::uint8_t> zero(72 + zero_width / 32 + zero_width / 8);
        std::memcpy(zero.data(), "RTRELL05", 8);
        tyloi::TqLayout::integer(zero.data() + 8, 5, 4);
        tyloi::TqLayout::integer(zero.data() + 12, 1, 4);
        tyloi::TqLayout::integer(zero.data() + 16, zero_width, 4);
        tyloi::TqLayout::integer(zero.data() + 24, 16, 4);
        tyloi::TqLayout::integer(zero.data() + 28, zero_width / 8, 4);
        const auto view = pack_row(zero, 0);
        auto* views = static_cast<TrellisProjectionView*>(host_->data());
        std::fill_n(views, count_, view);
        try {
            output_.dense().zero_();
            if (!mapped_)
                TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(packet_address_, host_->data(), bytes_, cudaMemcpyHostToDevice,
                                                     mfq_current_cuda_stream()));
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
        } catch (...) {
            tyloi::cuda::RowStageStorage::retire_streams(*context_, host_, output_, packet_, fence_, streams_,
                                                         std::current_exception());
            throw;
        }
    }

    ~TqRowStage() override {
        tyloi::cuda::RowStageStorage::retire_streams(*context_, host_, output_, packet_, fence_, streams_);
    }
    const ::tyloi::Tensor& output() const override { return output_; }
    bool mapped_rows() const override { return mapped_; }
    void upload(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) override {
        if (shape != shape_ || ids.size() != std::size_t(count_)) {
            throw std::invalid_argument("TQ stage upload shape changed");
        }
        const MfqCudaGuard guard(device_);
        fence_.before_write();
        retain_stream();
        auto* images = static_cast<std::uint8_t*>(host_->data()) + images_offset_;
        const auto selection = read_->collect(ids, shape, images, bytes_ - images_offset_);
        std::vector<TrellisProjectionView> unique;
        unique.reserve(selection.rows.size());
        for (const auto& row : selection.rows)
            unique.push_back(row_view(row, unique.size()));
        auto* views = static_cast<TrellisProjectionView*>(host_->data());
        for (std::size_t i = 0; i < ids.size(); ++i)
            views[i] = unique[selection.inverse[i]];
        if (!mapped_) {
            mfq_cuda_record_stream(packet_, mfq_get_current_cuda_stream(device_.index));
            fence_.begin_transfer(mfq_current_cuda_stream());
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(packet_address_, host_->data(),
                                                 images_offset_ + unique.size() * image_stride_, cudaMemcpyHostToDevice,
                                                 mfq_current_cuda_stream()));
            fence_.record_transfer(mfq_current_cuda_stream());
        }
    }
    void decode() override {
        const MfqCudaGuard guard(device_);
        retain_stream();
        const auto stream = mfq_get_current_cuda_stream(device_.index);
        const auto capture = fence_.join(stream.stream());
        mfq_cuda_record_stream(output_.dense(), stream);
        if (packet_.defined()) {
            mfq_cuda_record_stream(packet_, stream);
        }
        status(mfq_tq_embedding_rows(reinterpret_cast<const TrellisProjectionView*>(packet_address_), int(count_),
                                     int(columns_), output_.dense().data_ptr(), 0, stream.stream()));
        fence_.record_consumer(stream.stream(), capture);
    }
    void upload_graph(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) override {
        const MfqCudaGuard guard(device_);
        fence_.owner_fenced();
        upload(ids, shape);
    }
};

} // namespace

std::pair<std::size_t, std::size_t> row_stage_growth(const std::vector<std::shared_ptr<tyloi::TqTable>>& tables,
                                                     std::int64_t rows_per_shard,
                                                     const std::vector<std::int64_t>& shape,
                                                     const ::tyloi::Device& device, std::size_t* pinned_bytes) {
    const auto layout = tq_stage_layout(tables, rows_per_shard, shape, device);
    if (std::uint64_t(layout.count) > SIZE_MAX / std::uint64_t(layout.columns) / sizeof(std::uint16_t))
        throw std::overflow_error("TQ row stage output exceeds bounds");
    const auto output = std::size_t(layout.count) * std::size_t(layout.columns) * sizeof(std::uint16_t);
    const auto image_bytes = layout.bytes - layout.images_offset;
    const auto pending =
        image_bytes <= weights::row_prefetch_limit &&
                std::all_of(tables.begin(), tables.end(), [](const auto& table) { return table->parallel_reads(); })
            ? image_bytes
            : 0;
    if (output > SIZE_MAX - layout.bytes || pending > SIZE_MAX - layout.bytes)
        throw std::overflow_error("TQ row stage bytes exceed bounds");
    if (pinned_bytes)
        *pinned_bytes = layout.bytes;
    // Mapping can fail after the host allocation and requires a device packet.
    return {layout.bytes + pending, output + layout.bytes};
}

std::shared_ptr<RowStage> make_row_stage(const std::vector<std::shared_ptr<tyloi::TqTable>>& tables,
                                         std::int64_t rows_per_shard, const std::vector<std::int64_t>& shape,
                                         const ::tyloi::Device& device, std::shared_ptr<weights::TqRead> read) {
    return std::make_shared<TqRowStage>(tables, rows_per_shard, shape, device, std::move(read));
}

} // namespace tyloi::cuda::tq
