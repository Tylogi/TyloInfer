#include "engine/backends/cuda/ops/gguf/rows.h"
#include "backend.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/weights/memory.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/row_stage.h"
#include "engine/weights/tables/rows.h"

#include <algorithm>
#include <climits>
#include <cstring>
#include <limits>
#include <stdexcept>

namespace tyloi::cuda::gguf {
namespace {
using Tables = std::vector<std::shared_ptr<weights::GgufRows>>;

struct Layout {
    std::int64_t count = 1, width = 0;
    std::size_t stride = 0, offset = 0, bytes = 0, payload = 0, output = 0;
};

Layout layout(const Tables& tables, std::int64_t rows, const std::vector<std::int64_t>& shape, tensor::Device device) {
    if (tables.empty() || !tables.front() || rows <= 0 || (!device.is_cpu() && !device.is_cuda()))
        throw std::invalid_argument("invalid GGUF row stage");
    Layout result;
    for (const auto extent : shape) {
        if (extent <= 0 || result.count > INT64_MAX / extent)
            throw std::overflow_error("invalid GGUF row stage shape");
        result.count *= extent;
    }
    result.width = tables.front()->width();
    if (result.width <= 0)
        throw std::invalid_argument("invalid GGUF row width");
    for (std::size_t i = 0; i < tables.size(); ++i) {
        const auto& table = tables[i];
        if (!table || table->width() != result.width || table->rows() <= 0 || table->rows() > rows ||
            (i + 1 < tables.size() && table->rows() != rows))
            throw std::invalid_argument("invalid GGUF row shard geometry");
        if (!table->staged_row_bytes() || table->staged_row_bytes() > SIZE_MAX - 7)
            throw std::overflow_error("GGUF staged row size exceeds bounds");
        result.stride = std::max(result.stride, std::size_t(table->staged_row_bytes()));
    }
    result.stride = (result.stride + 7) & ~std::size_t(7);
    const auto count = std::size_t(result.count);
    if (count > SIZE_MAX / sizeof(StagedRow) || count > SIZE_MAX / result.stride)
        throw std::overflow_error("GGUF row stage packet exceeds bounds");
    result.offset = count * sizeof(StagedRow);
    result.payload = count * result.stride;
    if (result.payload > SIZE_MAX - result.offset || result.offset + result.payload > INT64_MAX)
        throw std::overflow_error("GGUF row stage packet exceeds tensor limits");
    result.bytes = result.offset + result.payload;
    auto output_shape = shape;
    output_shape.push_back(result.width);
    result.output = tensor::make_contiguous_view(nullptr, output_shape,
                                                 device.is_cuda() ? tensor::kFloat16 : tensor::kFloat32, device)
                        .nbytes();
    if (device.is_cuda() && result.count > (INT64_MAX - 255) / result.width)
        throw std::overflow_error("GGUF row stage kernel geometry exceeds bounds");
    return result;
}

void validate_ids(const Tables& tables, std::int64_t rows, const Layout& prepared,
                  const std::vector<std::int64_t>& ids) {
    if (ids.size() != std::size_t(prepared.count))
        throw std::invalid_argument("GGUF row stage upload shape differs");
    for (const auto id : ids) {
        if (id < 0 || std::uint64_t(id / rows) >= tables.size() || id % rows >= tables[std::size_t(id / rows)]->rows())
            throw std::out_of_range("GGUF row stage shard id");
    }
}

bool mapped_packet(const Layout& prepared, tensor::Device device) {
    int can_map = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device.index));
    return can_map && prepared.bytes <= 16 * 1024;
}

void fill_packet(void* destination, const Tables& tables, std::int64_t rows, const Layout& layout,
                 weights::GgufRead& read, const std::vector<std::int64_t>& ids,
                 const std::vector<std::int64_t>& shape) {
    auto payload = read.collect(ids, shape);
    if (!payload.is_cpu() || payload.scalar_type() != tensor::kUInt8 || !payload.is_contiguous() ||
        payload.dim() != 2 || payload.size(0) != layout.count || payload.size(1) != std::int64_t(layout.stride))
        throw std::runtime_error("GGUF row reader returned invalid payload");
    auto* descriptors = static_cast<StagedRow*>(destination);
    for (std::size_t i = 0; i < ids.size(); ++i) {
        const auto& table = tables[std::size_t(ids[i] / rows)];
        descriptors[i] = {layout.offset + i * layout.stride, std::int32_t(table->staged_type()), 0};
    }
    std::memcpy(static_cast<std::byte*>(destination) + layout.offset, payload.data_ptr(), layout.payload);
}

class GgufRowStage final : public weights::RowStage {
    Tables tables_;
    std::shared_ptr<weights::GgufRead> read_;
    std::vector<std::int64_t> shape_;
    std::int64_t rows_;
    Layout layout_;
    tensor::Device device_;
    std::shared_ptr<Context> context_;
    std::vector<StreamHandle> streams_;
    RowStageFence fence_;
    std::unique_ptr<RowStageStorage> host_;
    tensor::DenseTensor packet_;
    tensor::Tensor output_;
    void* packet_address_ = nullptr;
    bool mapped_ = false;

    StreamHandle retain_stream() {
        const auto stream = current_stream(device_.index);
        if (std::none_of(streams_.begin(), streams_.end(),
                         [&](const auto& prior) { return prior.stream() == stream.stream(); }))
            streams_.push_back(stream);
        return stream;
    }
    void prepare(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) {
        if (shape != shape_)
            throw std::invalid_argument("GGUF row stage upload shape differs");
        validate_ids(tables_, rows_, layout_, ids);
        fill_packet(host_->data(), tables_, rows_, layout_, *read_, ids, shape);
    }

  public:
    GgufRowStage(Tables tables, std::int64_t rows, std::vector<std::int64_t> shape, tensor::Device device,
                 std::shared_ptr<weights::GgufRead> read)
        : tables_(std::move(tables)), read_(std::move(read)), shape_(std::move(shape)), rows_(rows),
          layout_(layout(tables_, rows_, shape_, device)), device_(device) {
        if (!device_.is_cuda())
            throw std::invalid_argument("GGUF row stage requires CUDA");
        if (!read_)
            read_ = std::make_shared<weights::GgufRead>(tables_, rows_);
        const ResidentAllocationScope resident;
        const tyloi::weights::AllocationScope allocation;
        const MfqCudaGuard guard(device_);
        context_ = default_context(device_.index);
        const auto stream = retain_stream();
        mapped_ = mapped_packet(layout_, device_);
        host_ = std::make_unique<RowStageStorage>(layout_.bytes, mapped_);
        if (mapped_)
            TYLOINFER_CUDA_CHECK(cudaHostGetDevicePointer(&packet_address_, host_->data(), 0));
        else {
            packet_ = cuda::empty({std::int64_t(layout_.bytes)},
                                  tensor::TensorOptions().device(device_).dtype(tensor::kUInt8));
            packet_address_ = packet_.data_ptr();
        }
        auto output_shape = shape_;
        output_shape.push_back(layout_.width);
        output_ = cuda::empty(output_shape, tensor::TensorOptions().device(device_).dtype(tensor::kFloat16));
        std::memset(host_->data(), 0, layout_.bytes);
        auto* descriptors = static_cast<StagedRow*>(host_->data());
        for (std::int64_t i = 0; i < layout_.count; ++i)
            descriptors[i] = {layout_.offset + std::size_t(i) * layout_.stride,
                              std::int32_t(tables_.front()->staged_type()), 0};
        try {
            output_.dense().zero_();
            if (!mapped_)
                TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(packet_address_, host_->data(), layout_.bytes,
                                                     cudaMemcpyHostToDevice, stream.stream()));
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        } catch (...) {
            RowStageStorage::retire_streams(*context_, host_, output_, packet_, fence_, streams_,
                                            std::current_exception());
            throw;
        }
    }
    ~GgufRowStage() override { RowStageStorage::retire_streams(*context_, host_, output_, packet_, fence_, streams_); }
    const tensor::Tensor& output() const override { return output_; }
    bool mapped_rows() const override { return mapped_; }
    void upload(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) override {
        const MfqCudaGuard guard(device_);
        const auto stream = retain_stream();
        fence_.before_write();
        prepare(ids, shape);
        if (!mapped_) {
            packet_.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
            fence_.begin_transfer(stream.stream());
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(packet_address_, host_->data(), layout_.bytes, cudaMemcpyHostToDevice,
                                                 stream.stream()));
            fence_.record_transfer(stream.stream());
        }
    }
    void upload_graph(const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape) override {
        if (!mapped_) {
            upload(ids, shape);
            return;
        }
        fence_.owner_fenced();
        prepare(ids, shape);
    }
    void decode() override {
        const MfqCudaGuard guard(device_);
        const auto stream = retain_stream();
        const auto capture = fence_.join(stream.stream());
        output_.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        if (packet_.defined())
            packet_.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        staged_rows(packet_address_, layout_.count, layout_.width, output_.dense().data_ptr(), true, stream.stream());
        fence_.record_consumer(stream.stream(), capture);
    }
};
} // namespace

struct EagerRowPacket::Impl {
    struct Slot {
        Slot(std::size_t bytes, tensor::Device device, StreamHandle stream)
            : bytes(bytes), device(device), stream(std::move(stream)), context(default_context(device.index)),
              host(std::make_unique<RowStageStorage>(bytes)),
              packet(cuda::empty({std::int64_t(bytes)}, tensor::TensorOptions().device(device).dtype(tensor::kUInt8))) {
        }
        ~Slot() {
            if (pending) {
                try {
                    uploaded.synchronize();
                } catch (...) {
                    retain_failure(std::current_exception());
                }
            }
        }

        void retain_failure(std::exception_ptr failure) noexcept {
            RowStageStorage::retain_failure(*context, std::move(host), std::move(failure), std::move(packet),
                                            std::move(stream), std::move(uploaded));
            pending = false;
        }

        std::size_t bytes;
        tensor::Device device;
        StreamHandle stream;
        std::shared_ptr<Context> context;
        std::unique_ptr<RowStageStorage> host;
        tensor::DenseTensor packet;
        Event uploaded;
        bool pending = false;
    };

    tensor::Tensor decode(const Tables& tables, std::int64_t rows, const Layout& layout,
                          const std::vector<std::int64_t>& ids, const std::vector<std::int64_t>& shape,
                          tensor::Device device, const std::shared_ptr<weights::GgufRead>& read) {
        const MfqCudaGuard guard(device);
        const auto stream = current_stream(device.index);
        if (!slot || slot->bytes < layout.bytes || slot->device != device || slot->stream.stream() != stream.stream()) {
            slot.reset();
            const ResidentAllocationScope resident;
            slot = std::make_unique<Slot>(layout.bytes, device, stream);
        }
        // Only the DMA reads the pinned source. Stream order protects the device packet.
        if (slot->pending) {
            try {
                slot->uploaded.synchronize();
            } catch (...) {
                slot->retain_failure(std::current_exception());
                slot.reset();
                throw;
            }
            slot->pending = false;
        }
        fill_packet(slot->host->data(), tables, rows, layout, *read, ids, shape);
        auto output_shape = shape;
        output_shape.push_back(layout.width);
        auto output = cuda::empty(output_shape, tensor::TensorOptions().device(device).dtype(tensor::kFloat16));
        slot->packet.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        try {
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(slot->packet.data_ptr(), slot->host->data(), layout.bytes,
                                                 cudaMemcpyHostToDevice, stream.stream()));
            slot->uploaded.record(stream.stream());
            slot->pending = true;
        } catch (...) {
            if (cudaStreamSynchronize(stream.stream()) != cudaSuccess) {
                slot->retain_failure(std::current_exception());
                slot.reset();
            }
            throw;
        }
        staged_rows(slot->packet.data_ptr(), layout.count, layout.width, output.data_ptr(), true, stream.stream());
        return output;
    }

    std::unique_ptr<Slot> slot;
};

EagerRowPacket::EagerRowPacket() : impl_(std::make_unique<Impl>()) {}
EagerRowPacket::~EagerRowPacket() = default;

std::shared_ptr<weights::RowStage> make_row_stage(const Tables& tables, std::int64_t rows,
                                                  const std::vector<std::int64_t>& shape, tensor::Device device,
                                                  std::shared_ptr<weights::GgufRead> read) {
    return std::make_shared<GgufRowStage>(tables, rows, shape, device, std::move(read));
}

std::pair<std::size_t, std::size_t> row_stage_growth(const Tables& tables, std::int64_t rows,
                                                     const std::vector<std::int64_t>& shape, tensor::Device device,
                                                     std::size_t* pinned_bytes) {
    const auto prepared = layout(tables, rows, shape, device);
    if (device.is_cpu()) {
        if (pinned_bytes)
            *pinned_bytes = 0;
        return {prepared.output, 0};
    }
    const auto packet = mapped_packet(prepared, device) ? 0 : prepared.bytes;
    if (prepared.payload > SIZE_MAX - prepared.bytes || prepared.output > SIZE_MAX - packet)
        throw std::overflow_error("GGUF row stage growth exceeds bounds");
    if (pinned_bytes)
        *pinned_bytes = prepared.bytes;
    return {prepared.bytes + prepared.payload, packet + prepared.output};
}

tensor::Tensor lookup_rows(const Tables& tables, std::int64_t rows, const std::vector<std::int64_t>& ids,
                           const std::vector<std::int64_t>& shape, tensor::Device device,
                           std::shared_ptr<weights::GgufRead> read, EagerRowPacket* packet) {
    if (std::find(shape.begin(), shape.end(), 0) != shape.end()) {
        if (std::any_of(shape.begin(), shape.end(), [](auto extent) { return extent < 0; }) || !ids.empty())
            throw std::invalid_argument("GGUF row lookup shape differs");
        const auto prepared = layout(tables, rows, {}, device);
        if (read)
            read->clear();
        auto output_shape = shape;
        output_shape.push_back(prepared.width);
        return cuda::empty(output_shape, tensor::TensorOptions().device(device).dtype(
                                             device.is_cuda() ? tensor::kFloat16 : tensor::kFloat32));
    }
    const auto prepared = layout(tables, rows, shape, device);
    validate_ids(tables, rows, prepared, ids);
    if (device.is_cpu()) {
        if (read)
            read->clear();
        auto output_shape = shape;
        output_shape.push_back(prepared.width);
        auto output = cuda::empty(output_shape, tensor::TensorOptions().device(device).dtype(tensor::kFloat32));
        for (std::size_t i = 0; i < ids.size(); ++i)
            tables[std::size_t(ids[i] / rows)]->decode_row(ids[i] % rows,
                                                           output.data_ptr<float>() + i * std::size_t(prepared.width));
        return output;
    }
    if (packet && read && !mapped_packet(prepared, device))
        return packet->impl_->decode(tables, rows, prepared, ids, shape, device, read);
    auto stage = make_row_stage(tables, rows, shape, device, std::move(read));
    stage->upload(ids, shape);
    stage->decode();
    return stage->output();
}
} // namespace tyloi::cuda::gguf
