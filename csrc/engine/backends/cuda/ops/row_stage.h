#pragma once

#include "engine/weights/tables/rows.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/tensor/tensor.h"

#include <exception>
#include <memory>
#include <optional>
#include <stdexcept>

namespace tyloi::weights {
class RowPacketRead;
}

namespace tyloi::cuda {

// Host row packets are reusable storage.  Eager consumers leave an event
// behind; graph owners fence their replay externally and must not make that
// event host-synchronizable.
class RowStageFence {
    std::unique_ptr<Event> done_;
    cudaStream_t stream_ = nullptr;
    bool pending_ = false;
    bool recorded_ = false;

  public:
    void initialize() {
        if (!done_)
            done_ = std::make_unique<Event>();
    }

    void before_write() {
        if (pending_) {
            if (recorded_)
                done_->synchronize();
            else
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        pending_ = false;
    }

    void owner_fenced() noexcept { pending_ = false; }

    void begin_transfer(cudaStream_t stream) noexcept {
        stream_ = stream;
        pending_ = true;
        recorded_ = false;
    }

    void record_transfer(cudaStream_t stream) {
        begin_transfer(stream);
        initialize();
        done_->record(stream);
        recorded_ = true;
    }

    cudaStreamCaptureStatus join(cudaStream_t stream) const {
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        // Warmup can record the last consumer on this stream. The captured
        // program still needs an external dependency for later DMA uploads
        // that may arrive on another stream when the graph is replayed.
        if (pending_ && (stream != stream_ || capture != cudaStreamCaptureStatusNone)) {
            if (recorded_)
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(
                    stream, done_->get(), capture == cudaStreamCaptureStatusNone ? 0 : cudaEventWaitExternal));
            else
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream_));
        }
        return capture;
    }

    void record_consumer(cudaStream_t stream, cudaStreamCaptureStatus capture) {
        if (capture == cudaStreamCaptureStatusNone)
            record_transfer(stream);
    }
};

// This replaces the existing pinned-buffer allocation. On fence failure it
// also owns the matching packet, output and streams until Context can drain.
class RowStageStorage final : public FailedContextOwner {
  public:
    explicit RowStageStorage(std::size_t bytes, bool mapped = false)
        : host_(std::in_place, bytes, mapped), bytes_(bytes) {
        memory::charge_tensor_host_bytes(bytes);
    }

    ~RowStageStorage() noexcept override {
        host_.reset();
        memory::tensor_host_bytes.fetch_sub(bytes_);
    }

    void* data() const noexcept { return host_->data(); }

    template <class... Resources>
    static void retain_failure(Context& context, std::unique_ptr<RowStageStorage> owner, std::exception_ptr failure,
                               Resources&&... resources) noexcept {
        if (owner)
            (owner->keep(std::forward<Resources>(resources)), ...);
        context.retain_failed_owner(std::move(owner), std::move(failure));
    }

    static void retire_streams(Context& context, std::unique_ptr<RowStageStorage>& owner, tensor::Tensor& output,
                               tensor::DenseTensor& packet, RowStageFence& fence, std::vector<StreamHandle>& streams,
                               std::exception_ptr failure = {}) noexcept {
        try {
            const DeviceGuard guard(context.device());
            for (const auto& stream : streams)
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
            output = {};
            packet = {};
            owner.reset();
        } catch (...) {
            retain_failure(context, std::move(owner), failure ? failure : std::current_exception(), std::move(output),
                           std::move(packet), std::move(fence), std::move(streams));
        }
    }

  private:
    void keep(tensor::Tensor&& value) noexcept { output_ = std::move(value); }
    void keep(tensor::DenseTensor&& value) noexcept { packet_ = std::move(value); }
    void keep(RowStageFence&& value) noexcept { fence_ = std::move(value); }
    void keep(std::vector<StreamHandle>&& value) noexcept { streams_ = std::move(value); }
    void keep(StreamHandle&& value) noexcept { stream_ = std::move(value); }
    void keep(Event&& value) noexcept { event_.emplace(std::move(value)); }

    std::optional<HostBuffer> host_;
    std::size_t bytes_;
    std::vector<StreamHandle> streams_;
    StreamHandle stream_;
    RowStageFence fence_;
    std::optional<Event> event_;
    tensor::DenseTensor packet_;
    tensor::Tensor output_;
};

std::shared_ptr<weights::RowStage> make_dense_row_stage(const std::vector<tensor::Tensor>& tables,
                                                        std::int64_t rows_per_shard,
                                                        const std::vector<std::int64_t>& shape, tensor::Device device,
                                                        std::shared_ptr<weights::RowPacketRead> read = {});

} // namespace tyloi::cuda
