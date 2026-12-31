#pragma once

#include "engine/error.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/tensor/tensor.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <stdexcept>

namespace tyloi::cuda {

// The caller owns the device destination and the submission stream. Each
// host slot remains live through its last DMA read.
class WeightUploadStaging {
  public:
    static constexpr std::size_t chunk_bytes = 4u << 20;

    explicit WeightUploadStaging(int device) : device_(device) {}
    WeightUploadStaging(const WeightUploadStaging&) = delete;
    WeightUploadStaging& operator=(const WeightUploadStaging&) = delete;

    ~WeightUploadStaging() {
        for (auto& slot : slots_)
            if (slot.pending) {
                // Preserve the original exception if a reader failed during upload.
                try {
                    slot.copied->synchronize();
                } catch (const Error&) {
                }
            }
    }

    void prepare(std::size_t maximum) {
        if (slot_count_ || !maximum)
            return;
        const DeviceGuard guard(device_);
        const auto size = static_cast<std::int64_t>(std::min(maximum, chunk_bytes));
        const auto options = tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kUInt8);
        try {
            for (auto& slot : slots_)
                slot.bytes = cuda::empty({size}, options.pinned_memory(true));
        } catch (const engine::ResourceExhausted&) {
            for (auto& slot : slots_)
                slot.bytes = {};
            slots_.front().bytes = cuda::empty({size}, options);
            slot_count_ = 1;
            return;
        }
        for (auto& slot : slots_)
            slot.copied.emplace();
        slot_count_ = slots_.size();
    }

    std::size_t allocated_bytes() const { return slot_count_ ? slot_count_ * slots_.front().bytes.nbytes() : 0; }

    template <class Read> void upload(std::byte* destination, std::size_t bytes, cudaStream_t stream, Read read) {
        if (!bytes)
            return;
        if (!slot_count_)
            throw std::logic_error("weight upload staging is not prepared");
        const DeviceGuard guard(device_);
        const auto chunk = slots_.front().bytes.nbytes();
        for (std::size_t offset = 0; offset < bytes;) {
            const auto count = std::min(chunk, bytes - offset);
            auto& slot = slots_[next_];
            next_ = (next_ + 1) % slot_count_;
            wait(slot);
            auto* input = slot.bytes.data_ptr<std::byte>();
            read(offset, input, count);
            TYLOINFER_NATIVE_CUDA_CHECK(
                cudaMemcpyAsync(destination + offset, input, count, cudaMemcpyHostToDevice, stream));
            if (slot.copied) {
                try {
                    slot.copied->record(stream);
                } catch (...) {
                    (void)cudaStreamSynchronize(stream);
                    throw;
                }
                slot.pending = true;
            } else {
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
            }
            offset += count;
        }
    }

    void finish() {
        for (auto& slot : slots_)
            wait(slot);
    }

    void reset() {
        finish();
        for (auto& slot : slots_)
            slot = {};
        slot_count_ = next_ = 0;
    }

  private:
    struct Slot {
        tensor::DenseTensor bytes;
        std::optional<Event> copied;
        bool pending = false;
    };

    static void wait(Slot& slot) {
        if (!slot.pending)
            return;
        slot.copied->synchronize();
        slot.pending = false;
    }

    int device_;
    std::array<Slot, 2> slots_;
    std::size_t slot_count_ = 0;
    std::size_t next_ = 0;
};

} // namespace tyloi::cuda
