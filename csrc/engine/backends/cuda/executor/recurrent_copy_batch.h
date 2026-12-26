#pragma once
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/state/recurrent/state.h"
#include "recurrent_copy_kernel.h"

#include <span>

namespace tyloi::cuda {
// A rollback restores independent recurrent states. Retain their owners while
// collecting copies, then submit them together; dependent copies retain order.
class RecurrentCopyBatch {
    struct Copy {
        DenseTensor destination, source;
    };
    inline static thread_local RecurrentCopyBatch* current_ = nullptr;
    RecurrentCopyBatch* previous_ = nullptr;
    std::vector<Copy> owners_;
    std::vector<DmaCopy> copies_;
    StreamHandle stream_;
    int device_ = -1;
    bool enabled_ = false;
    std::size_t batched_ = 0;
    static bool overlaps(const void* a, std::size_t an, const void* b, std::size_t bn) {
        const auto x = reinterpret_cast<std::uintptr_t>(a), y = reinterpret_cast<std::uintptr_t>(b);
        return x <= y ? y - x < an : x - y < bn;
    }
    bool append(DenseTensor& destination, const DenseTensor& source) {
        if (!enabled_ || !destination.is_cuda() || !source.is_cuda() || destination.device() != source.device() ||
            !destination.is_contiguous() || !source.is_contiguous() ||
            destination.scalar_type() != source.scalar_type() || destination.sizes() != source.sizes()) {
            flush();
            return false;
        }
        if (!source.numel() || destination.data_ptr() == source.data_ptr())
            return true;
        if (overlaps(destination.data_ptr(), destination.nbytes(), source.data_ptr(), source.nbytes())) {
            flush();
            return false;
        }
        const auto stream = current_stream(destination.get_device());
        if (device_ != destination.get_device() || stream_.stream() != stream.stream()) {
            flush();
            device_ = destination.get_device();
            stream_ = stream;
        }
        // CUDA batch copies are unordered. A data dependency must form a new
        // packet, including overlapping destinations, even when owners differ.
        for (const auto& copy : copies_)
            if (overlaps(copy.destination, copy.bytes, source.data_ptr(), source.nbytes()) ||
                overlaps(copy.source, copy.bytes, destination.data_ptr(), destination.nbytes()) ||
                overlaps(copy.destination, copy.bytes, destination.data_ptr(), destination.nbytes())) {
                flush();
                break;
            }
        copies_.push_back({destination.data_ptr(), source.data_ptr(), source.nbytes()});
        owners_.push_back({destination, source});
        return true;
    }

  public:
    explicit RecurrentCopyBatch(bool enabled = true) : previous_(current_) {
        if (previous_)
            previous_->flush();
        const auto* option = tyloi::cuda::env_lookup("TYLOINFER_RECURRENT_COPY_BATCH");
        enabled_ = enabled && (!option || option[0] != '0');
        current_ = this;
    }
    RecurrentCopyBatch(const RecurrentCopyBatch&) = delete;
    RecurrentCopyBatch& operator=(const RecurrentCopyBatch&) = delete;
    // The caller flushes explicitly before consuming restored state. An
    // exception cancels pending copies and lets request recovery reset state.
    ~RecurrentCopyBatch() { current_ = previous_; }
    void flush() {
        if (copies_.empty())
            return;
        DeviceGuard guard(device_);
        for (const auto& owner : owners_) {
            mfq_cuda_record_stream(owner.destination, stream_);
            mfq_cuda_record_stream(owner.source, stream_);
        }
        copy_recurrent_states(copies_.data(), copies_.size(), stream_);
        batched_ += copies_.size();
        copies_.clear();
        owners_.clear();
    }
    std::size_t batched_copies() const { return batched_; }
    static void flush_current() {
        if (current_)
            current_->flush();
    }
    static bool active() { return current_ && current_->enabled_; }
    static bool try_copy(DenseTensor& destination, const DenseTensor& source) {
        return current_ && current_->append(destination, source);
    }
};
inline void copy_recurrent_state(DenseTensor& destination, const DenseTensor& source) {
    if (!RecurrentCopyBatch::try_copy(destination, source))
        destination.copy_(source);
}

// Each source is an independent confirmed state. Capturing this operation
// refreshes the snapshot owners on every replay, before the first update.
inline std::vector<state::Recurrent::State>
snapshot_recurrent_states(std::span<const state::Recurrent* const> sources) {
    std::vector<state::Recurrent::State> snapshots;
    snapshots.reserve(sources.size());
    RecurrentCopyBatch copies;
    for (const auto* source : sources) {
        if (!source) {
            snapshots.emplace_back();
            continue;
        }
        if (!source->defined() || source->pending())
            throw std::logic_error("recurrent snapshot requires confirmed state");
        const auto& live = source->view();
        if (!live.convolution.device().is_cuda() || !live.recurrent.device().is_cuda()) {
            copies.flush();
            snapshots.push_back(source->snapshot());
            continue;
        }
        state::Recurrent::State snapshot{empty_like(live.convolution.dense()), empty_like(live.recurrent.dense()),
                                         live.transposed};
        copy_recurrent_state(snapshot.convolution.dense(), live.convolution.dense());
        copy_recurrent_state(snapshot.recurrent.dense(), live.recurrent.dense());
        snapshots.push_back(std::move(snapshot));
    }
    copies.flush();
    return snapshots;
}
} // namespace tyloi::cuda
