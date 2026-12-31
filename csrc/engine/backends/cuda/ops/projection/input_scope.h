#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/executor/graph/window.h"

#include <algorithm>
#include <cstdint>
#include <memory>
#include <span>
#include <vector>

namespace tyloi::cuda {

// One immutable activation batch. Operators describe their numerical packets;
// this scope owns reuse and stream lifetime, without retaining serving state.
class ProjectionInputScope {
  public:
    using Packet = std::vector<tensor::DenseTensor>;
    struct Key {
        const void* layout = nullptr;
        std::int64_t variant = 0;
        std::span<const std::int8_t> basis;
        const tensor::DenseTensor* device_basis = nullptr;
        bool (*compatible)(std::int64_t, std::int64_t) = nullptr;
    };

    explicit ProjectionInputScope(const tensor::DenseTensor& input, bool cross_stream = false)
        : source_(input), previous_(active_), cross_stream_(cross_stream) {
        if (!input.defined() || !input.is_cuda() || !input.is_contiguous() || !input.dim())
            return;
        if (active_ && active_->matches(input)) {
            owner_ = active_;
            owner_->cross_stream_ |= cross_stream;
            return;
        }
        owner_ = this;
        active_ = this;
    }
    ~ProjectionInputScope() {
        if (owner_ == this)
            active_ = previous_;
    }
    ProjectionInputScope(const ProjectionInputScope&) = delete;
    ProjectionInputScope& operator=(const ProjectionInputScope&) = delete;

    std::size_t packets() const noexcept { return owner_ ? owner_->entries_.size() : 0; }
    static bool accepts(const tensor::DenseTensor& input) { return active_ && active_->matches(input); }

    static Packet find(const tensor::DenseTensor& input, const Key& key) {
        if (!accepts(input))
            return {};
        const auto stream = current_stream(input.get_device());
        for (auto& entry : active_->entries_) {
            if (entry.layout != key.layout ||
                !(key.compatible ? key.compatible(entry.variant, key.variant) : entry.variant == key.variant) ||
                !std::ranges::equal(entry.basis, key.basis) ||
                !same_view(entry.device_basis, key.device_basis ? *key.device_basis : tensor::DenseTensor{}))
                continue;
            if (entry.producer.stream() != stream.stream()) {
                if (!entry.ready)
                    continue;
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), entry.ready->get(), 0));
            }
            for (const auto& value : entry.values)
                if (value.defined())
                    value.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
            return entry.values;
        }
        return {};
    }

    static Packet publish(const tensor::DenseTensor& input, const Key& key, Packet values) {
        if (!accepts(input) || values.empty())
            return values;
        Entry entry;
        entry.layout = key.layout;
        entry.variant = key.variant;
        entry.basis.assign(key.basis.begin(), key.basis.end());
        if (key.device_basis)
            entry.device_basis = *key.device_basis;
        entry.values = values;
        entry.producer = current_stream(input.get_device());
        const auto& stream = entry.producer;
        input.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        for (const auto& value : values)
            if (value.defined())
                value.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        if (active_->cross_stream_) {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
            auto* window = DecodeWindow::recording();
            // Capture-local events must outlive all replays. The public graph
            // window retains just the event, not this input or packet owner.
            // An unmanaged capture can still reuse within its producer stream.
            if (capture == cudaStreamCaptureStatusNone || window) {
                entry.ready = std::make_shared<Event>();
                entry.ready->record(stream.stream());
                if (capture != cudaStreamCaptureStatusNone)
                    window->workspace<Event>(entry.ready.get(), [event = entry.ready] { return event; });
            }
        }
        active_->entries_.push_back(std::move(entry));
        return values;
    }

  private:
    struct Entry {
        const void* layout = nullptr;
        std::int64_t variant = 0;
        std::vector<std::int8_t> basis;
        tensor::DenseTensor device_basis;
        Packet values;
        StreamHandle producer;
        std::shared_ptr<Event> ready;
    };
    static bool same_view(const tensor::DenseTensor& left, const tensor::DenseTensor& right) {
        if (!left.defined() || !right.defined())
            return left.defined() == right.defined();
        if (!(left.storage() == right.storage() && left.byte_offset() == right.byte_offset() &&
              left.device() == right.device() && left.scalar_type() == right.scalar_type() &&
              left.sizes() == right.sizes()))
            return false;
        for (std::int64_t dimension = 0; dimension < left.dim(); ++dimension)
            if (left.stride(dimension) != right.stride(dimension))
                return false;
        return true;
    }
    bool matches(const tensor::DenseTensor& input) const {
        // Contiguous flatten/reshape views denote the same rows and columns.
        return input.defined() && input.dim() && input.is_contiguous() && input.storage() == source_.storage() &&
               input.byte_offset() == source_.byte_offset() && input.device() == source_.device() &&
               input.scalar_type() == source_.scalar_type() && input.numel() == source_.numel() &&
               input.size(-1) == source_.size(-1);
    }
    tensor::DenseTensor source_;
    ProjectionInputScope* previous_ = nullptr;
    ProjectionInputScope* owner_ = nullptr;
    bool cross_stream_ = false;
    std::vector<Entry> entries_;
    inline static thread_local ProjectionInputScope* active_ = nullptr;
};

} // namespace tyloi::cuda
