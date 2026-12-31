#pragma once

#include "engine/backends/cuda/executor/residency/storage.h"

namespace tyloi::cuda {

// The readiness byte is published alongside the format's views under the
// replay reader lease. The CPU partition and device snapshot use one decision.
class RoutedGraphResident {
  public:
    RoutedGraphResident(std::int64_t experts, std::size_t view_bytes, bool wait_for_uploads, bool cache_views = false)
        : experts_(experts), view_bytes_(view_bytes) {
        const auto signal_stride = wait_for_uploads ? sizeof(std::uint64_t) : 0;
        if (experts <= 0 || !view_bytes || view_bytes > std::size_t(INT64_MAX - 1) - signal_stride ||
            std::size_t(experts) > std::size_t(INT64_MAX - 15) / (view_bytes + 1 + signal_stride))
            throw std::invalid_argument("invalid routed resident view table");
        const auto bytes = experts * static_cast<std::int64_t>(view_bytes);
        ready_offset_ = (bytes + experts + 7) & ~std::int64_t{7};
        const auto views_end = ready_offset_ + experts * static_cast<std::int64_t>(signal_stride);
        host_ = cuda::empty({views_end + (cache_views ? 8 : 0)},
                            tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kUInt8).pinned_memory(true));
        void* mapped = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, host_.data_ptr(), 0));
        mapped_ = static_cast<const std::uint8_t*>(mapped);
        if (cache_views) {
            generation_offset_ = views_end;
            *reinterpret_cast<std::uint64_t*>(host_.data_ptr<std::uint8_t>() + generation_offset_) = 0;
        }
        snapshot.bind_ready_map({host_.data_ptr<std::uint8_t>() + bytes, static_cast<std::size_t>(experts_)});
        if (wait_for_uploads) {
            signals_ = reinterpret_cast<std::uint64_t*>(host_.data_ptr<std::uint8_t>() + ready_offset_);
            std::fill_n(signals_, experts_, 0);
            snapshot.bind_upload_map({signals_, static_cast<std::size_t>(experts_)});
        }
    }

    template <class View> std::span<View> views() {
        return {host_.data_ptr<View>(), std::size_t(experts_) * view_bytes_ / sizeof(View)};
    }

    template <class View> const View* mapped_views() const { return reinterpret_cast<const View*>(mapped_); }

    const std::uint8_t* mapped_ready() const { return mapped_ + std::size_t(experts_) * view_bytes_; }

    const std::uint64_t* mapped_upload_ready() const {
        return signals_ ? reinterpret_cast<const std::uint64_t*>(mapped_ + ready_offset_) : nullptr;
    }

    const std::uint64_t* mapped_generation() const {
        return generation_offset_ ? reinterpret_cast<const std::uint64_t*>(mapped_ + generation_offset_) : nullptr;
    }

    void publish_generation() {
        if (generation_offset_)
            *reinterpret_cast<std::uint64_t*>(host_.data_ptr<std::uint8_t>() + generation_offset_) =
                snapshot.generation();
    }

    weights::RoutedResidentSnapshot snapshot;

  private:
    tensor::DenseTensor host_;
    const std::uint8_t* mapped_ = nullptr;
    std::int64_t experts_;
    std::size_t view_bytes_;
    std::int64_t ready_offset_ = 0;
    std::int64_t generation_offset_ = 0;
    std::uint64_t* signals_ = nullptr;
};

} // namespace tyloi::cuda
