#pragma once

#include "engine/backends/cuda/native/tensor/backend.h"
#include <functional>
#include <mutex>

namespace tyloi::cuda {

class QsaPrefillArchive {
  public:
    using Admit = std::function<void(std::size_t)>;

    // The caller protects submissions until D2H is complete. A surviving
    // CPU view keeps that image immutable after the submission lock is released.
    tensor::DenseTensor acquire(std::size_t bytes, const tensor::TensorOptions& options,
                                std::unique_lock<std::mutex>& lock, const Admit& admit = {}) {
        const auto reusable = [&] {
            return host_.defined() && host_.nbytes() >= bytes && host_.weak_storage_owner().use_count() == 1;
        };
        if (!reusable()) {
            if (admit) {
                lock.unlock();
                admit(bytes);
                lock.lock();
            }
            if (!admit || !reusable())
                host_ = cuda::empty({static_cast<std::int64_t>(bytes)},
                                    options.device(tensor::kCPU).dtype(tensor::kUInt8).pinned_memory(true));
        }
        return host_.narrow(0, 0, static_cast<std::int64_t>(bytes));
    }

  private:
    tensor::DenseTensor host_;
};

} // namespace tyloi::cuda
