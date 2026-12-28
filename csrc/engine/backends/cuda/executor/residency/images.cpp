#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/native/device.h"
#include <cassert>

namespace tyloi::weights {
RoutedImages::Fences& RoutedImages::fences() {
    if (!fences_)
        fences_ = std::make_shared<Fences>();
    return *fences_;
}

void RoutedImages::clear() noexcept {
    images.clear();
    device = {};
    upload_bytes = 0;
    graph_images_.clear();
    graph_host_images_.clear();
    graph_copies.clear();
    fences_.reset();
    retired_ = false;
}
void RoutedImages::wait() const {
    if (!uploads_pending())
        return;
    assert(device.is_cuda());
    const cuda::DeviceGuard guard(device.index);
    const auto stream = cuda::current_stream(device.index);
    for (const auto& event : fences_->ready)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), event->get(), 0));
    for (const auto& exchange : fences_->exchanges)
        if (!exchange->landed())
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), exchange->wait_recorded().get(), 0));
}

void RoutedImages::wait_for_uploads() const {
    if (!uploads_pending())
        return;
    for (const auto& event : fences_->ready)
        event->synchronize();
    for (const auto& exchange : fences_->exchanges)
        if (!exchange->landed())
            exchange->wait();
}

void RoutedImages::retire() {
    if (retired_)
        return;
    if (!images.empty()) {
        const auto stream = cuda::current_stream(device.index);
        for (const auto& image : images)
            image.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    }
    retired_ = true;
}
} // namespace tyloi::weights
