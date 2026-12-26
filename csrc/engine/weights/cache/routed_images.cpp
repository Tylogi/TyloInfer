#include "engine/weights/cache/routed_images.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/backends/cuda/native/device.h"
#include <cassert>

namespace tyloi::weights {
void RoutedImages::clear() noexcept {
    images.clear();
    device = {};
    upload_bytes = 0;
    graph_images_.clear();
    graph_host_images_.clear();
    graph_copies.clear();
    ready_.clear();
    exchanges_.clear();
    retired_ = false;
}
void RoutedImages::wait() const {
    if (!uploads_pending())
        return;
    assert(device.is_cuda());
    const cuda::DeviceGuard guard(device.index);
    const auto stream = cuda::current_stream(device.index);
    for (const auto& event : ready_)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), event->get(), 0));
    for (const auto& exchange : exchanges_)
        if (!exchange->landed())
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), exchange->wait_recorded().get(), 0));
}

void RoutedImages::wait_for_uploads() const {
    for (const auto& event : ready_)
        event->synchronize();
    for (const auto& exchange : exchanges_)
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
