#include "engine/weights/layer_stream.h"
#include "components/error.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/io/file_range_reader.h"
#include "engine/memory/host.h"
#include "engine/tensor/encoding/ggml.h"
#include "engine/weights/encoding/tq/tensor.h"
#include "engine/weights/memory.h"
#include "engine/weights/prefetch.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <stdexcept>
#include <vector>

namespace tyloi::weights {
namespace {

Tensor replace_buffers(const Tensor& tensor, const std::vector<DenseTensor>& buffers) {
    if (const auto* tq = tensor.representation<encoding::TqTensor>())
        return std::make_shared<encoding::TqTensor>(buffers.at(0), tq->size(0), tq->size(1), tq->layout());
    if (const auto* ggml = tensor.representation<GgmlQuantizedTensor>(); ggml && (ggml->rotation || ggml->correction))
        throw std::invalid_argument("streamed GGML layers require self-contained weights");
    if (const auto* encoded = tensor.representation<EncodedTensor>())
        return encoded->with_buffers(buffers);
    if (tensor.is_encoded()) throw std::invalid_argument("unsupported streamed layer weight encoding");
    return buffers.at(0);
}

DenseTensor view(const DenseTensor& arena, const DenseTensor& source, std::size_t offset) {
    return DenseTensor(arena.storage(),
        make_contiguous_view(nullptr, source.sizes(), source.scalar_type(), arena.device()), offset);
}

} // namespace

struct LayerStream::Impl {
    static constexpr std::size_t chunk = 4u << 20;
    struct Fragment {
        std::size_t offset;
        std::size_t bytes;
        DenseTensor source;
        const FileRangeReader* reader = nullptr;
        std::uint64_t file_offset = 0;
    };
    struct Layer {
        std::size_t size;
        DenseTensor packed;
        std::vector<Fragment> fragments;
    };
    struct Slot {
        DenseTensor bytes;
        cuda::Event ready, used;
        std::size_t layer = std::numeric_limits<std::size_t>::max();
        bool consumed = false;
    };
    struct HostSlot {
        DenseTensor bytes;
        cuda::Event copied;
        bool pending = false;
    };

    Device device;
    cuda::Stream copy;
    std::map<std::filesystem::path, std::unique_ptr<FileRangeReader>> readers;
    std::vector<Layer> layers;
    std::array<Slot, 2> slots;
    std::array<HostSlot, 2> host_slots;
    std::size_t slot_count, maximum = 0, host = 0, file = 0;
    std::size_t pinned = 0;
    bool pack_host;
    std::size_t next_host_slot = 0;
    Slot* active = nullptr;
    cuda::StreamHandle compute;
    std::future<void> prefetch;

    Impl(Device target, bool prefetch, bool pack_host)
        : device(target), copy(target.index), slot_count(prefetch ? 2 : 1), pack_host(pack_host) {}

    Slot& slot(std::size_t index) { return slots[index % slot_count]; }
    void prepare_host_staging() {
        if (host_slots.back().bytes.defined()) return;
        const auto options = TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(true);
        const auto bytes = static_cast<std::int64_t>(std::min(maximum, chunk));
        for (auto& slot : host_slots) slot.bytes = cuda::empty({bytes}, options);
    }
    void upload(Slot& target, const Fragment& fragment) {
        const auto* host = fragment.source.defined() ? fragment.source.data_ptr<std::byte>() : nullptr;
        const bool pinned = host && fragment.source.is_pinned();
        for (std::size_t offset = 0; offset < fragment.bytes; offset += chunk) {
            const auto count = std::min(chunk, fragment.bytes - offset);
            auto* staging = pinned ? nullptr : &host_slots[next_host_slot++ % host_slots.size()];
            const void* data;
            if (staging) {
                // The copy event fences the last DMA read before the CPU fills the slot again.
                if (staging->pending) staging->copied.synchronize();
                auto* destination = staging->bytes.data_ptr<std::byte>();
                if (fragment.reader) fragment.reader->read(fragment.file_offset + offset, destination, count);
                else std::memcpy(destination, host + offset, count);
                data = destination;
            } else data = host + offset;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(
                static_cast<std::byte*>(target.bytes.data_ptr()) + fragment.offset + offset,
                data, count, cudaMemcpyHostToDevice, copy.get()));
            if (staging) {
                staging->copied.record(copy.get());
                staging->pending = true;
            }
        }
    }

    void queue(std::size_t index) {
        auto& target = slot(index);
        if (target.layer == index) return;
        if (target.consumed) copy.wait(target.used);
        target.layer = std::numeric_limits<std::size_t>::max();
        const auto& layer = layers.at(index);
        if (layer.packed.defined()) upload(target, {0, layer.packed.nbytes(), layer.packed});
        else for (const auto& fragment : layer.fragments) upload(target, fragment);
        target.ready.record(copy.get());
        target.layer = index;
        target.consumed = false;
    }

    void look_ahead(std::size_t index) {
        if (slot_count != 2 || index >= layers.size() || slot(index).layer == index) return;
        if (!host_slots.front().bytes.defined() || layers[index].packed.defined()) {
            queue(index);
            return;
        }
        // Positional reads and staging-ring waits must not delay compute submission.
        std::packaged_task<void()> job([this, index] {
            const cuda::DeviceGuard guard(device.index);
            queue(index);
        });
        auto pending = job.get_future();
        submit_weight_prefetch(std::move(job));
        prefetch = std::move(pending);
    }
};

LayerStream::LayerStream(Device device, bool prefetch, bool pack_host) {
    if (!device.is_cuda()) throw std::invalid_argument("layer weight streaming requires CUDA");
    const cuda::DeviceGuard guard(device.index);
    impl_ = std::make_unique<Impl>(device, prefetch, pack_host);
}

LayerStream::~LayerStream() {
    const cuda::DeviceGuard guard(impl_->device.index);
    try {
        if (impl_->prefetch.valid()) impl_->prefetch.wait();
        impl_->copy.synchronize();
        if (impl_->active) TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(impl_->compute.stream()));
        for (auto& slot : impl_->slots)
            if (slot.consumed) slot.used.synchronize();
    } catch (...) { std::terminate(); }
}

namespace {

std::size_t next_offset(const DenseTensor& buffer, std::size_t& bytes) {
    if (!buffer.defined()) return 0;
    if (!buffer.device().is_cpu() || !buffer.is_contiguous())
        throw std::invalid_argument("streamed layer weights require contiguous host buffers");
    constexpr auto limit = std::size_t(std::numeric_limits<std::int64_t>::max());
    if (bytes > limit - 255) throw std::overflow_error("streamed layer weight size overflow");
    const auto offset = (bytes + 255) & ~std::size_t(255);
    if (buffer.nbytes() > limit - offset) throw std::overflow_error("streamed layer weight size overflow");
    bytes = offset + buffer.nbytes();
    return offset;
}

} // namespace

void LayerStream::measure(const Tensor& tensor, std::size_t& bytes) {
    for (const auto* buffer : tensor.buffers()) next_offset(*buffer, bytes);
}

void LayerStream::allocate(std::span<const std::size_t> sizes) {
    if (sizes.empty() || std::find(sizes.begin(), sizes.end(), 0) != sizes.end())
        throw std::invalid_argument("streamed layer has no immutable weights");
    impl_->layers.reserve(sizes.size());
    impl_->maximum = *std::max_element(sizes.begin(), sizes.end());
    if (impl_->pack_host) {
        auto available = sample_host_memory().headroom();
        for (const auto size : sizes) {
            if (size > available) {
                impl_->pack_host = false;
                break;
            }
            available -= size;
        }
    }
    const cuda::DeviceGuard guard(impl_->device.index);
    const auto allocation_stream = cuda::current_stream(impl_->device.index);
    for (std::size_t i = 0; i < impl_->slot_count; ++i) {
        auto& slot = impl_->slots[i];
        slot.bytes = cuda::empty({static_cast<std::int64_t>(impl_->maximum)},
            TensorOptions{}.device(impl_->device).dtype(kUInt8));
        slot.ready.record(allocation_stream.stream());
        impl_->copy.wait(slot.ready);
        observe_weight(slot.bytes);
    }
}

void LayerStream::allocate_host(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - impl_->host)
        throw std::overflow_error("streamed model weight size overflow");
    auto& layer = impl_->layers.emplace_back(LayerStream::Impl::Layer{bytes, {}, {}});
    if (impl_->pack_host) {
        try {
            layer.packed = cuda::empty({static_cast<std::int64_t>(bytes)},
                TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(true));
        } catch (const MfqResourceExhausted&) {
            // The driver can reject pinning before ordinary RAM runs out.
            impl_->pack_host = false;
        }
        if (layer.packed.defined()) {
            observe_weight(layer.packed);
            impl_->pinned += bytes;
        }
    }
    impl_->host += bytes;
}

Tensor LayerStream::pack(std::size_t index, const Tensor& tensor, std::size_t& bytes,
        const LayerFileRanges& files) {
    auto& layer = impl_->layers.at(index);
    const auto& target = impl_->slot(index).bytes;
    std::vector<DenseTensor> buffers;
    for (const auto* buffer : tensor.buffers()) {
        const auto offset = next_offset(*buffer, bytes);
        if (bytes > layer.size) throw std::logic_error("streamed layer weight layout changed during preparation");
        if (buffer->defined()) {
            if (buffer->nbytes()) {
                if (layer.packed.defined())
                    std::memcpy(layer.packed.data_ptr<std::byte>() + offset, buffer->data_ptr(), buffer->nbytes());
                else {
                    const auto mapped = files.find(buffer->data_ptr());
                    if (mapped != files.end() && mapped->second.nbytes == buffer->nbytes()) {
                        const auto& range = mapped->second;
                        auto& reader = impl_->readers[range.path];
                        if (!reader) reader = std::make_unique<FileRangeReader>(range.path, model_file_read_mode());
                        if (range.offset > reader->size() || range.nbytes > reader->size() - range.offset)
                            throw std::out_of_range("streamed layer weight exceeds its file");
                        impl_->prepare_host_staging();
                        layer.fragments.push_back({offset, buffer->nbytes(), {}, reader.get(), range.offset});
                        impl_->file += buffer->nbytes();
                    } else {
                        if (!buffer->is_pinned()) impl_->prepare_host_staging();
                        layer.fragments.push_back({offset, buffer->nbytes(), *buffer});
                        observe_weight(*buffer);
                    }
                }
            }
            buffers.push_back(view(target, *buffer, offset));
        } else buffers.emplace_back();
    }
    return replace_buffers(tensor, buffers);
}

void LayerStream::bind(const std::shared_ptr<LayerStream>& stream) {
    if (stream->impl_->file > stream->impl_->host)
        throw std::logic_error("file weight bytes exceed streamed layer image sizes");
    cuda::Executor::current().bind_layer_stream(stream);
    if (cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"))
        std::fprintf(stderr, "native_layer_stream host_bytes=%zu file_bytes=%zu pinned_image_bytes=%zu staging_bytes=%zu device_bytes=%zu slots=%zu files=%zu\n",
            stream->host_bytes(), stream->file_bytes(), stream->impl_->pinned,
            stream->impl_->host_slots.front().bytes.defined() ? 2 * std::min(stream->impl_->maximum, Impl::chunk) : 0,
            stream->device_bytes(), stream->impl_->slot_count, stream->impl_->readers.size());
}

void LayerStream::stage(std::size_t index) {
    const auto device = impl_->device;
    const cuda::DeviceGuard guard(device.index);
    const auto stream = cuda::current_stream(device.index);
    cudaStreamCaptureStatus capture;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
        throw std::logic_error("streamed layer weights require eager CUDA execution");
    if (impl_->prefetch.valid()) impl_->prefetch.get();
    if (impl_->active) {
        impl_->active->used.record(impl_->compute.stream());
        impl_->active->consumed = true;
    }
    impl_->queue(index);
    auto& slot = impl_->slot(index);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), slot.ready.get(), 0));
    impl_->compute = stream;
    impl_->active = &slot;
    impl_->look_ahead(index + 1);
}

std::size_t LayerStream::host_bytes() const noexcept { return impl_->host - impl_->file; }
std::size_t LayerStream::file_bytes() const noexcept { return impl_->file; }
std::size_t LayerStream::device_bytes() const noexcept { return impl_->maximum * impl_->slot_count; }

} // namespace tyloi::weights
