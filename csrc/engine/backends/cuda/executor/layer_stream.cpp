#include "engine/weights/layer_stream.h"
#include "engine/error.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/backends/cuda/native/weight_upload.h"
#include "engine/io/file_range_reader.h"
#include "engine/memory/host.h"
#include "engine/tensor/encoding/ggml/tensor.h"
#include "engine/weights/memory.h"
#include "engine/weights/prefetch.h"

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstring>
#include <exception>
#include <limits>
#include <map>
#include <mutex>
#include <stdexcept>
#include <vector>

namespace tyloi::weights {
namespace {

Tensor replace_buffers(const Tensor& tensor, const std::vector<DenseTensor>& buffers) {
    if (const auto* ggml = tensor.representation<GgmlQuantizedTensor>(); ggml && (ggml->rotation || ggml->correction))
        throw std::invalid_argument("streamed GGML layers require self-contained weights");
    if (const auto* encoded = tensor.representation<EncodedTensor>())
        return encoded->with_buffers(buffers);
    if (tensor.is_encoded())
        throw std::invalid_argument("unsupported streamed layer weight encoding");
    return buffers.at(0);
}

DenseTensor view(const DenseTensor& arena, const DenseTensor& source, std::size_t offset) {
    return DenseTensor(arena.storage(),
                       make_contiguous_view(nullptr, source.sizes(), source.scalar_type(), arena.device()), offset);
}

DenseTensor vacant_arena(Device device, std::size_t bytes) {
    auto storage = std::make_shared<TensorStorage>();
    storage->device = device;
    const std::array shape{static_cast<std::int64_t>(bytes)};
    return DenseTensor(std::move(storage), make_contiguous_view(nullptr, shape, kUInt8, device));
}

} // namespace

struct LayerStream::Impl {
    struct RamImages final : HostCache {
        struct Image {
            DenseTensor bytes;
            std::size_t file_bytes = 0;
        };
        mutable std::mutex mutex;
        std::map<std::size_t, std::shared_ptr<Image>> images;
        std::shared_ptr<Image> get(std::size_t layer) {
            std::lock_guard lock(mutex);
            const auto found = images.find(layer);
            return found == images.end() ? nullptr : found->second;
        }
        void put(std::size_t layer, const std::shared_ptr<Image>& image) {
            std::lock_guard lock(mutex);
            images.insert_or_assign(layer, image);
        }
        std::pair<std::size_t, std::size_t> bytes() const {
            std::lock_guard lock(mutex);
            std::size_t total = 0, file = 0;
            for (const auto& [layer, image] : images) {
                total += image->bytes.nbytes();
                file += image->file_bytes;
            }
            return {total, file};
        }
        std::size_t reclaim(std::size_t bytes) override {
            std::lock_guard lock(mutex);
            std::size_t released = 0;
            for (auto it = images.begin(); it != images.end() && released < bytes;) {
                if (it->second.use_count() != 1) {
                    ++it;
                    continue;
                }
                released += it->second->bytes.nbytes();
                it = images.erase(it);
            }
            return released;
        }
        std::size_t reclaim_unused(std::size_t bytes) override { return reclaim(bytes); }
        std::size_t reclaim_duplicates(std::size_t bytes) override { return reclaim(bytes); }
    };
    struct Fragment {
        std::size_t offset;
        std::size_t bytes;
        DenseTensor source;
        const FileRangeReader* reader = nullptr;
        std::uint64_t file_offset = 0;
        std::function<void(std::uint64_t, std::byte*, std::size_t)> read;
    };
    struct Layer {
        std::size_t size;
        DenseTensor packed;
        std::vector<Fragment> fragments;
    };
    struct Slot {
        DenseTensor bytes;
        std::shared_ptr<RamImages::Image> source;
        cuda::Event ready, used;
        std::size_t layer = std::numeric_limits<std::size_t>::max();
        bool consumed = false;
    };
    struct Binding {
        std::size_t layer;
        Tensor* target;
    };

    Device device;
    cuda::Stream copy;
    std::map<std::filesystem::path, std::unique_ptr<FileRangeReader>> readers;
    std::vector<Layer> layers;
    std::array<Slot, 2> slots;
    std::vector<Binding> bindings;
    cuda::WeightUploadStaging staging;
    std::size_t slot_count, maximum = 0, host = 0, file = 0;
    std::size_t pinned = 0;
    std::size_t host_limit = 0;
    std::size_t ram_admission_bytes = 0;
    bool pack_host, transient = false, resident = false, needs_staging = false;
    Slot* active = nullptr;
    cuda::StreamHandle compute;
    std::future<void> prefetch;
    std::shared_ptr<RamImages> ram;

    Impl(Device target, bool prefetch, bool pack_host)
        : device(target), copy(target.index), staging(target.index), slot_count(prefetch ? 2 : 1), pack_host(pack_host),
          host_limit(cuda::env_size("TYLOINFER_MOE_HOST_PHYSICAL_BYTES", 0)) {}

    Slot& slot(std::size_t index) { return slots[index % slot_count]; }
    std::shared_ptr<RamImages::Image> cached(std::size_t index) {
        if (!ram)
            return {};
        if (auto image = ram->get(index))
            return image;
        const auto& layer = layers.at(index);
        std::size_t file_bytes = 0;
        for (const auto& fragment : layer.fragments)
            if (fragment.reader || fragment.read)
                file_bytes += fragment.bytes;
        if (!file_bytes)
            return {};
        const auto used = ram->bytes().first;
        if (used > ram_admission_bytes || layer.size > ram_admission_bytes - used)
            return {};
        const auto available = optional_host_cache_room(sample_host_memory(), host_limit, maximum * slot_count);
        if (layer.size > available || staging.allocated_bytes() > available - layer.size)
            return {};
        auto image = std::make_shared<RamImages::Image>();
        try {
            const cuda::PinnedReclaimPause optional;
            image->bytes =
                cuda::empty({static_cast<std::int64_t>(layer.size)}, TensorOptions{}.device(kCPU).dtype(kUInt8));
        } catch (const ResourceExhausted&) {
            return {};
        } catch (const std::bad_alloc&) {
            return {};
        }
        image->file_bytes = file_bytes;
        for (const auto& fragment : layer.fragments) {
            auto* data = image->bytes.data_ptr<std::byte>() + fragment.offset;
            if (fragment.read)
                fragment.read(fragment.file_offset, data, fragment.bytes);
            else if (fragment.reader)
                fragment.reader->read(fragment.file_offset, data, fragment.bytes);
            else
                std::memcpy(data, fragment.source.data_ptr(), fragment.bytes);
        }
        ram->put(index, image);
        return image;
    }
    void upload(Slot& target, const Fragment& fragment) {
        auto* data = target.bytes.data_ptr<std::byte>() + fragment.offset;
        const auto* host = fragment.source.defined() ? fragment.source.data_ptr<std::byte>() : nullptr;
        if (host && fragment.source.is_pinned()) {
            constexpr auto chunk = cuda::WeightUploadStaging::chunk_bytes;
            for (std::size_t offset = 0; offset < fragment.bytes; offset += chunk) {
                const auto count = std::min(chunk, fragment.bytes - offset);
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaMemcpyAsync(data + offset, host + offset, count, cudaMemcpyHostToDevice, copy.get()));
            }
        } else {
            staging.upload(data, fragment.bytes, copy.get(),
                           [&](std::size_t offset, std::byte* destination, std::size_t count) {
                               if (fragment.read)
                                   fragment.read(fragment.file_offset + offset, destination, count);
                               else if (fragment.reader)
                                   fragment.reader->read(fragment.file_offset + offset, destination, count);
                               else
                                   std::memcpy(destination, host + offset, count);
                           });
        }
    }

    void queue(std::size_t index) {
        auto& target = slot(index);
        if (target.layer == index)
            return;
        if (target.source) {
            target.ready.synchronize();
            target.source.reset();
        }
        if (target.consumed)
            copy.wait(target.used);
        target.layer = std::numeric_limits<std::size_t>::max();
        const auto& layer = layers.at(index);
        target.source = cached(index);
        if (target.source)
            upload(target, {0, target.source->bytes.nbytes(), target.source->bytes});
        else if (layer.packed.defined())
            upload(target, {0, layer.packed.nbytes(), layer.packed});
        else
            for (const auto& fragment : layer.fragments)
                upload(target, fragment);
        target.ready.record(copy.get());
        target.layer = index;
        target.consumed = false;
    }

    void look_ahead(std::size_t index) {
        if (slot_count != 2 || index >= layers.size() || slot(index).layer == index)
            return;
        if (!staging.allocated_bytes() || layers[index].packed.defined()) {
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
    if (!device.is_cuda())
        throw std::invalid_argument("layer weight streaming requires CUDA");
    const cuda::DeviceGuard guard(device.index);
    impl_ = std::make_unique<Impl>(device, prefetch, pack_host);
}

LayerStream::~LayerStream() {
    const cuda::DeviceGuard guard(impl_->device.index);
    try {
        if (impl_->prefetch.valid())
            impl_->prefetch.wait();
        impl_->copy.synchronize();
        impl_->staging.finish();
        if (impl_->active)
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(impl_->compute.stream()));
        for (auto& slot : impl_->slots)
            if (slot.consumed)
                slot.used.synchronize();
    } catch (...) {
        std::terminate();
    }
}

namespace {

std::size_t next_offset(const DenseTensor& buffer, std::size_t& bytes) {
    if (!buffer.defined())
        return 0;
    if (!buffer.device().is_cpu() || !buffer.is_contiguous())
        throw std::invalid_argument("streamed layer weights require contiguous host buffers");
    constexpr auto limit = std::size_t(std::numeric_limits<std::int64_t>::max());
    if (bytes > limit - 255)
        throw std::overflow_error("streamed layer weight size overflow");
    const auto offset = (bytes + 255) & ~std::size_t(255);
    if (buffer.nbytes() > limit - offset)
        throw std::overflow_error("streamed layer weight size overflow");
    bytes = offset + buffer.nbytes();
    return offset;
}

} // namespace

std::shared_ptr<LayerStream> LayerStream::prepare_payloads(Device device, bool prefetch, const PackedLayers& layers,
                                                           const LayerFileRanges& files, bool transient) {
    auto stream = std::shared_ptr<LayerStream>(new LayerStream(device, prefetch, files.empty()));
    std::vector<std::size_t> sizes;
    std::vector<std::vector<std::pair<std::size_t, std::size_t>>> layouts;
    for (const auto& layer : layers) {
        auto& layout = layouts.emplace_back();
        std::size_t bytes = 0;
        for (const auto& payload : layer) {
            if (!payload.destination || payload.parts.empty())
                throw std::invalid_argument("streamed payload requires a destination and source parts");
            if (bytes > std::size_t(INT64_MAX) - 255)
                throw std::overflow_error("streamed payload size overflow");
            const auto offset = (bytes + 255) & ~std::size_t(255);
            auto end = offset;
            for (const auto& part : payload.parts) {
                if (!part.defined() || !part.device().is_cpu() || !part.is_contiguous() ||
                    part.nbytes() > std::size_t(INT64_MAX) - end)
                    throw std::invalid_argument("invalid streamed payload source");
                end += part.nbytes();
            }
            if (end == offset)
                throw std::invalid_argument("empty streamed payload");
            layout.emplace_back(offset, end - offset);
            bytes = end;
        }
        sizes.push_back(bytes);
    }
    stream->allocate(sizes, transient);
    for (std::size_t index = 0; index < layers.size(); ++index) {
        stream->allocate_host(sizes[index]);
        for (std::size_t field = 0; field < layers[index].size(); ++field) {
            const auto& payload = layers[index][field];
            const auto [offset, bytes] = layouts[index][field];
            auto next = offset;
            for (const auto& part : payload.parts) {
                stream->append(index, next, part, files);
                next += part.nbytes();
            }
            const std::array shape{static_cast<std::int64_t>(bytes)};
            *payload.destination = DenseTensor(stream->impl_->slot(index).bytes.storage(),
                                               make_contiguous_view(nullptr, shape, kUInt8, device), offset);
            stream->remember(index, *payload.destination);
        }
    }
    bind(stream);
    return stream;
}

void LayerStream::measure(const Tensor& tensor, std::size_t& bytes) {
    for (const auto* buffer : tensor.buffers())
        next_offset(*buffer, bytes);
}

void LayerStream::allocate(std::span<const std::size_t> sizes, bool transient) {
    if (sizes.empty() || std::find(sizes.begin(), sizes.end(), 0) != sizes.end())
        throw std::invalid_argument("streamed layer has no immutable weights");
    impl_->layers.reserve(sizes.size());
    impl_->maximum = *std::max_element(sizes.begin(), sizes.end());
    impl_->transient = transient;
    if (transient) {
        impl_->ram = std::make_shared<Impl::RamImages>();
        register_host_cache(impl_->ram);
    }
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
    if (transient) {
        // Unbacked views carry layout only and are never submitted to CUDA.
        for (std::size_t i = 0; i < impl_->slot_count; ++i)
            impl_->slots[i].bytes = vacant_arena(impl_->device, impl_->maximum);
    } else
        materialize();
}

void LayerStream::materialize() {
    if (impl_->resident)
        return;
    const cuda::DeviceGuard guard(impl_->device.index);
    const auto allocation_stream = cuda::current_stream(impl_->device.index);
    std::array<DenseTensor, 2> allocated;
    // Keep the old views intact if either allocation fails.
    for (std::size_t i = 0; i < impl_->slot_count; ++i)
        allocated[i] = cuda::empty({static_cast<std::int64_t>(impl_->maximum)},
                                   TensorOptions{}.device(impl_->device).dtype(kUInt8));
    if (impl_->needs_staging)
        impl_->staging.prepare(impl_->maximum);
    for (std::size_t i = 0; i < impl_->slot_count; ++i) {
        auto& slot = impl_->slots[i];
        slot.bytes = std::move(allocated[i]);
        slot.ready.record(allocation_stream.stream());
        impl_->copy.wait(slot.ready);
        observe_weight(slot.bytes);
    }
    impl_->resident = true;
    if (impl_->ram) {
        const auto used = impl_->ram->bytes().first;
        const auto available =
            optional_host_cache_room(sample_host_memory(), impl_->host_limit, impl_->maximum * impl_->slot_count);
        // Do not repeatedly spend RAM that the OS recovers by paging earlier
        // images out. Reserve the in-flight layer images before admitting cache.
        impl_->ram_admission_bytes = used + available;
    }
    rebind();
}

void LayerStream::remember(std::size_t layer, Tensor& tensor) {
    if (impl_->transient)
        impl_->bindings.push_back({layer, &tensor});
}

void LayerStream::rebind() {
    for (const auto& binding : impl_->bindings) {
        std::vector<DenseTensor> buffers;
        for (const auto* old : binding.target->buffers())
            buffers.push_back(old->defined() ? view(impl_->slot(binding.layer).bytes, *old, old->byte_offset())
                                             : DenseTensor{});
        *binding.target = replace_buffers(*binding.target, buffers);
    }
}

void LayerStream::release() {
    if (!impl_->transient || !impl_->resident)
        return;
    const cuda::DeviceGuard guard(impl_->device.index);
    if (impl_->prefetch.valid())
        impl_->prefetch.get();
    impl_->copy.synchronize();
    impl_->staging.finish();
    if (impl_->active)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(impl_->compute.stream()));
    for (auto& slot : impl_->slots)
        if (slot.consumed)
            slot.used.synchronize();
    for (std::size_t i = 0; i < impl_->slot_count; ++i) {
        auto& slot = impl_->slots[i];
        slot.bytes = vacant_arena(impl_->device, impl_->maximum);
        slot.layer = std::numeric_limits<std::size_t>::max();
        slot.consumed = false;
        slot.source.reset();
    }
    rebind();
    impl_->staging.reset();
    impl_->active = nullptr;
    impl_->compute = {};
    impl_->resident = false;
}

void LayerStream::allocate_host(std::size_t bytes) {
    if (bytes > std::numeric_limits<std::size_t>::max() - impl_->host)
        throw std::overflow_error("streamed model weight size overflow");
    auto& layer = impl_->layers.emplace_back(LayerStream::Impl::Layer{bytes, {}, {}});
    if (impl_->pack_host) {
        try {
            layer.packed = cuda::empty({static_cast<std::int64_t>(bytes)},
                                       TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(true));
        } catch (const ResourceExhausted&) {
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

void LayerStream::append(std::size_t index, std::size_t offset, const DenseTensor& buffer,
                         const LayerFileRanges& files) {
    auto& layer = impl_->layers.at(index);
    if (!buffer.nbytes())
        return;
    if (layer.packed.defined())
        std::memcpy(layer.packed.data_ptr<std::byte>() + offset, buffer.data_ptr(), buffer.nbytes());
    else {
        const auto mapped = files.find(buffer.data_ptr());
        if (mapped != files.end() && mapped->second.nbytes == buffer.nbytes()) {
            const auto& range = mapped->second;
            FileRangeReader* file = nullptr;
            if (!range.read) {
                auto& reader = impl_->readers[range.path];
                if (!reader)
                    reader = std::make_unique<FileRangeReader>(range.path, model_file_read_mode());
                if (range.offset > reader->size() || range.nbytes > reader->size() - range.offset)
                    throw std::out_of_range("streamed layer weight exceeds its file");
                file = reader.get();
            }
            impl_->needs_staging = true;
            if (!impl_->transient)
                impl_->staging.prepare(impl_->maximum);
            layer.fragments.push_back({offset, buffer.nbytes(), {}, file, range.offset, range.read});
            impl_->file += buffer.nbytes();
        } else {
            if (!buffer.is_pinned()) {
                impl_->needs_staging = true;
                if (!impl_->transient)
                    impl_->staging.prepare(impl_->maximum);
            }
            layer.fragments.push_back({offset, buffer.nbytes(), buffer});
            observe_weight(buffer);
        }
    }
}

Tensor LayerStream::pack(std::size_t index, const Tensor& tensor, std::size_t& bytes, const LayerFileRanges& files) {
    auto& layer = impl_->layers.at(index);
    const auto& target = impl_->slot(index).bytes;
    std::vector<DenseTensor> buffers;
    for (const auto* buffer : tensor.buffers()) {
        const auto offset = next_offset(*buffer, bytes);
        if (bytes > layer.size)
            throw std::logic_error("streamed layer weight layout changed during preparation");
        if (buffer->defined()) {
            append(index, offset, *buffer, files);
            buffers.push_back(view(target, *buffer, offset));
        } else
            buffers.emplace_back();
    }
    return replace_buffers(tensor, buffers);
}

void LayerStream::bind(const std::shared_ptr<LayerStream>& stream) {
    if (stream->impl_->file > stream->impl_->host)
        throw std::logic_error("file weight bytes exceed streamed layer image sizes");
    cuda::Executor::current().bind_layer_stream(stream);
    if (cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"))
        std::fprintf(stderr,
                     "native_layer_stream host_bytes=%zu file_bytes=%zu pinned_image_bytes=%zu staging_bytes=%zu "
                     "device_bytes=%zu slots=%zu files=%zu\n",
                     stream->host_bytes(), stream->file_bytes(), stream->impl_->pinned,
                     stream->impl_->staging.allocated_bytes(), stream->device_bytes(), stream->impl_->slot_count,
                     stream->impl_->readers.size());
}

void LayerStream::stage(std::size_t index) {
    const auto device = impl_->device;
    const cuda::DeviceGuard guard(device.index);
    const auto stream = cuda::current_stream(device.index);
    cudaStreamCaptureStatus capture;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
        throw std::logic_error("streamed layer weights require eager CUDA execution");
    if (index >= impl_->layers.size())
        throw std::out_of_range("streamed layer index is out of range");
    materialize();
    if (impl_->transient && cuda::env_lookup("TYLOINFER_TRACE_KERNEL_DISPATCH"))
        std::fprintf(stderr, "native_layer_stream stage=%zu ram_cache_bytes=%zu\n", index,
                     impl_->ram ? impl_->ram->bytes().first : 0);
    if (impl_->prefetch.valid())
        impl_->prefetch.get();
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

std::size_t LayerStream::host_bytes() const noexcept {
    return impl_->host - impl_->file + (impl_->ram ? impl_->ram->bytes().first : 0);
}
std::size_t LayerStream::file_bytes() const noexcept {
    return impl_->file - (impl_->ram ? impl_->ram->bytes().second : 0);
}
std::size_t LayerStream::device_bytes() const noexcept { return impl_->resident ? required_device_bytes() : 0; }
std::size_t LayerStream::required_device_bytes() const noexcept { return impl_->maximum * impl_->slot_count; }
bool LayerStream::transient() const noexcept { return impl_->transient; }

} // namespace tyloi::weights
