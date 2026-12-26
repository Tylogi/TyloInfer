#pragma once

#include "engine/tensor/tensor.h"
#include "engine/weights/fields.h"
#include "engine/weights/source/tensor.h"

#include <cstddef>
#include <memory>
#include <vector>

namespace tyloi::cuda {
class Executor;
}

namespace tyloi::weights {

// Prepare immutable device views over staged host or file payloads.
class LayerStream {
  public:
    // Concatenated byte payloads retain codec boundaries only in their consumers.
    struct Payload {
        Tensor* destination;
        std::vector<DenseTensor> parts;
    };
    using PackedLayers = std::vector<std::vector<Payload>>;
    static std::shared_ptr<LayerStream> prepare_payloads(Device, bool prefetch, const PackedLayers&,
                                                         const LayerFileRanges&, bool transient = false);
    template <class Layers>
    static std::shared_ptr<LayerStream> prepare(Device device, bool prefetch, Layers& layers,
                                                const LayerFileRanges& files, bool transient = false) {
        auto stream = std::shared_ptr<LayerStream>(new LayerStream(device, prefetch, files.empty()));
        std::vector<std::size_t> sizes;
        sizes.reserve(layers.size());
        for (auto& layer : layers) {
            std::size_t bytes = 0;
            fields::tensors(layer, [&](const Tensor& weight) { measure(weight, bytes); });
            sizes.push_back(bytes);
        }
        stream->allocate(sizes, transient);
        for (std::size_t index = 0; index < layers.size(); ++index) {
            stream->allocate_host(sizes[index]);
            std::size_t offset = 0;
            fields::tensors(layers[index], [&](Tensor& weight) {
                weight = stream->pack(index, weight, offset, files);
                stream->remember(index, weight);
            });
        }
        bind(stream);
        return stream;
    }

    ~LayerStream();
    std::size_t host_bytes() const noexcept;
    std::size_t file_bytes() const noexcept;
    std::size_t device_bytes() const noexcept;
    std::size_t required_device_bytes() const noexcept;
    bool transient() const noexcept;
    // The model's tensor handles outlive this stream. Retire all consumers
    // before releasing views; the next stage recreates the same two-slot plan.
    void release();

  private:
    friend class cuda::Executor;
    LayerStream(Device device, bool prefetch, bool pack_host);
    static void measure(const Tensor&, std::size_t& bytes);
    void allocate(std::span<const std::size_t> sizes, bool transient);
    void remember(std::size_t layer, Tensor& tensor);
    void materialize();
    void rebind();
    void allocate_host(std::size_t bytes);
    Tensor pack(std::size_t layer, const Tensor&, std::size_t& offset, const LayerFileRanges&);
    void append(std::size_t layer, std::size_t offset, const DenseTensor&, const LayerFileRanges&);
    static void bind(const std::shared_ptr<LayerStream>& stream);
    void stage(std::size_t layer);

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

} // namespace tyloi::weights
