#pragma once

#include "engine/tensor/tensor.h"
#include "engine/weights/layout/placement.h"
#include "engine/weights/moe/spec.h"
#include "engine/weights/source/source.h"

#include <cstddef>
#include <cstdint>
#include <exception>
#include <functional>
#include <memory>
#include <optional>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

namespace tyloi::weights {

struct BiasWeight {
    ::tyloi::Tensor weight;
    ::tyloi::Tensor bias;
};

BiasWeight bias_rows(const BiasWeight& value, int64_t begin, int64_t count);

struct DenseProjections {
    std::vector<Tensor> gate_up;
    Tensor down;
};
} // namespace tyloi::weights

namespace tyloi::weights::fields {

/** Enumerate owning tensor handles and reject unsupported sharded streaming. */
template <class Visitor> void tensors(const ::tyloi::Tensor& weight, Visitor visit) {
    if (weight.representation<::tyloi::ShardedTensor>() != nullptr)
        throw std::runtime_error("streamed vision weights require one CUDA device");
    if (!weight || !weight.defined())
        return;
    visit(weight);
}

template <class Visitor> void tensors(const ::tyloi::weights::BiasWeight& weight, Visitor visit) {
    tensors(weight.weight, visit);
    if (weight.bias && weight.bias.defined())
        tensors(weight.bias, visit);
}

// Anything that enumerates its own tensors, such as a vision weight block.
template <class Weights, class Visitor,
          class = decltype(std::declval<Weights&>().visit_tensors(std::declval<Visitor>()))>
void tensors(Weights& weights, Visitor visit) {
    weights.visit_tensors(visit);
}

// Weight preparation: publish a copy of every tensor on `device`.
inline void to_device(::tyloi::Tensor& weight, ::tyloi::Device device) { weight = weight.relocated(device); }

inline void to_device(::tyloi::weights::BiasWeight& weight, ::tyloi::Device device) {
    to_device(weight.weight, device);
    if (weight.bias && weight.bias.defined())
        to_device(weight.bias, device);
}

template <class Weights> void to_device(Weights& weights, ::tyloi::Device device) { weights.to_device(device); }

template <class Weights> std::size_t bytes(const Weights& weights) {
    std::vector<std::shared_ptr<::tyloi::TensorStorage>> backings;
    tensors(weights, [&](const ::tyloi::Tensor& tensor) {
        const auto parts = tensor.backings();
        backings.insert(backings.end(), parts.begin(), parts.end());
    });
    return ::tyloi::backing_bytes(backings);
}

} // namespace tyloi::weights::fields

namespace tyloi::weights {
using LoadProgress = std::function<void(std::size_t completed, std::size_t total)>;

/** Reports completed layers without counting a failed construction as complete. */
class LayerLoadProgress {
  public:
    LayerLoadProgress(LoadProgress report, std::size_t completed, std::size_t total)
        : report_(std::move(report)), completed_(completed), total_(total), exceptions_(std::uncaught_exceptions()) {
        notify(completed_);
    }
    LayerLoadProgress(const LayerLoadProgress&) = delete;
    LayerLoadProgress& operator=(const LayerLoadProgress&) = delete;
    ~LayerLoadProgress() {
        if (std::uncaught_exceptions() == exceptions_)
            notify(completed_ + 1);
    }

  private:
    void notify(std::size_t completed) const noexcept {
        if (!report_ || !total_ || completed > total_)
            return;
        // A reporting failure must not interrupt weight construction or its cleanup.
        try {
            report_(completed, total_);
        } catch (...) {
        }
    }
    LoadProgress report_;
    std::size_t completed_, total_;
    int exceptions_;
};

// Only the synchronous initial load may publish worker startup frames.
// Background residency changes and later reloads have no startup listener.
class ExpertLoadProgressScope {
  public:
    using Listener = void (*)(std::size_t completed_bytes, std::size_t total_bytes);
    explicit ExpertLoadProgressScope(Listener listener) : previous_(std::exchange(current_, listener)) {}
    ~ExpertLoadProgressScope() { current_ = previous_; }
    ExpertLoadProgressScope(const ExpertLoadProgressScope&) = delete;
    ExpertLoadProgressScope& operator=(const ExpertLoadProgressScope&) = delete;
    static Listener current() noexcept { return current_; }

  private:
    inline static thread_local Listener current_ = nullptr;
    Listener previous_;
};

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

    void stage(std::size_t layer);

  private:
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

    struct Impl;
    std::unique_ptr<Impl> impl_;
};

std::vector<::tyloi::Tensor> pack_projections(std::vector<::tyloi::Tensor> weights, bool group_nint, bool cpu_layer);

} // namespace tyloi::weights

namespace tyloi {
class Residency;
}

struct MfqDropFileCacheGuard {
    bool& setting;
    bool previous;

    MfqDropFileCacheGuard(bool enabled, bool& value) : setting(value), previous(value) { setting = enabled; }

    ~MfqDropFileCacheGuard() { setting = previous; }
};

namespace tyloi::weights {
// The source and executor outlive all loading, including streamed media layers.
struct Loader {
    enum class EmbeddingMode { automatic, streamed, device };

    struct Options {
        MoeLoadOptions quant;
        bool grouped = true;
        bool shard_dense = false;
        bool ranges = true;
        bool preload = false;
        bool mirror_attention_kv = true;
        int min_slots = 8;
    };
    struct Placement {
        Device target{};
        bool drop_cache = false;
        ParallelConfig tensor;
        ParallelConfig experts;
    };

    Loader(const source::Source& source, Residency& residency, Options options, Placement placement);
    const tyloi::source::Source& source;
    Residency& residency;
    Options options;
    Placement placement;
    const char* role = "";
    LoadProgress progress;
    LayerLoadProgress track_layer(std::size_t completed, std::size_t total) const {
        return LayerLoadProgress(progress, completed, total);
    }

    Loader for_layer(Device target) const {
        auto result = *this;
        result.placement.target = target;
        return result;
    }
    Loader for_streamed_layers(std::string_view tensor_prefix, bool spare_memory_only = false) const;
    const LayerFileRanges& layer_files() const noexcept;
    bool has(const std::string& name) const { return has_tensor(source, name); }
    bool has_prefix(const std::string& prefix) const { return has_tensor_prefix(source, prefix); }
    static DenseTensor map_embedding_storage(const DenseTensor& cpu, int device, bool device_read_control = false);
    // Dense parameters promote half precision to F32; native/host preserve stored dtype.
    ::tyloi::Tensor tensor(const std::string& name) const;
    ::tyloi::Tensor native(const std::string& name) const;
    ::tyloi::Tensor host(const std::string& name) const;
    ::tyloi::Tensor norm(const std::string& name, std::int64_t width) const;
    BiasWeight biased(const std::string& weight_name, const std::string& bias_name = {}) const;
    BiasWeight affine(const std::string& weight_name, const std::string& bias_name) const;
    ::tyloi::Tensor weight(const std::string& name, std::optional<TensorParallelAxis> axis = std::nullopt,
                           const std::vector<tyloi::TensorParallelSlice>* slices = nullptr) const;
    // preserve_boundaries controls storage packing only.
    std::vector<::tyloi::Tensor> group(const std::vector<std::string>& names, size_t prefix = 0,
                                       const std::vector<tyloi::TensorParallelSlice>* slices = nullptr,
                                       bool preserve_boundaries = false) const;
    std::vector<::tyloi::Tensor> gate_up(const std::vector<std::string>& names, const ::tyloi::Tensor& down,
                                         size_t prefix = 2, bool preserve_boundaries = false) const;
    ::tyloi::Tensor embedding(const std::string& name, bool independent_output, std::size_t* host_bytes = nullptr,
                              EmbeddingMode mode = EmbeddingMode::automatic) const;
    ::tyloi::Tensor rows(const std::string& name) const;
    ::tyloi::Tensor experts(const std::string& name, bool cacheable = false, int layer = -1,
                            const std::string& role = {}, bool cpu_offloaded = false) const;
    ::tyloi::Tensor dense(const std::string& name) const;
    ::tyloi::Tensor routed(const std::string& name, int layer, int64_t experts, int64_t output, int64_t input,
                           const std::string& role = {}) const;
    std::size_t routed_resident_bytes(const std::string& name) const;
    std::vector<::tyloi::Tensor> routed_gate_up(const std::string& prefix, int layer, int64_t experts, int64_t width,
                                                int64_t input, const std::string& role = {}) const;

  private:
    std::shared_ptr<LayerFileRanges> layer_files_;
    Tensor read_host(const std::string& name) const;
    DenseTensor read_host_value(const std::string& name) const;
    ::tyloi::DenseTensor host_value(const std::string& name) const;
};
} // namespace tyloi::weights
