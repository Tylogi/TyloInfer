#include "mlx_gguf_expert_cache.h"
#include "mlx_gguf_prefill.h"
#include "mlx_gguf_staged.h"
#include "mlx_gguf_internal.h"
#include "mlx_gguf_expert_cache_internal.h"
#include "mlx_expert_segment_cache.h"
#include "mlx_expert_segment_cache_internal.h"
#include "engine/backends/metal/native/kernel_prepare.h"
#include "mlx_expert_activity.h"
#include "mlx_resource_telemetry.h"
#include "mlx_moe_ops.h"
#include "engine/backends/metal/native/resident_allocations.h"
#include "engine/backends/metal/native/tensor/tensor.h"
#include "engine/weights/source/source.h"
#include "engine/weights/memory.h"
#include <algorithm>
#include <array>
#include <climits>
#include <cmath>
#include <mutex>

namespace tyloi::metal {
namespace gguf_cache_detail {
std::size_t metadata_reservation(const std::vector<Layer>& layers) {
    std::size_t total = 0;
    const auto add = [&](std::size_t bytes) {
        const auto reserved = segment_metadata_reservation(bytes);
        if (reserved > SIZE_MAX - total)
            throw std::overflow_error("GGUF metadata extent is too large");
        total += reserved;
    };
    for (const auto& layer : layers)
        for (const auto& projection : layer) {
            if (!projection.expert_dtypes.empty())
                add(std::size_t(projection.shape[0]) * 2 * sizeof(std::uint32_t));
            if (projection.rotation)
                add(projection.rotation->signs.empty() ? sizeof(float)
                                                       : projection.rotation->signs.size() * sizeof(float));
        }
    return total;
}
std::size_t resident_reservation(const std::vector<Layer>& layers) {
    std::size_t total = metadata_reservation(layers);
    for (const auto& layer : layers)
        for (const auto& p : layer) {
            if (!p.expert_dtypes.empty())
                return 0;
            const auto planes = gguf_staged_enabled()
                                    ? MlxGgufStagedPrefill::plane_sizes(gguf_format_id(p.dtype), p.shape[0], p.shape[1],
                                                                        p.shape[2], bool(p.rotation))
                                    : std::nullopt;
            std::size_t staged = 0;
            if (planes)
                for (const auto bytes : *planes)
                    staged += segment_metadata_reservation(bytes);
            else
                staged = segment_metadata_reservation(std::size_t(p.shape[0]) * p.shape[1] * p.stride);
            const auto native =
                !p.rotation && p.shape[1] % 64 == 0
                    ? mlx_native_gguf_packed_bytes(gguf_format_id(p.dtype), p.shape[0] * p.shape[1], p.shape[2])
                    : std::nullopt;
            const auto reserved = std::max(staged, native ? segment_metadata_reservation(*native) : 0);
            if (reserved > SIZE_MAX - total)
                throw std::overflow_error("GGUF resident extent is too large");
            total += reserved;
        }
    return total;
}
const StringMetadata& metadata(const tyloi::weights::Source& source) { return source.metadata(); }
const std::string& dtype(const tyloi::weights::Source& source, const std::string& name) {
    return tyloi::weights::require_tensor(source, name).dtype;
}
std::uint64_t extent(const tyloi::weights::Source& source, const std::string& name) {
    return tyloi::weights::require_tensor(source, name).nbytes;
}
std::vector<std::int64_t> shape(const tyloi::weights::Source& source, const std::string& name,
                                tyloi::weights::Metadata& shapes) {
    const auto& tensor = tyloi::weights::require_tensor(source, name);
    if (tensor.shape)
        return *tensor.shape;
    if (shapes.is_null()) {
        const auto found = source.metadata().find("tensor_shapes");
        if (found == source.metadata().end())
            throw std::runtime_error("missing tensor shape: " + name);
        shapes = tyloi::weights::Metadata::parse(found->second);
    }
    if (!shapes.contains(name))
        throw std::runtime_error("missing tensor shape: " + name);
    return shapes.at(name).get<std::vector<std::int64_t>>();
}
void prepared(const tyloi::weights::Source&, const std::string&) {}

std::optional<Projection::Rotation> rotation(const tyloi::weights::Source& source,
                                             const tyloi::weights::Metadata& layouts, const std::string& name) {
    if (const auto* transforms = source.hadamard_transforms()) {
        const auto found = transforms->find(name);
        if (found == transforms->end())
            return std::nullopt;
        return Projection::Rotation{found->second.block_size,
                                    std::vector<float>(found->second.signs.begin(), found->second.signs.end())};
    }
    if (!source.metadata().contains("gguf_hadamard")) {
        const auto required = source.metadata().find("gguf_requires_hadamard");
        if (required != source.metadata().end() && required->second == "true")
            throw std::invalid_argument("GGUF Hadamard descriptors are missing");
    }
    if (!layouts.contains(name))
        return std::nullopt;
    const auto& entry = layouts.at(name);
    return Projection::Rotation{entry.at("block_size").get<std::int64_t>(),
                                entry.at("signs").get<std::vector<float>>()};
}
bool normalized_rotations(const tyloi::weights::Source& source) { return source.hadamard_transforms() != nullptr; }
} // namespace gguf_cache_detail
using gguf_cache_detail::describe;
using gguf_cache_detail::Layer;

namespace {
using namespace mlx::core;
using namespace gguf_cache_detail;

void configure(MlxGgufWeight& weight, const Projection& projection) {
    if (projection.rotation)
        weight.set_hadamard(projection.rotation->block, projection.rotation->signs);
}

std::optional<MlxGgufPrefillPlan> ffn_plan(const std::array<MlxGgufWeight, 3>& w, const array& input,
                                           const array& ids) {
    if (w[0].has_mixed_formats() || w[1].has_mixed_formats() || w[2].has_mixed_formats())
        return std::nullopt;
    if (!gguf_compact_ffn_available(w[0], w[1], w[2], ids) &&
        !(gguf_expert_prefill_available(input) && !gguf_short_sparse_routes(ids, w[0].expert_count())))
        return std::nullopt;
    const int tile = gguf_prefill_tile_rows(w[0], w[1], w[2], ids);
    if (tile == 16 && (w[0].has_staged_planes() || w[1].has_staged_planes() || w[2].has_staged_planes()))
        return std::nullopt;
    return MlxGgufPrefillPlan(input, ids, w[0].expert_count(), tile);
}

array ffn(const std::array<MlxGgufWeight, 3>& w, const array& input, const array& ids, const array& weights,
          bool float_accumulation = false, float limit = 0.f) {
    if (const auto plan = ffn_plan(w, input, ids))
        return plan->down(w[2], plan->gate_up(w[0], w[1], nullptr, nullptr, limit), weights, float_accumulation);
    std::optional<MlxGgufRoutePlan> plan;
    if (ids.shape(0) > 6)
        plan = gguf_route_plan(ids, w[0].expert_count(),
                               w[0].has_mixed_formats() && w[1].has_mixed_formats() && w[2].has_mixed_formats());
    const auto* routes = plan ? &*plan : nullptr;
    auto hidden = w[0].routed_swiglu(w[1], input, ids, routes, limit);
    if (!float_accumulation)
        return w[2].routed_weighted_matmul(hidden, ids, weights, routes);
    auto pairs = w[2].routed_matmul(hidden, ids, false, routes);
    return moe_weighted_reduce(float_accumulation ? astype(pairs, float32) : pairs, weights);
}
} // namespace

struct MlxGgufExpertCache::Impl {
    struct RouteSample {
        ExpertHeat heat;
        std::optional<array> ids;
        unsigned calls = 0;

        void collect(int experts) {
            if (ids && ids->is_available()) {
                heat.observe(*ids, experts);
                ids.reset();
            }
        }
        std::optional<array>* capture(int experts) {
            // Bound the retained samples to one per layer. Never evaluate or
            // wait for an MLX graph to satisfy a monitoring request.
            if (MlxKernelPreparation::collecting() || calls++ % 4)
                return nullptr;
            collect(experts);
            return &ids;
        }
    };
    std::vector<RouteSample> samples;
    std::vector<Layer> layers;
    std::vector<std::optional<std::array<MlxGgufWeight, 3>>> weights;
    std::vector<std::optional<std::array<MlxNativeGgufWeight, 3>>> native;
    std::unique_ptr<MlxExpertSegmentCache> cache;
    std::unique_ptr<SegmentPlan> source;
    std::size_t limit = 0, resident_bytes = 0, resident_capacity;
    bool uniform;
    int workers;
    MlxSsdExpertCacheStats counters;
    MlxResourceTelemetry resources;
    std::optional<array> pending;
    mutable std::mutex mutex;

    Impl(std::vector<Layer> value, MlxExpertSegmentCache::Plan plan, std::size_t capacity, std::size_t budget,
         int workers)
        : layers(std::move(value)), source(std::make_unique<SegmentPlan>(*plan.impl_)), limit(budget),
          resident_capacity(capacity), workers(workers) {
        samples.resize(layers.size());
        weights.resize(layers.size());
        native.resize(layers.size());
        uniform = std::all_of(layers.begin(), layers.end(), [](const auto& layer) {
            return std::all_of(layer.begin(), layer.end(), [](const auto& p) { return p.expert_dtypes.empty(); });
        });
        if (budget < resident_capacity || !uniform)
            cache = std::make_unique<MlxExpertSegmentCache>(std::move(plan), budget, workers, true);
    }
    void drain() {
        if (cache)
            cache->drain();
        if (pending) {
            pending->eval();
            pending.reset();
        }
    }
    void clear_weights() {
        for (auto& sample : samples)
            sample = {};
        weights.assign(layers.size(), std::nullopt);
        native.assign(layers.size(), std::nullopt);
        resident_bytes = 0;
        resources.set({0, 0, 0, source->backing, 0});
    }
    MlxGgufWeight read_projection(std::size_t index, int p) {
        const auto& projection = layers[index][p];
        const auto& field = source->layers[index].source.fields[p];
        const auto bytes = std::size_t(projection.shape[0]) * projection.shape[1] * projection.stride;
        auto weight = MlxGgufWeight::allocate_packed(projection.dtype, projection.shape, bytes);
        auto storage = tyloi::metal::as_array(weight.bytes_);
        auto* destination = reinterpret_cast<std::byte*>(storage.data<std::uint8_t>());
        const auto& reader = source->readers.at(field.tensor);
        if (field.expert_offsets.empty()) {
            const std::array target{std::span(destination, bytes)};
            reader.read(field.begin(0), target);
            ++counters.read_calls;
        } else {
            for (int expert = 0; expert < projection.shape[0]; ++expert) {
                const auto size = field.size(expert);
                const std::array target{std::span(destination, size)};
                reader.read(field.begin(expert), target);
                destination += size;
                ++counters.read_calls;
            }
        }
        counters.bytes_read += bytes;
        return weight;
    }
    std::size_t layer_bytes(std::size_t index) const {
        std::vector<std::shared_ptr<tensor::TensorStorage>> storage;
        if (weights[index])
            for (const auto& weight : *weights[index]) {
                const auto buffers = weight.backings();
                storage.insert(storage.end(), buffers.begin(), buffers.end());
            }
        if (native[index])
            for (const auto& weight : *native[index])
                for (const auto& plane : weight.planes) {
                    const auto buffers = tyloi::metal::tensor(plane).backings();
                    storage.insert(storage.end(), buffers.begin(), buffers.end());
                }
        return tensor::backing_bytes(storage);
    }
    void release_layer(std::size_t index) {
        drain();
        resident_bytes -= layer_bytes(index);
        weights[index].reset();
        native[index].reset();
        resources.set({0, 0, resident_bytes, source->backing, 0});
    }
    bool prepare_fused(std::size_t index) {
        const auto& layer = layers.at(index);
        if (cache || std::any_of(layer.begin(), layer.end(), [](const auto& p) {
                return p.rotation || !p.expert_dtypes.empty() || p.shape[1] % 64 ||
                       !mlx_native_gguf_packed_bytes(gguf_format_id(p.dtype), p.shape[0] * p.shape[1], p.shape[2]);
            }))
            return false;
        if (native[index])
            return true;
        release_layer(index);
        tyloi::weights::Memory ledger;
        tyloi::weights::LoadScope scope(ledger);
        const auto load = [&](int p) {
            auto raw = read_projection(index, p);
            const auto& shape = layer[p].shape;
            auto result = mlx_native_gguf_pack(tyloi::metal::as_array(raw.bytes_), raw.format_, shape[0] * shape[1],
                                               shape[2], raw.row_bytes_);
            result.outputs = shape[1];
            result.experts = shape[0];
            eval(std::vector<array>(result.planes.begin(), result.planes.end()));
            return result;
        };
        auto loaded = std::array{load(0), load(1), load(2)};
        native[index] = std::move(loaded);
        const auto bytes = layer_bytes(index);
        if (resident_bytes > limit || bytes > limit - resident_bytes) {
            native[index].reset();
            throw std::runtime_error("native GGUF layout exceeds the routed cache budget");
        }
        resident_bytes += bytes;
        counters.loads += layer[0].shape[0];
        resources.set({0, 0, resident_bytes, source->backing, 0});
        return true;
    }
    const std::array<MlxGgufWeight, 3>& resident_layer(std::size_t index) {
        if (!weights[index]) {
            if (native[index])
                release_layer(index);
            // These buffers belong to the routed cache budget, not the dense
            // model ledger. Consumers retain the immutable arrays themselves.
            tyloi::weights::Memory ledger;
            tyloi::weights::LoadScope scope(ledger);
            const auto& layer = layers[index];
            const auto load = [&](int p) {
                auto weight = read_projection(index, p);
                configure(weight, layer[p]);
                if (gguf_staged_enabled())
                    MlxGgufStagedPrefill::prepare(weight);
                return weight;
            };
            auto loaded = std::array{load(0), load(1), load(2)};
            std::vector<std::shared_ptr<tensor::TensorStorage>> storage;
            for (const auto& weight : loaded) {
                auto backing = weight.backings();
                storage.insert(storage.end(), backing.begin(), backing.end());
            }
            const auto bytes = tensor::backing_bytes(storage);
            if (resident_bytes > limit || bytes > limit - resident_bytes)
                throw std::runtime_error("resident GGUF layout exceeds the routed cache budget");
            resident_bytes += bytes;
            counters.loads += layer[0].shape[0];
            weights[index] = std::move(loaded);
            resources.set({0, 0, resident_bytes, source->backing, 0});
        }
        return *weights[index];
    }
    const std::array<MlxGgufWeight, 3>& layer_weights(std::size_t index) {
        if (!weights[index]) {
            const auto& layer = layers[index];
            const auto& tables = cache->address_tables(index);
            const auto load = [&](int p) {
                auto weight = layer[p].expert_dtypes.empty()
                                  ? MlxGgufWeight::from_address_table(layer[p].dtype, layer[p].shape, tables[p],
                                                                      cache->residency())
                                  : MlxGgufWeight::from_mixed_address_table(layer[p].shape, layer[p].expert_dtypes,
                                                                            tables[p], cache->residency());
                configure(weight, layer[p]);
                return weight;
            };
            auto loaded = std::array{load(0), load(1), load(2)};
            std::vector<std::shared_ptr<tensor::TensorStorage>> storage;
            for (const auto& weight : loaded) {
                auto backing = weight.backings();
                storage.insert(storage.end(), backing.begin(), backing.end());
            }
            cache->record_metadata(storage);
            weights[index] = std::move(loaded);
        }
        return *weights[index];
    }
};

MlxGgufExpertCache::Plan::Plan(std::unique_ptr<Impl> impl) : impl_(std::move(impl)) {}
MlxGgufExpertCache::Plan::Plan(Plan&&) noexcept = default;
MlxGgufExpertCache::Plan& MlxGgufExpertCache::Plan::operator=(Plan&&) noexcept = default;
MlxGgufExpertCache::Plan::~Plan() = default;
std::size_t MlxGgufExpertCache::Plan::minimum() const noexcept { return impl_->segments.minimum(); }
std::size_t MlxGgufExpertCache::Plan::capacity() const noexcept { return impl_->resident_capacity; }
MlxGgufExpertCache::Plan MlxGgufExpertCache::plan(const tyloi::weights::Source& source,
                                                  const std::vector<std::string>& prefixes) {
    auto description = describe(source, prefixes);
    auto segments = MlxExpertSegmentCache::plan(source, std::move(description.segments));
    segments.reserve_metadata(gguf_cache_detail::metadata_reservation(description.layers));
    return Plan(std::make_unique<Plan::Impl>(std::move(description.layers), std::move(segments)));
}
MlxGgufExpertCache::MlxGgufExpertCache(Plan plan, std::size_t budget, int workers)
    : impl_(std::make_shared<Impl>(std::move(plan.impl_->layers), std::move(plan.impl_->segments),
                                   plan.impl_->resident_capacity, budget, workers)) {}
MlxGgufExpertCache::MlxGgufExpertCache(const tyloi::weights::Source& source, const std::vector<std::string>& prefixes,
                                       std::size_t budget, int workers)
    : MlxGgufExpertCache(plan(source, prefixes), budget, workers) {}

void MlxGgufExpertCache::validate_layer(std::size_t layer, int experts, int input, int intermediate) const {
    if (impl_->layers.at(layer)[0].shape != Shape{experts, intermediate, input})
        throw std::invalid_argument("GGUF expert cache layer does not match model geometry");
}
void MlxGgufExpertCache::prepare_layer(std::size_t index, int top_k, float limit) const {
    if (!std::isfinite(limit) || limit < 0.f)
        throw std::invalid_argument("invalid GGUF SwiGLU limit");
    auto* preparation = MlxKernelPreparation::current();
    if (!preparation)
        return;
    const auto& layer = impl_->layers.at(index);
    if (top_k < 1 || top_k > layer[0].shape[0])
        throw std::invalid_argument("invalid GGUF preparation route count");
    if (impl_->native[index])
        return;
    if (!impl_->cache) {
        const auto& weights = impl_->resident_layer(index);
        preparation->collect([&] {
            for (const auto dtype : {float16, bfloat16})
                for (const auto rows : preparation->row_buckets())
                    preparation->add(gguf_routed_ffn(weights, zeros({rows, layer[0].shape[2]}, dtype),
                                                     zeros({rows, top_k}, int32), zeros({rows, top_k}, float32), limit,
                                                     true));
        });
    }
    if (std::any_of(layer.begin(), layer.end(), [](const Projection& p) { return !p.expert_dtypes.empty(); })) {
        const auto metadata_weight = [&](int p) {
            auto table = zeros({layer[p].shape[0]}, uint64);
            table.eval();
            const auto bytes = static_cast<MTL::Buffer*>(table.buffer().ptr())->allocatedSize();
            std::shared_ptr<tyloi::metal::ResidentAllocations> residency =
                tyloi::metal::ResidentAllocations::retain_arrays({table}, bytes, true);
            auto weight =
                layer[p].expert_dtypes.empty()
                    ? MlxGgufWeight::from_address_table(layer[p].dtype, layer[p].shape, table, std::move(residency))
                    : MlxGgufWeight::from_mixed_address_table(layer[p].shape, layer[p].expert_dtypes, table,
                                                              std::move(residency));
            configure(weight, layer[p]);
            return weight;
        };
        const std::array weights{metadata_weight(0), metadata_weight(1), metadata_weight(2)};
        preparation->collect([&] {
            for (const auto rows : preparation->row_buckets())
                for (const bool partial : {false, true})
                    preparation->add(ffn(weights, zeros({rows, layer[0].shape[2]}, float16),
                                         zeros({rows, top_k}, int32), zeros({rows, top_k}, float32), partial, limit));
        });
        return;
    }
    std::array<std::vector<array>, 3> values;
    for (int p = 0; p < 3; ++p)
        values[p].push_back(zeros({layer[p].shape[1], layer[p].stride}, uint8));
    eval(values[0][0], values[1][0], values[2][0]);
    const std::vector<std::int32_t> selected{0};
    std::array<MlxGgufWeight, 3> weights{
        MlxGgufWeight::from_experts(layer[0].dtype, layer[0].shape, selected, values[0]),
        MlxGgufWeight::from_experts(layer[1].dtype, layer[1].shape, selected, values[1]),
        MlxGgufWeight::from_experts(layer[2].dtype, layer[2].shape, selected, values[2])};
    for (int p = 0; p < 3; ++p)
        configure(weights[p], layer[p]);
    preparation->collect([&] {
        for (const auto rows : preparation->row_buckets())
            for (const bool partial : {false, true})
                preparation->add(ffn(weights, zeros({rows, layer[0].shape[2]}, float16), zeros({rows, top_k}, int32),
                                     zeros({rows, top_k}, float32), partial, limit));
    });
}
array MlxGgufExpertCache::apply_ffn(std::size_t layer_index, const array& input, const array& ids,
                                    const array& route_weights, const array* parallel, float limit) {
    return apply_ffn_impl(layer_index, input, ids, route_weights, parallel, limit, false);
}
array MlxGgufExpertCache::apply_unique_ffn(std::size_t layer_index, const array& input, const array& ids,
                                           const array& route_weights, float limit) {
    return apply_ffn_impl(layer_index, input, ids, route_weights, nullptr, limit, true);
}
array MlxGgufExpertCache::apply_ffn_impl(std::size_t layer_index, const array& input, const array& ids,
                                         const array& route_weights, const array* parallel, float limit,
                                         bool unique_per_token) {
    std::lock_guard lock(impl_->mutex);
    if (!std::isfinite(limit) || limit < 0.f)
        throw std::invalid_argument("invalid GGUF SwiGLU limit");
    const auto& layer = impl_->layers.at(layer_index);
    if (ids.ndim() != 2 || route_weights.shape() != ids.shape() || input.ndim() == 0 ||
        input.shape(-1) != layer[0].shape[2] || input.size() / layer[0].shape[2] != std::size_t(ids.shape(0)))
        throw std::invalid_argument("GGUF expert FFN inputs and routes disagree");
    if (!impl_->cache) {
        const auto& weights = impl_->resident_layer(layer_index);
        auto output = unique_per_token ? gguf_routed_ffn(weights, input, ids, route_weights, limit, true)
                                       : ffn(weights, input, ids, route_weights, false, limit);
        if (auto* sample = impl_->samples[layer_index].capture(layer[0].shape[0]))
            *sample = ids;
        impl_->pending = output;
        impl_->counters.requests += ids.size();
        impl_->counters.hits += ids.size();
        return output.dtype() == input.dtype() ? output : astype(output, input.dtype());
    }
    std::optional<MlxGgufRoutePlan> plan;
    std::optional<MlxGgufPrefillPlan> prefill;
    auto output = impl_->cache->apply(
        layer_index, ids, 2,
        [&] {
            const auto& weights = impl_->layer_weights(layer_index);
            if (!prefill)
                prefill = ffn_plan(weights, input, ids);
            if (prefill) {
                return prefill->gate_up(weights[0], weights[1], nullptr, nullptr, limit);
            }
            if (!plan && ids.shape(0) > 6)
                plan = gguf_route_plan(ids, weights[0].expert_count(),
                                       weights[0].has_mixed_formats() && weights[1].has_mixed_formats() &&
                                           weights[2].has_mixed_formats());
            return weights[0].routed_swiglu(weights[1], input, ids, plan ? &*plan : nullptr, limit);
        },
        [&](const array& hidden, bool partial) {
            if (prefill)
                return prefill->down(impl_->layer_weights(layer_index)[2], hidden, route_weights, partial);
            if (!partial)
                return impl_->layer_weights(layer_index)[2].routed_weighted_matmul(hidden, ids, route_weights,
                                                                                   plan ? &*plan : nullptr);
            auto pairs =
                impl_->layer_weights(layer_index)[2].routed_matmul(hidden, ids, false, plan ? &*plan : nullptr);
            return moe_weighted_reduce(partial ? astype(pairs, float32) : pairs, route_weights);
        },
        parallel);
    return output.dtype() == input.dtype() ? output : astype(output, input.dtype());
}
bool MlxGgufExpertCache::prepare_fused(std::size_t layer) {
    std::lock_guard lock(impl_->mutex);
    return impl_->prepare_fused(layer);
}
std::optional<array> MlxGgufExpertCache::apply_fused(std::size_t layer, const array& input,
                                                     const std::array<MlxNativeGgufWeight, 3>& shared,
                                                     const array& router, const array& scalar_gate, const array& slots,
                                                     int top_k, bool uniform_expert_rows, bool short_expert_tiles) {
    std::lock_guard lock(impl_->mutex);
    if (!impl_->prepare_fused(layer))
        return std::nullopt;
    auto output = mlx_native_gguf_moe({*impl_->native[layer], shared, router, scalar_gate, slots, top_k}, input,
                                      uniform_expert_rows, short_expert_tiles,
                                      impl_->samples[layer].capture(impl_->layers[layer][0].shape[0]));
    if (!MlxKernelPreparation::collecting()) {
        impl_->pending = output;
        const auto routes = input.size() / input.shape(-1) * top_k;
        impl_->counters.requests += routes;
        impl_->counters.hits += routes;
    }
    return output;
}
void MlxGgufExpertCache::set_prefill_next_rows(std::size_t layer, std::size_t rows) {
    std::lock_guard lock(impl_->mutex);
    if (impl_->cache)
        impl_->cache->set_prefill_next_rows(layer, rows);
}
void MlxGgufExpertCache::preload() {
    std::lock_guard lock(impl_->mutex);
    if (impl_->cache)
        impl_->cache->preload();
    else
        for (std::size_t layer = 0; layer < impl_->layers.size(); ++layer)
            if (!impl_->native[layer])
                impl_->resident_layer(layer);
}
void MlxGgufExpertCache::drain() {
    std::lock_guard lock(impl_->mutex);
    impl_->drain();
}
bool MlxGgufExpertCache::requires_row_admission() const noexcept { return bool(impl_->cache); }
std::size_t MlxGgufExpertCache::limit_bytes() const noexcept {
    return impl_->cache ? impl_->cache->limit_bytes() : impl_->limit;
}
std::size_t MlxGgufExpertCache::backing_bytes() const noexcept { return impl_->source->backing; }
std::size_t MlxGgufExpertCache::resident_bytes() const noexcept {
    return impl_->cache ? impl_->cache->resident_bytes() : impl_->resident_bytes;
}
std::size_t MlxGgufExpertCache::set_limit(std::size_t bytes) {
    std::lock_guard lock(impl_->mutex);
    if (impl_->cache) {
        if (!impl_->uniform || bytes < impl_->resident_capacity)
            return impl_->cache->set_limit(bytes);
        impl_->drain();
        const auto before = impl_->cache->resident_bytes();
        impl_->clear_weights();
        impl_->cache.reset();
        impl_->limit = bytes;
        return before;
    }
    const auto minimum = impl_->source->maximum_entry + impl_->source->metadata_reserve;
    if (bytes < minimum)
        throw std::invalid_argument("GGUF expert cache budget is below its minimum");
    impl_->drain();
    impl_->limit = bytes;
    const auto before = impl_->resident_bytes;
    if (bytes < impl_->resident_capacity) {
        impl_->clear_weights();
        MlxExpertSegmentCache::Plan plan(std::make_unique<SegmentPlan>(*impl_->source));
        impl_->cache = std::make_unique<MlxExpertSegmentCache>(std::move(plan), bytes, impl_->workers, true);
    }
    const auto after = resident_bytes();
    return before > after ? before - after : 0;
}
weights::ExpertActivitySnapshot MlxGgufExpertCache::expert_activity() const {
    std::lock_guard lock(impl_->mutex);
    if (impl_->cache)
        return impl_->cache->expert_activity();
    weights::ExpertActivitySnapshot rows;
    rows.reserve(impl_->layers.size());
    for (std::size_t i = 0; i < impl_->layers.size(); ++i) {
        const int count = impl_->layers[i][0].shape[0];
        auto& sample = impl_->samples[i];
        sample.collect(count);
        rows.push_back(sample.heat.snapshot(count, impl_->weights[i] || impl_->native[i]));
    }
    return rows;
}

MlxSsdExpertCacheStats MlxGgufExpertCache::stats() const {
    std::lock_guard lock(impl_->mutex);
    if (impl_->cache)
        return impl_->cache->stats();
    auto result = impl_->counters;
    result.resident_bytes = impl_->resident_bytes;
    for (std::size_t i = 0; i < impl_->weights.size(); ++i)
        if (impl_->weights[i] || impl_->native[i])
            result.resident_experts += impl_->layers[i][0].shape[0];
    return result;
}
void MlxGgufExpertCache::clear() {
    std::lock_guard lock(impl_->mutex);
    impl_->drain();
    if (impl_->cache)
        impl_->cache->clear();
    impl_->clear_weights();
}
} // namespace tyloi::metal
