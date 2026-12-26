#include "engine/weights/moe/ggml_bank.h"
#include "experts.h"
#include "engine/weights/encoding/mfe.h"
#include "engine/weights/moe/prepare/dispatch.h"
#include "engine/weights/moe/prepare/prepare.h"
#include "engine/weights/moe/prepare/projection.h"
#include "engine/weights/cache/routed_cache.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/moe/routed_groups.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/kernels/moe/routed_snapshot.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/weights/encoding/format_features.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"

#include <algorithm>
#include <cassert>
#include <limits>
#include <stdexcept>
#include <utility>

bool tyloi::MfeTensor::nint_only() const {
    return !pools.empty() && std::all_of(pools.begin(), pools.end(),
                                         [](const MixedMoePool& pool) { return pool.family == MixedMoeFamily::Nint; });
}

bool tyloi::MfeTensor::defined() const noexcept {
    if (n_experts <= 0 || out_per_expert <= 0 || neuron_len <= 0)
        return false;
    if (routed_bank)
        return routed_bank->valid() && bool(representation);
    if (cached_source)
        return true;
    if (!shards.empty()) {
        for (const auto& shard : shards)
            if (!shard.weight || !shard.weight->defined())
                return false;
        return true;
    }
    if (compact) {
        if (compact->empty())
            return false;
        for (const auto& pool : *compact)
            if (!pool.weight.defined() || !pool.expert_local.defined())
                return false;
        return true;
    }
    if (pools.empty())
        return false;
    for (const auto& pool : pools) {
        const auto* payload = pool.payload();
        if (!(payload ? payload->defined() : pool.nepq.indices_packed.defined()) || !pool.expert_local.defined())
            return false;
    }
    return true;
}

std::int64_t tyloi::MfeTensor::numel() const {
    TensorView view;
    view.rank = 3;
    view.sizes[0] = n_experts;
    view.sizes[1] = out_per_expert;
    view.sizes[2] = neuron_len;
    return view.numel();
}

std::size_t tyloi::MfeTensor::nbytes() const {
    const auto elements = numel();
    if (static_cast<std::uint64_t>(elements) > std::numeric_limits<std::size_t>::max() / 2)
        throw std::overflow_error("tensor byte count overflow");
    return static_cast<std::size_t>(elements) * 2;
}

std::size_t tyloi::MfeTensor::backing_nbytes() const { return backing_bytes(buffers()); }

std::int64_t tyloi::MfeTensor::size(std::int64_t dimension) const {
    if (dimension < 0)
        dimension += 3;
    switch (dimension) {
    case 0:
        return n_experts;
    case 1:
        return out_per_expert;
    case 2:
        return neuron_len;
    default:
        throw std::out_of_range("tensor dimension is out of range");
    }
}

const tyloi::Device& tyloi::MfeTensor::device() const noexcept {
    if (routed_bank)
        return routed_bank->target;
    if (cached_source)
        return source_device;
    if (!shards.empty() && shards.front().weight)
        return shards.front().weight->device();
    if (compact && !compact->empty())
        return compact->front().expert_local.device();
    for (const auto& pool : pools) {
        const auto* payload = pool.payload();
        if (payload && payload->defined())
            return payload->device();
        if (!payload && pool.nepq.indices_packed.defined())
            return pool.nepq.indices_packed.device();
    }
    static const Device unprepared{};
    return unprepared;
}

std::vector<const tyloi::DenseTensor*> tyloi::MfeTensor::buffers() const {
    std::vector<const DenseTensor*> result;
    if (routed_bank) {
        if (routed_bank->resident.defined())
            result.push_back(&routed_bank->resident);
        if (routed_bank->resident_addresses.defined())
            result.push_back(&routed_bank->resident_addresses);
    }
    if (compact)
        for (const auto& pool : *compact) {
            auto values = pool.weight.buffers();
            result.insert(result.end(), values.begin(), values.end());
            result.push_back(&pool.expert_local);
        }
    for (const auto& shard : shards)
        if (shard.weight) {
            auto values = shard.weight->buffers();
            result.insert(result.end(), values.begin(), values.end());
        }
    for (const auto& pool : pools) {
        if (const auto* payload = pool.payload()) {
            auto values = payload->buffers();
            result.insert(result.end(), values.begin(), values.end());
        } else {
            auto values = nepq_buffers(pool.nepq);
            result.insert(result.end(), values.begin(), values.end());
        }
        result.push_back(&pool.expert_local);
    }
    if (nvq_dispatch) {
        const auto& d = *nvq_dispatch;
        result.insert(result.end(), {&d.metadata_device, &d.metadata_host, &d.map_ptrs, &d.weight_ptrs, &d.weight_sizes,
                                     &d.pool_params, &d.initial_expert_pool, &d.initial_expert_local});
    }
    if (nint_dispatch) {
        const auto& d = *nint_dispatch;
        result.insert(result.end(), {&d.metadata_device, &d.metadata_host, &d.map_ptrs, &d.pool_params,
                                     &d.initial_expert_pool, &d.initial_expert_local});
    }
    return result;
}

void tyloi::MfeTensor::record_stream(std::uintptr_t stream, std::shared_ptr<void> lifetime) const {
    int cuda_device = -1;
    for (const auto& shard : shards) {
        if (cuda_device >= 0 && cuda_device != shard.device)
            throw std::invalid_argument("MFE stream recording across CUDA devices is unsupported");
        cuda_device = shard.device;
    }
    for (const auto* buffer : buffers())
        if (buffer && buffer->defined() && buffer->is_cuda()) {
            if (cuda_device >= 0 && cuda_device != buffer->get_device())
                throw std::invalid_argument("MFE stream recording across CUDA devices is unsupported");
            cuda_device = buffer->get_device();
        }
    for (const auto* buffer : buffers())
        if (buffer && buffer->defined())
            buffer->record_stream(stream, lifetime);
}

std::shared_ptr<::tyloi::TensorImpl> tyloi::MfeTensor::relocated(Device target) const {
    if (!defined())
        throw std::invalid_argument("MFE relocation before preparation is unsupported");
    auto moved = std::make_shared<MfeTensor>(*this);
    if (device() == target)
        return moved;
    if (nvq_dispatch || nint_dispatch || cached_source || routed_bank || !shards.empty())
        throw std::invalid_argument("MFE relocation with dispatch, cached source, or shards is unsupported");
    if (compact)
        moved->compact = std::make_shared<std::vector<MfePoolWeight>>(*compact);
    for (const auto* buffer : moved->buffers()) {
        auto& writable = const_cast<DenseTensor&>(*buffer);
        if (writable.defined() && writable.device() != target)
            writable = writable.to(target);
    }
    return moved;
}

namespace tyloi::weights {

void prepare_experts(std::span<const ::tyloi::Tensor> gate_up, const ::tyloi::Tensor& down, std::int64_t top_k,
                     double limit) {
    // This preparation API does not carry activation semantics. A single
    // projection may be joined Gate/Up or ungated Up; its caller validates it.
    if (gate_up.size() == 2)
        validate_expert_geometry(gate_up, down);
    // Graph/capture support is decided by the execution driver.
    (void)top_k;
    (void)limit;
    if (gate_up.size() != 2 || !down.defined())
        return;
    const auto banks = ::tq_banks(gate_up[0], gate_up[1], down);
    if (!banks.gate || !banks.up || !banks.down)
        return;
    if (banks.gate->experts != banks.up->experts || banks.gate->experts != banks.down->experts ||
        banks.gate->out != banks.up->out || banks.gate->input != banks.up->input ||
        banks.down->input != banks.gate->out || banks.down->out != banks.gate->input)
        throw std::invalid_argument("TQ MoE Gate, Up and Down geometry differs");
}

void PreparedExperts::clear() noexcept {
    mode = Mode::gpu;
    weight.reset();
    RoutedImages::clear();
    ggml.clear();
    cpu.clear();
    dispatch.groups.clear();
    dispatch.kinds.clear();
    device = {};
    complete = quantized = retired_ = false;
    upload_bytes = 0;
    source_.reset();
}

void PreparedExperts::retire() {
    if (retired_)
        return;
    RoutedImages::retire();
    if (!ggml.empty()) {
        const auto stream = cuda::current_stream(device.index);
        for (const auto& image : ggml)
            image.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    }
    retired_ = true;
}

void PreparedExperts::record_cpu(std::size_t projections) { (void)projections; }

void PreparedExperts::record_hybrid() {}

PreparedExperts prepare_cached_projection(const MfeTensor& weight, const MoeRoutePlan& route, Device input_device,
                                          ExpertProjection projection, bool heterogeneous) {
    (void)weight;
    (void)route;
    (void)input_device;
    (void)projection;
    (void)heterogeneous;
    throw std::runtime_error("Legacy MFQ tensor formats are no longer supported");
}

// Build a stable histogram directly from the readback, retaining first-use
// order. The device indices are optional; the counts and IDs never are.
template <class Id> static void count_expert_rows(ExpertRows& rows, const Id* ids) {
    std::vector<std::int64_t> counts(std::size_t(rows.experts));
    rows.groups.reserve(counts.size());
    const auto slots = rows.host_ids.numel();
    for (std::int64_t i = 0; i < slots; ++i) {
        const auto id = ids[i];
        if (id < 0 || id >= rows.experts)
            throw std::out_of_range("routed expert ID is out of bounds");
        if (!counts[id]++)
            rows.groups.push_back({id, 0, 0});
    }
    std::int64_t begin = 0;
    for (auto& group : rows.groups) {
        group.begin = begin;
        group.count = counts[group.expert];
        begin += group.count;
    }
}

void ExpertRows::build_indices() const {
    if (!index_device.is_cuda() || !host_ids.defined() || groups.empty())
        throw std::logic_error("routed index map requires a host routing plan");
    const cuda::DeviceGuard guard(index_device.index);
    const auto count = host_ids.numel();
    auto host = cuda::empty({2, count}, TensorOptions{}.device(kCPU).dtype(kInt64));
    auto* inputs = host.data_ptr<std::int64_t>();
    auto* slots = inputs + count;
    std::vector<std::int64_t> cursor(static_cast<std::size_t>(experts));
    for (const auto& group : groups)
        cursor[group.expert] = group.begin;
    const auto scatter = [&](const auto* ids) {
        std::int64_t slot = 0;
        for (std::int64_t token = 0; token < tokens; ++token) {
            for (std::int64_t route = 0; route < routes; ++route, ++slot) {
                const auto position = cursor[ids[slot]]++;
                inputs[position] = token;
                slots[position] = slot;
            }
        }
    };
    if (host_ids.scalar_type() == kInt32)
        scatter(host_ids.data_ptr<std::int32_t>());
    else
        scatter(host_ids.data_ptr<std::int64_t>());
    auto packed = host.to(index_device);
    grouped = {packed.select(0, 0), packed.select(0, 1)};
}

ExpertRows group_expert_rows(const DenseTensor& ids, std::int64_t experts, bool device_resident,
                             const ExpertRouteStage* stage, const ExpertAddressSnapshot* snapshot) {
    if (!ids.is_cuda() || ids.dim() != 2 || ids.size(1) <= 0 || experts <= 0 ||
        (ids.scalar_type() != kInt32 && ids.scalar_type() != kInt64))
        throw std::invalid_argument("invalid routed expert IDs");
    const auto device = ids.device();
    const cuda::DeviceGuard guard(device.index);
    const auto stream = mfq_get_current_cuda_stream(device.index);
    ExpertRows result{};
    result.tokens = ids.size(0);
    result.routes = ids.size(1);
    result.experts = experts;
    if (device_resident) {
        const auto slots = ids.numel();
        cuda::RouteGroup* groups = nullptr;
        if (result.tokens > 1) {
            const auto bytes = (slots + 1) * static_cast<std::int64_t>(sizeof(cuda::RouteGroup));
            result.device_groups = cuda::empty({bytes}, ids.options().dtype(kUInt8));
            groups = result.device_groups.data_ptr<cuda::RouteGroup>();
        }
        if (snapshot && ids.scalar_type() == kInt32 && ids.is_contiguous() && slots <= 1024) {
            result.device_ids = cuda::empty(ids.sizes(), ids.options().dtype(kInt64));
            if (cuda::try_prepare_resident_routes(
                    snapshot->mapped, snapshot->device, ids.data_ptr<std::int32_t>(),
                    result.device_ids.data_ptr<std::int64_t>(), slots, experts,
                    cuda::route_group_capacity(static_cast<int>(result.tokens)), groups, stream.stream(),
                    snapshot->upload_ready, snapshot->generation, snapshot->cached_generations,
                    {snapshot->publish_ids, snapshot->publish_ready, snapshot->publish_clock}))
                return result;
            if (snapshot->publish_ready) {
                cuda::moe_publish_routes(nullptr, ids.data_ptr<std::int32_t>(), nullptr, snapshot->publish_ids,
                                         snapshot->publish_ready, 0, static_cast<int>(slots), stream.stream(),
                                         snapshot->publish_clock);
                TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
        if (!snapshot && groups && ids.scalar_type() == kInt32 && ids.is_contiguous()) {
            result.device_ids = cuda::empty(ids.sizes(), ids.options().dtype(kInt64));
            cuda::prepare_route_groups(ids.data_ptr<std::int32_t>(), result.device_ids.data_ptr<std::int64_t>(), slots,
                                       static_cast<int>(result.tokens), groups, stream.stream());
            return result;
        }
        result.device_ids = ids.to(kInt64).contiguous();
        const auto* selected = result.device_ids.data_ptr<std::int64_t>();
        if (snapshot) {
            if (cuda::try_prepare_resident_routes_cached(snapshot->mapped, snapshot->device, selected, slots, experts,
                                                         cuda::route_group_capacity(static_cast<int>(result.tokens)),
                                                         groups, stream.stream(), snapshot->upload_ready,
                                                         snapshot->generation, snapshot->cached_generations,
                                                         {snapshot->publish_ids, snapshot->publish_ready,
                                                          snapshot->publish_clock, ids.scalar_type() == kInt64}))
                return result;
            if (snapshot->publish_ready && ids.scalar_type() == kInt64) {
                cuda::moe_publish_routes(nullptr, reinterpret_cast<const std::int32_t*>(selected), nullptr,
                                         snapshot->publish_ids, snapshot->publish_ready, 0, static_cast<int>(slots * 2),
                                         stream.stream(), snapshot->publish_clock);
                TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
            }
            cuda::snapshot_routed_addresses(snapshot->mapped, snapshot->device, selected, slots, experts,
                                            stream.stream(), nullptr, 3, nullptr, snapshot->upload_ready);
        }
        if (groups)
            cuda::prepare_route_groups(selected, slots, static_cast<int>(result.tokens), groups, stream.stream());
        return result;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
        throw std::invalid_argument("routed expert grouping requires eager execution");
    if (!result.tokens)
        return result;
    if (stage && (!stage->host_ids.is_cpu() || stage->host_ids.sizes() != ids.sizes() ||
                  stage->host_ids.scalar_type() != ids.scalar_type() || !stage->host_ids.is_contiguous() ||
                  !stage->host_indices.is_cpu() || stage->host_indices.scalar_type() != kInt64 ||
                  stage->host_indices.dim() != 2 || stage->host_indices.size(0) != 2 ||
                  stage->host_indices.size(1) < ids.numel() || !stage->host_indices.options().pinned()))
        throw std::invalid_argument("invalid routed staging buffers");
    if (stage)
        result.host_ids = stage->host_ids;
    else if (auto* executor = cuda::Executor::active()) {
        auto readback = executor->route_readbacks().acquire(stream);
        readback->submit(ids);
        readback->wait();
        result.host_ids = readback->host_ids();
    } else
        result.host_ids = ids.contiguous().cpu();
    const auto host_ids = result.host_ids;
    // Both direct and staged readbacks own their IDs. A deferred projection
    // never touches the staging scratch after its upload fence is recorded.
    if (experts <= host_ids.numel()) {
        result.index_device = device;
        if (host_ids.scalar_type() == kInt32)
            count_expert_rows(result, host_ids.data_ptr<std::int32_t>());
        else
            count_expert_rows(result, host_ids.data_ptr<std::int64_t>());
        return result;
    }
    std::vector<std::int64_t> unique;
    std::vector<std::vector<std::int64_t>> groups;
    // Keep the established I64 grouping implementation. Instantiating it for
    // both widths regresses its host loop with the supported GCC toolchain.
    // Widen I32 into ordinary vector storage, never another pinned tensor.
    std::vector<std::int64_t> widened;
    const std::int64_t* group_ids;
    if (host_ids.scalar_type() == kInt32) {
        const auto* begin = host_ids.data_ptr<std::int32_t>();
        widened.assign(begin, begin + host_ids.numel());
        group_ids = widened.data();
    } else
        group_ids = host_ids.data_ptr<std::int64_t>();
    weights::group_routed_experts({group_ids, std::size_t(host_ids.numel())}, experts, unique, &groups);
    std::vector<std::int64_t> inputs, slots;
    inputs.reserve(host_ids.numel());
    slots.reserve(host_ids.numel());
    result.groups.reserve(unique.size());
    for (std::size_t i = 0; i < unique.size(); ++i) {
        result.groups.push_back({unique[i], std::int64_t(slots.size()), std::int64_t(groups[i].size())});
        for (const auto slot : groups[i]) {
            inputs.push_back(slot / result.routes);
            slots.push_back(slot);
        }
    }
    const auto upload = [&](std::vector<std::int64_t>& values, int index) {
        const auto count = static_cast<std::int64_t>(values.size());
        if (stage) {
            auto host = stage->host_indices.select(0, index).narrow(0, 0, count);
            auto target = cuda::empty({count}, ids.options().dtype(kInt64));
            std::copy(values.begin(), values.end(), host.data_ptr<std::int64_t>());
            cuda::copy_into(target, host, true);
            return target;
        }
        return cuda::from_blob(values.data(), {count}, TensorOptions{}.device(kCPU).dtype(kInt64))
            .to(device, false, false);
    };
    result.grouped.inputs = upload(inputs, 0);
    result.grouped.slots = upload(slots, 1);
    return result;
}

void attach_ggml_views(PreparedExperts& prepared, const GgmlExpertBank& bank, std::span<const std::int64_t> ids) {
    prepared.ggml.reserve(prepared.images.size());
    for (std::size_t i = 0; i < prepared.images.size(); ++i) {
        auto view = bank.image;
        view.packed = prepared.images[i];
        if (view.correction) {
            view.correction->first = ids[i] * view.out;
            view.correction->rows = view.out;
        }
        prepared.ggml.push_back(std::move(view));
    }
}

PreparedExperts prepare_cached_projection(const GgmlExpertBank& bank, std::span<const ExpertRows::Group> selected) {
    if (!bank.cache || selected.empty() || bank.expert_bytes <= 0)
        throw std::invalid_argument("invalid GGUF expert preparation");
    std::vector<std::int64_t> ids;
    ids.reserve(selected.size());
    for (const auto& group : selected)
        ids.push_back(group.expert);
    PreparedExperts result(bank.cache->prepare_prefill_group(bank, ids));
    attach_ggml_views(result, bank, ids);
    return result;
}

PreparedExperts prepare_indexed_projection(const GgmlExpertBank& bank, std::span<const std::int64_t> selected,
                                           const RoutedUpload* upload) {
    if (!bank.cache || selected.empty())
        throw std::invalid_argument("invalid indexed GGML expert preparation");
    PreparedExperts result(bank.cache->prepare(bank, selected, upload));
    attach_ggml_views(result, bank, selected);
    return result;
}

void observe_expert_routes(std::span<const Tensor> gate_up, const Tensor& down, Device device,
                           const DenseTensor& host_ids, int row_offset, int row_total, bool prefill, std::int64_t visit,
                           std::int64_t visits) {
    if (!host_ids.defined() || gate_up.empty() || gate_up.size() > 2)
        return;
    const auto* output = expert_images(down, device);
    if (!output)
        return;
    const std::array banks{expert_images(gate_up.front(), device),
                           gate_up.size() == 2 ? expert_images(gate_up.back(), device) : output, output};
    output->cache->observe_routes(std::span{banks}.first(gate_up.size() + 1), host_ids.to(kInt32), row_offset,
                                  row_total, prefill, visit, visits);
}

bool cached(const ::tyloi::Tensor&) { return false; }

bool expert_parallel(const ::tyloi::Tensor& gate_up, const ::tyloi::Tensor& down) {
    (void)gate_up;
    (void)down;
    return false;
}

} // namespace tyloi::weights

namespace tyloi::cuda {

bool supports_projection_glu_epilogue(const MfeTensor& weight) {
    if (!weight.shards.empty()) {
        return std::all_of(weight.shards.begin(), weight.shards.end(), [](const auto& shard) {
            if (!shard.weight)
                throw std::runtime_error("expert-parallel MoE shard is missing");
            return supports_projection_glu_epilogue(*shard.weight);
        });
    }
    if (weight.compact)
        return true;
    return false;
}

static bool supports_prequantized_input(const MfeTensor& weight) {
    if (!weight.shards.empty())
        return false;
    if ((weight.compact && !weight.compact->empty()) || weight.cached_source)
        return true;
    return false;
}

bool can_reuse_activation_for(const MfeTensor& producer, const MfeTensor& consumer) {
    if (!supports_prequantized_input(producer) || !supports_prequantized_input(consumer) ||
        producer.neuron_len != consumer.neuron_len || bool(producer.compact) != bool(consumer.compact))
        return false;
    const bool shared = (producer.cached_source && producer.cached_source == consumer.cached_source) ||
                        (!producer.cached_source && !consumer.cached_source && !producer.compact && !consumer.compact &&
                         &producer == &consumer) ||
                        (!producer.cached_source && !consumer.cached_source && producer.compact &&
                         producer.compact == consumer.compact);
    if (!shared)
        return false;
    const auto geometry = [](const MfeTensor& weight) {
        std::vector<MoeActivationGeometry> result;
        if (weight.compact) {
            for (const auto& pool : *weight.compact) {
                MoeActivationGeometry value{static_cast<int>(pool.weight.ng), static_cast<int>(pool.weight.gs), 0, 0};
                if (std::find(result.begin(), result.end(), value) == result.end())
                    result.push_back(value);
            }
        }
        return result;
    };
    const auto available = geometry(producer);
    const auto required = geometry(consumer);
    return !available.empty() && !required.empty() &&
           std::all_of(required.begin(), required.end(), [&](const auto& value) {
               return std::find(available.begin(), available.end(), value) != available.end();
           });
}

bool supports_clamped_swiglu(const MfeTensor& weight) {
    if (!weight.shards.empty()) {
        return std::all_of(weight.shards.begin(), weight.shards.end(), [](const auto& shard) {
            if (!shard.weight)
                throw std::runtime_error("expert-parallel MoE shard is missing");
            return supports_clamped_swiglu(*shard.weight);
        });
    }
    return weight.compact && !weight.compact->empty();
}

} // namespace tyloi::cuda
