#include "experts.h"
#include "engine/weights/encoding/mfe.h"
#include "engine/weights/moe/prepare/dispatch.h"
#include "engine/weights/moe/prepare/prepare.h"
#include "engine/weights/moe/prepare/projection.h"
#include "engine/weights/cache/ggml.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/moe/routed_groups.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/kernels/projection/gguf/input.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/kernels/projection/gguf/routes/route_groups.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/weights/encoding/format_features.h"
#include "engine/backends/cuda/ops/ffn/tq/banks.h"

#if TYLOINFER_ENABLE_MFQ_COMPAT
#include "residency/cached_source_internal.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#endif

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
    if (n_experts <= 0 || out_per_expert <= 0 || neuron_len <= 0) return false;
    if (cached_source) return true;
    if (!shards.empty()) {
        for (const auto& shard : shards) if (!shard.weight || !shard.weight->defined()) return false;
        return true;
    }
    if (compact) {
        if (compact->empty()) return false;
        for (const auto& pool : *compact)
            if (!pool.weight.defined() || !pool.expert_local.defined()) return false;
        return true;
    }
    if (pools.empty()) return false;
    for (const auto& pool : pools) {
        const auto* payload = pool.payload();
        if (!(payload ? payload->defined() : pool.nepq.indices_packed.defined()) ||
            !pool.expert_local.defined()) return false;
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

std::size_t tyloi::MfeTensor::backing_nbytes() const {
    return backing_bytes(buffers());
}

std::int64_t tyloi::MfeTensor::size(std::int64_t dimension) const {
    if (dimension < 0) dimension += 3;
    switch (dimension) {
        case 0: return n_experts;
        case 1: return out_per_expert;
        case 2: return neuron_len;
        default: throw std::out_of_range("tensor dimension is out of range");
    }
}

const tyloi::Device& tyloi::MfeTensor::device() const noexcept {
    if (cached_source) return source_device;
    if (!shards.empty() && shards.front().weight) return shards.front().weight->device();
    if (compact && !compact->empty()) return compact->front().expert_local.device();
    for (const auto& pool : pools) {
        const auto* payload = pool.payload();
        if (payload && payload->defined()) return payload->device();
        if (!payload && pool.nepq.indices_packed.defined()) return pool.nepq.indices_packed.device();
    }
    static const Device unprepared{};
    return unprepared;
}

#if TYLOINFER_ENABLE_MFQ_COMPAT
namespace {

std::vector<std::int32_t> host_route_ids(const MoeRoutePlan& route) {
    auto ids = route.ids.to(::tyloi::kCPU).to(::tyloi::kInt32).contiguous();
    const auto count = static_cast<std::size_t>(ids.numel());
    return std::vector<std::int32_t>(
        ids.data_ptr<std::int32_t>(), ids.data_ptr<std::int32_t>() + count);
}

} // namespace

tyloi::weights::PreparedExperts MoeCachedSource::prepare(
        const MoeRoutePlan& route, ::tyloi::Device input_device,
        tyloi::weights::ExpertProjection projection, bool heterogeneous) {
    using tyloi::MoeDispatchKind;
    using tyloi::weights::ExpertProjection;
    using tyloi::weights::PreparedExperts;

    cache_->finish_pipeline_exchanges();
    PreparedExperts result;
    result.complete = cache_->complete_residency();
    result.quantized = bool(quant_source_);
    result.device = cache_->device();

    const auto requested_projection = projection;
    if (projection == ExpertProjection::clamp && quant_source_)
        projection = ExpertProjection::project;

    const auto stage = [&] {
        result.mode = PreparedExperts::Mode::staged;
        result.weight = requested_projection == ExpertProjection::clamp
            ? stage_cpu_mixed_moe(cpu_, heterogeneous)
            : stage_fallback_runtime(heterogeneous);
        return std::move(result);
    };

    if (use_full_projection(route)) {
        if (projection == ExpertProjection::prequantized)
            throw std::runtime_error(
                "cached prequantized activation reuse only supports decode-sized routes");
        cache_->count_full_projection_fallback();
        return stage();
    }

    const bool complete = result.complete;
    const bool hybrid_projection = projection == ExpertProjection::project ||
        (complete && (projection == ExpertProjection::prequantized ||
                      projection == ExpertProjection::glu));
    const bool can_hybrid = quant_source_ && quant_source_->host_cache() &&
        input_device.is_cuda() &&
        (complete || cache_->options_.policy.hybrid_cpu) &&
        hybrid_projection && (complete || route.ids.size(0) == 1);
    if (can_hybrid) {
        const auto ids = host_route_ids(route);
        auto dispatch = tyloi::plan_moe_dispatch(
            ids, cpu_->n_experts,
            complete && route.ids.size(0) != 1 ? 0 : ids.size(),
            [&](int expert) { return quant_source_->gpu_resident(expert); },
            [&](int expert) {
                return !quant_source_->host_cache()->contains(
                    quant_source_->host_key(expert));
            });
        std::vector<int> gpu_experts;
        for (const auto& group : dispatch.groups) {
            if (group.kind == MoeDispatchKind::Cpu)
                result.cpu.emplace(
                    group.expert, quant_source_->acquire_expert(group.expert));
            else
                gpu_experts.push_back(group.expert);
        }
        if (!result.cpu.empty()) {
            result.dispatch = std::move(dispatch);
            if (gpu_experts.empty()) {
                result.mode = PreparedExperts::Mode::hybrid;
                return std::move(result);
            }
            if (input_device != cache_->device())
                throw std::runtime_error(
                    "cached MoE input device differs from cache owner");
            if (cache_->prepare(*this, gpu_experts, false)) {
                result.mode = PreparedExperts::Mode::hybrid;
                result.weight = active_;
                return std::move(result);
            }
            if (complete)
                throw std::logic_error(
                    "resident GPU subset does not fit its arena");
            result.cpu.clear();
            result.dispatch = {};
        }
    }

    const auto experts = route_experts(route);
    if (cache_->prepare(*this, experts, false)) {
        if (input_device.is_cuda() && input_device != cache_->device())
            throw std::runtime_error(
                "cached MoE input device differs from cache owner");
        result.mode = PreparedExperts::Mode::gpu;
        result.weight = active_;
        return std::move(result);
    }

    if (quant_source_) {
        const auto ids = host_route_ids(route);
        auto dispatch = tyloi::plan_moe_dispatch(
            ids, cpu_->n_experts, 0,
            [](int) { return false; }, [](int) { return false; });
        for (const auto& group : dispatch.groups)
            result.cpu.emplace(
                group.expert, quant_source_->acquire_expert(group.expert));
        result.mode = PreparedExperts::Mode::cpu;
        result.dispatch = std::move(dispatch);
        return std::move(result);
    }

    cache_->count_full_projection_fallback();
    return stage();
}
#endif

std::vector<const tyloi::DenseTensor*> tyloi::MfeTensor::buffers() const {
    std::vector<const DenseTensor*> result;
    if (compact) for (const auto& pool : *compact) {
        auto values = pool.weight.buffers();
        result.insert(result.end(), values.begin(), values.end());
        result.push_back(&pool.expert_local);
    }
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (cached_source) {
        auto values = cached_source->source_tensor().buffers();
        result.insert(result.end(), values.begin(), values.end());
    }
#endif
    for (const auto& shard : shards) if (shard.weight) {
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
        result.insert(result.end(), {&d.metadata_device, &d.metadata_host, &d.map_ptrs,
            &d.weight_ptrs, &d.weight_sizes, &d.pool_params,
            &d.initial_expert_pool, &d.initial_expert_local});
    }
    if (nint_dispatch) {
        const auto& d = *nint_dispatch;
        result.insert(result.end(), {&d.metadata_device, &d.metadata_host, &d.map_ptrs,
            &d.pool_params, &d.initial_expert_pool, &d.initial_expert_local});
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
    for (const auto* buffer : buffers()) if (buffer && buffer->defined() && buffer->is_cuda()) {
        if (cuda_device >= 0 && cuda_device != buffer->get_device())
            throw std::invalid_argument("MFE stream recording across CUDA devices is unsupported");
        cuda_device = buffer->get_device();
    }
    for (const auto* buffer : buffers())
        if (buffer && buffer->defined()) buffer->record_stream(stream, lifetime);
}

std::shared_ptr<::tyloi::TensorImpl> tyloi::MfeTensor::relocated(Device target) const {
    if (!defined())
        throw std::invalid_argument("MFE relocation before preparation is unsupported");
    auto moved = std::make_shared<MfeTensor>(*this);
    if (device() == target) return moved;
    if (nvq_dispatch || nint_dispatch || cached_source || !shards.empty())
        throw std::invalid_argument("MFE relocation with dispatch, cached source, or shards is unsupported");
    if (compact) moved->compact = std::make_shared<std::vector<MfePoolWeight>>(*compact);
    for (const auto* buffer : moved->buffers()) {
        auto& writable = const_cast<DenseTensor&>(*buffer);
        if (writable.defined() && writable.device() != target) writable = writable.to(target);
    }
    return moved;
}

namespace tyloi::weights {

void prepare_experts(std::span<const ::tyloi::Tensor> gate_up,
                     const ::tyloi::Tensor& down,
                     std::int64_t top_k, double limit) {
    // Graph/capture support is decided by the execution driver.
    (void)top_k;
    (void)limit;
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if ((gate_up.size() == 1 || gate_up.size() == 2) && down.defined()) {
        const auto* gate = gate_up[0].representation<MfeTensor>();
        const auto* up = gate_up.back().representation<MfeTensor>();
        const auto* output = down.representation<MfeTensor>();
        if (gate && up && output && gate->cached_source && up->cached_source &&
            output->cached_source &&
            (gate_up.size() == 2 ||
             (gate->out_per_expert % 2 == 0 &&
              gate->out_per_expert / 2 == output->neuron_len)))
            gate->cached_source->add_bundle(*up->cached_source, *output->cached_source);
    }
#endif
    if (gate_up.size() != 2 || !down.defined()) return;
    const auto banks = ::tq_banks(gate_up[0], gate_up[1], down);
    const bool any = bool(banks.gate || banks.up || banks.down);
    if (!any) return;
    if (!banks.gate || !banks.up || !banks.down)
        throw std::invalid_argument("TQ MoE requires matching Gate, Up and Down banks");
    if (banks.gate->experts != banks.up->experts || banks.gate->experts != banks.down->experts ||
        banks.gate->out != banks.up->out || banks.gate->input != banks.up->input ||
        banks.down->input != banks.gate->out || banks.down->out != banks.gate->input)
        throw std::invalid_argument("TQ MoE Gate, Up and Down geometry differs");
}

void PreparedExperts::clear() noexcept {
    mode = Mode::gpu;
    weight.reset();
    ggml.clear();
    cpu.clear();
    dispatch.groups.clear();
    dispatch.kinds.clear();
    device = {};
    complete = quantized = retired_ = false;
    upload_bytes = 0;
    source_.reset();
    graph_images_.clear();
    graph_host_images_.clear();
    graph_copies.clear();
    ready_.clear();
    exchanges_.clear();
}

void PreparedExperts::wait() const {
    if (!uploads_pending()) return;
    assert(device.is_cuda());
    const cuda::DeviceGuard guard(device.index);
    const auto stream = cuda::current_stream(device.index);
    for (const auto& event : ready_)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), event->get(), 0));
    for (const auto& exchange : exchanges_)
        if (!exchange->landed())
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), exchange->wait_recorded().get(), 0));
}

void PreparedExperts::wait_for_uploads() const {
    for (const auto& event : ready_) event->synchronize();
    for (const auto& exchange : exchanges_)
        if (!exchange->landed()) exchange->wait();
}

void PreparedExperts::retire() {
    if (retired_) return;
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (source_ && weight &&
            (mode == Mode::gpu || mode == Mode::hybrid))
        source_->cache_->record_compute_use();
#endif
    if (!ggml.empty()) {
        const auto stream = cuda::current_stream(device.index);
        for (const auto& image : ggml)
            image.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
    }
    retired_ = true;
}

void PreparedExperts::record_cpu(std::size_t projections) {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (source_ && source_->quant_source_)
        source_->quant_source_->record_cpu_projections(projections);
#else
    (void)projections;
#endif
}

void PreparedExperts::record_hybrid() {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (!source_ || mode != Mode::hybrid) return;
    std::size_t gpu = 0;
    for (const auto& group : dispatch.groups)
        if (group.kind != tyloi::MoeDispatchKind::Cpu) ++gpu;
    source_->cache_->record_hybrid(
        static_cast<int>(cpu.size()), static_cast<int>(gpu));
#endif
}

PreparedExperts prepare_cached_projection(
        const MfeTensor& weight, const MoeRoutePlan& route, Device input_device,
        ExpertProjection projection, bool heterogeneous) {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (!weight.cached_source)
        throw std::invalid_argument("MFE weight has no cached source");
    auto result = weight.cached_source->prepare(
        route, input_device, projection, heterogeneous);
    result.source_ = weight.cached_source;
    return result;
#else
    (void)weight;
    (void)route;
    (void)input_device;
    (void)projection;
    (void)heterogeneous;
    throw std::runtime_error("Legacy MFQ inference requires a compatibility build");
#endif
}

ExpertRows group_expert_rows(const DenseTensor& ids, std::int64_t experts, bool device_resident,
        const ExpertRouteStage* stage, const ExpertAddressSnapshot* snapshot) {
    if (!ids.is_cuda() || ids.dim() != 2 || ids.size(1) <= 0 || experts <= 0 ||
        (ids.scalar_type() != kInt32 && ids.scalar_type() != kInt64))
        throw std::invalid_argument("invalid GGUF route IDs");
    const auto device = ids.device();
    const cuda::DeviceGuard guard(device.index);
    const auto stream = mfq_get_current_cuda_stream(device.index);
    ExpertRows result{};
    result.tokens = ids.size(0);
    result.routes = ids.size(1);
    result.experts = experts;
    if (device_resident) {
        const auto slots = ids.numel();
        cuda::gguf::RouteGroup* groups = nullptr;
        if (result.tokens > 1) {
            const auto bytes = (slots + 1) * static_cast<std::int64_t>(sizeof(cuda::gguf::RouteGroup));
            result.device_groups = cuda::empty({bytes}, ids.options().dtype(kUInt8));
            groups = result.device_groups.data_ptr<cuda::gguf::RouteGroup>();
        }
        if (snapshot && ids.scalar_type() == kInt32 && ids.is_contiguous() && slots <= 1024) {
            result.device_ids = cuda::empty(ids.sizes(), ids.options().dtype(kInt64));
            if (cuda::gguf::try_prepare_resident_routes(snapshot->mapped, snapshot->device,
                    ids.data_ptr<std::int32_t>(), result.device_ids.data_ptr<std::int64_t>(), slots,
                    experts, cuda::gguf::route_group_capacity(static_cast<int>(result.tokens)),
                    groups, stream.stream(), snapshot->upload_ready, snapshot->generation,
                    snapshot->cached_generations, {snapshot->publish_ids, snapshot->publish_ready}))
                return result;
            if (snapshot->publish_ready) {
                cuda::moe_publish_routes(nullptr, ids.data_ptr<std::int32_t>(), nullptr,
                    snapshot->publish_ids, snapshot->publish_ready, 0, static_cast<int>(slots), stream.stream());
                TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
            }
        }
        result.device_ids = ids.to(kInt64).contiguous();
        const auto* selected = result.device_ids.data_ptr<std::int64_t>();
        if (snapshot) {
            if (cuda::gguf::try_prepare_resident_routes(snapshot->mapped, snapshot->device, selected,
                    slots, experts, cuda::gguf::route_group_capacity(static_cast<int>(result.tokens)),
                    groups, nullptr, nullptr, stream.stream(), snapshot->upload_ready))
                return result;
            cuda::gguf::snapshot_routed_addresses(snapshot->mapped, snapshot->device, selected,
                slots, experts, stream.stream(), nullptr, 3, nullptr, snapshot->upload_ready);
        }
        if (groups) cuda::gguf::prepare_route_groups(selected, slots, static_cast<int>(result.tokens),
            groups, stream.stream());
        return result;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
        throw std::invalid_argument("GGUF routed projection requires eager execution");
    if (!result.tokens) return result;
    if (stage && (!stage->host_ids.is_cpu() || stage->host_ids.sizes() != ids.sizes() ||
            stage->host_ids.scalar_type() != ids.scalar_type() || !stage->host_ids.is_contiguous() ||
            !stage->host_indices.is_cpu() || stage->host_indices.scalar_type() != kInt64 ||
            stage->host_indices.dim() != 2 || stage->host_indices.size(0) != 2 ||
            stage->host_indices.size(1) < ids.numel() || !stage->host_indices.options().pinned()))
        throw std::invalid_argument("invalid GGUF route staging buffers");
    result.host_ids = stage ? stage->host_ids : ids.contiguous().cpu();
    const auto host_ids = result.host_ids.to(kInt64);
    std::vector<std::int64_t> unique;
    std::vector<std::vector<std::int64_t>> groups;
    weights::group_routed_experts({host_ids.data_ptr<std::int64_t>(), std::size_t(host_ids.numel())},
        experts, unique, &groups);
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
        return cuda::from_blob(values.data(), {count},
            TensorOptions{}.device(kCPU).dtype(kInt64)).to(device, false, false);
    };
    result.inputs = upload(inputs, 0);
    result.slots = upload(slots, 1);
    return result;
}

PreparedExperts prepare_cached_projection(const GgmlExpertBank& bank,
        std::span<const ExpertRows::Group> selected) {
    if (!bank.cache || selected.empty() || bank.expert_bytes <= 0)
        throw std::invalid_argument("invalid GGUF expert preparation");
    std::vector<std::int64_t> ids;
    ids.reserve(selected.size());
    for (const auto& group : selected) ids.push_back(group.expert);
    return bank.cache->prepare_prefill_group(bank, ids);
}

PreparedExperts prepare_indexed_projection(const GgmlExpertBank& bank,
        std::span<const std::int64_t> selected, const GgmlUpload* upload) {
    if (!bank.cache || selected.empty())
        throw std::invalid_argument("invalid indexed GGML expert preparation");
    return bank.cache->prepare(bank, selected, upload);
}

void observe_ggml_routes(std::span<const GgmlExpertBank* const> banks,
        const DenseTensor& host_ids, int row_offset, int row_total, bool prefill,
        std::int64_t visit, std::int64_t visits) {
    banks.back()->cache->observe_routes(banks, host_ids, row_offset, row_total, prefill, visit, visits);
}

bool cached(const ::tyloi::Tensor& bank) {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    const auto* weight = bank.representation<::tyloi::MfeTensor>();
    return weight && bool(weight->cached_source);
#else
    (void)bank;
    return false;
#endif
}

bool expert_parallel(const ::tyloi::Tensor& gate_up,
                     const ::tyloi::Tensor& down) {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    const auto* gate = gate_up.representation<::tyloi::MfeTensor>();
    const auto* output = down.representation<::tyloi::MfeTensor>();
    if (!gate || !output ||
        gate->shards.size() != output->shards.size() || gate->shards.empty())
        return false;
    for (std::size_t index = 0; index < gate->shards.size(); ++index) {
        const auto& gate_shard = gate->shards[index];
        const auto& down_shard = output->shards[index];
        if (!gate_shard.weight || !down_shard.weight ||
            gate_shard.device != down_shard.device ||
            gate_shard.expert_begin != down_shard.expert_begin ||
            gate_shard.expert_end != down_shard.expert_end)
            return false;
    }
    return true;
#else
    (void)gate_up;
    (void)down;
    return false;
#endif
}

#if TYLOINFER_ENABLE_MFQ_COMPAT
Placement expert_placement(const MfeTensor& weight) {
    Placement result;
    if (!weight.shards.empty()) {
        std::int64_t end = 0;
        for (const auto& shard : weight.shards) {
            if (!shard.weight || shard.device < 0 || shard.expert_begin != end ||
                shard.expert_end <= end || shard.expert_end > weight.n_experts ||
                shard.weight->size(0) != weight.size(0) || shard.weight->size(1) != weight.size(1) ||
                shard.weight->size(2) != weight.size(2))
                throw std::invalid_argument("invalid expert-parallel MFE shard");
            check_placement(expert_placement(*shard.weight), Device(DeviceType::cuda, shard.device));
            result.devices.emplace_back(DeviceType::cuda, shard.device);
            end = shard.expert_end;
        }
        if (end != weight.n_experts) throw std::invalid_argument("incomplete expert-parallel MFE shards");
    } else if (weight.cached_source) return weight.cached_source->placement();
    else {
        const auto add_payload = [&](const TensorImpl& payload) {
            for (const auto* buffer : payload.buffers()) {
                if (!buffer || !buffer->defined()) continue;
                if (!buffer->is_cuda()) throw std::invalid_argument("expert weight is not prepared for CUDA execution");
                if (std::find(result.devices.begin(), result.devices.end(), buffer->device()) == result.devices.end())
                    result.devices.push_back(buffer->device());
            }
        };
        if (weight.compact) for (const auto& pool : *weight.compact) add_payload(pool.weight);
        for (const auto& pool : weight.pools) if (const auto* payload = pool.payload()) add_payload(*payload);
        if (result.devices.empty()) throw std::invalid_argument("expert weight is not prepared");
        if (result.devices.size() != 1) throw std::invalid_argument("expert weight fields are on different devices");
    }
    return result;
}

bool supports_geglu(const MfeTensor& weight) {
    if (!weight.shards.empty()) return std::all_of(weight.shards.begin(), weight.shards.end(),
        [](const auto& shard) { return shard.weight && supports_geglu(*shard.weight); });
    return (weight.compact && !weight.compact->empty()) ||
        (weight.cached_source ? weight.cached_source->source_tensor().nint_only() : weight.nint_only());
}

#endif

} // namespace tyloi::weights

namespace tyloi::cuda {

bool supports_projection_glu_epilogue(const MfeTensor& weight) {
    if (!weight.shards.empty()) {
        return std::all_of(weight.shards.begin(), weight.shards.end(), [](const auto& shard) {
            if (!shard.weight) throw std::runtime_error("expert-parallel MoE shard is missing");
            return supports_projection_glu_epilogue(*shard.weight);
        });
    }
    if (weight.compact) return true;
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (weight.cached_source) return weight.cached_source->source_tensor().nint_only();
    if (!weight.pools.empty()) return weight.nint_only();
#endif
    return false;
}

static bool supports_prequantized_input(const MfeTensor& weight) {
    if (!weight.shards.empty()) return false;
    if ((weight.compact && !weight.compact->empty()) || weight.cached_source) return true;
#if TYLOINFER_ENABLE_MFQ_COMPAT
    return !weight.compact && !weight.pools.empty();
#else
    return false;
#endif
}

bool can_reuse_activation_for(const MfeTensor& producer, const MfeTensor& consumer) {
    if (!supports_prequantized_input(producer) || !supports_prequantized_input(consumer) ||
        producer.neuron_len != consumer.neuron_len || bool(producer.compact) != bool(consumer.compact))
        return false;
    const bool shared = (producer.cached_source && producer.cached_source == consumer.cached_source) ||
        (!producer.cached_source && !consumer.cached_source && !producer.compact &&
         !consumer.compact && &producer == &consumer) ||
        (!producer.cached_source && !consumer.cached_source && producer.compact &&
         producer.compact == consumer.compact);
    if (!shared) return false;
    const auto geometry = [](const MfeTensor& weight) {
        std::vector<MoeActivationGeometry> result;
        if (weight.compact) {
            for (const auto& pool : *weight.compact) {
                MoeActivationGeometry value{static_cast<int>(pool.weight.ng), static_cast<int>(pool.weight.gs), 0, 0};
                if (std::find(result.begin(), result.end(), value) == result.end()) result.push_back(value);
            }
        }
#if TYLOINFER_ENABLE_MFQ_COMPAT
        else if (weight.cached_source || !weight.pools.empty()) {
            result = moe_activation_geometry(weight.cached_source ? weight.cached_source->source_tensor().pools : weight.pools);
        }
#endif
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
            if (!shard.weight) throw std::runtime_error("expert-parallel MoE shard is missing");
            return supports_clamped_swiglu(*shard.weight);
        });
    }
#if TYLOINFER_ENABLE_MFQ_COMPAT
    return (weight.compact && !weight.compact->empty()) ||
        (!weight.compact && !weight.cached_source && !weight.pools.empty() && supports_clamp(weight)) ||
        (weight.cached_source && weight.cached_source->supports_clamped_swiglu());
#else
    return weight.compact && !weight.compact->empty();
#endif
}

void prefetch_experts(const MfeTensor& weight, const MoeRoutePlan& route, bool begin) {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    if (weight.cached_source) {
        if (begin) weight.cached_source->begin_prefetch(route);
        else weight.cached_source->prefetch(route);
    }
#endif
}

} // namespace tyloi::cuda
