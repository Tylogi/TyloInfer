#include "engine/backends/cuda/executor/kv/memory.h"

#include "engine/memory/budget.h"
#include "engine/config.h"
#include "engine/load.h"
#include "engine/generation/prefill/budget.h"
#include "engine/weights/cache/cache.h"
#include "components/error.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/executor/qsa/tq_cache.h"
#include "engine/backends/cuda/executor/qsa/ram_cache.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/vmm.h"

#include <algorithm>
#include <cstdlib>
#include <iostream>
#include <set>
#include <stdexcept>
#include <string_view>
#include <tuple>

namespace tyloi::cuda {
namespace {
constexpr const char* insufficient = "kv_memory_insufficient: available VRAM and RAM cannot hold the configured KV "
                                     "cache; choose automatic with SSD KV or reduce context length";
std::size_t width_bytes(const TensorOptions& options) { return scalar_size(options.scalar_type()); }
std::size_t setting(const char* name, std::size_t fallback) {
    const char* value = tyloi::cuda::env_lookup(name);
    if (!value || !*value)
        return fallback;
    char* end = nullptr;
    const auto result = std::strtoull(value, &end, 10);
    if (*value == '-' || !end || *end)
        throw std::invalid_argument(std::string("invalid ") + name);
    return std::size_t(result);
}
} // namespace

engine::KvOptions kv_memory_options(const state::KvPrecisionPolicy* precision) {
    engine::KvOptions o;
    o.relative_kv_int8 = (precision ? *precision : engine::kv_precision_policy()).relative_int8();
    if (const auto* p = tyloi::cuda::env_lookup("TYLOINFER_KV_PLACEMENT"))
        o.placement = p;
    if (o.placement != "auto" && o.placement != "auto_ssd" && o.placement != "vram" && o.placement != "ram")
        throw std::invalid_argument("invalid KV placement");
    if (const auto* p = tyloi::cuda::env_lookup("TYLOINFER_KV_ALLOCATION")) {
        const std::string allocation = p;
        if (allocation != "preallocated" && allocation != "dynamic")
            throw std::invalid_argument("invalid KV allocation");
        o.dynamic = allocation == "dynamic";
    }
    if (o.dynamic && (o.placement == "ram" || o.placement == "auto_ssd"))
        throw std::invalid_argument(
            "kv_dynamic_unavailable: experimental dynamic KV requires VRAM or automatic without SSD");
    o.gpu_limit = setting("TYLOINFER_KV_GPU_LIMIT_BYTES", 0);
    o.gpu_budget = setting("TYLOINFER_KV_GPU_BUDGET_BYTES", 0);
    o.budget_policy = tyloi::cuda::env_lookup("TYLOINFER_KV_RAM_PREALLOCATED") || o.gpu_budget;
    o.ram_preallocated = setting("TYLOINFER_KV_RAM_PREALLOCATED", 1) != 0;
    if (!o.ram_preallocated && o.placement != "auto_ssd")
        throw std::invalid_argument("kv_ssd_required: disabling RAM preallocation requires SSD KV");
    o.ram_limit_set = tyloi::cuda::env_lookup("TYLOINFER_KV_RAM_LIMIT_BYTES") != nullptr;
    o.ram_limit = setting("TYLOINFER_KV_RAM_LIMIT_BYTES", 0);
    o.auto_stream_threshold = int64_t(setting("TYLOINFER_KV_AUTO_STREAM_MIN_CONTEXT", 65536));
    o.resident_cells = int64_t(setting("TYLOINFER_KV_RESIDENT_CELLS", 32768));
    if (const auto* p = tyloi::cuda::env_lookup("TYLOINFER_RUNTIME_PREFIX_CACHE_DIR"))
        o.directory = p;
    o.qsa_ram_bits = qsa_tq_cache_bits();
    o.qsa_fixed_precision = qsa_fixed_cache_precision(o.qsa_ram_bits);
    if (const auto* p = tyloi::cuda::env_lookup("TYLOINFER_QSA_TQ_DIRECTORY"))
        o.qsa_directory = p;
    return o;
}

void configure_qsa_kv_memory(engine::KvOptions& policy, const engine::KvLoadOptions& load, bool supported_layout,
                             bool packed_kv) {
    using Mode = engine::QsaCacheMode;
    if (load.allocation) {
        policy.preallocate_context = *load.allocation == engine::KvAllocationMode::safe;
        policy.dynamic = false;
        if (policy.preallocate_context) {
            policy.placement = supported_layout ? "ram" : "vram";
            policy.ram_preallocated = true;
        }
    }
    const bool compact = supported_layout && !packed_kv && !policy.dynamic &&
                         (policy.placement == "ram" || policy.placement == "auto" || policy.placement == "auto_ssd");
    const auto* env_setting = env_lookup("TYLOINFER_QSA_CACHE_MODE");
    const std::string_view env_mode = env_setting ? env_setting : "";
    const bool legacy_override = env_setting || env_lookup("TYLOINFER_QSA_RAM_KV_BITS") || policy.qsa_ram_bits;
    auto mode = load.qsa_mode;
    if (compact && (!mode || *mode == Mode::automatic) && (env_mode == "auto" || env_mode == "adaptive"))
        mode = Mode::adaptive;
    if (!mode && compact && !legacy_override)
        mode = Mode::automatic;

    if (!compact && supported_layout && !packed_kv && policy.placement == "vram" &&
        (!mode || *mode == Mode::automatic || *mode == Mode::affine8) &&
        (policy.qsa_ram_bits == 8 || (!legacy_override && policy.relative_kv_int8))) {
        // The resident store uses the same canonical Affine8 images without a RAM archive.
        policy.qsa_ram_bits = 0;
        policy.qsa_fixed_precision = true;
        return;
    }

    if (!mode) {
        if (!supported_layout || (!compact && policy.qsa_ram_bits.value_or(0) > 0))
            policy.qsa_ram_bits.reset();
        return;
    }
    if (!compact && *mode != Mode::automatic && *mode != Mode::legacy)
        throw std::invalid_argument("compressed QSA KV requires four-token blocks and RAM or automatic KV placement");

    switch (*mode) {
    case Mode::legacy:
        policy.qsa_ram_bits.reset();
        break;
    case Mode::automatic:
        if (!compact)
            policy.qsa_ram_bits.reset();
        else if (!policy.qsa_ram_bits) {
            policy.qsa_ram_bits = 8;
            policy.qsa_fixed_precision = true;
            if (!policy.preallocate_context && load.qsa_mode && !load.placement &&
                !env_lookup("TYLOINFER_KV_PLACEMENT") && !policy.qsa_directory.empty())
                policy.placement = "auto_ssd";
        }
        break;
    case Mode::fp16:
        policy.qsa_ram_bits = 16;
        policy.qsa_fixed_precision = true;
        break;
    case Mode::affine8:
        policy.qsa_ram_bits = 8;
        policy.qsa_fixed_precision = true;
        break;
    case Mode::tq4:
        policy.qsa_ram_bits = 4;
        policy.qsa_fixed_precision = true;
        break;
    case Mode::adaptive:
        // Start from Affine8 and let the RAM cache change precision under pressure.
        policy.qsa_ram_bits = 8;
        policy.qsa_fixed_precision = false;
        break;
    }
}

std::string qsa_session_key(const engine::KvOptions& policy) {
    if (!policy.qsa_ram_bits)
        return {};
    return ";qsa-ram-session=" + std::to_string(*policy.qsa_ram_bits) + (policy.qsa_fixed_precision ? "-fixed" : "");
}

KvMemoryManager::KvMemoryManager(engine::KvOptions options) : options_(std::move(options)) {
    if (options_.placement != "auto" && options_.placement != "auto_ssd" && options_.placement != "vram" &&
        options_.placement != "ram")
        throw std::invalid_argument("invalid KV placement");
    if (options_.dynamic && (options_.placement == "ram" || options_.placement == "auto_ssd"))
        throw std::invalid_argument(
            "kv_dynamic_unavailable: experimental dynamic KV requires VRAM or automatic without SSD");
    if (!options_.ram_preallocated && options_.placement != "auto_ssd")
        throw std::invalid_argument("kv_ssd_required: disabling RAM preallocation requires SSD KV");
}
std::shared_ptr<CompactQsaAllocation> KvMemoryManager::register_compact_index(Device device, std::size_t bytes) {
    std::size_t required = bytes;
    for (auto it = compact_indexes_.begin(); it != compact_indexes_.end();) {
        if (const auto index = it->lock()) {
            required = engine::prefill_budget_add(required, index->index_bytes);
            ++it;
        } else
            it = compact_indexes_.erase(it);
    }
    if (options_.gpu_budget && required > options_.gpu_budget)
        throw std::runtime_error(
            "kv_budget_below_indexer: VRAM KV budget must cover the complete target indexer cache");
    auto index = std::make_shared<CompactQsaAllocation>(CompactQsaAllocation{device, bytes, {}});
    compact_indexes_.push_back(index);
    return index;
}
std::size_t KvMemoryManager::spill_compact_indexes(Device device, std::size_t bytes) {
    const auto* forced = env_lookup("TYLOINFER_QSA_CPU_INDEXER");
    if (!bytes || compact_indexes_.empty() || options_.placement == "vram" || options_.gpu_budget ||
        (forced && *forced))
        return 0;
    const DeviceGuard guard(device.index);
    int mapped = 0, unified = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device.index));
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, device.index));
    if (!mapped || !unified)
        return 0;
    auto remaining_ram = engine::available_kv_ram(options_);
    if (options_.ram_limit_set) {
        for (const auto& [name, used] : metrics())
            if (name == "kv_memory_ram_bytes") {
                remaining_ram =
                    std::min(remaining_ram, options_.ram_limit - std::min(options_.ram_limit, std::size_t(used)));
                break;
            }
    }
    std::size_t moved = 0;
    for (const auto& weak : compact_indexes_) {
        const auto index = weak.lock();
        if (!index || index->device != device || !index->index_bytes || index->index_bytes > remaining_ram)
            continue;
        const auto cache = index->cache.lock();
        if (!cache || !cache->ram() || cache->host_indexer_bytes())
            continue;
        try {
            cache->relocate_indexer(true);
        } catch (const ResourceExhausted&) {
            break;
        }
        moved += index->index_bytes;
        remaining_ram -= index->index_bytes;
        if (moved >= bytes)
            break;
    }
    if (moved && env_flag("TYLOINFER_TRACE_QSA_TQ", false))
        std::cerr << "native_qsa_indexer_spill device=" << device.index << " requested_bytes=" << bytes
                  << " moved_bytes=" << moved << '\n';
    return moved;
}
std::shared_ptr<PackedKvAllocation> KvMemoryManager::add_packed(PackedKvLayout layout) {
    if (ready_ || !packed_.expired())
        throw std::logic_error("packed KV layout must be registered once before finalization");
    if (!layout.device.is_cuda() || layout.device.index < 0 || layout.maximum <= 0 || !layout.resident_bytes ||
        !layout.packed_bytes || layout.staging_bytes < 4096)
        throw std::invalid_argument("invalid packed KV layout");
    auto allocation = std::make_shared<PackedKvAllocation>(PackedKvAllocation{layout, {}});
    packed_ = allocation;
    return allocation;
}

void KvMemoryManager::bind_budget(engine::Budget* budget) {
    budget_ = budget;
    if (offload_)
        offload_->bind_budget(budget);
}

void KvMemoryManager::finalize_packed(PackedKvAllocation& allocation, weights::Cache& cache,
                                      std::size_t minimum_experts) {
    const auto& layout = allocation.layout;
    const auto context = default_context(layout.device.index);
    const auto reserve = engine::prefill_budget_add(options::workspace_reserve_bytes(), minimum_experts);
    const auto fixed = engine::prefill_budget_add(reserve, layout.fixed_device_bytes);
    auto available = context->available_memory();
    const auto required = engine::prefill_budget_add(fixed, layout.index_bytes);
    if (available < required) {
        context->reclaim_idle_memory();
        available = context->available_memory();
    }
    if (layout.index_bytes) {
        const auto* force = env_lookup("TYLOINFER_QSA_CPU_INDEXER");
        const bool requested = force && force[0] == '1';
        const bool automatic = !force && available < required && options_.placement != "vram" && !options_.gpu_budget &&
                               engine::available_kv_ram(options_) >= layout.index_bytes;
        if (requested || automatic) {
            int mapped = 0, unified = 0;
            TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, layout.device.index));
            TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&unified, cudaDevAttrUnifiedAddressing, layout.device.index));
            if (requested && engine::available_kv_ram(options_) < layout.index_bytes)
                cache.reserve(engine::prefill_budget_add(layout.index_bytes, std::size_t(1) << 30));
            allocation.host_indexer = mapped && unified && engine::available_kv_ram(options_) >= layout.index_bytes;
            if (requested && !allocation.host_indexer)
                throw std::runtime_error("kv_ram_insufficient: cannot place the Indexer cache in mapped RAM");
        }
    }
    const auto index = allocation.host_indexer ? 0 : layout.index_bytes;
    const auto fixed_total = engine::prefill_budget_add(fixed, index);
    if (available < fixed_total)
        throw std::runtime_error(insufficient);
    if (options_.gpu_budget && options_.gpu_budget < index)
        throw std::runtime_error(
            "kv_budget_below_indexer: VRAM KV budget must cover the complete target indexer cache");
    auto resident_room = available - fixed_total;
    if (options_.gpu_limit)
        resident_room = std::min(resident_room, options_.gpu_limit);
    if (options_.gpu_budget)
        resident_room = std::min(resident_room, options_.gpu_budget - index);
    if (!layout.packed_requested && options_.placement != "ram" && layout.resident_bytes <= resident_room) {
        gpu_budget_ = engine::prefill_budget_add(index, layout.resident_bytes);
        return;
    }

    const engine::KvDemand demand{.raw = layout.packed_bytes,
                                  .index = index,
                                  .reserve = fixed,
                                  .per_cell = layout.block_bytes,
                                  .stream_buffer = layout.staging_bytes,
                                  .maximum = layout.maximum,
                                  .discrete = separate_memory(layout.device.index),
                                  .packed_stream = true,
                                  .host_index_bytes = allocation.host_indexer ? layout.index_bytes : 0};
    auto placement = engine::Budget::place_kv(options_, demand, available, cache);
    if (placement.disk_needed)
        std::cerr << "runtime_kv_warning code=kv_ssd_overflow target_spill_bytes=" << *placement.disk_needed
                  << " message=KV may spill to SSD; long-context latency and disk usage will increase\n";
    auto config = std::move(placement.offload.value());
    config.device = layout.device;
    gpu_budget_ = engine::prefill_budget_add(index, config.gpu_budget_bytes);
    ram_required_ = layout.packed_bytes - placement.gpu;
    offload_ = std::make_shared<state::KvOffloadStore>(std::move(config));
    if (setting("TYLOINFER_KV_EXPERT_LOAN", 1)) {
        cache.prepare_kv();
        lending_ = true;
        offload_->lend(cache);
    }
    allocation.offload = offload_;
    std::cerr << "runtime_kv_memory placement=" << options_.placement
              << " allocation=packed raw_bytes=" << layout.packed_bytes << " index_bytes=" << index
              << " host_index_bytes=" << demand.host_index_bytes << " streaming=1\n";
}

std::shared_ptr<KvMemoryAllocation> KvMemoryManager::add(int64_t maximum, int64_t heads, int64_t kw, int64_t vw,
                                                         int64_t iw, int64_t pool,
                                                         const ::tyloi::TensorOptions& options,
                                                         int64_t selected_columns) {
    if (ready_) {
        auto policy = options_;
        policy.additional_request = true;
        if (policy.budget_policy && policy.gpu_budget)
            for (const auto& weak : allocations_)
                if (auto existing = weak.lock()) {
                    const auto& layout = existing->layout;
                    if (layout.maximum != maximum || layout.heads != heads || layout.key_width != kw ||
                        layout.value_width != vw || layout.index_width != iw || layout.pool != pool ||
                        layout.dtype != options.scalar_type() || existing->selected_columns != selected_columns ||
                        existing->options.target_device() != options.target_device())
                        continue;
                    policy.gpu_budget = layout.index_bytes() +
                                        (existing->hot.exclusive()
                                             ? std::size_t(existing->hot.keys.numel() + existing->hot.values.numel()) *
                                                   width_bytes(existing->options)
                                         : existing->host || existing->offload ? 0
                                                                               : layout.raw_bytes());
                    break;
                }
        // Independent graph sessions require directly addressable raw caches.
        // Admit extra GPU sessions against currently free memory.
        if (!automatic_ram_ && !policy.budget_policy && (policy.placement == "auto" || policy.placement == "auto_ssd"))
            policy.placement = "vram";
        KvMemoryManager child(policy);
        child.bind_budget(budget_);
        auto a = child.add(maximum, heads, kw, vw, iw, pool, options, selected_columns);
        child.finalize(*cache_);
        allocations_.push_back(a);
        return a;
    }
    auto a = std::make_shared<KvMemoryAllocation>();
    a->layout = {maximum, heads, kw, vw, iw, pool, options.scalar_type()};
    a->options = options;
    a->selected_columns = selected_columns;
    allocations_.push_back(a);
    return a;
}
void KvMemoryManager::finalize(tyloi::weights::Cache& cache, std::size_t minimum_experts) {
    if (ready_)
        return;
    cache_ = &cache;
    if (!options_.ram_preallocated && options_.placement != "auto_ssd")
        throw std::invalid_argument("kv_ssd_required: disabling RAM preallocation requires SSD KV");
    std::size_t raw = 0, index = 0;
    for (auto& weak : allocations_)
        if (auto a = weak.lock()) {
            raw += a->layout.raw_bytes();
            index += a->layout.index_bytes();
        }
    if (auto packed = packed_.lock()) {
        if (raw)
            throw std::logic_error("packed and planar KV placements cannot share one arena");
        finalize_packed(*packed, cache, minimum_experts);
        ready_ = true;
        return;
    }
    if (!raw) {
        ready_ = true;
        return;
    }
    const bool admission = budget_ && options_.additional_request;
    auto device = tyloi::Device(tyloi::kCUDA);
    for (const auto& weak : allocations_)
        if (auto a = weak.lock()) {
            device = a->options.target_device();
            break;
        }
    auto context = default_context(device.index);
    context->reclaim_idle_memory();
    const auto reserve =
        (options_.additional_request ? std::size_t(256) << 20 : ::tyloi::cuda::options::workspace_reserve_bytes()) +
        minimum_experts;
    // Long discrete-memory sessions keep canonical raw KV in RAM. The GPU
    // cache is bounded by resident cells; selected rows are resolved on-device
    // and the same fixed addresses remain valid in decode/MTP CUDA Graphs.
    int64_t maximum = 0, maximum_cells = options_.resident_cells;
    std::size_t per_cell = 0, fixed_metadata = 0;
    for (auto& weak : allocations_)
        if (auto a = weak.lock()) {
            maximum = std::max(maximum, a->layout.maximum);
            maximum_cells = std::min(maximum_cells, a->layout.maximum);
            per_cell += a->layout.row_bytes();
            fixed_metadata += std::size_t(a->layout.maximum) * 16 + 56;
        }
    const bool discrete = separate_memory(device.index);
    const bool tiered_budget = options_.budget_policy && discrete;
    const auto initial_free = context->available_memory();
    if (!admission && (initial_free < reserve || index > initial_free - reserve))
        throw std::runtime_error(insufficient);
    std::size_t initial_mapped = 0;
    if (admission && options_.dynamic) {
        if (tiered_budget && options_.gpu_budget && options_.gpu_budget < index)
            throw std::runtime_error(
                "kv_budget_below_indexer: VRAM KV budget must cover the complete target indexer cache");
        if (!vmm::vmm_available())
            throw std::runtime_error("kv_dynamic_unavailable: CUDA virtual memory management is unavailable");
        for (const auto& weak : allocations_)
            if (auto a = weak.lock())
                initial_mapped = engine::prefill_budget_add(initial_mapped, a->initial_bytes());
    }
    // A small target context must not shrink staging below the selected KV
    // workspace. That would turn an 8K prefill into thousands of per-row
    // gathers even though the fixed decode workspace can hold a whole layer.
    std::size_t stream_buffer = std::min<std::size_t>(64ULL << 20, std::max<std::size_t>(4096, raw / 16));
    if (tiered_budget)
        for (const auto& weak : allocations_)
            if (auto a = weak.lock()) {
                stream_buffer = std::max(stream_buffer, std::size_t(16 * a->selected_columns * a->layout.heads) *
                                                            (a->layout.key_width + a->layout.value_width) *
                                                            width_bytes(a->options));
            }
    const engine::KvDemand demand{.raw = raw,
                                  .index = index,
                                  .reserve = reserve,
                                  .per_cell = per_cell,
                                  .metadata = fixed_metadata,
                                  .initial_mapped = initial_mapped,
                                  .stream_buffer = stream_buffer,
                                  .allocations =
                                      std::size_t(std::count_if(allocations_.begin(), allocations_.end(),
                                                                [](const auto& weak) { return !weak.expired(); })),
                                  .maximum = maximum,
                                  .cells = maximum_cells,
                                  .discrete = discrete,
                                  .dynamic_available = options_.dynamic && vmm::vmm_available(),
                                  .admission = admission};
    const auto* stream_graphs = tyloi::cuda::env_lookup("TYLOINFER_KV_STREAM_GRAPHS");
    const auto layout_bytes = [&](const engine::KvPlacement& placement) {
        const auto& offload_config = placement.offload;
        std::vector<std::pair<tyloi::Device, std::size_t>> required;
        const auto add = [&](tyloi::Device device, std::size_t bytes) {
            auto entry =
                std::find_if(required.begin(), required.end(), [&](const auto& item) { return item.first == device; });
            if (entry == required.end())
                required.emplace_back(device, bytes);
            else
                entry->second = engine::prefill_budget_add(entry->second, bytes);
        };
        if (offload_config)
            add(device, offload_config->gpu_hot_bytes());
        std::set<std::tuple<int64_t, int64_t, int, int64_t, int64_t>> gather_layouts;
        for (auto& weak : allocations_)
            if (auto a = weak.lock()) {
                auto bytes = a->layout.index_bytes();
                if (options_.dynamic) {
                    bytes = engine::prefill_budget_add(bytes, a->initial_bytes());
                } else if (placement.exclusive || placement.automatic_ram) {
                    bytes = engine::prefill_budget_add(bytes, HotKvCache::layout(a->layout.heads, a->layout.maximum,
                                                                                 placement.cells, a->layout.key_width,
                                                                                 a->layout.value_width, a->options,
                                                                                 placement.exclusive)
                                                                  .gpu_bytes());
                } else if (options_.placement != "ram" && !placement.raw_host_only && !offload_config) {
                    bytes = engine::prefill_budget_add(bytes, a->layout.raw_bytes());
                }
                add(a->options.target_device(), bytes);
                if (offload_config && (!stream_graphs || stream_graphs[0] != '0') && a->selected_columns) {
                    const auto rows = 8 * a->selected_columns,
                               width = a->layout.heads * (a->layout.key_width + a->layout.value_width);
                    const auto key = std::make_tuple(rows, width, int(a->options.scalar_type()), a->layout.heads,
                                                     a->layout.key_width);
                    if (gather_layouts.insert(key).second)
                        add(device, state::KvOffloadStore::gather_layout(rows, width, a->options.scalar_type(),
                                                                         a->layout.heads, a->layout.key_width)
                                        .gpu_bytes());
                }
            }
        return required;
    };
    if (admission) {
        const auto count =
            std::count_if(allocations_.begin(), allocations_.end(), [](const auto& weak) { return !weak.expired(); });
        auto capacity = engine::prefill_budget_add(std::max(raw, initial_mapped), fixed_metadata);
        capacity = engine::prefill_budget_add(capacity, std::size_t(std::max<int64_t>(0, maximum_cells)) *
                                                            std::size_t(count) * 12);
        const auto candidate = engine::Budget::place_kv(
            options_, demand, engine::prefill_budget_add(engine::prefill_budget_add(reserve, index), capacity), cache);
        for (const auto& [device, bytes] : layout_bytes(candidate))
            budget_->reclaim_kv(device, engine::prefill_budget_add(bytes, reserve));
    }
    auto available = admission ? context->available_memory() : initial_free;
    auto selected = engine::Budget::place_kv(options_, demand, available, cache);
    while (admission && (selected.exclusive || selected.automatic_ram || selected.offload)) {
        std::size_t shortage = 0;
        for (const auto& [device, bytes] : layout_bytes(selected)) {
            const auto needed = engine::prefill_budget_add(bytes, reserve);
            const auto free = default_context(device.index)->available_memory();
            if (needed > free)
                shortage = std::max(shortage, needed - free);
        }
        if (!shortage || available <= reserve || index >= available - reserve)
            break;
        const auto headroom = available - reserve - index;
        available -= std::min(shortage, headroom);
        selected = engine::Budget::place_kv(options_, demand, available, cache);
    }
    if (budget_)
        for (const auto& [device, bytes] : layout_bytes(selected))
            budget_->reserve_kv(device, engine::prefill_budget_add(bytes, reserve));
    automatic_ram_ = selected.automatic_ram;
    const auto cells = selected.cells;
    const auto gpu = selected.gpu;
    auto& offload_config = selected.offload;
    if (selected.disk_needed)
        std::cerr << "runtime_kv_warning code=kv_ssd_overflow target_spill_bytes=" << *selected.disk_needed
                  << " message=KV may spill to SSD; long-context latency and disk usage will increase\n";
    if (offload_config) {
        offload_config->device = device;
        offload_ = std::make_shared<state::KvOffloadStore>(std::move(*offload_config));
    }
    ResidentAllocationScope resident;
    if (tiered_budget && !options_.additional_request && !options_.dynamic && setting("TYLOINFER_KV_EXPERT_LOAN", 1)) {
        cache_->prepare_kv();
        lending_ = true;
    }
    for (auto& weak : allocations_)
        if (auto allocation = weak.lock())
            allocation->materialize(options_, selected, offload_, lending_ ? cache_ : nullptr);
    if (offload_ && lending_)
        offload_->lend(*cache_);
    // Reserve shared decode I/O buffers before sizing the expert arenas.
    // Graph capture must not discover a large workspace after admission.
    if (offload_ && (!stream_graphs || stream_graphs[0] != '0'))
        for (auto& weak : allocations_)
            if (auto a = weak.lock()) {
                if (a->selected_columns)
                    a->graph_gather_ = offload_->gather_workspace(
                        8 * a->selected_columns, a->layout.heads * (a->layout.key_width + a->layout.value_width),
                        a->options.scalar_type(), a->layout.heads, a->layout.key_width);
            }
    ready_ = true;
    gpu_budget_ = index + std::min(raw, gpu);
    ram_required_ = raw - std::min(raw, gpu);
    std::cerr << "runtime_kv_memory placement=" << options_.placement
              << " allocation=" << (options_.dynamic ? "dynamic" : "preallocated") << " raw_bytes=" << raw
              << " index_bytes=" << index << " streaming=" << bool(offload_) << '\n';
    if (automatic_ram_)
        std::cerr << "runtime_kv_ram_resident cells=" << cells << " maximum=" << maximum << " raw_ram_bytes=" << raw
                  << " graph=1\n";
    if (tiered_budget)
        std::cerr << "runtime_kv_tier_budget gpu_bytes=" << index + gpu
                  << " raw_ram_required=" << raw - std::min(raw, gpu)
                  << " ram_preallocated=" << options_.ram_preallocated << " exclusive=" << selected.exclusive << "\n";
}
std::vector<std::pair<tyloi::Device, std::size_t>> KvMemoryManager::growth(int64_t tokens) const {
    if (tokens < 0)
        throw std::invalid_argument("KV growth position must be nonnegative");
    std::vector<std::pair<tyloi::Device, std::size_t>> result;
    for (const auto& weak : allocations_)
        if (auto allocation = weak.lock()) {
            const auto bytes = allocation->growth_bytes(std::min(allocation->layout.maximum, tokens));
            if (!bytes)
                continue;
            const auto device = allocation->options.target_device();
            auto entry =
                std::find_if(result.begin(), result.end(), [&](const auto& item) { return item.first == device; });
            if (entry == result.end())
                result.emplace_back(device, bytes);
            else
                entry->second = engine::prefill_budget_add(entry->second, bytes);
        }
    return result;
}
void KvMemoryManager::ensure(int64_t tokens) {
    if (lending_)
        cache_->protect_kv(tokens);
    const auto required = growth(tokens);
    if (budget_)
        for (const auto& [device, bytes] : required)
            budget_->reserve_kv(device, engine::prefill_budget_add(bytes, 64ULL << 20));
    for (auto& weak : allocations_)
        if (auto allocation = weak.lock())
            allocation->ensure(std::min(allocation->layout.maximum, tokens));
}
std::size_t KvMemoryManager::growth_reserve() const {
    std::size_t result = 0;
    for (auto& weak : allocations_)
        if (auto a = weak.lock())
            result += a->growth_bytes(a->layout.maximum);
    return result;
}
std::size_t KvMemoryManager::expert_budget_charge() const {
    std::size_t bytes = growth_reserve();
    for (auto& weak : allocations_)
        if (auto a = weak.lock())
            bytes += a->gpu_bytes();
    if (offload_)
        bytes += offload_->config().gpu_budget_bytes +
                 (offload_->graph_workspace_bytes() > offload_->config().buffer_bytes
                      ? offload_->graph_workspace_bytes() - offload_->config().buffer_bytes
                      : 0);
    return bytes;
}
std::vector<std::pair<std::string, double>> KvMemoryManager::metrics() const {
    std::size_t gpu = 0, ram = 0, capacity = 0, vmm = 0;
    int64_t resident_cells = 0;
    const auto loan = lending_ ? cache_->kv_metrics() : tyloi::weights::Cache::KvMetrics{};
    if (const auto packed = packed_.lock()) {
        const auto& layout = packed->layout;
        capacity =
            engine::prefill_budget_add(layout.index_bytes, offload_ ? layout.packed_bytes : layout.resident_bytes);
        if (offload_) {
            const auto& config = offload_->config();
            gpu = config.gpu_hot_bytes();
            ram = config.ram_preallocated ? config.ram_budget_bytes : 0;
        }
    }
    for (auto& weak : allocations_)
        if (auto a = weak.lock()) {
            gpu += a->gpu_bytes();
            ram += a->ram_bytes();
            capacity += a->layout.raw_bytes() + a->layout.index_bytes();
            if (a->virtual_keys_)
                vmm += a->gpu_bytes() - a->layout.index_bytes();
            if (a->hot.defined())
                resident_cells = resident_cells ? std::min(resident_cells, a->hot.keys.size(2)) : a->hot.keys.size(2);
        }
    std::size_t compact_disk = 0, compact_payload = 0, metadata_ram = 0, metadata_gpu = 0, indexer_ram = 0;
    std::uint64_t compact_reads = 0, compact_writes = 0;
    bool compact = false, compact_ram = false;
    std::set<const void*> ram_pools;
    for (const auto& weak : compact_indexes_)
        if (const auto index = weak.lock()) {
            const auto cache = index->cache.lock();
            if (!cache)
                continue;
            compact = true;
            const auto host_index = cache->host_indexer_bytes();
            if (!host_index)
                gpu += index->index_bytes;
            capacity += std::max(index->index_bytes, host_index);
            indexer_ram += host_index;
            if (const auto memory = cache->ram_memory()) {
                compact_ram = true;
                compact_disk += memory->disk + memory->index_disk;
                compact_payload += memory->payload;
                metadata_ram += memory->metadata_ram;
                metadata_gpu += memory->metadata_device;
                compact_reads += memory->ssd_read_bytes;
                compact_writes += memory->ssd_written_bytes;
                if (ram_pools.insert(memory->pool).second)
                    ram += memory->allocated;
            }
        }
    auto result = std::vector<std::pair<std::string, double>>{
        {"kv_memory_supported", capacity ? 1.0 : 0.0},
        {"kv_memory_dynamic", options_.dynamic ? 1.0 : 0.0},
        {"kv_memory_preallocated", options_.dynamic ? 0.0 : 1.0},
        {"kv_memory_capacity_bytes", double(capacity)},
        {"kv_memory_gpu_bytes", double(gpu + (offload_ ? offload_->lent_bytes() : 0) - loan.bytes)},
        {"kv_memory_ram_bytes", double(ram)},
        {"kv_memory_expert_loan_bytes", double(loan.bytes)},
        {"kv_memory_expert_loan_hit_bytes", double(loan.hit_bytes)},
        {"kv_memory_expert_loan_lookup_us", loan.lookup_us},
        {"kv_memory_gpu_budget_bytes", double(gpu_budget_)},
        {"kv_memory_cold_required_bytes", double(ram_required_)},
        {"kv_memory_ram_preallocated", options_.ram_preallocated ? 1.0 : 0.0},
        {"kv_memory_vmm_bytes", double(vmm)},
        {"kv_memory_auto_ram", automatic_ram_ ? 1.0 : 0.0},
        {"kv_memory_resident_cells", double(resident_cells)},
        {"kv_memory_ssd_enabled", options_.placement == "auto_ssd" ? 1.0 : 0.0}};
    // The resident-only cache uses zero as its Affine8 placement marker.
    const int ram_bits = options_.qsa_ram_bits.value_or(0);
    if (compact)
        result.insert(result.end(),
                      {{"qsa_kv_offload_enabled", compact_ram ? 1.0 : 0.0},
                       {"qsa_kv_ram_enabled", compact_ram ? 1.0 : 0.0},
                       {"qsa_kv_ssd_enabled", ssd_enabled() ? 1.0 : 0.0},
                       {"qsa_kv_fixed_bits", options_.qsa_fixed_precision ? double(ram_bits ? ram_bits : 8) : 0.0},
                       {"qsa_kv_adaptive", options_.qsa_fixed_precision ? 0.0 : 1.0},
                       {"qsa_kv_ram_bytes", double(compact_payload)},
                       {"qsa_kv_ssd_bytes", double(compact_disk)},
                       {"qsa_kv_metadata_ram_bytes", double(metadata_ram)},
                       {"qsa_kv_metadata_gpu_bytes", double(metadata_gpu)},
                       {"qsa_indexer_ram_bytes", double(indexer_ram)},
                       {"qsa_kv_ssd_read_bytes", double(compact_reads)},
                       {"qsa_kv_ssd_written_bytes", double(compact_writes)}});
    return result;
}
} // namespace tyloi::cuda
