#include "engine/state/kv/offload.h"
#include "engine/state/kv/qsa_blocks.h"
#include "engine/budget.h"
#include "engine/executor.h"
#include "engine/ops/ops.h"
#include "engine/residency.h"
#include "engine/weights/layout/prefetch.h"

#include <algorithm>
#include <array>
#include <bit>
#include <cstring>
#include <iterator>
#include <list>
#include <map>
#include <mutex>
#include <numeric>
#include <stdexcept>
#include <unordered_map>
#include <limits>
#include <tuple>
namespace tyloi::state {
namespace {
std::size_t checked_multiply(std::size_t a, std::size_t b) {
    if (b && a > std::numeric_limits<std::size_t>::max() / b)
        throw std::overflow_error("CUDA KV gather size overflow");
    return a * b;
}
std::size_t checked_add(std::size_t a, std::size_t b) {
    if (a > std::numeric_limits<std::size_t>::max() - b)
        throw std::overflow_error("CUDA KV gather size overflow");
    return a + b;
}
constexpr auto no_offset = std::numeric_limits<std::size_t>::max();
struct Slots {
    std::map<std::size_t, std::size_t> free;
    explicit Slots(std::size_t bytes = 0) {
        if (bytes)
            free[0] = bytes;
    }
    std::size_t take(std::size_t bytes) {
        for (auto it = free.begin(); it != free.end(); ++it)
            if (it->second >= bytes) {
                const auto offset = it->first, remaining = it->second - bytes;
                free.erase(it);
                if (remaining)
                    free[offset + bytes] = remaining;
                return offset;
            }
        return no_offset;
    }
    void give(std::size_t offset, std::size_t bytes) {
        if (offset == no_offset)
            return;
        auto next = free.lower_bound(offset);
        if (next != free.begin()) {
            auto prior = std::prev(next);
            if (prior->first + prior->second == offset) {
                offset = prior->first;
                bytes += prior->second;
                free.erase(prior);
            }
        }
        next = free.lower_bound(offset);
        if (next != free.end() && offset + bytes == next->first) {
            bytes += next->second;
            free.erase(next);
        }
        free[offset] = bytes;
    }
};

} // namespace

namespace {
struct RamSlab {
    tensor::Tensor arena;
    Slots slots;
    std::size_t used = 0;
};
} // namespace

struct KvOffloadStore::Block {
    std::uint64_t id = 0;
    std::size_t bytes = 0;
    tensor::Tensor gpu;
    tensor::Tensor unfinished;
    tensor::TensorOptions options;
    int64_t rows = 0, width = 0;
    cache::QsaKvStore::BlockPtr cold;
    std::size_t gpu_offset = no_offset, ram_offset = no_offset;
    RamSlab* ram_slab = nullptr;
    std::list<Block*>::iterator ram_order;
};

struct KvOffloadStore::Impl {
    tyloi::engine::Budget* budget = nullptr;
    explicit Impl(memory::KvOffloadConfig value, ::tyloi::Executor* owner) : config(std::move(value)), executor(owner) {
        if ((!config.device.is_cuda() || config.device.index < 0) &&
            (!config.device.is_metal() || config.device.index != 0))
            throw std::invalid_argument("KV offload requires CUDA or Metal 0");
        if (config.device.is_metal() && (!executor || config.preallocate))
            throw std::invalid_argument("Metal KV offload requires an executor and non-preallocated storage");
#if !TYLOINFER_HAS_CUDA
        if (config.device.is_cuda())
            throw std::invalid_argument("CUDA KV offload is unavailable");
#endif
#if !TYLOINFER_HAS_METAL
        if (config.device.is_metal())
            throw std::invalid_argument("Metal KV offload is unavailable");
#endif
        if (config.buffer_bytes < 4096 || config.gpu_budget_bytes < config.buffer_bytes)
            throw std::invalid_argument("CUDA KV budget cannot hold its I/O staging buffer");
        if (config.preallocate) {
            weights::Resident resident;
            gpu_arena =
                ops::empty({int64_t(hot_limit())}, tensor::TensorOptions().device(config.device).dtype(tensor::kUInt8));
            gpu_slots = Slots(hot_limit());
            if (config.ram_preallocated && config.ram_budget_bytes)
                ram_arena = ops::empty({int64_t(config.ram_budget_bytes)},
                                       tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kUInt8));
            ram_slots = Slots(config.ram_preallocated ? config.ram_budget_bytes : 0);
            if (!config.ram_preallocated)
                initialize_disk();
        } else
            initialize_disk();
    }
    void initialize_disk() {
        if (ram)
            return;
        if (!config.ssd_enabled)
            throw std::runtime_error("kv_memory_insufficient: available VRAM and RAM cannot hold the configured KV "
                                     "cache; choose automatic with SSD KV or reduce context length");
        cache::QsaKvStoreConfig cold;
        cold.buffer_bytes = config.buffer_bytes;
        cold.budget_bytes =
            (config.preallocate && config.ram_preallocated ? 0 : config.ram_budget_bytes) + config.buffer_bytes;
        cold.directory = config.directory;
        ram = std::make_shared<cache::QsaKvStore>(std::move(cold));
    }
    std::size_t hot_limit() const { return config.gpu_hot_bytes(); }
    void touch_ram(Block& block) {
        ram_lru.splice(ram_lru.begin(), ram_lru, block.ram_order);
        ++ram_hits;
    }
    void release_empty_slab(RamSlab* slab) {
        if (!slab || slab->used)
            return;
        elastic_ram_bytes -= slab->arena.nbytes();
        const auto found = std::ranges::find_if(elastic_ram, [&](const auto& entry) { return &entry == slab; });
        elastic_ram.erase(found);
    }
    void release_ram(Block& block) {
        if (block.ram_offset == no_offset)
            return;
        auto* slab = block.ram_slab;
        auto& slots = slab ? slab->slots : ram_slots;
        slots.give(block.ram_offset, block.bytes);
        if (slab)
            slab->used -= block.bytes;
        release_empty_slab(slab);
        ram_lru.erase(block.ram_order);
        ram_bytes -= block.bytes;
        block.ram_offset = no_offset;
        block.ram_slab = nullptr;
    }
    tensor::Tensor ram_view(const Block& block) const {
        const auto& arena = block.ram_slab ? block.ram_slab->arena : ram_arena;
        return ops::storage_view(arena, block.ram_offset, {block.rows, block.width}, block.options.scalar_type());
    }
    std::pair<RamSlab*, std::size_t> claim_ram(std::size_t bytes) {
        if (auto offset = ram_slots.take(bytes); offset != no_offset)
            return {nullptr, offset};
        if (!config.grow_ram) {
            for (;;) {
                spill_ram();
                if (auto offset = ram_slots.take(bytes); offset != no_offset)
                    return {nullptr, offset};
            }
        }
        for (auto& slab : elastic_ram)
            if (auto offset = slab.slots.take(bytes); offset != no_offset)
                return {&slab, offset};
        const auto available = memory::admit_kv_ram_growth(bytes, budget);
        if (available < bytes)
            throw std::runtime_error("kv_memory_insufficient: available RAM cannot hold the active KV cache");
        const auto capacity = std::min(available, std::max(bytes, config.buffer_bytes));
        const weights::Resident resident;
        const auto options = tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kUInt8);
        elastic_ram.push_back({ops::empty({static_cast<std::int64_t>(capacity)}, options), Slots(capacity), 0});
        elastic_ram_bytes = checked_add(elastic_ram_bytes, capacity);
        auto& slab = elastic_ram.back();
        return {&slab, slab.slots.take(bytes)};
    }
    void spill_ram() {
        if (ram_lru.empty())
            throw std::runtime_error("kv_memory_insufficient: no free RAM KV blocks");
        auto& block = *ram_lru.back();
        initialize_disk();
        if (!block.cold) {
            std::vector<std::uint8_t> payload(block.bytes);
            std::memcpy(payload.data(), ram_view(block).dense().data_ptr<uint8_t>(), block.bytes);
            block.cold = ram->write(std::move(payload));
        }
        release_ram(block);
    }
    void store_cold(const BlockPtr& block, const tensor::Tensor& host = {}) {
        if (block->ram_offset != no_offset || block->cold)
            return;
        if (config.preallocate && config.ram_preallocated &&
            (block->bytes <= config.ram_budget_bytes || config.grow_ram)) {
            auto [slab, offset] = claim_ram(block->bytes);
            try {
                const auto& arena = slab ? slab->arena : ram_arena;
                auto target =
                    ops::storage_view(arena, offset, {block->rows, block->width}, block->options.scalar_type());
                ops::copy_into(target, host ? host : block->gpu);
                ram_lru.push_front(block.get());
            } catch (...) {
                (slab ? slab->slots : ram_slots).give(offset, block->bytes);
                release_empty_slab(slab);
                throw;
            }
            block->ram_order = ram_lru.begin();
            block->ram_offset = offset;
            block->ram_slab = slab;
            if (slab)
                slab->used += block->bytes;
            ram_bytes += block->bytes;
        } else {
            initialize_disk();
            if (budget)
                budget->reserve_ram(host ? block->bytes : checked_multiply(block->bytes, 2));
            const auto cpu =
                host ? host : ops::contiguous(block->gpu.relocated(tensor::Device{tensor::DeviceType::cpu, 0}));
            std::vector<std::uint8_t> payload(block->bytes);
            std::memcpy(payload.data(), cpu.dense().data_ptr(), payload.size());
            block->cold = ram->write(std::move(payload));
        }
        if (!host)
            d2h_bytes += block->bytes;
    }
    BlockPtr make_block(const tensor::Tensor& rows, const std::shared_ptr<Impl>& owner) {
        std::weak_ptr<Impl> weak = owner;
        auto block = BlockPtr(new Block, [weak](Block* value) {
            if (auto impl = weak.lock())
                impl->release(value);
            delete value;
        });
        block->id = ++next_id;
        block->bytes = rows.nbytes();
        block->rows = rows.size(0);
        block->width = rows.size(1);
        block->options = rows.options().device(config.device).pinned_memory(false);
        return block;
    }
    bool evict_one() {
        while (!lru.empty()) {
            auto found = hot.find(lru.back());
            auto block = found->second.block.lock();
            if (block) {
                store_cold(block);
                gpu_slots.give(block->gpu_offset, block->bytes);
                block->gpu_offset = no_offset;
                block->gpu = {};
                gpu_bytes -= block->bytes;
                ++evictions;
            }
            lru.pop_back();
            hot.erase(found);
            if (block)
                return true;
        }
        return false;
    }
    tensor::Tensor allocate_gpu(const BlockPtr& block) {
        auto offset = gpu_slots.take(block->bytes);
        while (offset == no_offset && evict_one())
            offset = gpu_slots.take(block->bytes);
        if (offset == no_offset)
            throw std::runtime_error("CUDA KV arena cannot hold one block");
        loan_region.protect(int64_t(offset + block->bytes));
        block->gpu_offset = offset;
        return ops::storage_view(gpu_arena, offset, {block->rows, block->width}, block->options.scalar_type());
    }
    void touch(const BlockPtr& block) {
        auto found = hot.find(block->id);
        if (found != hot.end())
            lru.splice(lru.begin(), lru, found->second.order);
        else {
            lru.push_front(block->id);
            hot.emplace(block->id, Hot{block, lru.begin()});
            gpu_bytes += block->bytes;
        }
    }
    void evict() {
        if (config.preallocate) {
            while (gpu_bytes > hot_limit())
                if (!evict_one())
                    break;
            return;
        }
        while (gpu_bytes > hot_limit() && !lru.empty()) {
            const auto id = lru.back();
            auto found = hot.find(id);
            auto block = found->second.block.lock();
            if (block) {
                if (!block->cold) {
                    if (budget)
                        budget->reserve_ram(block->bytes * 2);
                    tensor::Tensor cpu =
                        ops::contiguous(block->gpu.relocated(tensor::Device{tensor::DeviceType::cpu, 0}));
                    std::vector<std::uint8_t> payload(block->bytes);
                    std::memcpy(payload.data(), cpu.dense().data_ptr(), payload.size());
                    block->cold = ram->write(std::move(payload));
                    d2h_bytes += block->bytes;
                }
                block->gpu = {};
                gpu_bytes -= block->bytes;
                ++evictions;
            }
            lru.pop_back();
            hot.erase(found);
        }
    }
    void release(Block* block) {
        std::lock_guard<std::recursive_mutex> lock(mutex);
        auto found = hot.find(block->id);
        if (found != hot.end()) {
            gpu_bytes -= block->bytes;
            lru.erase(found->second.order);
            hot.erase(found);
        }
        if (config.preallocate) {
            gpu_slots.give(block->gpu_offset, block->bytes);
            release_ram(*block);
        }
    }
    struct Hot {
        std::weak_ptr<Block> block;
        std::list<std::uint64_t>::iterator order;
    };
    memory::KvOffloadConfig config;
    ::tyloi::Executor* executor = nullptr;
    std::shared_ptr<cache::QsaKvStore> ram;
    tensor::Tensor gpu_arena;
    ::tyloi::weights::KvRegion loan_region;
    tensor::Tensor ram_arena;
    Slots gpu_slots, ram_slots;
    std::list<RamSlab> elastic_ram;
    std::size_t elastic_ram_bytes = 0;
    // The block deleter unlinks its entry under mutex before destroying the block.
    std::list<Block*> ram_lru;
    std::size_t ram_bytes = 0;
    std::uint64_t ram_hits = 0;
    mutable std::recursive_mutex mutex;
    std::list<std::uint64_t> lru;
    std::unordered_map<std::uint64_t, Hot> hot;
    std::map<std::tuple<int64_t, int64_t, int, int64_t, int64_t, std::uintptr_t>,
             std::shared_ptr<ops::KvGatherWorkspace>>
        gather_workspaces;
    std::size_t gpu_bytes = 0;
    std::uint64_t next_id = 0, hits = 0, h2d_bytes = 0, d2h_bytes = 0, evictions = 0;
};

KvOffloadStore::KvOffloadStore(memory::KvOffloadConfig config, ::tyloi::Executor* executor)
    : impl_(std::make_shared<Impl>(std::move(config), executor)) {}
KvOffloadStore::~KvOffloadStore() = default;
KvOffloadStore::GatherLayout KvOffloadStore::gather_layout(int64_t rows, int64_t width, tensor::ScalarType dtype,
                                                           int64_t heads, int64_t key_width) {
    if (rows <= 0 || width <= 0 || (dtype != tensor::kFloat16 && dtype != tensor::kInt16 && dtype != tensor::kInt32) ||
        heads <= 0 || width % heads || key_width < 0 || (key_width && key_width >= width / heads))
        throw std::invalid_argument("invalid CUDA KV gather geometry");
    constexpr auto max_descriptors = (std::numeric_limits<int64_t>::max() - 4) / 4;
    if (rows > std::numeric_limits<int64_t>::max() / width || rows > max_descriptors ||
        (key_width && heads > max_descriptors / rows / 2))
        throw std::overflow_error("CUDA KV gather size overflow");
    GatherLayout layout{rows, width, 4 + rows * (key_width ? 2 * heads : 1) * 4, dtype};
    (void)layout.gpu_bytes();
    return layout;
}
std::size_t KvOffloadStore::GatherLayout::host_bytes() const {
    const auto payload =
        checked_multiply(checked_multiply(std::size_t(rows), std::size_t(width)), tensor::scalar_size(dtype));
    return checked_add(payload, checked_multiply(std::size_t(descriptors), sizeof(std::int64_t)));
}

std::size_t KvOffloadStore::GatherLayout::gpu_bytes() const {
    const auto payload =
        checked_multiply(checked_multiply(std::size_t(rows), std::size_t(width)), tensor::scalar_size(dtype));
    return checked_add(host_bytes(), payload);
}
std::shared_ptr<ops::KvGatherWorkspace> KvOffloadStore::gather_workspace(int64_t rows, int64_t width,
                                                                         tensor::ScalarType dtype, int64_t heads,
                                                                         int64_t key_width, std::uintptr_t stream) {
    if (impl_->config.device.is_metal())
        throw std::runtime_error("Metal KV fixed gather is unsupported");
    const auto plan = gather_layout(rows, width, dtype, heads, key_width);
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    // Eager gathers on one stream reuse the largest live buffers. Captured
    // callers use the exact-size entry to retain stable backing addresses.
    const auto key = std::tuple{stream ? std::int64_t{0} : rows, width, int(dtype), heads, key_width, stream};
    const auto found = impl_->gather_workspaces.find(key);
    if (found == impl_->gather_workspaces.end() || found->second->rows.size(0) < rows) {
        weights::Resident resident;
        auto fresh = std::make_shared<ops::KvGatherWorkspace>();
        fresh->heads = heads;
        fresh->key_width = key_width;
        const auto gpu = tensor::TensorOptions().device(impl_->config.device).dtype(dtype);
        const auto host = tensor::TensorOptions().device(tensor::kCPU).dtype(dtype).pinned_memory(true);
        fresh->rows = ops::zeros({plan.rows, plan.width}, gpu);
        fresh->upload = ops::empty({plan.rows, plan.width}, gpu);
        fresh->host = ops::empty({plan.rows, plan.width}, host);
        fresh->descriptors = ops::zeros(
            {plan.descriptors}, tensor::TensorOptions().device(tensor::kCPU).dtype(tensor::kInt64).pinned_memory(true));
        fresh->device_descriptors =
            ops::zeros({plan.descriptors}, tensor::TensorOptions().device(impl_->config.device).dtype(tensor::kInt64));
        return impl_->gather_workspaces.insert_or_assign(key, std::move(fresh)).first->second;
    }
    return found->second;
}
std::shared_ptr<ops::KvGatherWorkspace>
KvOffloadStore::find_graph_gather(const GatherLayout& layout, std::int64_t heads, std::int64_t key_width) const {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    const auto found =
        impl_->gather_workspaces.find({layout.rows, layout.width, int(layout.dtype), heads, key_width, 0});
    return found == impl_->gather_workspaces.end() ? nullptr : found->second;
}

void KvOffloadStore::reclaim_idle_gathers() {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    std::erase_if(impl_->gather_workspaces,
                  [](const auto& entry) { return std::get<5>(entry.first) == 0 && entry.second.use_count() == 1; });
}

std::size_t KvOffloadStore::graph_workspace_bytes() const {
    if (impl_->config.device.is_metal())
        return 0;
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    std::size_t bytes = 0;
    for (const auto& [key, work] : impl_->gather_workspaces)
        bytes += work->rows.nbytes() + work->upload.nbytes() + work->device_descriptors.nbytes();
    return bytes;
}
const memory::KvOffloadConfig& KvOffloadStore::config() const { return impl_->config; }

KvOffloadStore::BlockPtr KvOffloadStore::write(const tensor::Tensor& input) {
    const bool metal = impl_->config.device.is_metal();
    const auto type = input.scalar_type();
    const bool valid_type =
        type == tensor::kFloat16 || (metal ? (type == tensor::ScalarType::bfloat16 ||
                                              type == tensor::ScalarType::float32 || type == tensor::ScalarType::uint32)
                                           : (type == tensor::kInt16 || type == tensor::kInt32));
    if (input.device() != impl_->config.device || input.is_encoded() || input.dim() != 2 || !input.numel() ||
        !valid_type)
        throw std::invalid_argument("KV microblock must contain nonempty supported GPU rows");
    const auto bytes = input.nbytes();
    if (bytes > impl_->config.buffer_bytes / 2)
        throw std::invalid_argument("CUDA KV microblock exceeds its write staging buffer");
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    auto block = impl_->make_block(input, impl_);
    if (metal) {
        if (impl_->budget)
            impl_->budget->reserve_kv(impl_->config.device, bytes);
        block->gpu = ::tyloi::ops::clone(input);
        impl_->executor->submit(std::span<const tensor::Tensor>(&block->gpu, 1));
    } else {
        auto rows = ops::contiguous(input);
        if (impl_->config.preallocate && bytes > impl_->hot_limit()) {
            block->gpu = rows;
            impl_->store_cold(block);
            block->gpu = {};
            ++impl_->evictions;
            return block;
        }
        if (impl_->config.preallocate) {
            block->gpu = impl_->allocate_gpu(block);
            ops::copy_into(block->gpu, rows);
        } else {
            const weights::Resident resident;
            block->gpu = ops::clone(rows);
        }
    }
    impl_->touch(block);
    impl_->evict();
    return block;
}

tensor::Tensor KvOffloadStore::read(const BlockPtr& block) {
    if (!block)
        throw std::invalid_argument("missing CUDA KV block");
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    if (block->gpu.defined()) {
        ++impl_->hits;
        impl_->touch(block);
        if (!impl_->config.device.is_metal())
            return tensor::Tensor{block->gpu.dense()};
        return block->gpu;
    }
    if (block->unfinished) {
        auto output = block->unfinished.relocated(impl_->config.device);
        impl_->h2d_bytes += block->bytes;
        return output;
    }
    if (impl_->config.preallocate) {
        auto result = ops::empty({block->rows, block->width}, block->options);
        if (block->ram_offset != no_offset) {
            auto source = impl_->ram_view(*block);
            ops::copy_into(result, source);
            impl_->touch_ram(*block);
        } else {
            if (!impl_->ram || !block->cold)
                throw std::runtime_error("missing spilled KV block");
            auto payload = impl_->ram->read(block->cold);
            auto cpu_options = block->options;
            cpu_options.device(tensor::kCPU).pinned_memory(false);
            auto source =
                ops::from_blob(const_cast<uint8_t*>(payload->data()), {block->rows, block->width}, cpu_options);
            ops::copy_into(result, source);
        }
        impl_->h2d_bytes += block->bytes;
        return result;
    }
    if (impl_->budget)
        impl_->budget->reserve_ram(block->bytes * 2);
    auto payload = impl_->ram->read(block->cold);
    if (impl_->config.device.is_metal() && impl_->budget)
        impl_->budget->reserve_kv(impl_->config.device, block->bytes);
    auto cpu_options = block->options;
    cpu_options.device(tensor::kCPU);
    auto cpu = ops::empty({block->rows, block->width}, cpu_options);
    std::memcpy(cpu.dense().data_ptr(), payload->data(), block->bytes);
    const weights::Resident resident;
    auto gpu = cpu.relocated(impl_->config.device);
    impl_->h2d_bytes += block->bytes;
    if (block->bytes <= impl_->hot_limit()) {
        block->gpu = impl_->config.device.is_metal() ? gpu : tensor::Tensor{gpu.dense()};
        impl_->touch(block);
        impl_->evict();
    }
    return gpu;
}

void KvOffloadStore::flush() {
    if (impl_->ram)
        impl_->ram->flush();
}
void KvOffloadStore::bind_budget(tyloi::engine::Budget* budget) { impl_->budget = budget; }
void KvOffloadStore::lend(tyloi::Residency& cache) {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    impl_->loan_region.reset();
    if (!impl_->gpu_arena.defined() || !impl_->gpu_arena.nbytes())
        return;
    impl_->loan_region = cache.lend_kv(impl_->gpu_arena);
}
std::size_t KvOffloadStore::lent_bytes() const {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    return impl_->loan_region.bytes();
}
std::vector<std::pair<std::string, double>> KvOffloadStore::metrics() const {
    std::lock_guard<std::recursive_mutex> lock(impl_->mutex);
    const auto cold = impl_->ram ? impl_->ram->stats() : cache::QsaKvStoreStats{};
    auto ram_bytes = cold.hot_bytes;
    if (impl_->config.preallocate && impl_->config.ram_preallocated)
        ram_bytes = impl_->ram_arena.nbytes() + impl_->elastic_ram_bytes;
    return {{"qsa_kv_offload_enabled", 1.0},
            {"qsa_kv_ssd_enabled", impl_->config.ssd_enabled ? 1.0 : 0.0},
            {"qsa_kv_graph_workspace_bytes", double(graph_workspace_bytes())},
            {"qsa_kv_resident_bytes",
             double((impl_->config.preallocate ? impl_->hot_limit() : impl_->gpu_bytes) - lent_bytes())},
            {"qsa_kv_budget_bytes", double(impl_->config.gpu_budget_bytes)},
            {"qsa_kv_ram_enabled", impl_->config.ram_budget_bytes || impl_->config.grow_ram ? 1.0 : 0.0},
            {"qsa_kv_ram_bytes", double(ram_bytes)},
            {"qsa_kv_ram_limit_bytes", double(impl_->config.ram_budget_bytes + impl_->elastic_ram_bytes)},
            {"qsa_kv_ssd_bytes", double(cold.disk_bytes)},
            {"qsa_kv_pending_bytes", double(cold.pending_bytes)},
            {"qsa_kv_ssd_reads", double(cold.reads)},
            {"qsa_kv_ram_hits", double(cold.hits + impl_->ram_hits)},
            {"qsa_kv_gpu_hits", double(impl_->hits)},
            {"qsa_kv_ssd_read_bytes", double(cold.read_bytes)},
            {"qsa_kv_ssd_written_bytes", double(cold.written_bytes)},
            {"qsa_kv_h2d_bytes", double(impl_->h2d_bytes)},
            {"qsa_kv_d2h_bytes", double(impl_->d2h_bytes)},
            {"qsa_kv_gpu_evictions", double(impl_->evictions)}};
}

bool KvOffloadSequence::host_only() const {
    const auto& config = store_->config();
    return config.device.is_cuda() && config.preallocate && !config.gpu_hot_bytes();
}

void KvOffloadSequence::append_host_only(const tensor::Tensor& source, bool from_device) {
    auto& impl = *store_->impl_;
    std::lock_guard lock(impl.mutex);
    if (from_device)
        impl.d2h_bytes += source.nbytes();
    tensor::Tensor rows = source;
    if (const auto tail = position_ % block_rows_; tail) {
        const std::array<tensor::Tensor, 2> parts{range_host(position_ - tail, tail), rows};
        rows = ops::cat(parts, 0);
    }
    std::vector<KvOffloadStore::BlockPtr> appended;
    appended.reserve((rows.size(0) - 1) / block_rows_ + 1);
    for (int64_t start = 0; start < rows.size(0);) {
        const auto count = std::min(block_rows_, rows.size(0) - start);
        const auto part = ops::slice(rows, 0, start, start + count);
        auto block = impl.make_block(part, store_->impl_);
        if (count == block_rows_)
            impl.store_cold(block, part);
        else {
            block->unfinished = ops::empty({count, width_}, part.options().pinned_memory(false));
            ops::copy_into(block->unfinished, part);
        }
        appended.push_back(std::move(block));
        start += count;
    }
    const auto full = std::size_t(position_ / block_rows_);
    blocks_.reserve(checked_add(full, appended.size()));
    blocks_.resize(full);
    blocks_.insert(blocks_.end(), std::make_move_iterator(appended.begin()), std::make_move_iterator(appended.end()));
    position_ += source.size(0);
    options_ = source.options().device(impl.config.device).pinned_memory(false);
}

bool KvOffloadSequence::truncate_host(int64_t position) {
    if (!host_only())
        return false;
    auto& impl = *store_->impl_;
    std::lock_guard lock(impl.mutex);
    const auto full = position / block_rows_, tail = position % block_rows_;
    KvOffloadStore::BlockPtr remainder;
    if (tail) {
        auto rows = range_host(position - tail, tail);
        remainder = impl.make_block(rows, store_->impl_);
        remainder->unfinished = std::move(rows);
    }
    blocks_.resize(full);
    if (remainder)
        blocks_.push_back(std::move(remainder));
    position_ = position;
    return true;
}

tensor::Tensor KvOffloadSequence::range_host(int64_t start, int64_t count) const {
    if (start < 0 || count <= 0 || start > position_ || count > position_ - start)
        throw std::out_of_range("host KV range exceeds its sequence");
    auto& impl = *store_->impl_;
    std::lock_guard lock(impl.mutex);
    auto output = ops::empty({count, width_}, options_.device(tensor::kCPU).pinned_memory(false));
    const auto stride = std::size_t(width_) * tensor::scalar_size(dtype_);
    std::vector<cache::QsaKvStore::ReadRequest> reads;
    auto* dest = output.dense().data_ptr<std::uint8_t>();
    for (int64_t written = 0; written < count;) {
        const auto row = start + written, offset = row % block_rows_;
        const auto& block = blocks_.at(row / block_rows_);
        const auto part = std::min(count - written, block->rows - offset);
        const auto bytes = std::size_t(part) * stride, skip = std::size_t(offset) * stride;
        if (block->gpu) {
            ops::copy_into(ops::slice(output, 0, written, written + part),
                           ops::slice(block->gpu, 0, offset, offset + part));
            impl.d2h_bytes += bytes;
        } else if (block->unfinished) {
            std::memcpy(dest + written * stride, block->unfinished.dense().data_ptr<std::uint8_t>() + skip, bytes);
        } else if (block->ram_offset != no_offset) {
            std::memcpy(dest + written * stride, impl.ram_view(*block).dense().data_ptr<std::uint8_t>() + skip, bytes);
        } else {
            if (!impl.ram || !block->cold)
                throw std::runtime_error("missing spilled KV block");
            if (!skip && bytes == block->bytes)
                reads.push_back({block->cold, dest + written * stride, bytes});
            else {
                const auto data = impl.ram->read(block->cold);
                std::memcpy(dest + written * stride, data->data() + skip, bytes);
            }
        }
        written += part;
    }
    if (!reads.empty())
        impl.ram->read_into_batch(reads);
    return output;
}

std::size_t KvOffloadSequence::gather_row_limit(std::size_t output_row_bytes) const {
    constexpr auto header_bytes = 4 * sizeof(std::int64_t);
    const auto row_bytes = KvOffloadStore::gather_layout(1, width_, dtype_).gpu_bytes() - header_bytes;
    return (store_->config().buffer_bytes - header_bytes) / checked_add(row_bytes, output_row_bytes);
}

std::pair<tensor::Tensor, tensor::Tensor> KvOffloadSequence::materialize_selection(tensor::Tensor remapped,
                                                                                   const std::vector<int64_t>& unique,
                                                                                   std::uintptr_t stream,
                                                                                   std::size_t limit) const {
    const auto out = remapped.relocated(store_->config().device);
    if (unique.empty())
        return {ops::zeros({1, width_}, options_), out};
    if (unique.size() > limit)
        throw std::runtime_error("KV selection exceeds the admitted gather workspace");
    const auto capacity = int64_t(std::min(limit, std::bit_ceil(unique.size())));
    auto workspace = store_->gather_workspace(capacity, width_, dtype_, 1, 0, stream);
    gather_into(unique, *workspace);
    return {ops::slice(workspace->rows, 0, 0, int64_t(unique.size())), out};
}

std::pair<tensor::Tensor, tensor::Tensor> KvOffloadSequence::gather_selected(const tensor::Tensor& selections,
                                                                             std::uintptr_t stream,
                                                                             std::size_t output_row_bytes) const {
    const auto device = store_->config().device;
    if (!device.is_cuda() || selections.device() != device || selections.scalar_type() != tensor::kInt32 ||
        !selections.numel())
        throw std::invalid_argument("invalid streamed KV selection");
    // The blocking read also orders reuse of this stream's pinned gather workspace.
    auto mapped = ops::contiguous(selections).relocated(tensor::Device{tensor::kCPU, 0});
    auto* ids = mapped.dense().data_ptr<std::int32_t>();
    const auto count = std::min(selections.numel(), position_);
    std::vector<std::int64_t> unique;
    std::unordered_map<std::int32_t, std::int32_t> slots;
    unique.reserve(count);
    slots.reserve(count);
    for (int64_t i = 0; i < selections.numel(); ++i) {
        const auto index = ids[i];
        if (index < 0)
            continue;
        if (index >= position_)
            throw std::out_of_range("streamed KV selected row exceeds its sequence");
        const auto [slot, added] = slots.try_emplace(index, static_cast<std::int32_t>(unique.size()));
        if (added)
            unique.push_back(index);
        ids[i] = slot->second;
    }
    return materialize_selection(std::move(mapped), unique, stream, gather_row_limit(output_row_bytes));
}

void KvOffloadSequence::gather_selected_windows(
    const tensor::Tensor& selections, std::uintptr_t stream, std::size_t output_row_bytes,
    const std::function<void(tensor::Tensor, tensor::Tensor, int64_t)>& consume) const {
    const auto device = store_->config().device;
    if (selections.device() != device || !device.is_cuda() || selections.scalar_type() != tensor::kInt32 ||
        selections.dim() != 3 || selections.size(0) != 1 || !selections.numel())
        throw std::invalid_argument("invalid streamed KV query windows");
    const auto limit = gather_row_limit(output_row_bytes);
    auto mapped = ops::contiguous(selections).relocated(tensor::Device{tensor::kCPU, 0});
    auto* ids = mapped.dense().data_ptr<std::int32_t>();
    const auto queries = selections.size(1), columns = selections.size(2);
    const auto max_unique = std::min<std::size_t>({limit, std::size_t(selections.numel()), std::size_t(position_)});
    std::vector<int64_t> unique;
    std::unordered_map<std::int32_t, std::int32_t> slots;
    std::vector<std::int32_t> remapped(columns);
    unique.reserve(max_unique);
    slots.reserve(max_unique);
    for (int64_t first = 0; first < queries;) {
        unique.clear();
        slots.clear();
        auto end = first;
        for (; end < queries; ++end) {
            const auto existing = unique.size();
            auto* row = ids + end * columns;
            for (int64_t col = 0; col < columns; ++col) {
                const auto index = row[col];
                remapped[col] = -1;
                if (index < 0)
                    continue;
                if (index >= position_)
                    throw std::out_of_range("streamed KV selected row exceeds its sequence");
                const auto [slot, added] = slots.try_emplace(index, static_cast<std::int32_t>(unique.size()));
                if (added)
                    unique.push_back(index);
                if (unique.size() > limit)
                    break;
                remapped[col] = slot->second;
            }
            if (unique.size() > limit) {
                for (auto i = existing; i < unique.size(); ++i)
                    slots.erase(static_cast<std::int32_t>(unique[i]));
                unique.resize(existing);
                break;
            }
            std::copy(remapped.begin(), remapped.end(), row);
        }
        if (end == first)
            throw std::runtime_error("one attention query exceeds the admitted KV gather workspace");
        auto [rows, indices] = materialize_selection(ops::slice(mapped, 1, first, end), unique, stream, limit);
        consume(std::move(rows), std::move(indices), first);
        first = end;
    }
}

void KvOffloadSequence::gather_into(const std::vector<int64_t>& rows, const ops::KvGatherWorkspace& work) const {
    if (rows.empty())
        throw std::invalid_argument("invalid fixed CUDA KV gather workspace");
    const GatherSlice slice{this, rows, 0};
    gather_into({&slice, 1}, work);
}

void KvOffloadSequence::gather_into(std::span<const GatherSlice> slices, const ops::KvGatherWorkspace& work,
                                    const void* mapped_host) const {
    if (store_->config().device.is_metal())
        throw std::runtime_error("Metal KV fixed gather is unsupported");
    if (work.rows.size(1) != width_ || work.rows.scalar_type() != dtype_)
        throw std::invalid_argument("invalid fixed CUDA KV gather workspace");
    auto& impl = *store_->impl_;
    std::lock_guard<std::recursive_mutex> lock(impl.mutex);
    std::int64_t end = 0;
    std::size_t count = 0;
    for (const auto& slice : slices) {
        const auto* sequence = slice.sequence;
        if (!sequence || sequence->store_.get() != store_.get() || sequence->width_ != width_ ||
            sequence->dtype_ != dtype_ || slice.destination < end || slice.destination > work.rows.size(0) ||
            slice.rows.size() > std::size_t(work.rows.size(0) - slice.destination))
            throw std::invalid_argument("invalid CUDA KV gather slice");
        end = slice.destination + std::ssize(slice.rows);
        count += slice.rows.size();
    }
    std::vector<ops::KvGatherRow> gather_rows;
    gather_rows.reserve(count);
    std::vector<std::shared_ptr<const std::vector<uint8_t>>> payloads;
    const auto source_for = [&](const auto& block) -> tensor::Tensor {
        if (block->gpu.defined()) {
            impl.touch(block);
            ++impl.hits;
            return block->gpu;
        }
        if (block->unfinished)
            return block->unfinished;
        if (block->ram_offset != no_offset) {
            auto source = impl.ram_view(*block);
            impl.touch_ram(*block);
            return source;
        }
        if (!impl.ram || !block->cold)
            throw std::runtime_error("missing spilled KV block");
        auto payload = impl.ram->read(block->cold);
        auto cpu_options = block->options;
        cpu_options.device(tensor::kCPU).pinned_memory(false);
        auto source = ops::from_blob(const_cast<uint8_t*>(payload->data()), {block->rows, block->width}, cpu_options);
        payloads.push_back(std::move(payload));
        return source;
    };
    for (const auto& slice : slices) {
        const auto* sequence = slice.sequence;
        if (mapped_host && !impl.config.ssd_enabled) {
            // Mapped RAM can preserve selection order, so adjacent output
            // rows can share one upload descriptor even across input blocks.
            std::unordered_map<std::int64_t, tensor::Tensor> sources;
            const tensor::Tensor* source = nullptr;
            std::int64_t previous = -1;
            for (std::size_t i = 0; i < slice.rows.size(); ++i) {
                const auto row = slice.rows[i];
                if (row < 0 || row >= sequence->position_)
                    throw std::out_of_range("CUDA KV selected row exceeds its sequence");
                const auto block = row / sequence->block_rows_;
                if (block != previous) {
                    auto [entry, inserted] = sources.try_emplace(block);
                    if (inserted)
                        entry->second = source_for(sequence->blocks_.at(block));
                    source = &entry->second;
                    previous = block;
                }
                gather_rows.push_back(
                    {*source, row % sequence->block_rows_, slice.destination + static_cast<std::int64_t>(i)});
            }
            continue;
        }
        std::map<std::int64_t, std::vector<std::pair<std::int64_t, std::int64_t>>> groups;
        for (std::size_t i = 0; i < slice.rows.size(); ++i) {
            const auto row = slice.rows[i];
            if (row < 0 || row >= sequence->position_)
                throw std::out_of_range("CUDA KV selected row exceeds its sequence");
            groups[row / sequence->block_rows_].emplace_back(row % sequence->block_rows_,
                                                             slice.destination + static_cast<std::int64_t>(i));
        }
        for (const auto& [index, selected] : groups) {
            const auto source = source_for(sequence->blocks_.at(index));
            for (const auto& [row, output] : selected)
                gather_rows.push_back({source, row, output});
        }
    }
    if (!gather_rows.empty())
        impl.h2d_bytes += ops::gather_kv(gather_rows, work, mapped_host);
}

} // namespace tyloi::state
