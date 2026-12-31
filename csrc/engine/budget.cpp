#include "engine/budget.h"

#include "engine/config.h"
#include "engine/generation/prefill/budget.h"
#include "engine/generation/sequence.h"
#include "engine/memory/host.h"
#include "engine/memory/policy.h"
#include "engine/state/session/sessions.h"
#include "engine/generation/output.h"
#include "engine/engine.h"
#include "engine/weights/memory.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/error.h"

#include <algorithm>
#include <iostream>
#include <limits>
#include <memory>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::engine {
static void require_device(tensor::Device device) {
    if (device.is_cuda()) {
        if (device.index < 0)
            throw std::invalid_argument("budget requires a CUDA device");
    } else if (!device.is_metal() || device.index != 0) {
        throw std::invalid_argument("budget requires a supported device");
    }
}

static std::size_t accelerator_growth_with_headroom(std::size_t bytes) {
    // Small state changes can reuse live allocator pages. Scale the allowance
    // with the requested growth so a short packet cannot reserve a full tile.
    return prefill_budget_add(bytes, std::min(bytes, std::size_t(64) << 20));
}

Budget::Budget(::tyloi::Executor& executor, ::tyloi::weights::Memory& weight_memory, state::Sessions& cache,
               tensor::Device primary)
    : executor_(executor), weight_memory_(weight_memory), cache_(cache), primary_(primary),
      initial_expert_budget_(executor.residency().budget()) {
    require_device(primary);
    const auto resources = memory(primary_);
    allocation_ceiling_ = resources.limit;
    shared_memory_ = resources.pool.has_value();
}

Budget::~Budget() { unbind(); }

void Budget::bind_dense_graph_retirement(std::function<bool()> retire) { retire_dense_graphs_ = std::move(retire); }
void Budget::bind_indexer_spill(std::function<std::size_t(tensor::Device, std::size_t)> spill) {
    spill_indexer_ = std::move(spill);
}
void Budget::bind_idle_graph_release(std::function<bool(tensor::Device)> release) {
    release_idle_graph_ = std::move(release);
}

bool Budget::release_idle_graph(tensor::Device device, std::size_t bytes) {
    while (memory(device).allocatable < bytes && release_idle_graph_ && release_idle_graph_(device))
        executor_.reclaim(device);
    return memory(device).allocatable >= bytes;
}

bool Budget::retire_borrowed_dense_graphs() {
    if (!executor_.residency().has_borrowed_dense() || !retire_dense_graphs_ || !retire_dense_graphs_())
        return false;
    const auto borrowed = executor_.residency().borrowed_dense_bytes(primary_);
    if (spill_indexer_ && borrowed && !shared_memory_ && memory(primary_).allocatable < borrowed) {
        executor_.reclaim(primary_);
        if (memory(primary_).allocatable < borrowed && trim_prefix(borrowed, primary_))
            executor_.reclaim(primary_);
        const auto available = memory(primary_).allocatable;
        if (available < borrowed && spill_indexer_(primary_, borrowed - available))
            executor_.reclaim(primary_);
    }
    return true;
}

void Budget::restore_dense(tensor::Device device, std::size_t reserve, std::uint64_t borrowed_after) {
    const auto borrowed = executor_.residency().borrowed_dense_bytes(device, borrowed_after);
    if (borrowed_after && !borrowed)
        return;
    if (borrowed) {
        const auto demand = prefill_budget_add(borrowed, reserve);
        if (memory(device).allocatable < demand) {
            executor_.reclaim(device);
            if (memory(device).allocatable < demand && trim_prefix(demand, device))
                executor_.reclaim(device);
        }
    }
    executor_.residency().restore_dense(device, reserve, borrowed_after);
}

void Budget::restore_dense(tensor::Device device, std::span<const std::pair<tensor::Device, std::size_t>> growth) {
    std::size_t pending = 0;
    for (const auto& [target, bytes] : growth)
        if (target == device)
            pending = prefill_budget_add(pending, bytes);
    restore_dense(device, accelerator_growth_with_headroom(pending));
}

void Budget::unbind() noexcept {
    if (!ram_shares_.empty()) {
        ram_shares_.clear();
        try {
            executor_.residency().share_host(0);
        } catch (...) {
        }
    }
}

::tyloi::Executor::Memory Budget::memory(tensor::Device device) const { return executor_.memory({&device, 1}).front(); }

void Budget::reclaim(std::size_t bytes) {
    const auto available = memory(primary_).allocatable;
    if (available >= bytes)
        return;
    executor_.reclaim(primary_);
    if (memory(primary_).allocatable >= bytes)
        return;
    if (release_idle_graph(primary_, bytes))
        return;
    const auto released = trim_prefix(bytes, primary_);
    if (memory(primary_).allocatable < bytes) {
        executor_.residency().release_workspace(bytes, "workspace");
        executor_.reclaim(primary_);
    }
    if (released)
        std::cerr << "runtime_workspace_reclaim requested_bytes=" << bytes
                  << " available_bytes=" << memory(primary_).allocatable << " prefix_released_bytes=" << released
                  << '\n';
}

void Budget::reclaim_kv(tensor::Device device, std::size_t bytes) {
    require_device(device);
    if (memory(device).allocatable >= bytes)
        return;
    executor_.reclaim(device);
    if (memory(device).allocatable >= bytes)
        return;
    if (release_idle_graph(device, bytes))
        return;
    if (device == primary_) {
        trim_prefix(bytes, primary_);
        if (memory(device).allocatable >= bytes)
            return;
        executor_.residency().release_workspace(bytes, "kv_growth");
        executor_.reclaim(device);
        if (device.is_cuda() && memory(device).allocatable < bytes) {
            executor_.residency().workspace(bytes);
            executor_.reclaim(device);
        }
    }
}

void Budget::reserve_kv(tensor::Device device, std::size_t bytes, bool prefill) {
    require_device(device);
    // No residency changes are needed when the current allocation fits.
    // Reclaim and borrowing paths still recheck after changing ownership.
    if (!prefill && memory(device).allocatable >= bytes)
        return;
    // The driver's residency budget can move between reclaim and admission.
    // Both attempts occur before the caller allocates.
    std::size_t available = 0;
    for (int attempt = 0; attempt < 2; ++attempt) {
        reclaim_kv(device, bytes);
        if (prefill)
            borrow_dense_workspace(device, bytes);
        available = memory(device).allocatable;
        if (available >= bytes)
            return;
    }
    std::cerr << "runtime_context_growth requested_bytes=" << bytes << " available_bytes=" << available
              << " prefill=" << prefill
              << " dense_borrowed_bytes=" << executor_.residency().borrowed_dense_bytes(device) << '\n';
    throw engine::InferenceInputError(
        engine::InferenceInputErrorCode::ContextLength,
        device.is_cuda() ? "insufficient VRAM for context growth; reduce concurrent requests or prompt length"
                         : "insufficient RAM for context growth; reduce concurrent requests or prompt length");
}

void Budget::reserve_ram(std::size_t bytes) {
    cache_.reserve_ram(bytes);
    executor_.residency().reserve(bytes);
    if (bytes && shared_memory_)
        reserve_kv(primary_, bytes);
}

namespace {
std::size_t host_target(std::size_t free, std::size_t shortage) {
    return free + std::min(shortage, std::numeric_limits<std::size_t>::max() - free);
}
} // namespace

void Budget::reclaim_ram_to(std::size_t target) {
    cache_.reserve_ram(target);
    const auto free = memory::sample_host_memory().headroom();
    if (target > free)
        executor_.residency().reclaim_host_duplicates(target - free);
}

std::size_t Budget::reclaim_ram_capacity_to(std::size_t target) {
    return executor_.residency().reserve_host_capacity(target);
}

void Budget::share_ram(const void* worker, std::size_t bytes) {
    if (!bytes && !ram_shares_.contains(worker))
        return;
    const auto [entry, inserted] = bytes ? ram_shares_.try_emplace(worker, 0) : std::pair{ram_shares_.end(), false};
    auto total = bytes;
    std::size_t previous_total = 0;
    for (const auto& [owner, reserved] : ram_shares_) {
        previous_total = host_target(previous_total, reserved);
        if (owner != worker)
            total = host_target(total, reserved);
    }
    try {
        if (total)
            cache_.reserve_ram(total);
        executor_.residency().share_host(total);
    } catch (...) {
        if (inserted)
            ram_shares_.erase(entry);
        try {
            executor_.residency().share_host(previous_total);
        } catch (...) {
        }
        throw;
    }
    if (bytes)
        entry->second = bytes;
    else
        ram_shares_.erase(worker);
}

void Budget::reserve(std::span<const std::pair<tensor::Device, std::size_t>> growth, bool prefill) {
    reserve_growth(growth, prefill, false);
}

void Budget::reserve_growth(std::span<const std::pair<tensor::Device, std::size_t>> growth, bool prefill,
                            bool measured) {
    auto scope = primary_.is_metal() ? executor_.enter() : nullptr;
    const auto accelerator_bytes = [measured](std::size_t bytes) {
        return measured ? bytes : accelerator_growth_with_headroom(bytes);
    };
    if (shared_memory_) {
        std::size_t cpu = 0, accelerator = 0;
        for (const auto& [device, bytes] : growth) {
            if (!bytes)
                continue;
            if (device.is_cpu() && device.index == 0)
                cpu = prefill_budget_add(cpu, bytes);
            else {
                require_device(device);
                if (device != primary_)
                    throw std::invalid_argument("budget requires a supported device");
                accelerator = prefill_budget_add(accelerator, bytes);
            }
        }
        if (!cpu && !accelerator)
            return;
        const auto total = prefill_budget_add(cpu, accelerator_bytes(accelerator));
        if (cpu) {
            cache_.reserve_ram(cpu);
            executor_.residency().reserve(cpu);
        }
        reserve_kv(primary_, total);
        return;
    }
    std::vector<std::pair<tensor::Device, std::size_t>> totals;
    for (const auto& [device, bytes] : growth) {
        if (!bytes)
            continue;
        const auto entry = std::ranges::find(totals, device, &std::pair<tensor::Device, std::size_t>::first);
        if (entry == totals.end())
            totals.emplace_back(device, bytes);
        else
            entry->second = prefill_budget_add(entry->second, bytes);
    }
    for (const auto& [device, bytes] : totals) {
        if (device.is_cpu())
            reserve_ram(bytes);
        else
            reserve_kv(device, accelerator_bytes(bytes), prefill);
    }
}

std::size_t Budget::reclaim_host_pinning(std::size_t bytes) {
    return executor_.residency().reclaim_host_pinning(bytes);
}

void Budget::reserve_host_pinning(tensor::Device device, std::size_t bytes) {
    if (!bytes)
        return;
    require_device(device);
    if (!device.is_cuda())
        throw std::invalid_argument("pinned storage requires a CUDA device");
    executor_.residency().reserve_host_pinning(device, bytes);
}

void Budget::reserve_graph(std::span<const std::pair<tensor::Device, std::size_t>> growth, bool measured,
                           std::span<const std::pair<tensor::Device, std::size_t>> pinned_growth) try {
    reserve_growth(growth, false, measured);
    std::vector<std::pair<tensor::Device, std::size_t>> totals;
    for (const auto& [device, bytes] : pinned_growth) {
        if (!bytes)
            continue;
        require_device(device);
        if (!device.is_cuda())
            throw std::invalid_argument("pinned Graph growth requires a CUDA device");
        const auto entry = std::ranges::find(totals, device, &std::pair<tensor::Device, std::size_t>::first);
        if (entry == totals.end())
            totals.emplace_back(device, bytes);
        else
            entry->second = prefill_budget_add(entry->second, bytes);
    }
    for (const auto& [device, bytes] : totals)
        reserve_host_pinning(device, bytes);
} catch (const GraphMemoryBudgetExceeded&) {
    throw;
} catch (const ResourceExhausted& error) {
    throw GraphMemoryBudgetExceeded(error.what());
}

bool Budget::place_graph_snapshots(std::span<const std::pair<tensor::Device, std::size_t>> growth) {
    auto scope = primary_.is_metal() ? executor_.enter() : nullptr;
    std::size_t bytes = 0;
    bool fits = true;
    for (const auto& [device, size] : growth) {
        bytes = prefill_budget_add(bytes, size);
        if (!device.is_cpu() && memory(device).allocatable < accelerator_growth_with_headroom(size))
            fits = false;
    }
    // Warmup snapshots are temporary. Keep expert and graph storage intact
    // when the backup fits in idle host memory without reclaiming anything.
    const bool use_device = shared_memory_ || fits || memory::sample_host_memory().headroom() < bytes;
    if (use_device)
        reserve_graph(growth);
    return use_device;
}

std::size_t Budget::trim_prefix(std::size_t bytes, tensor::Device device) {
    std::size_t hot = 0;
    for (const auto& [name, value] : cache_.metrics())
        if (name == "prefix_cache_hot_bytes")
            hot = std::size_t(value);
    if (!hot)
        return 0;
    const auto available = memory(device).allocatable;
    const auto shortage = bytes > available ? bytes - available : 0;
    return cache_.trim_hot(hot > shortage ? hot - shortage : 0);
}

void Budget::workspace(tensor::Device device, std::size_t bytes) {
    const memory::TimingScope timing(memory::TimingOperation::workspace);
    require_device(device);
    if (memory(device).allocatable >= bytes)
        return;
    {
        const memory::TimingScope reclaim(memory::TimingOperation::workspace_reclaim);
        executor_.reclaim(device);
    }
    if (memory(device).allocatable >= bytes)
        return;
    const auto released = trim_prefix(bytes, device);
    if (memory(device).allocatable < bytes) {
        {
            const memory::TimingScope weights(memory::TimingOperation::workspace_weights);
            executor_.residency().workspace(bytes);
        }
        {
            const memory::TimingScope reclaim(memory::TimingOperation::workspace_reclaim);
            executor_.reclaim(device);
        }
    }
    // Expert workspace can be returned after prefill. Destroy the recorded
    // decode program only if the loan still cannot cover the allocation.
    if (memory(device).allocatable < bytes)
        release_idle_graph(device, bytes);
    std::cerr << "runtime_workspace_budget requested_bytes=" << bytes
              << " available_bytes=" << memory(device).allocatable << " prefix_released_bytes=" << released << '\n';
}

void Budget::prefill_workspace(tensor::Device device, std::size_t bytes) {
    workspace(device, bytes);
    borrow_dense_workspace(device, bytes);
}

void Budget::borrow_dense_workspace(tensor::Device device, std::size_t bytes,
                                    const std::filesystem::path& paused_spill_directory) {
    if (!device.is_cuda() || !retire_dense_graphs_ || !executor_.residency().has_dense_projections() ||
        memory(device).allocatable >= bytes)
        return;
    if (!retire_dense_graphs_())
        return;
    executor_.reclaim(device);
    std::size_t reserved_ram = 0;
    for (const auto& [_, share] : ram_shares_)
        reserved_ram = prefill_budget_add(reserved_ram, share);
    executor_.residency().borrow_dense(
        device, bytes, reserved_ram, [this](std::size_t host) { reserve_ram(host); }, paused_spill_directory);
}

std::int64_t Budget::tiled_workspace(tensor::Device device, weights::Loan& loan, const Workspace& request,
                                     bool allow_dense_loan) {
    require_device(device);
    if (!request.bytes || !request.tile || !request.tile->compute || *request.tile->compute <= 0 ||
        request.tile->tokens <= 0 || !request.tile->row_bytes)
        throw std::invalid_argument("invalid prefill workspace geometry");
    const auto& tile = *request.tile;
    const auto bytes_for = [&](std::int64_t rows) {
        constexpr auto maximum = std::numeric_limits<std::size_t>::max();
        return std::size_t(rows) > maximum / tile.row_bytes ? maximum : std::size_t(rows) * tile.row_bytes;
    };
    auto resources = memory(device);
    auto experts = executor_.residency().prefill_budget(true);
    auto reusable = prefill_budget_add(resources.workspace, experts.lendable_bytes);
    auto fixed = prefill_budget_add(request.bytes, experts.transfer_bytes);
    const auto wanted = std::min({tile.tokens, *tile.compute, max_prefill_compute_chunk});
    const auto required = prefill_budget_add(fixed, bytes_for(wanted));
    if (required > prefill_budget_add(resources.allocatable, reusable)) {
        if (allow_dense_loan)
            prefill_workspace(device, required - reusable);
        else
            workspace(device, required - reusable);
        resources = memory(device);
        experts = executor_.residency().prefill_budget(true);
        reusable = prefill_budget_add(resources.workspace, experts.lendable_bytes);
        fixed = prefill_budget_add(request.bytes, experts.transfer_bytes);
    }
    const auto before = prefill_budget_add(resources.allocatable, reusable);
    const auto requested = select_prefill_chunk(tile.tokens, wanted, before, fixed, tile.row_bytes);
    if (!requested)
        throw std::runtime_error("insufficient prefill workspace before expert loan");
    loan.begin(prefill_budget_add(fixed, bytes_for(requested)));
    resources = memory(device);
    const auto after = prefill_budget_add(resources.allocatable, resources.workspace);
    const auto admitted = select_prefill_chunk(
        tile.tokens, requested, after, prefill_budget_add(request.bytes, loan.transfer_bytes()), tile.row_bytes);
    if (!admitted)
        throw std::runtime_error("insufficient prefill workspace after expert loan");
    if (admitted != requested)
        std::cerr << "runtime_prefill_chunk_budget requested=" << requested << " compute=" << admitted
                  << " available_bytes=" << after << '\n';
    return admitted;
}

static constexpr auto batch_prefill_margin = std::size_t(64) << 20;

std::size_t Budget::batch_prefill_floor(std::size_t state_growth, bool allow_borrow) const {
    const auto prefill = executor_.residency().prefill_budget(false);
    // Warmup runs before the routed images have landed. Leave the real
    // state/transfer floor ordinary, and let the first prompt borrow scratch
    // from the preloaded images as subsequent prompts do.
    const auto projection = allow_borrow && prefill.routed_loan_enabled ? 0 : prefill.reserve_bytes;
    return prefill_budget_add(prefill_budget_add(projection, prefill.transfer_bytes),
                              prefill_budget_add(batch_prefill_margin, state_growth));
}

PrefillChunk Budget::batch(tensor::Device device, std::size_t row_bytes, PrefillChunk chunk,
                           const std::function<PrefillWorkspaceBytes(std::int64_t)>& demand, bool allow_borrow,
                           BatchWorkspace* admitted_workspace) {
    require_device(device);
    if (chunk.count <= 0 || !row_bytes)
        throw std::invalid_argument("invalid batch prefill workspace geometry");
    const auto wanted = admitted_workspace ? chunk.count : std::min(chunk.count, max_prefill_compute_chunk);
    auto resources = memory(device);
    const auto prefill = executor_.residency().prefill_budget(false);
    const auto fixed = prefill_budget_add(batch_prefill_margin, prefill.transfer_bytes);
    std::size_t lendable = 0;
    const auto workspace_bytes = [&](std::int64_t count) {
        const auto rows = std::size_t(count);
        const auto limit = std::numeric_limits<std::size_t>::max();
        const auto activations = row_bytes > limit / rows ? limit : row_bytes * rows;
        const auto growth = demand(count);
        // Transfer and state allocations stay outside the loan. Projection
        // workspace can consume borrowed backing just like activations.
        const auto scratch =
            prefill_budget_add(prefill.reserve_bytes, prefill_budget_add(activations, growth.loanable));
        // A contiguous allocation needs ordinary space even if a collection
        // of borrowed blocks has the same aggregate capacity.
        return PrefillWorkspaceBytes{
            prefill_budget_add(prefill_budget_add(fixed, growth.ordinary), growth.contiguous_scratch),
            scratch - std::min(scratch, growth.contiguous_scratch)};
    };
    const auto required = [](const PrefillWorkspaceBytes& bytes, std::size_t loan) {
        return prefill_budget_add(bytes.ordinary, bytes.loanable - std::min(bytes.loanable, loan));
    };
    const auto target = workspace_bytes(wanted);
    const auto available_loan = [&] { return prefill_budget_add(resources.workspace, lendable); };
    if (allow_borrow && required(target, resources.workspace) > resources.allocatable)
        lendable = executor_.residency().prefill_budget(true).lendable_bytes;
    if (const auto bytes = required(target, available_loan()); bytes > resources.allocatable) {
        prefill_workspace(device, bytes);
        resources = memory(device);
        if (allow_borrow)
            lendable = executor_.residency().prefill_budget(true).lendable_bytes;
    }
    const auto fits = [&](std::int64_t count) {
        return required(count == wanted ? target : workspace_bytes(count), available_loan()) <= resources.allocatable;
    };
    const auto selected = admitted_workspace ? (fits(wanted) ? wanted : 0) : engine::select_prefill_chunk(wanted, fits);
    if (!selected || (admitted_workspace && selected != chunk.count))
        throw InferenceInputError(
            InferenceInputErrorCode::ContextLength,
            device.is_cuda() ? "insufficient CUDA workspace for batched prefill; reduce concurrent requests"
                             : "insufficient device workspace for batched prefill; reduce concurrent requests");
    chunk.last &= selected == chunk.count;
    chunk.count = selected;
    if (admitted_workspace) {
        const auto bytes = selected == wanted ? target : workspace_bytes(selected);
        admitted_workspace->bytes = required(bytes, resources.workspace);
        admitted_workspace->ordinary_bytes = bytes.ordinary;
        admitted_workspace->borrow = allow_borrow && admitted_workspace->bytes > resources.allocatable;
    }
    return chunk;
}

void Budget::open_batch_workspace(tensor::Device device, const BatchWorkspace& plan, weights::Loan& loan) {
    if (!plan.borrow)
        return;
    loan.begin(plan.bytes);
    const auto resources = memory(device);
    const auto ordinary = std::max(plan.ordinary_bytes, plan.bytes - std::min(plan.bytes, resources.workspace));
    if (resources.allocatable >= ordinary)
        return;
    if (resources.workspace) {
        // A partial loan still covers activations. Reclaim only the ordinary
        // shortfall while the borrowed backing remains protected.
        workspace(device, ordinary);
        if (memory(device).allocatable >= ordinary)
            return;
    }
    loan.finish();
    prefill_workspace(device, plan.bytes);
    if (memory(device).allocatable >= plan.bytes)
        return;
    // A previous prefill may have parked its workspace in the KV allocator.
    // Free those regions before retrying against the now-current expert pool.
    executor_.residency().release_workspace(plan.bytes, "batch_prefill");
    executor_.reclaim(device);
    if (memory(device).allocatable >= plan.bytes)
        return;
    loan.begin(plan.bytes);
    const auto retry = memory(device);
    if (retry.allocatable >= plan.ordinary_bytes &&
        prefill_budget_add(retry.allocatable, retry.workspace) >= plan.bytes)
        return;
    loan.finish();
    throw InferenceInputError(InferenceInputErrorCode::ContextLength,
                              "insufficient device workspace for batched prefill; reduce concurrent requests");
}

void Budget::request(tensor::Device device, bool retire_decode) {
    require_device(device);
    executor_.residency().request(retire_decode);
    executor_.reclaim(device);
}

bool Budget::retained_prefill(std::size_t tokens, bool resumed) const {
    return resumed && tokens <= 128 && executor_.residency().routing().storage_misses;
}

std::int64_t Budget::prefill(std::size_t tokens, std::int64_t limit, std::size_t row_bytes, bool resumed,
                             bool automatic, bool allow_borrow) {
    const auto routing = executor_.residency().routing();
    if (retained_prefill(tokens, resumed)) {
        std::cerr << "runtime_streamed_prefill retained_decode=1 tokens=" << tokens
                  << " chunk=" << std::min<std::int64_t>(4, limit) << '\n';
    } else if (primary_.is_cuda() && routing.storage_misses) {
        const auto reserve = executor_.residency().storage_workspace_reserve();
        if (tokens > 8)
            executor_.residency().lend_decode_storage(reserve);
        workspace(primary_, reserve);
    }
    return chunk(primary_, tokens, limit, row_bytes, resumed, automatic, allow_borrow);
}

std::int64_t Budget::chunk(tensor::Device device, std::size_t tokens, std::int64_t limit, std::size_t row_bytes,
                           bool resumed, bool automatic, bool allow_borrow) {
    require_device(device);
    if (retained_prefill(tokens, resumed))
        return std::min<int64_t>(4, limit);
    if (tokens <= 128)
        return std::min<int64_t>(std::max<std::size_t>(1, tokens), limit);

    auto budget = executor_.residency().prefill_budget(allow_borrow);
    auto resources = memory(device);
    auto available = engine::prefill_budget_add(engine::prefill_budget_add(resources.allocatable, resources.workspace),
                                                budget.lendable_bytes);
    const auto sequence_bytes =
        allow_borrow ? std::size_t(tokens <= 16384 ? tokens : std::min<std::size_t>(tokens, limit)) * row_bytes * 3 / 8
                     : 0;
    const auto fixed = engine::prefill_budget_add(budget.reserve_bytes + sequence_bytes, budget.transfer_bytes);
    const auto wanted = std::min<int64_t>({int64_t(tokens), limit, engine::max_prefill_compute_chunk});
    const auto required = engine::prefill_budget_add(fixed, std::size_t(wanted) * row_bytes);
    if (required > available) {
        prefill_workspace(device, required > budget.lendable_bytes ? required - budget.lendable_bytes : 0);
        budget = executor_.residency().prefill_budget(allow_borrow);
        resources = memory(device);
        available = engine::prefill_budget_add(resources.allocatable + resources.workspace, budget.lendable_bytes);
    }
    const auto chunk_size = engine::select_prefill_chunk(tokens, limit, available, fixed, row_bytes);
    if (!chunk_size)
        throw engine::InferenceInputError(
            engine::InferenceInputErrorCode::ContextLength,
            device.is_cuda() ? "insufficient CUDA workspace for prefill computation and expert transfer buffers"
                             : "insufficient device workspace for prefill computation and expert transfer buffers");
    std::cerr << "runtime_prefill_plan mode=" << (automatic ? "auto" : "limited") << " tokens=" << tokens
              << " limit=" << limit << " compute_chunk=" << chunk_size << " available_bytes=" << available
              << " lendable_bytes=" << budget.lendable_bytes << " transfer_bytes=" << budget.transfer_bytes << '\n';
    return chunk_size;
}

bool Budget::snapshot(tensor::Device device, std::size_t bytes, std::size_t peak) {
    require_device(device);
    std::size_t hot = 0, limit = 0;
    for (const auto& metric : cache_.metrics()) {
        if (metric.first == "prefix_cache_hot_bytes")
            hot = std::size_t(metric.second);
        if (metric.first == "prefix_cache_max_bytes")
            limit = std::size_t(metric.second);
    }
    const auto target = limit > bytes ? limit - bytes : 0;
    if (hot > target)
        cache_.trim_hot(target);
    const auto needed = peak + (std::size_t(64) << 20);
    workspace(device, needed);
    const auto available = memory(device).allocatable;
    if (available < needed) {
        std::cerr << "runtime_session_cache action=skip reason=workspace_pressure"
                  << " requested_bytes=" << needed << " available_bytes=" << available << '\n';
        return false;
    }
    return true;
}

Budget::Change Budget::change(const engine::SessionCommand& command) { return Change(*this, command); }

Budget::Change::Change(Budget& budget, const engine::SessionCommand& command) : budget_(budget), bytes(command.bytes) {
    const auto resources = budget.memory(budget.primary_);
    dense =
        resources.pool ? budget.weight_memory_.resident_bytes() : budget.weight_memory_.resident_bytes(budget.primary_);
    minimum = budget.executor_.residency().minimum();
    requested_weights = command.weight_bytes.value_or(budget.weight_budget_);
    if (requested_weights && requested_weights < dense + minimum)
        throw std::invalid_argument("weight budget is below dense weights and minimum expert working set");
    limit = command.bytes ? budget.allocation_ceiling_
                                ? std::min<std::size_t>(command.bytes, budget.allocation_ceiling_)
                                : command.bytes
                          : budget.allocation_ceiling_;
    if (limit) {
        limit = std::min(limit, std::min(resources.total, resources.available + resources.resident));
    }
    if (limit && limit < dense + minimum)
        throw std::invalid_argument("resident memory budget is below non-offloadable weights");
    previous_limit = resources.limit;
    previous_experts = budget.executor_.residency().budget();
    before = resources.resident;
}

engine::SessionResult Budget::Change::apply() {
    auto& residency = budget_.executor_.residency();
    auto& cache_ = budget_.cache_;
    auto& executor = budget_.executor_;
    const auto device = budget_.primary_;
    residency.retire_decode();
    executor.reclaim(device);
    auto target = requested_weights ? requested_weights - dense : budget_.initial_expert_budget_;
    std::size_t hot = 0, expert_bytes = 0;
    for (const auto& [name, value] : cache_.metrics())
        if (name == "prefix_cache_hot_bytes")
            hot = std::size_t(value);
    for (const auto& [name, value] : residency.metrics())
        if (name == "resident_expert_cache_bytes")
            expert_bytes = std::size_t(value);
    auto used = budget_.memory(device).resident;
    if (limit && used > limit) {
        cache_.trim_hot(hot > used - limit ? hot - (used - limit) : 0);
        executor.reclaim(device);
        used = budget_.memory(device).resident;
    }
    const auto fixed = used > expert_bytes ? used - expert_bytes : 0;
    if (limit) {
        if (fixed > limit || minimum > limit - fixed)
            throw std::invalid_argument("resident memory budget is below live KV and workspace requirements");
        target = std::min(target, limit - fixed);
    }
    try {
        if (!limit || limit > previous_limit)
            executor.set_memory_limit(device, limit);
        residency.resize(std::max(target, minimum));
        executor.set_memory_limit(device, limit);
    } catch (...) {
        executor.set_memory_limit(device, 0);
        residency.resize(previous_experts);
        executor.set_memory_limit(device, previous_limit);
        throw;
    }
    budget_.resident_budget_ = bytes;
    budget_.weight_budget_ = requested_weights;
    const auto after = budget_.memory(device).resident;
    return {before > after ? before - after : 0, {}};
}

} // namespace tyloi::engine
