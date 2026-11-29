#include "engine/weights/cache/resources.h"
#include "engine/weights/cache/ggml.h"
#include "engine/memory/host.h"
#include "engine/generation/prefill/budget.h"

#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/weights/moe/residency/expert_cache.h"
#include "engine/weights/moe/residency/prefill_routes.h"
#include "engine/weights/moe/residency/startup_profile.h"
#if TYLOINFER_ENABLE_MFQ_COMPAT
#include "engine/weights/moe/residency/expert_cache_internal.h"
#endif
#include "engine/weights/source/source.h"
#include "engine/weights/prefetch.h"
#include "engine/weights/tq/cache.h"
#include "env.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <iostream>
#include <stdexcept>

namespace tyloi::weights {

namespace {
std::size_t routed_bytes(const std::vector<std::shared_ptr<RoutedWeightPool>>& pools,
        std::size_t (RoutedWeightPool::*measure)() const) {
    std::size_t total = 0;
    for (const auto& pool : pools)
        total = engine::prefill_budget_add(total, (pool.get()->*measure)());
    return total;
}

} // namespace

struct Cache::Routes::Impl {
    std::shared_ptr<MoeExpertCache> cache;
    std::vector<std::shared_ptr<RoutedWeightPool>> pools;
    struct Prompt {
        std::shared_ptr<RoutedWeightPool> pool;
        std::shared_ptr<PrefillRouteJournal> journal;
    };
    std::vector<Prompt> prompts;
    int rows = 0;

    bool speculating() const { return cache || !pools.empty(); }
    void discard() noexcept {
        discard_moe_speculative_routes(cache);
        for (const auto& pool : pools) pool->discard_routes();
        for (const auto& prompt : prompts) prompt.pool->detach_prefill(*prompt.journal);
        cache.reset();
        pools.clear();
        rows = 0;
        prompts.clear();
    }
};

Cache::Routes::Routes() noexcept = default;
Cache::Routes::Routes(Routes&&) noexcept = default;
Cache::Routes::~Routes() {
    if (impl_) impl_->discard();
}

void Cache::Routes::begin(Cache& owner, int rows) {
    owner.join_route_admission();
    if (!impl_) impl_ = std::make_unique<Impl>();
    if (impl_->speculating() || !impl_->prompts.empty())
        throw std::logic_error("speculative routes already pending");
    auto cache = owner.data_->moe;
    auto pools = owner.data_->routed_pools;
    std::size_t started = 0;
    try {
        begin_moe_speculative_routes(cache, rows);
        for (const auto& pool : pools) {
            pool->begin_routes(rows);
            ++started;
        }
    } catch (...) {
        while (started) pools[--started]->discard_routes();
        discard_moe_speculative_routes(cache);
        throw;
    }
    impl_->cache = std::move(cache);
    impl_->pools = std::move(pools);
    impl_->rows = rows;
}

void Cache::Routes::begin_prefill(Cache& owner, int rows) {
    if (rows < 0) throw std::invalid_argument("invalid prefill row count");
    begin_prefill(owner, rows ? std::span<const int>{&rows, 1} : std::span<const int>{});
}

bool Cache::Routes::begin_prefill(Cache& owner, std::span<const int> request_rows) {
    owner.join_route_admission();
    if (impl_) throw std::logic_error("route journal already started");
    auto pending = std::make_unique<Impl>();
    try {
        for (const auto& pool : owner.data_->routed_pools) {
            if (!pool->cache_demand()) continue;
            pending->prompts.push_back({pool, std::make_shared<PrefillRouteJournal>(request_rows)});
            pool->attach_prefill(*pending->prompts.back().journal);
        }
    } catch (...) {
        pending->discard();
        throw;
    }
    if (pending->prompts.empty()) return false;
    impl_ = std::move(pending);
    return true;
}

void Cache::Routes::detach_prefill() noexcept {
    if (impl_) for (const auto& prompt : impl_->prompts)
        prompt.pool->detach_prefill(*prompt.journal);
}

void Cache::Routes::inherit_prefill_displacements(Routes& preceding) noexcept {
    if (!impl_ || !preceding.impl_) return;
    for (const auto& prompt : impl_->prompts)
        for (const auto& planned : preceding.impl_->prompts)
            if (prompt.pool == planned.pool)
                prompt.journal->inherit_displacements(*planned.journal);
}

void Cache::Routes::finish_loan(Loan& loan) const {
    if (impl_) for (const auto& prompt : impl_->prompts)
        loan.set_route_hint(prompt.pool, prompt.journal);
    loan.finish();
}

void Cache::Routes::finish_prefill(bool complete) {
    if (!impl_ || impl_->prompts.empty()) return;
    const std::uint8_t keep = complete;
    finish_prefill(std::span<const std::uint8_t>{&keep, 1});
}

void Cache::Routes::finish_prefill(std::span<const std::uint8_t> accepted) {
    if (!impl_ || impl_->prompts.empty()) return;
    detach_prefill();
    auto pending = std::move(impl_);
    for (const auto& prompt : pending->prompts)
        prompt.pool->finish_prefill(*prompt.journal, accepted);
}

void Cache::Routes::resolve(int rows, bool cancelled) {
    if (!impl_ || !impl_->speculating()) return;
    if (cancelled) {
        impl_->discard();
        return;
    }
    try {
        if (rows < 0 || rows > impl_->rows)
            throw std::invalid_argument("committed route prefix is out of range");
        std::vector<std::uint8_t> keep(std::size_t(impl_->rows), std::uint8_t(0));
        std::fill(keep.begin(), keep.begin() + rows, std::uint8_t(1));
        commit(keep, true);
    } catch (...) {
        impl_->discard();
        throw;
    }
}

void Cache::Routes::resolve(std::span<const std::uint8_t> keep) {
    commit(keep, false);
}

void Cache::Routes::commit(std::span<const std::uint8_t> keep, bool single_sequence) {
    if (!impl_ || !impl_->speculating()) return;
    try {
        if (keep.size() != std::size_t(impl_->rows))
            throw std::invalid_argument("speculative route mask row count is out of range");
        commit_moe_speculative_routes(impl_->cache, keep, single_sequence);
        for (const auto& pool : impl_->pools) pool->commit_routes(keep, single_sequence);
    } catch (...) {
        impl_->discard();
        throw;
    }
    impl_->cache.reset();
    impl_->pools.clear();
    impl_->rows = 0;
}

struct Cache::Warmup::Impl {
    std::shared_ptr<MoeExpertCache> cache;
    std::vector<std::pair<std::shared_ptr<RoutedWeightPool>, bool>> learning;
    bool suspended = false;
    bool previous_residency = false;
    bool previous_learning = false;
};

Cache::Warmup::Warmup(Cache& owner, bool suspend_residency) : impl_(std::make_unique<Impl>()) {
    impl_->cache = owner.data_->moe;
    const auto& pools = owner.data_->routed_pools;
    impl_->learning.reserve(pools.size());
    impl_->suspended = suspend_residency;
    if (suspend_residency) impl_->previous_residency = suspend_moe_residency(impl_->cache, true);
    impl_->previous_learning = set_moe_reuse_learning(impl_->cache, false);
    try {
        for (const auto& pool : pools)
            impl_->learning.emplace_back(pool, pool->set_learning(false));
    } catch (...) {
        for (const auto& [pool, previous] : impl_->learning) pool->set_learning(previous);
        set_moe_reuse_learning(impl_->cache, impl_->previous_learning);
        if (impl_->suspended) suspend_moe_residency(impl_->cache, impl_->previous_residency);
        throw;
    }
}

Cache::Warmup::~Warmup() {
    for (const auto& [pool, previous] : impl_->learning) pool->set_learning(previous);
    set_moe_reuse_learning(impl_->cache, impl_->previous_learning);
    if (impl_->suspended) suspend_moe_residency(impl_->cache, impl_->previous_residency);
}

void Cache::Warmup::drain() {
    finish_moe_expert_exchanges(impl_->cache);
}

void Cache::Warmup::release(Device device, bool decode) {
    if (!device.is_cuda() || device.index < 0)
        throw std::invalid_argument("warmup requires a CUDA device");
    if (decode) release_moe_decode_buffers(impl_->cache);
    else release_moe_prefill_buffers(impl_->cache);
    cuda::default_context(device.index)->reclaim_idle_memory();
}

void Cache::begin_load(bool adaptive_routes) {
    reset();
    data_->adaptive_routes = adaptive_routes;
    auto& executor = cuda::Executor::current();
    data_->exec = executor.tq();
    data_->host_bytes = cuda::env_size("TYLOINFER_MOE_HOST_CACHE_BYTES", 0);
    data_->host_limit = cuda::env_size("TYLOINFER_MOE_HOST_PHYSICAL_BYTES", 0);
    data_->profile_route_admission = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
}

void Cache::configure(std::size_t bytes, const CachePolicy& policy, bool preload,
        const std::string& profile_path) {
    data_->device_bytes = bytes;
    data_->adaptive_routes = policy.adapt;
    const auto& options = cuda::Executor::current().options();
    data_->moe = make_moe_expert_cache(static_cast<std::int64_t>(bytes), MoeCacheOptions{
        .policy = policy,
        .host_bytes = data_->host_bytes,
        .host_limit = data_->host_limit,
        .preload = preload,
        .heterogeneous = options.projection.moe.heterogeneous});
    if (!profile_path.empty() && data_->moe)
        set_moe_expert_cache_profile(*data_->moe, tyloi::load_moe_cache_profile(profile_path));
}

bool Cache::needs_finalize() const {
    const auto& moe = data_->moe;
    return moe_expert_cache_has_sources(moe) && !moe_expert_cache_finalized(moe);
}

void Cache::finalize(std::size_t reserve, std::size_t kv_charge) {
    if (needs_finalize())
        finalize_moe_expert_cache(data_->moe, reserve, kv_charge);
    const auto demand = routed_bytes(data_->routed_pools, &RoutedWeightPool::cache_demand);
    if (data_->device_bytes && !data_->routed_pools.empty()) {
        const auto ceiling = moe_expert_cache_has_sources(data_->moe)
            ? std::min(*data_->device_bytes, moe_expert_cache_budget_bytes(data_->moe)) : *data_->device_bytes;
        resize_budget(ceiling);
    } else if (demand) {
        const auto context = cuda::default_context(mfq_current_cuda_device());
        const auto available = context->available_memory();
        const auto workspace = engine::prefill_budget_add(reserve, cuda::options::workspace_reserve_bytes());
        resize_budget(std::min(demand, available - std::min(available, workspace)));
    }
}

std::vector<std::pair<std::string, double>> Cache::metrics() const {
    auto result = moe_expert_cache_has_sources(data_->moe) ? moe_expert_memory_metrics(data_->moe)
        : std::vector<std::pair<std::string, double>>{};
    const auto merge = [&](auto counters) {
        for (auto& [name, value] : counters) {
            const auto match = std::find_if(result.begin(), result.end(), [&](const auto& entry) { return entry.first == name; });
            if (match == result.end()) result.emplace_back(std::move(name), value);
            else if (name.ends_with("_enabled")) match->second = std::max(match->second, value);
            else match->second += value;
        }
    };
    for (const auto& pool : data_->routed_pools) merge(pool->metrics());
    if (data_->profile_route_admission) {
        result.emplace_back("expert_route_admission_ms",
            double(data_->route_admission_ns.load(std::memory_order_relaxed)) / 1e6);
        result.emplace_back("expert_route_admission_wait_ms",
            double(data_->route_admission_wait_ns.load(std::memory_order_relaxed)) / 1e6);
    }
    append_workspace_metrics(result);
    return result;
}

void Cache::report(std::ostream& output) const {
    if (data_->moe) print_moe_expert_cache_stats(data_->moe, output);
}

Cache::Activity Cache::activity() const {
    auto bytes = moe_expert_streamed_bytes(data_->moe);
    for (const auto& pool : data_->routed_pools) bytes += pool->streamed_bytes();
    return {bytes, moe_expert_graph_captures(data_->moe)};
}

std::size_t Cache::budget() const {
    return engine::prefill_budget_add(routed_bytes(data_->routed_pools, &RoutedWeightPool::budget),
        moe_expert_cache_has_sources(data_->moe) ? moe_expert_cache_budget_bytes(data_->moe) : 0);
}

std::size_t Cache::minimum() const {
    return moe_expert_cache_minimum_bytes(data_->moe);
}

bool Cache::empty() const {
    return !data_->moe && data_->routed_pools.empty();
}

Cache::Routing Cache::routing() const {
    return {
        .shared_slots = moe_expert_cache_has_sources(data_->moe),
        .needs_expert_staging = std::ranges::any_of(data_->routed_pools, &RoutedWeightPool::has_streamed_sources),
        .storage_misses = moe_expert_cache_ssd_experts(data_->moe),
    };
}

bool Cache::legacy_experts_resident() const {
#if TYLOINFER_ENABLE_MFQ_COMPAT
    const auto& cache = data_->moe;
    return cache && cache->has_sources() && cache->finalized() &&
        cache->complete_residency() && cache->budget_bytes() > 0;
#else
    return false;
#endif
}

Cache::PrefillBudget Cache::prefill_budget(bool allow_borrow) const {
    const auto budget = moe_prefill_workspace_budget(data_->moe, allow_borrow);
    std::size_t lendable = budget.lendable_bytes;
    const auto* option = cuda::env_lookup("TYLOINFER_PREFILL_BORROW");
    const bool routed_loan_enabled = (!option || option[0] != '0') && !data_->routed_pools.empty();
    if (allow_borrow && routed_loan_enabled) {
        const Device device(kCUDA, mfq_current_cuda_device());
        for (const auto& pool : data_->routed_pools)
            lendable = std::max(lendable, pool->lendable_bytes(device));
    }
    constexpr std::size_t expert_reserve = std::size_t(1) << 30;
    const auto route = routing();
    std::size_t reserve = route.shared_slots || route.needs_expert_staging ? expert_reserve : 0;
    if (route.storage_misses)
        reserve = std::max(expert_reserve, cuda::options::workspace_reserve_bytes());
    return {reserve, lendable, budget.transfer_bytes, routed_loan_enabled};
}

Cache::PrefillReservation::PrefillReservation(Cache& cache, Device device, std::size_t workspace) {
    if (!device.is_cuda() || !workspace) return;
    const auto previous = cache.budget();
    if (!previous) return;
    const auto& data = *cache.data_;
    const auto context = cuda::default_context(device.index);
    if (context->workspace_loan_active()) return;
    const auto fixed = moe_expert_cache_has_sources(data.moe) ? moe_expert_cache_budget_bytes(data.moe) : 0;
    const auto resident = engine::prefill_budget_add(fixed,
        routed_bytes(data.routed_pools, &RoutedWeightPool::resident_bytes));
    const auto available = context->available_memory();
    const auto spare = available - std::min(available, workspace);
    // Keep newly admitted experts from claiming the workspace during prefill.
    const auto limit = std::max(cache.minimum(), engine::prefill_budget_add(resident, spare));
    if (limit >= previous) return;
    cache.resize_budget(limit, true);
    cache_ = &cache;
    previous_ = previous;
    if (cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_MEMORY", false))
        std::cerr << "runtime_prefill_reservation workspace_bytes=" << workspace
            << " previous_cache_bytes=" << previous << " cache_bytes=" << cache.budget() << '\n';
}

Cache::PrefillReservation::~PrefillReservation() {
    if (cache_) {
        try { cache_->resize_budget(previous_, true); }
        catch (const std::exception& error) {
            std::cerr << "runtime_prefill_reservation restore_error=" << error.what() << '\n';
        }
    }
}

void Cache::workspace(std::size_t bytes) {
    join_route_admission();
    if (!data_->routed_pools.empty()) {
        const Device device(kCUDA, mfq_current_cuda_device());
        for (const auto& pool : data_->routed_pools)
            pool->reclaim_device(device, bytes, true);
    }
    reserve_moe_workspace(data_->moe, bytes);
}

void Cache::request(bool retire_decode) {
    finish_exchange();
    if (retire_decode) release_moe_decode_buffers(data_->moe);
    else retire_prefill();
}

std::size_t Cache::storage_workspace_reserve() const {
    return cuda::options::workspace_reserve_bytes();
}

bool Cache::lend_decode_storage(std::size_t workspace) {
    return lend_moe_decode_cache_for_prefill(data_->moe, workspace);
}

static std::size_t installed_graph_reserve(std::size_t transient) {
    // Permanent graph storage is already charged. Preserve allocator and
    // sampling space, along with future KV growth that has not been mapped.
    constexpr auto driver_headroom = std::size_t(700) << 20;
    const auto workspace = cuda::env_lookup("TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB")
        ? cuda::options::workspace_reserve_bytes() : std::max(transient, driver_headroom);
    const auto kv = cuda::Executor::current().kv_memory();
    return engine::prefill_budget_add(workspace, kv ? kv->growth_reserve() : 0);
}

void Cache::prepare(Stage stage, Device device, const source::Source* source,
        std::optional<std::size_t> admitted_workspace) {
    join_route_admission();
    if (stage == Stage::snapshot) {
        retire_prefill();
        return;
    }
    const bool decode = stage == Stage::decode || stage == Stage::graph_installed;
    const bool loaded_graph = stage == Stage::loaded && admitted_workspace && supports_graph_residency_restore(device);
    const auto reserve = [&] {
        if (loaded_graph) return installed_graph_reserve(*admitted_workspace);
        if (!decode || !admitted_workspace)
            return cuda::options::workspace_reserve_bytes();
        if (!cuda::env_lookup("TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB")) return *admitted_workspace;
        return std::max(*admitted_workspace, cuda::options::workspace_reserve_bytes());
    }();
    if ((decode || loaded_graph) && admitted_workspace &&
            !moe_expert_cache_has_sources(data_->moe) && !data_->routed_pools.empty()) {
        // The initial limit leaves space for prompt work and graph creation.
        // Once decode has a concrete allowance, give its unused part back
        // to the same expert pools without displacing live arenas.
        const auto context = cuda::default_context(device.index);
        if (!context->workspace_loan_active()) {
            if (loaded_graph) context->reclaim_idle_memory();
            const auto resident = routed_bytes(data_->routed_pools, &RoutedWeightPool::resident_bytes);
            const auto demand = routed_bytes(data_->routed_pools, &RoutedWeightPool::cache_demand);
            const auto headroom = context->available_routed_weight_memory(reserve);
            const auto desired = std::min({demand, data_->device_bytes.value_or(demand),
                engine::prefill_budget_add(resident, headroom)});
            if (desired > budget()) resize_budget(desired);
        }
    }
    if (stage == Stage::loaded && !data_->routed_pools.empty()) {
        const auto profile = source ? expert_startup_profile(*source) : ExpertStartupProfile{};
        for (const auto& pool : data_->routed_pools) {
            pool->reclaim_device(device, reserve, false);
            pool->prime_sources(device, reserve, profile);
        }
        if (loaded_graph) {
            data_->decode_workspace = std::pair{device, reserve};
            if (cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
                std::cerr << "runtime_routed_graph_startup reserve_bytes=" << reserve
                    << " cache_bytes=" << budget() << '\n';
        }
    }
    if (decode)
        for (const auto& pool : data_->routed_pools)
            pool->restore_decode(device, reserve, true);
    if (decode) data_->decode_workspace = std::pair{device, reserve};
    if (decode && !data_->moe) return;
    if (!device.is_cuda() || device.index < 0)
        throw std::invalid_argument("budget requires a CUDA device");
    prepare_moe_decode_residency(data_->moe);
    cuda::default_context(device.index)->reclaim_idle_memory();
    restore_workspace(cuda::options::workspace_reserve_bytes(), source);
}

bool Cache::supports_graph_residency_restore(Device device) const {
    if (!device.is_cuda() || data_->routed_pools.empty() || moe_expert_cache_has_sources(data_->moe))
        return false;
    return !cuda::default_context(device.index)->workspace_loan_active();
}

bool Cache::restore_graph_residency(Device device, std::size_t transient) {
    if (!supports_graph_residency_restore(device)) return false;
    const auto context = cuda::default_context(device.index);

    const bool trace = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
    const auto started = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto reserve = installed_graph_reserve(transient);
    const auto before = budget();
    // The graph already owns its scratch. Only drain and trim when the
    // measured free space cannot cover subsequent requests on this device.
    auto available = context->available_memory();
    if (available < reserve) {
        context->reclaim_idle_memory();
        available = context->available_memory();
    }
    if (available < reserve) {
        join_route_admission();
        // A removed view may leave the segment mapped while other experts
        // still own it. Reclaim whole eligible backings before pricing refill.
        for (const auto& pool : data_->routed_pools)
            pool->reclaim_device(device, reserve, true);
        const auto resident = routed_bytes(data_->routed_pools, &RoutedWeightPool::resident_bytes);
        const auto headroom = context->available_routed_weight_memory(reserve);
        const auto target = std::max(minimum(), engine::prefill_budget_add(resident, headroom));
        if (target < before) resize_budget(target, true);
    }
    const auto reclaimed = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    prepare(Stage::graph_installed, device, nullptr, reserve);
    if (trace) {
        const auto restored = std::chrono::steady_clock::now();
        std::cerr << "runtime_routed_graph_installed reserve_bytes=" << reserve
            << " previous_cache_bytes=" << before << " cache_bytes=" << budget()
            << " available_bytes=" << context->available_memory()
            << " elapsed_ms=" << std::chrono::duration<double, std::milli>(restored - started).count()
            << " reclaim_ms=" << std::chrono::duration<double, std::milli>(reclaimed - started).count()
            << " refill_ms=" << std::chrono::duration<double, std::milli>(restored - reclaimed).count() << '\n';
    }
    return true;
}

void Cache::resize(std::size_t bytes) {
    resize_budget(bytes);
    data_->device_bytes = bytes;
}

void Cache::resize_budget(std::size_t bytes, bool preserve_fixed_capacity) {
    join_route_admission();
    const bool legacy = moe_expert_cache_has_sources(data_->moe);
    const auto required = legacy && preserve_fixed_capacity
        ? moe_expert_cache_budget_bytes(data_->moe) : minimum();
    if (bytes < required || bytes > std::size_t(INT64_MAX))
        throw std::invalid_argument("invalid routed weight cache budget");
    const auto legacy_demand = preserve_fixed_capacity ? required : moe_expert_cache_demand(data_->moe);
    long double unassigned_demand = legacy_demand - std::min(legacy_demand, required);
    struct Grant { RoutedWeightPool* pool; std::size_t old, demand, next; };
    std::vector<Grant> grants;
    grants.reserve(data_->routed_pools.size());
    for (const auto& pool : data_->routed_pools) {
        const auto demand = pool->cache_demand();
        grants.push_back({pool.get(), pool->budget(), demand, 0});
        unassigned_demand += demand;
    }
    auto unassigned_bytes = bytes - required;
    for (auto& grant : grants) {
        if (!grant.demand) continue;
        const auto fraction = grant.demand / unassigned_demand;
        grant.next = fraction >= 1 ? unassigned_bytes :
            std::min(unassigned_bytes, static_cast<std::size_t>(unassigned_bytes * fraction));
        unassigned_bytes -= grant.next;
        unassigned_demand -= grant.demand;
    }

    // Release backing before applying any growth against the shared ceiling.
    for (const auto& grant : grants)
        if (grant.old > grant.next) grant.pool->resize(grant.next, preserve_fixed_capacity);
    try {
        if (legacy && !preserve_fixed_capacity) resize_moe_expert_cache(data_->moe, required + unassigned_bytes);
    } catch (...) {
        for (const auto& grant : grants)
            if (grant.old > grant.next) grant.pool->resize(grant.old, false);
        throw;
    }
    for (const auto& grant : grants)
        if (grant.old < grant.next) grant.pool->resize(grant.next, false);
}

std::size_t Cache::reserve(std::size_t bytes) {
    const auto reclaimed = reclaim_host(bytes, data_->host_limit);
    return reclaimed + reclaim_moe_optional_host(data_->moe, bytes);
}

std::size_t Cache::reclaim_host_duplicates(std::size_t bytes) {
    std::size_t reclaimed = 0;
    for (const auto& pool : data_->routed_pools) {
        if (reclaimed >= bytes) break;
        reclaimed += pool->reclaim_duplicates(bytes - reclaimed);
    }
    if (reclaimed < bytes) reclaimed += reclaim_moe_expert_duplicates(data_->moe, bytes - reclaimed);
    return reclaimed;
}

std::size_t Cache::reserve_host_capacity(std::size_t bytes) {
    const auto reclaimed = reclaim_host(bytes, data_->host_limit);
    return reclaimed + reserve_moe_expert_host(data_->moe, bytes);
}

void Cache::share_host(std::size_t bytes) {
    for (const auto& pool : data_->routed_pools) pool->share_host_budget(bytes);
    share_moe_expert_host(data_->moe, bytes);
}

void Cache::drain() const {
    join_route_admission();
    drain_moe_expert_cache(data_->moe);
}

void Cache::finish_exchange() const {
    join_route_admission();
    finish_moe_expert_exchanges(data_->moe);
}

void Cache::admit_routes(Device device, bool defer_scheduled) {
    if (!data_->adaptive_routes || !device.is_cuda()) return;
    if (data_->routed_admission.valid()) {
        if (!defer_scheduled) finish_route_admission();
        return;
    }
    const auto& workspace = data_->decode_workspace;
    // Route updates must leave the same headroom as decode admission.
    const auto reserve = workspace && workspace->first == device
        ? workspace->second : cuda::options::workspace_reserve_bytes();
    run_route_admission(device, reserve);
}

void Cache::finish_route_admission() const {
    join_route_admission();
}

void Cache::schedule_route_admission(Device device) {
    if (!data_->adaptive_routes || !device.is_cuda() || data_->routed_pools.empty()) return;
    join_route_admission();
    if (!std::ranges::any_of(data_->routed_pools, [](const auto& pool) { return pool->admission_due(); }))
        return;
    const auto& workspace = data_->decode_workspace;
    const auto reserve = workspace && workspace->first == device
        ? workspace->second : cuda::options::workspace_reserve_bytes();
    const auto producer = cuda::current_stream(device.index);
    // Allocations and workspace reservations belong to the producer's
    // executor; binding only its stream would select a thread-local pool.
    cuda::ContextSet contexts{{device.index, cuda::default_context(device.index)}};
    std::packaged_task<void()> job([this, device, reserve, producer, contexts = std::move(contexts)]() mutable {
        const cuda::DeviceGuard guard(device.index);
        const cuda::ContextGuard context(contexts);
        const cuda::StreamGuard stream(producer);
        if (data_->profile_route_admission)
            std::cerr << "runtime_routed_admission_worker active=1\n";
        run_route_admission(device, reserve);
    });
    auto pending = job.get_future();
    submit_weight_prefetch(std::move(job));
    data_->routed_admission = std::move(pending);
}

bool Cache::join_route_admission() const {
    if (!data_->routed_admission.valid()) return false;
    const bool measure = data_->profile_route_admission &&
        data_->routed_admission.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    const auto started = measure ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    data_->routed_admission.get();
    if (measure)
        data_->route_admission_wait_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count(), std::memory_order_relaxed);
    return true;
}

void Cache::run_route_admission(Device device, std::size_t reserve) {
    const auto started = data_->profile_route_admission ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (const auto& pool : data_->routed_pools) pool->admit_routes(device, reserve);
    if (data_->profile_route_admission)
        data_->route_admission_ns.fetch_add(std::chrono::duration_cast<std::chrono::nanoseconds>(
            std::chrono::steady_clock::now() - started).count(), std::memory_order_relaxed);
}

void Cache::retire_prefill() {
    release_moe_prefill_buffers(data_->moe);
}

void Cache::discard_prefill() {
    discard_moe_prefill_routes(data_->moe);
}

void Cache::settle() {
    release_workspace();
    finish_exchange();
}

void Cache::trace(const char* boundary, bool wait, const source::Source* source) {
    std::cerr << "moe_request_cache_stats boundary=" << boundary << '\n';
    if (wait) print_moe_expert_cache_stats(data_->moe, std::cerr);
    std::cerr << "moe_phase_metrics boundary=" << boundary;
    for (const auto& [name, value] : metrics())
        if (name == "ssd_expert_read_wait_ms" || name == "expert_route_wait_ms" ||
            name == "expert_host_fetch_ms" || name == "expert_host_copy_ms" ||
            name == "expert_transfer_cache_prepare_ms" || name == "ssd_expert_bytes_read" ||
            name == "expert_vram_demotion_bytes" || name == "expert_vram_demotion_ms" ||
            name == "ssd_expert_read_count" || name == "ram_expert_cache_hits" ||
            name == "ram_expert_cache_misses" || name == "ram_expert_pcie_read_bytes" ||
            name == "expert_logical_transfer_bytes") std::cerr << ' ' << name << '=' << value;
    std::cerr << '\n';
    if (source) {
        const auto io = source->file_read_stats();
        std::cerr << "runtime_model_io_stats boundary=" << boundary << " calls=" << io.calls
                  << " logical_bytes=" << io.logical_bytes << " physical_bytes=" << io.physical_bytes
                  << " read_ms=" << double(io.read_nanoseconds) / 1e6 << '\n';
    }
}

void Cache::reset() noexcept {
    try { join_route_admission(); } catch (...) {}
    clear_workspace();
    data_->borrowed_dense.clear();
    data_->dense_projections.clear();
    data_->dense_bytes_borrowed = 0;
    data_->dense_bytes_restored = 0;
    data_->moe.reset();
    data_->routed_pools.clear();
    data_->tq.reset();
    data_->ggml.reset();
    data_->device_bytes.reset();
    data_->decode_workspace.reset();
    data_->adaptive_routes = true;
    data_->route_admission_ns.store(0, std::memory_order_relaxed);
    data_->route_admission_wait_ns.store(0, std::memory_order_relaxed);
    data_->exec.reset();
    data_->kv.reset();
}

} // namespace tyloi::weights
