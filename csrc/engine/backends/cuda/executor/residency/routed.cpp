#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/kv/memory.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/float_bank.h"
#include "engine/backends/cuda/executor/residency/host.h"
#include "engine/backends/cuda/executor/residency/resources.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/error.h"
#include "engine/generation/prefill/budget.h"
#include "engine/memory/host.h"
#include "engine/memory/policy.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/weights/loader.h"
#include "engine/weights/moe/metrics.h"
#include "engine/weights/moe/profile.h"
#include "engine/weights/source/source.h"
#include "env.h"

#include <algorithm>
#include <array>
#include <chrono>
#include <climits>
#include <iostream>
#include <new>
#include <stdexcept>

namespace tyloi {
using namespace weights;

namespace {
std::size_t routed_bytes(const std::vector<std::shared_ptr<RoutedWeightPool>>& pools,
                         std::size_t (RoutedWeightPool::*measure)() const) {
    std::size_t total = 0;
    for (const auto& pool : pools)
        total = engine::prefill_budget_add(total, (pool.get()->*measure)());
    return total;
}

} // namespace

std::shared_ptr<RoutedExpertCache> Residency::routed_cache() {
    if (!data_->routed) {
        auto cache =
            std::make_shared<RoutedExpertCache>(data_->device_bytes.value_or(0), data_->host_bytes, data_->host_limit);
        register_host_cache(cache);
        if (source_registration_active_)
            cache->begin_source_registration();
        data_->routed_pools.emplace_back(cache);
        data_->routed = std::move(cache);
    }
    return data_->routed;
}

Tensor Residency::routed_float(const source::Source& source, const TensorMetadata& record,
                               source::Source::TensorReader read, ScalarType dtype, Device target, bool host_only,
                               std::span<const std::int64_t> expected) {
    if (!target.is_cuda() || !read || (dtype != kFloat32 && dtype != kFloat16 && dtype != kBFloat16))
        throw std::invalid_argument("invalid floating expert bank placement or dtype: " + record.name);
    const auto layout = read_dense_layout(source, record, scalar_size(dtype), 3);
    const auto experts = layout.shape[0], out = layout.shape[1], input = layout.shape[2];
    const auto payload = record.nbytes - layout.offset;
    if (experts <= 0 || experts > INT_MAX || out <= 0 || out > INT_MAX || input <= 0 || input > INT_MAX ||
        payload > std::uint64_t(INT64_MAX) || (!expected.empty() && !std::ranges::equal(layout.shape, expected)))
        throw std::invalid_argument("invalid floating expert bank geometry: " + record.name);

    auto bank = std::make_shared<FloatingExpertBank>();
    if (host_only)
        bank->placement = RoutedSourcePlacement::host_only;
    bank->target = target;
    bank->name = record.name;
    bank->experts = experts;
    bank->expert_bytes = static_cast<std::int64_t>(payload / experts);
    bank->out = out;
    bank->input = input;
    bank->dtype = dtype;

    const auto offset = [start = layout.offset, payload](std::uint64_t relative, std::size_t size) {
        if (relative > payload || size > payload - relative)
            throw std::out_of_range("floating expert image read exceeds the matrix bank");
        return start + relative;
    };
    source::Source::TensorBatchReader read_batch;
    if (auto batch = source.tensor_batch_reader(record.name)) {
        read_batch = [batch = std::move(batch), offset](const std::vector<ReadSpan>& reads) {
            auto ranges = reads;
            for (auto& range : ranges)
                range.offset = offset(range.offset, range.size);
            batch(ranges);
        };
    }
    bank->cache = routed_cache();
    bank->source_id = bank->cache->register_source(
        bank,
        [read = std::move(read), offset](std::uint64_t relative, std::byte* output, std::size_t size) {
            read(offset(relative, size), output, size);
        },
        std::move(read_batch));
    return bank;
}

Residency::SourceRegistration Residency::begin_source_registration() {
    join_route_admission();
    if (source_registration_active_)
        throw std::logic_error("source registration is already active");
    const auto tq = data_->tq ? std::optional{data_->tq->source_registration_count()} : std::nullopt;
    const auto routed = data_->routed ? std::optional{data_->routed->begin_source_registration()} : std::nullopt;
    source_registration_active_ = true;
    return SourceRegistration(*this, routed, tq);
}

void Residency::commit_source_registration(std::optional<std::size_t> routed) {
    if (data_->routed) {
        auto& pool = *data_->routed;
        const auto workspace = data_->decode_workspace ? data_->decode_workspace->second : storage_workspace_reserve();
        // Late banks can arrive after the loaded graph was sized. Expand only
        // an automatic budget that can keep the entire pool resident, before
        // priming the new images and capturing their first decode graph.
        if (data_->finalized && !data_->device_bytes && data_->decode_workspace) {
            const auto demand = pool.cache_demand();
            const auto before = pool.budget();
            if (demand > before) {
                const auto context = cuda::default_context(data_->decode_workspace->first.index);
                if (!context->workspace_loan_active() &&
                    demand <= engine::prefill_budget_add(pool.resident_bytes(),
                                                         context->available_routed_weight_memory(workspace))) {
                    data_->registration_budget = before;
                    pool.resize(demand);
                }
            }
        }
        pool.commit_source_registration(routed.value_or(0), data_->assert_resident, workspace);
        data_->registration_budget.reset();
    }
    source_registration_active_ = false;
}

void Residency::rollback_source_registration(std::optional<std::size_t> routed,
                                             std::optional<std::size_t> tq) noexcept {
    if (data_->tq) {
        data_->tq->rollback_source_registrations(tq.value_or(0));
        if (!tq)
            data_->tq.reset();
    }
    if (data_->routed) {
        data_->routed->rollback_source_registrations(routed.value_or(0));
        if (const auto budget = std::exchange(data_->registration_budget, std::nullopt)) {
            try {
                data_->routed->resize(*budget);
            } catch (...) {
                // A failed budget restore must not interrupt rollback during unwinding.
            }
        }
        if (!routed) {
            std::erase(data_->routed_pools, data_->routed);
            data_->routed.reset();
        }
    }
    source_registration_active_ = false;
}

struct Residency::Routes::Impl {
    std::vector<std::shared_ptr<RoutedWeightPool>> pools;
    struct Prompt {
        std::shared_ptr<RoutedWeightPool> pool;
        std::shared_ptr<PrefillRouteJournal> journal;
    };
    std::vector<Prompt> prompts;
    int rows = 0;

    bool speculating() const { return !pools.empty(); }
    void discard() noexcept {
        for (const auto& pool : pools)
            pool->discard_routes();
        for (const auto& prompt : prompts)
            prompt.pool->detach_prefill(*prompt.journal);
        pools.clear();
        rows = 0;
        prompts.clear();
    }
};

Residency::Routes::Routes() noexcept = default;
Residency::Routes::Routes(Routes&&) noexcept = default;
Residency::Routes::~Routes() {
    if (impl_)
        impl_->discard();
}

void Residency::Routes::begin(Residency& owner, int rows) {
    owner.join_route_admission();
    if (!impl_)
        impl_ = std::make_unique<Impl>();
    if (impl_->speculating() || !impl_->prompts.empty())
        throw std::logic_error("speculative routes already pending");
    auto pools = owner.data_->routed_pools;
    std::size_t started = 0;
    try {
        for (const auto& pool : pools) {
            pool->begin_routes(rows);
            ++started;
        }
    } catch (...) {
        while (started)
            pools[--started]->discard_routes();
        throw;
    }
    impl_->pools = std::move(pools);
    impl_->rows = rows;
}

void Residency::Routes::begin_prefill(Residency& owner, int rows) {
    if (rows < 0)
        throw std::invalid_argument("invalid prefill row count");
    begin_prefill(owner, rows ? std::span<const int>{&rows, 1} : std::span<const int>{});
}

bool Residency::Routes::begin_prefill(Residency& owner, std::span<const int> request_rows) {
    owner.join_route_admission();
    if (impl_)
        throw std::logic_error("route journal already started");
    auto pending = std::make_unique<Impl>();
    try {
        for (const auto& pool : owner.data_->routed_pools) {
            if (!pool->has_streamed_sources())
                continue;
            pending->prompts.push_back({pool, std::make_shared<PrefillRouteJournal>(request_rows)});
            pool->attach_prefill(*pending->prompts.back().journal);
        }
    } catch (...) {
        pending->discard();
        throw;
    }
    if (pending->prompts.empty())
        return false;
    impl_ = std::move(pending);
    return true;
}

void Residency::Routes::detach_prefill() noexcept {
    if (impl_)
        for (const auto& prompt : impl_->prompts)
            prompt.pool->detach_prefill(*prompt.journal);
}

void Residency::Routes::inherit_prefill_displacements(Routes& preceding) noexcept {
    if (!impl_ || !preceding.impl_)
        return;
    for (const auto& prompt : impl_->prompts)
        for (const auto& planned : preceding.impl_->prompts)
            if (prompt.pool == planned.pool)
                prompt.journal->inherit_displacements(*planned.journal);
}

void Residency::Routes::finish_loan(Loan& loan) const {
    if (impl_)
        for (const auto& prompt : impl_->prompts)
            loan.set_route_hint(prompt.pool, prompt.journal);
    loan.finish();
}

void Residency::Routes::finish_prefill(bool complete) {
    if (!impl_ || impl_->prompts.empty())
        return;
    const std::uint8_t keep = complete;
    finish_prefill(std::span<const std::uint8_t>{&keep, 1});
}

void Residency::Routes::finish_prefill(std::span<const std::uint8_t> accepted) {
    if (!impl_ || impl_->prompts.empty())
        return;
    detach_prefill();
    auto pending = std::move(impl_);
    for (const auto& prompt : pending->prompts)
        prompt.pool->finish_prefill(*prompt.journal, accepted);
}

void Residency::Routes::resolve(int rows, bool cancelled) {
    if (!impl_ || !impl_->speculating())
        return;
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

void Residency::Routes::resolve(std::span<const std::uint8_t> keep) { commit(keep, false); }

void Residency::Routes::commit(std::span<const std::uint8_t> keep, bool single_sequence) {
    if (!impl_ || !impl_->speculating())
        return;
    try {
        if (keep.size() != std::size_t(impl_->rows))
            throw std::invalid_argument("speculative route mask row count is out of range");
        for (const auto& pool : impl_->pools)
            pool->commit_routes(keep, single_sequence);
    } catch (...) {
        impl_->discard();
        throw;
    }
    impl_->pools.clear();
    impl_->rows = 0;
}

struct Residency::Warmup::Impl {
    Residency* owner;
    std::vector<std::shared_ptr<RoutedWeightPool>> pools;
};

Residency::Warmup::Warmup(Residency& owner, bool) : impl_(std::make_unique<Impl>()) {
    impl_->owner = &owner;
    const auto& pools = owner.data_->routed_pools;
    impl_->pools.reserve(pools.size());
    try {
        for (const auto& pool : pools) {
            pool->begin_route_warmup();
            impl_->pools.push_back(pool);
        }
    } catch (...) {
        for (const auto& pool : impl_->pools)
            pool->end_route_warmup();
        throw;
    }
}

Residency::Warmup::~Warmup() {
    for (const auto& pool : impl_->pools)
        pool->end_route_warmup();
}

void Residency::Warmup::drain() { impl_->owner->finish_exchange(); }

void Residency::Warmup::release(Device device, bool) {
    if (!device.is_cuda() || device.index < 0)
        throw std::invalid_argument("warmup requires a CUDA device");
    drain();
    cuda::default_context(device.index)->reclaim_idle_memory();
}

// The shared prefill scheduler requests only the active layer's image wave.
// No speculative format-specific workers need a separate priority mask.
struct Residency::Priority::Impl {};
Residency::Priority::Priority(Residency&, int, int) {}
Residency::Priority::~Priority() = default;
void Residency::Priority::finish() {}

void Residency::begin_load(bool adaptive_routes) {
    reset();
    data_->adaptive_routes = adaptive_routes;
    auto& executor = cuda::Executor::current();
    data_->exec = executor.tq();
    data_->host_bytes = cuda::env_size("TYLOINFER_MOE_HOST_CACHE_BYTES", 0);
    data_->host_limit = cuda::env_size("TYLOINFER_MOE_HOST_PHYSICAL_BYTES", 0);
    data_->profile_route_admission = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
}

void Residency::configure(std::size_t bytes, const CachePolicy& policy, bool, const std::string& profile_path) {
    auto profile = profile_path.empty() ? std::shared_ptr<const MoeCacheProfile>{}
                                        : std::make_shared<const MoeCacheProfile>(load_moe_cache_profile(profile_path));
    data_->device_bytes = bytes ? std::optional<std::size_t>{bytes} : std::nullopt;
    data_->adaptive_routes = policy.adapt;
    // Startup may read the checkpoint before the routed pool is sealed.
    data_->assert_resident = policy.assert_resident || !cuda::env_flag("TYLOINFER_MOE_SSD_EXPERTS", true);
    data_->startup_profile = std::move(profile);
    data_->finalized = false;
    // Startup warms every available tier for all representations. Transfer
    // concurrency and mapped access belong to the shared executor options;
    // legacy copy-block and worker settings do not create a second pipeline.
}

bool Residency::needs_finalize() const { return !data_->finalized && !data_->routed_pools.empty(); }

void Residency::finalize(std::size_t reserve, std::size_t) {
    const auto demand = routed_bytes(data_->routed_pools, &RoutedWeightPool::cache_demand);
    if (data_->device_bytes && !data_->routed_pools.empty()) {
        resize_budget(*data_->device_bytes);
    } else if (demand) {
        const auto context = cuda::default_context(mfq_current_cuda_device());
        const auto available = context->available_memory();
        const auto workspace = engine::prefill_budget_add(reserve, cuda::options::workspace_reserve_bytes());
        resize_budget(std::min(demand, available - std::min(available, workspace)));
    }
    data_->finalized = true;
}

std::vector<std::pair<std::string, double>> Residency::metrics() const {
    std::vector<std::pair<std::string, double>> result;
    const auto merge = [&](auto counters) {
        for (auto& [name, value] : counters) {
            const auto match =
                std::find_if(result.begin(), result.end(), [&](const auto& entry) { return entry.first == name; });
            if (match == result.end())
                result.emplace_back(std::move(name), value);
            else if (name.ends_with("_enabled"))
                match->second = std::max(match->second, value);
            else
                match->second += value;
        }
    };
    for (const auto& pool : data_->routed_pools)
        merge(pool->metrics());
    if (data_->profile_route_admission) {
        result.emplace_back("expert_route_admission_ms",
                            double(data_->route_admission_ns.load(std::memory_order_relaxed)) / 1e6);
        result.emplace_back("expert_route_admission_wait_ms",
                            double(data_->route_admission_wait_ns.load(std::memory_order_relaxed)) / 1e6);
    }
    append_workspace_metrics(result);
    return result;
}

void Residency::report(std::ostream& output) const {
    output << "routed_weight_cache";
    for (const auto& [name, value] : metrics())
        output << ' ' << name << '=' << value;
    output << '\n';
}

Residency::Activity Residency::activity() const {
    std::uint64_t bytes = 0;
    for (const auto& pool : data_->routed_pools)
        bytes += pool->streamed_bytes();
    return {bytes, 0};
}

RoutedTimings Residency::routed_timings() const {
    RoutedTimings result;
    for (const auto& pool : data_->routed_pools)
        result += pool->timings();
    return result;
}

ExpertActivitySnapshot Residency::expert_activity() const {
    ExpertActivitySnapshot result;
    for (std::size_t index = 0; index < data_->routed_pools.size(); ++index)
        for (auto row : data_->routed_pools[index]->expert_activity()) {
            row.id = std::to_string(index) + ":" + row.id;
            result.push_back(std::move(row));
        }
    return result;
}

std::size_t Residency::budget() const { return routed_bytes(data_->routed_pools, &RoutedWeightPool::budget); }

std::size_t Residency::minimum() const { return 0; }

bool Residency::empty() const { return !data_->device_bytes && data_->routed_pools.empty(); }

bool Residency::has_full_routed_residency() const {
    return !data_->routed_pools.empty() && std::ranges::all_of(data_->routed_pools, [](const auto& pool) {
        const auto bytes = pool->cache_demand();
        return bytes && pool->resident_bytes() >= bytes;
    });
}

Residency::Routing Residency::routing() const {
    return {
        .shared_slots = false,
        .needs_expert_staging = std::ranges::any_of(data_->routed_pools, &RoutedWeightPool::has_streamed_sources),
        .storage_misses = false,
    };
}

Residency::PrefillBudget Residency::prefill_budget(bool allow_borrow) const {
    std::size_t lendable = 0;
    const auto* option = cuda::env_lookup("TYLOINFER_PREFILL_BORROW");
    const bool routed_loan_enabled = (!option || option[0] != '0') && !data_->routed_pools.empty();
    if (allow_borrow && routed_loan_enabled) {
        const Device device(kCUDA, mfq_current_cuda_device());
        for (const auto& pool : data_->routed_pools)
            lendable = std::max(lendable, pool->lendable_bytes(device));
    }
    // An explicit workspace budget also applies to staged expert projections.
    // The scheduler accounts for activations and state growth separately.
    const auto expert_reserve = cuda::env_lookup("TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB")
                                    ? cuda::options::workspace_reserve_bytes()
                                    : ::tyloi::memory::staging_bytes;
    const auto route = routing();
    std::size_t reserve = route.shared_slots || route.needs_expert_staging ? expert_reserve : 0;
    if (route.storage_misses)
        reserve = std::max(expert_reserve, cuda::options::workspace_reserve_bytes());
    return {reserve, lendable, 0, routed_loan_enabled};
}

Residency::PrefillReservation::PrefillReservation(Residency& cache, Device device, std::size_t workspace) {
    if (!device.is_cuda() || !workspace)
        return;
    const auto previous = cache.budget();
    if (!previous)
        return;
    const auto& data = *cache.data_;
    const auto context = cuda::default_context(device.index);
    if (context->workspace_loan_active())
        return;
    const auto resident = routed_bytes(data.routed_pools, &RoutedWeightPool::resident_bytes);
    const auto available = context->available_memory();
    const auto spare = available - std::min(available, workspace);
    // Keep newly admitted experts from claiming the workspace during prefill.
    const auto limit = std::max(cache.minimum(), engine::prefill_budget_add(resident, spare));
    if (limit >= previous)
        return;
    cache.resize_budget(limit, true);
    cache_ = &cache;
    previous_ = previous;
    if (cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_MEMORY", false))
        std::cerr << "runtime_prefill_reservation workspace_bytes=" << workspace << " previous_cache_bytes=" << previous
                  << " cache_bytes=" << cache.budget() << '\n';
}

Residency::PrefillReservation::~PrefillReservation() {
    if (cache_) {
        try {
            cache_->resize_budget(previous_, true);
        } catch (const std::exception& error) {
            std::cerr << "runtime_prefill_reservation restore_error=" << error.what() << '\n';
        }
    }
}

void Residency::workspace(std::size_t bytes) {
    join_route_admission();
    if (!data_->routed_pools.empty()) {
        const Device device(kCUDA, mfq_current_cuda_device());
        for (const auto& pool : data_->routed_pools)
            pool->reclaim_device(device, bytes, true);
    }
}

void Residency::request(bool retire_decode) {
    finish_exchange();
    if (!retire_decode)
        retire_prefill();
}

std::size_t Residency::storage_workspace_reserve() const { return cuda::options::workspace_reserve_bytes(); }

bool Residency::lend_decode_storage(std::size_t) {
    // Common graph storage belongs to its window. Expert backing is lent by
    // Loan::begin after the caller has priced the actual workspace demand.
    return false;
}

static std::size_t installed_graph_reserve(std::size_t transient) {
    // Permanent graph storage is already charged. Preserve allocator and
    // sampling space, along with future KV growth that has not been mapped.
    constexpr auto driver_headroom = std::size_t(700) << 20;
    const auto workspace = cuda::env_lookup("TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB")
                               ? cuda::options::workspace_reserve_bytes()
                               : std::max(transient, driver_headroom);
    const auto kv = cuda::Executor::current().kv_memory();
    return engine::prefill_budget_add(workspace, kv ? kv->growth_reserve() : 0);
}

void Residency::prepare(Stage stage, Device device, const source::Source* source,
                        std::optional<std::size_t> admitted_workspace) {
    join_route_admission();
    if (stage == Stage::snapshot) {
        retire_prefill();
        return;
    }
    const bool decode = stage == Stage::decode || stage == Stage::graph_installed;
    // Refill can grow upload packets and host backups. Reclaim duplicate
    // backing before entering a pool's admission lock, preserving execution
    // headroom without evicting the only RAM copy of a streamed expert.
    if (decode) {
        const auto available = routed_host_headroom(data_->host_limit);
        if (available < routed_host_reserve)
            reclaim_host_duplicates(routed_host_reserve - available);
    }
    const bool loaded_graph = stage == Stage::loaded && admitted_workspace && supports_graph_residency_restore(device);
    const auto reserve = [&] {
        if (loaded_graph)
            return installed_graph_reserve(*admitted_workspace);
        if (!decode || !admitted_workspace)
            return cuda::options::workspace_reserve_bytes();
        if (!cuda::env_lookup("TYLOINFER_CUDA_WORKSPACE_RESERVE_GIB"))
            return *admitted_workspace;
        return std::max(*admitted_workspace, cuda::options::workspace_reserve_bytes());
    }();
    if ((decode || loaded_graph) && admitted_workspace && !data_->routed_pools.empty()) {
        // The initial limit leaves space for prompt work and graph creation.
        // Once decode has a concrete allowance, give its unused part back
        // to the same expert pools without displacing live arenas.
        const auto context = cuda::default_context(device.index);
        if (!context->workspace_loan_active()) {
            if (loaded_graph)
                context->reclaim_idle_memory();
            const auto resident = routed_bytes(data_->routed_pools, &RoutedWeightPool::resident_bytes);
            const auto demand = routed_bytes(data_->routed_pools, &RoutedWeightPool::cache_demand);
            const auto headroom = context->available_routed_weight_memory(reserve);
            const auto desired = std::min(
                {demand, data_->device_bytes.value_or(demand), engine::prefill_budget_add(resident, headroom)});
            if (desired > budget())
                resize_budget(desired);
        }
    }
    const bool warmup = stage == Stage::graph_warmup;
    if (warmup) {
        // Capture binds expert addresses permanently. Populate complete pools
        // before capture only when the startup workspace is already covered.
        if (!supports_graph_residency_restore(device))
            return;
        const auto demand = routed_bytes(data_->routed_pools, &RoutedWeightPool::cache_demand);
        if (!demand || demand > budget())
            return;
        const auto resident = routed_bytes(data_->routed_pools, &RoutedWeightPool::resident_bytes);
        if (resident >= demand ||
            demand - resident > cuda::default_context(device.index)->available_routed_weight_memory(reserve))
            return;
    }
    if ((stage == Stage::loaded || warmup) && !data_->routed_pools.empty()) {
        auto profile = source ? expert_startup_profile(*source) : ExpertStartupProfile{};
        profile.explicit_profile = data_->startup_profile.get();
        for (const auto& pool : data_->routed_pools) {
            pool->reclaim_device(device, reserve, false);
            pool->prime_sources(device, reserve, profile);
        }
        if (warmup)
            return;
        if (data_->assert_resident) {
            for (const auto& pool : data_->routed_pools)
                pool->require_resident(device);
        }
        if (loaded_graph) {
            data_->decode_workspace = std::pair{device, reserve};
            if (cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
                std::cerr << "runtime_routed_graph_startup reserve_bytes=" << reserve << " cache_bytes=" << budget()
                          << '\n';
        }
    }
    if (decode)
        for (const auto& pool : data_->routed_pools)
            pool->restore_decode(device, reserve, true);
    if (decode)
        data_->decode_workspace = std::pair{device, reserve};
    if (decode)
        return;
    if (!device.is_cuda() || device.index < 0)
        throw std::invalid_argument("budget requires a CUDA device");
    cuda::default_context(device.index)->reclaim_idle_memory();
    restore_workspace(cuda::options::workspace_reserve_bytes(), source);
}

bool Residency::supports_graph_residency_restore(Device device) const {
    if (!device.is_cuda() || data_->routed_pools.empty())
        return false;
    return !cuda::default_context(device.index)->workspace_loan_active();
}

void Residency::reclaim_graph_residency(Device device, std::size_t reserve, bool refill) {
    const auto context = cuda::default_context(device.index);
    // A boundary trim can synchronize the device. Finish every previously
    // scheduled submission before entering the driver, not just its planner.
    join_route_admission();
    const auto before = budget();
    // The graph already owns its scratch. Idle pages in another allocator
    // cannot fund routed allocations until that allocator releases them.
    // This entry runs at a paused capture or decode boundary.
    auto available = context->available_memory();
    bool trim = available < reserve;
    if (!trim && refill) {
        const auto resident = routed_bytes(data_->routed_pools, &RoutedWeightPool::resident_bytes);
        const auto demand = routed_bytes(data_->routed_pools, &RoutedWeightPool::cache_demand);
        const auto target = std::min(demand, data_->device_bytes.value_or(demand));
        const auto headroom = context->available_routed_weight_memory(reserve);
        if (resident < target && headroom < target - resident) {
            const auto [used, reserved] = context->pool_memory_stats();
            const auto idle = reserved - std::min(reserved, used);
            const auto routed_idle = context->available_routed_weight_memory(SIZE_MAX);
            trim = idle > routed_idle;
        }
    }
    if (trim) {
        context->reclaim_idle_memory();
        available = context->available_memory();
    }
    if (available < reserve) {
        // A removed view may leave the segment mapped while other experts
        // still own it. Reclaim whole eligible backings before pricing refill.
        for (const auto& pool : data_->routed_pools)
            pool->reclaim_device(device, reserve, true);
        const auto resident = routed_bytes(data_->routed_pools, &RoutedWeightPool::resident_bytes);
        const auto headroom = context->available_routed_weight_memory(reserve);
        const auto target = std::max(minimum(), engine::prefill_budget_add(resident, headroom));
        if (target < before)
            resize_budget(target, true);
    }
}

bool Residency::reserve_graph_residency(Device device, std::size_t transient, std::size_t pending) {
    if (!supports_graph_residency_restore(device))
        return false;
    const auto required = engine::prefill_budget_add(installed_graph_reserve(transient), pending);
    reclaim_graph_residency(device, required, false);
    const auto context = cuda::default_context(device.index);
    const auto available = detail::finish_routed_graph_reservation(
        required, [&] { return context->available_memory(); }, [&] { context->reclaim_idle_memory(); },
        [&] { reclaim_graph_residency(device, required, false); });
    if (available < required)
        throw GraphMemoryBudgetExceeded("insufficient CUDA Graph residency: required=" + std::to_string(required) +
                                        " available=" + std::to_string(available) +
                                        " pending=" + std::to_string(pending));
    return true;
}

bool Residency::restore_graph_residency(Device device, std::size_t transient) {
    if (!supports_graph_residency_restore(device))
        return false;
    const auto context = cuda::default_context(device.index);
    const bool trace = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
    const auto started = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto reserve = installed_graph_reserve(transient);
    const auto before = budget();
    reclaim_graph_residency(device, reserve, true);
    const auto reclaimed = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    prepare(Stage::graph_installed, device, nullptr, reserve);
    if (trace) {
        const auto restored = std::chrono::steady_clock::now();
        std::cerr << "runtime_routed_graph_installed reserve_bytes=" << reserve << " previous_cache_bytes=" << before
                  << " cache_bytes=" << budget() << " available_bytes=" << context->available_memory()
                  << " elapsed_ms=" << std::chrono::duration<double, std::milli>(restored - started).count()
                  << " reclaim_ms=" << std::chrono::duration<double, std::milli>(reclaimed - started).count()
                  << " refill_ms=" << std::chrono::duration<double, std::milli>(restored - reclaimed).count() << '\n';
    }
    return true;
}

void Residency::resize(std::size_t bytes) {
    resize_budget(bytes);
    data_->device_bytes = bytes;
}

void Residency::resize_budget(std::size_t bytes, bool preserve_fixed_capacity) {
    join_route_admission();
    const auto required = minimum();
    if (bytes < required || bytes > std::size_t(INT64_MAX))
        throw std::invalid_argument("invalid routed weight cache budget");
    long double unassigned_demand = 0;
    struct Grant {
        RoutedWeightPool* pool;
        std::size_t old, demand, next;
    };
    std::vector<Grant> grants;
    grants.reserve(data_->routed_pools.size());
    for (const auto& pool : data_->routed_pools) {
        const auto demand = pool->cache_demand();
        grants.push_back({pool.get(), pool->budget(), demand, 0});
        unassigned_demand += demand;
    }
    auto unassigned_bytes = bytes - required;
    for (auto& grant : grants) {
        if (!grant.demand)
            continue;
        const auto fraction = grant.demand / unassigned_demand;
        grant.next = fraction >= 1 ? unassigned_bytes
                                   : std::min(unassigned_bytes, static_cast<std::size_t>(unassigned_bytes * fraction));
        unassigned_bytes -= grant.next;
        unassigned_demand -= grant.demand;
    }

    // Release backing before applying any growth against the shared ceiling.
    for (const auto& grant : grants)
        if (grant.old > grant.next)
            grant.pool->resize(grant.next, preserve_fixed_capacity);
    for (const auto& grant : grants)
        if (grant.old < grant.next)
            grant.pool->resize(grant.next, false);
}

std::size_t Residency::reserve(std::size_t bytes) { return reclaim_host(bytes, data_->host_limit); }

std::size_t Residency::reclaim_host_duplicates(std::size_t bytes) {
    if (!bytes)
        return 0;
    std::size_t reclaimed = trim_host_cache();
    for (const auto& pool : data_->routed_pools) {
        if (reclaimed >= bytes)
            break;
        const auto released = pool->reclaim_duplicates(bytes - reclaimed);
        reclaimed += std::min(released, std::numeric_limits<std::size_t>::max() - reclaimed);
    }
    trim_host_cache();
    return reclaimed;
}

std::size_t Residency::reserve_host_capacity(std::size_t bytes) { return reclaim_host(bytes, data_->host_limit); }

struct Residency::PinnedRecovery::Impl {
    cuda::PinnedAllocationScope scope;
    Impl(Residency& cache, int device)
        : scope(device, [&cache](std::size_t bytes) { return cache.reclaim_host_pinning(bytes); }) {}
};
Residency::PinnedRecovery::PinnedRecovery(Residency& cache, Device device) {
    if (device.is_cuda())
        impl_ = std::make_unique<Impl>(cache, device.index);
}
Residency::PinnedRecovery::~PinnedRecovery() = default;

std::size_t Residency::reclaim_host_pinning(std::size_t bytes) {
    if (!bytes)
        return 0;
    join_route_admission();
    const cuda::PinnedReclaimPause boundary;
    return data_->routed ? data_->routed->reclaim_pinned(bytes) : 0;
}

void Residency::reserve_host_pinning(Device device, std::size_t pending) {
    using engine::memory_timing::Operation;
    using engine::memory_timing::Scope;
    const Scope admission(Operation::pin_admission);
    if (!pending)
        return;
    if (!device.is_cuda() || device.index < 0)
        throw std::invalid_argument("pinned Graph storage requires a CUDA device");
    // A driver pinning quota does not guarantee physical RAM. Restore the
    // existing execution reserve from duplicate caches before locking pages.
    const auto target = engine::prefill_budget_add(pending, routed_host_reserve);
    const auto host_available = routed_host_headroom(data_->host_limit);
    if (host_available < target)
        reclaim_host_duplicates(target - host_available);
    reclaim_host(pending, data_->host_limit);
    if (host_available < pending) {
        const auto remaining = routed_host_headroom(data_->host_limit);
        if (remaining < pending)
            throw ResourceExhausted("insufficient RAM for host pinning: required=" + std::to_string(pending) +
                                    " available=" + std::to_string(remaining));
    }
    const auto query = [&] {
        const Scope timing(Operation::pin_query);
        return cuda::shared_memory_available(device.index);
    };
    auto available = query();
    if (!available)
        return;
    // Expert growth reserves execution space. An execution allocation spends
    // that space instead of evicting reusable uploads to replenish it.
    if (*available >= pending)
        return;
    {
        const Scope timing(Operation::pin_join);
        join_route_admission();
    }
    // The joined admission can release or grow host staging storage.
    available = query();
    if (!available)
        return;
    for (;;) {
        if (*available >= pending)
            return;
        std::size_t released = 0;
        try {
            const Scope timing(Operation::pin_reclaim);
            const Scope reason(Operation::pin_hard_reclaim);
            if (data_->routed)
                released = data_->routed->reclaim_pinned(pending - *available);
        } catch (const std::bad_alloc&) {
            // A failed optional relocation preserves its source images. The
            // actual quota below still decides whether execution can proceed.
        }
        const auto previous = *available;
        available = query();
        if (!available || *available >= pending)
            return;
        if (!released || *available <= previous)
            break;
    }
    // Idle expert pinning yields its spare quota to execution. Active readers
    // may retain it; reject only when the actual new storage cannot fit.
    if (*available < pending)
        throw ResourceExhausted("insufficient CUDA host-pinning space: required=" + std::to_string(pending) +
                                " available=" + std::to_string(*available));
}

void Residency::share_host(std::size_t bytes) {
    for (const auto& pool : data_->routed_pools)
        pool->share_host_budget(bytes);
}

void Residency::drain() const { join_route_admission(); }

void Residency::finish_exchange() const { join_route_admission(); }

void Residency::admit_routes(Device device, bool defer_scheduled) {
    if (!data_->adaptive_routes || !device.is_cuda())
        return;
    if (data_->routed_admission.valid()) {
        if (!defer_scheduled)
            finish_route_admission();
        return;
    }
    const auto& workspace = data_->decode_workspace;
    // Route updates must leave the same headroom as decode admission.
    const auto reserve =
        workspace && workspace->first == device ? workspace->second : cuda::options::workspace_reserve_bytes();
    run_route_admission(device, reserve);
}

void Residency::finish_route_admission() const { join_route_admission(); }

void Residency::schedule_route_admission(Device device) {
    if (!data_->adaptive_routes || !device.is_cuda() || data_->routed_pools.empty())
        return;
    join_route_admission();
    if (!std::ranges::any_of(data_->routed_pools, [](const auto& pool) { return pool->admission_due(); }))
        return;
    const auto& workspace = data_->decode_workspace;
    const auto reserve =
        workspace && workspace->first == device ? workspace->second : cuda::options::workspace_reserve_bytes();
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

bool Residency::join_route_admission() const {
    if (!data_->routed_admission.valid())
        return false;
    const bool measure = data_->profile_route_admission &&
                         data_->routed_admission.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    const auto started = measure ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    data_->routed_admission.get();
    if (measure)
        data_->route_admission_wait_ns.fetch_add(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count(),
            std::memory_order_relaxed);
    return true;
}

void Residency::run_route_admission(Device device, std::size_t reserve) {
    const auto started =
        data_->profile_route_admission ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    for (const auto& pool : data_->routed_pools)
        pool->admit_routes(device, reserve);
    if (data_->profile_route_admission)
        data_->route_admission_ns.fetch_add(
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count(),
            std::memory_order_relaxed);
}

void Residency::retire_prefill() {
    // Scoped prefill callbacks own their packets and workspace leases.
}

void Residency::discard_prefill() {
    // Routes owns acceptance and rollback for the active request.
}

void Residency::settle() {
    release_workspace();
    finish_exchange();
}

void Residency::trace(const char* boundary, bool wait, const source::Source* source) {
    std::cerr << "moe_request_cache_stats boundary=" << boundary << '\n';
    if (wait) {
        finish_exchange();
        report(std::cerr);
    }
    std::cerr << "moe_phase_metrics boundary=" << boundary;
    for (const auto& [name, value] : metrics())
        if (name == "ssd_expert_read_wait_ms" || name == "expert_route_wait_ms" || name == "expert_host_fetch_ms" ||
            name == "expert_host_copy_ms" || name == "expert_transfer_cache_prepare_ms" ||
            name == "ssd_expert_bytes_read" || name == "expert_vram_demotion_bytes" ||
            name == "expert_vram_demotion_ms" || name == "ssd_expert_read_count" || name == "ram_expert_cache_hits" ||
            name == "ram_expert_cache_misses" || name == "ram_expert_pcie_read_bytes" ||
            name == "expert_logical_transfer_bytes")
            std::cerr << ' ' << name << '=' << value;
    std::cerr << '\n';
    if (source) {
        const auto io = source->file_read_stats();
        std::cerr << "runtime_model_io_stats boundary=" << boundary << " calls=" << io.calls
                  << " logical_bytes=" << io.logical_bytes << " physical_bytes=" << io.physical_bytes
                  << " read_ms=" << double(io.read_nanoseconds) / 1e6 << '\n';
    }
}

void Residency::reset() noexcept {
    try {
        join_route_admission();
    } catch (...) {
    }
    clear_workspace();
    data_->borrowed_dense.clear();
    data_->dense_projections.clear();
    data_->dense_bytes_borrowed = 0;
    data_->dense_bytes_restored = 0;
    data_->startup_profile.reset();
    data_->assert_resident = false;
    data_->finalized = false;
    data_->routed_pools.clear();
    data_->tq.reset();
    data_->routed.reset();
    data_->device_bytes.reset();
    data_->registration_budget.reset();
    data_->decode_workspace.reset();
    data_->adaptive_routes = true;
    data_->route_admission_ns.store(0, std::memory_order_relaxed);
    data_->route_admission_wait_ns.store(0, std::memory_order_relaxed);
    data_->exec.reset();
    data_->kv.reset();
}

} // namespace tyloi
