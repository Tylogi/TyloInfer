#include "engine/weights/loader.h"
#include "engine/residency.h"
#include "engine/memory/host.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/budget.h"
#include "engine/backends/metal/executor/executor.h"
#include "engine/backends/metal/ops/moe.h"
#include "engine/tensor/encoding/mx/affine.h"
#include "engine/weights/memory.h"
#include "engine/weights/moe/spec.h"
#include "engine/weights/source/source.h"
#include "engine/weights/tables/tq.h"
#include "mlx_tq_expert_cache.h"
#include "mlx_gguf_expert_cache.h"
#include "mlx_affine_expert_cache.h"

#include <mlx/mlx.h>
#include <algorithm>
#include <array>
#include <cmath>
#include <exception>
#include <limits>
#include <map>
#include <numeric>
#include <ostream>
#include <stdexcept>
#include <type_traits>
#include <utility>
#include <variant>

namespace tyloi {
using namespace weights;

using MetalCachePolicy = metal::ExpertCache;

struct Resident::Impl {};
Resident::Resident(Kind) : impl_(std::make_unique<Impl>()) {}
Resident::~Resident() = default;

struct Residency::Resources {
    struct Group {
        MetalCachePolicy cache;
        std::vector<std::string> prefixes;
        std::vector<int> layer_ids;
        std::size_t minimum = 0, maximum = 0, limit = 0;
    };
    std::vector<Group> groups;
    metal::Executor* owner = nullptr;
    const weights::Source* source = nullptr;
    bool ready = false;
    std::optional<std::size_t> configured;
    CachePolicy policy;
    bool preload = false;
    std::size_t shrink_experts(Residency& owner, std::size_t bytes);
};

Residency::SourceRegistration Residency::begin_source_registration() {
    if (source_registration_active_)
        throw std::logic_error("source registration is already active");
    source_registration_active_ = true;
    return SourceRegistration(*this, std::nullopt, std::nullopt);
}

void Residency::commit_source_registration(std::optional<std::size_t>) { source_registration_active_ = false; }
void Residency::rollback_source_registration(std::optional<std::size_t>, std::optional<std::size_t>) noexcept {
    source_registration_active_ = false;
}

namespace {
std::size_t add(std::size_t a, std::size_t b) {
    if (b > std::numeric_limits<std::size_t>::max() - a)
        throw std::overflow_error("Metal expert cache budget overflow");
    return a + b;
}
template <typename Visitor> decltype(auto) visit_cache(const MetalCachePolicy& cache, Visitor&& visitor) {
    return std::visit(std::forward<Visitor>(visitor), cache);
}
std::size_t limit(const MetalCachePolicy& cache) {
    return visit_cache(cache, [](const auto& value) { return value->limit_bytes(); });
}
std::size_t resident(const MetalCachePolicy& cache) {
    return visit_cache(cache, [](const auto& value) { return value->resident_bytes(); });
}
std::size_t set_limit(const MetalCachePolicy& cache, std::size_t bytes) {
    return visit_cache(cache, [&](const auto& value) { return value->set_limit(bytes); });
}
void clear(const MetalCachePolicy& cache) {
    visit_cache(cache, [](const auto& value) { value->clear(); });
}
void preload_cache(const MetalCachePolicy& cache) {
    visit_cache(cache, [](const auto& value) { value->preload(); });
}
void drain_cache(const MetalCachePolicy& cache) {
    visit_cache(cache, [](const auto& value) { value->drain(); });
}
void require_metal(tensor::Device device) {
    if (device != tensor::Device(tensor::DeviceType::metal))
        throw std::invalid_argument("Metal cache requires Metal device 0");
}
} // namespace

void weights::prepare_experts(std::span<const tensor::Tensor> gate_up, const tensor::Tensor& down, std::int64_t top_k,
                              double limit) {
    if ((gate_up.size() != 1 && gate_up.size() != 2) || !down || down.dim() != 3 || top_k <= 0 ||
        !std::isfinite(limit) || limit < 0)
        throw std::invalid_argument("incomplete Metal routed expert bank");
    for (const auto& bank : gate_up)
        if (!bank || bank.dim() != 3 || !bank.is_metal() || bank.size(0) != down.size(0))
            throw std::invalid_argument("invalid Metal routed expert bank");
    if (!down.is_metal() || down.size(1) <= 0 || down.size(2) <= 0 ||
        (gate_up.size() == 1 ? gate_up[0].size(1) != 2 * down.size(2)
                             : gate_up[0].size(1) != down.size(2) || gate_up[1].size(1) != down.size(2)) ||
        gate_up[0].size(2) <= 0)
        throw std::invalid_argument("invalid Metal routed expert bank geometry");
    const auto* gate = gate_up.front().representation<metal::ExpertBank>();
    const auto* up = gate_up.size() == 2 ? gate_up.back().representation<metal::ExpertBank>() : nullptr;
    const auto* down_bank = down.representation<metal::ExpertBank>();
    if (!gate && !up && !down_bank)
        return;
    const bool combined = gate_up.size() == 1 && gate && gate->role() == metal::ExpertRole::gate_up;
    if (!gate || !down_bank || down_bank->role() != metal::ExpertRole::down || gate->cache() != down_bank->cache() ||
        gate->layer() != down_bank->layer() ||
        (!combined && (!up || gate->role() != metal::ExpertRole::gate || up->role() != metal::ExpertRole::up ||
                       gate->cache() != up->cache() || gate->layer() != up->layer())))
        throw std::invalid_argument("incompatible Metal expert cache banks");
    std::visit(
        [&](const auto& cache) {
            cache->validate_layer(gate->layer(), static_cast<int>(down.size(0)),
                                  static_cast<int>(gate_up.front().size(2)), static_cast<int>(down.size(2)));
            cache->prepare_layer(gate->layer(), static_cast<int>(top_k), static_cast<float>(limit));
        },
        gate->cache());
}

Residency::Residency() : data_(std::make_unique<Resources>()) {}

void Residency::register_dense(const std::shared_ptr<DenseProjections>&) {}
bool Residency::has_dense_projections() const noexcept { return false; }
bool Residency::has_borrowed_dense() const noexcept { return false; }
std::size_t Residency::borrowed_dense_bytes(tensor::Device, std::uint64_t) const noexcept { return 0; }
std::uint64_t Residency::dense_bytes_borrowed() const noexcept { return 0; }
void Residency::borrow_dense(tensor::Device, std::size_t, std::size_t, const std::function<void(std::size_t)>&,
                             const std::filesystem::path&) {}
void Residency::restore_dense(tensor::Device, std::size_t, std::uint64_t) {}
Residency::~Residency() {
    try {
        retire();
    } catch (...) {
        std::terminate();
    }
}
void Residency::begin_load(bool) {
    retire();
    data_->owner = &metal::Executor::current();
}
void Residency::configure(std::size_t bytes, const CachePolicy& policy, bool preload, const std::string& profile_path) {
    if (!bytes)
        throw std::invalid_argument("Metal expert cache budget must be nonzero");
    if (!profile_path.empty())
        throw std::invalid_argument("Metal expert cache profiles are not supported");
    if (!data_->groups.empty())
        throw std::logic_error("cannot configure an active Metal expert cache");
    data_->configured = bytes;
    data_->policy = policy;
    data_->preload = preload;
}
std::size_t Residency::budget() const {
    if (data_->configured)
        return *data_->configured;
    std::size_t total = 0;
    for (const auto& group : data_->groups)
        total = add(total, group.limit);
    return total;
}
std::size_t Residency::minimum() const {
    std::size_t total = 0;
    for (const auto& group : data_->groups)
        total = add(total, group.minimum);
    return total;
}
bool Residency::empty() const { return data_->groups.empty(); }
std::vector<std::pair<std::string, double>> Residency::metrics() const {
    std::size_t bytes = 0;
    std::uint64_t hits = 0, misses = 0, evictions = 0, read = 0, calls = 0;
    for (const auto& group : data_->groups) {
        bytes = add(bytes, resident(group.cache));
        visit_cache(group.cache, [&](const auto& cache) {
            {
                const auto stats = cache->stats();
                hits += stats.hits;
                misses += stats.misses;
                evictions += stats.evictions;
                read += stats.bytes_read;
                calls += stats.read_calls;
            }
        });
    }
    return {{"resident_expert_cache_bytes", double(bytes)},
            {"expert_cache_budget_bytes", double(budget())},
            {"expert_cache_hits", double(hits)},
            {"expert_cache_misses", double(misses)},
            {"expert_cache_evictions", double(evictions)},
            {"ssd_expert_bytes_read", double(read)},
            {"ssd_expert_read_count", double(calls)}};
}
void Residency::report(std::ostream& output) const {
    for (const auto& [name, value] : metrics())
        output << name << '=' << value << ' ';
    output << '\n';
}
Residency::Activity Residency::activity() const {
    std::uint64_t bytes = 0;
    for (const auto& group : data_->groups)
        visit_cache(group.cache, [&](const auto& cache) { bytes += cache->stats().bytes_read; });
    return {bytes, 0};
}
Residency::Routing Residency::routing() const { return {}; }
bool Residency::has_full_routed_residency() const { return false; }
RoutedTimings Residency::routed_timings() const { return {}; }
ExpertActivitySnapshot Residency::expert_activity() const {
    ExpertActivitySnapshot result;
    for (const auto& group : data_->groups) {
        auto rows = visit_cache(group.cache, [](const auto& value) { return value->expert_activity(); });
        for (std::size_t i = 0; i < rows.size(); ++i) {
            // Residency slots are sorted by tensor prefix, not by model layer.
            if (group.layer_ids[i] < 0)
                continue;
            rows[i].id = group.prefixes[i];
            rows[i].layer = group.layer_ids[i];
            result.push_back(std::move(rows[i]));
        }
    }
    return result;
}
bool Residency::needs_finalize() const { return false; }
void Residency::finalize(std::size_t, std::size_t) {}
Residency::PrefillBudget Residency::prefill_budget(bool) const { return {}; }
Residency::PrefillReservation::PrefillReservation(Residency&, tensor::Device, std::size_t) {}
Residency::PrefillReservation::~PrefillReservation() = default;

void Residency::resize(std::size_t bytes) {
    if (data_->groups.empty()) {
        data_->configured = bytes;
        return;
    }
    auto minimum_bytes = minimum();
    if (bytes < minimum_bytes)
        throw std::invalid_argument("Metal expert cache budget is below its minimum");
    std::vector<std::size_t> next;
    next.reserve(data_->groups.size());
    for (const auto& group : data_->groups)
        next.push_back(group.minimum);
    auto remaining = bytes - minimum_bytes;
    constexpr bool has_mfe = false;
    if (has_mfe) {
        // MFE has no truthful static maximum. Fixed pools keep their real
        // minimum; the remaining configured budget is its physical ceiling.
        for (std::size_t i = 0; i < data_->groups.size(); ++i) {
        }
    } else {
        std::size_t total_room = 0;
        for (const auto& group : data_->groups)
            total_room = add(total_room, group.maximum - group.minimum);
        const auto distributable = std::min(remaining, total_room);
        if (total_room)
            for (std::size_t i = 0; i < data_->groups.size(); ++i) {
                const auto room = data_->groups[i].maximum - next[i];
                const auto grant = std::min(
                    room, static_cast<std::size_t>(static_cast<long double>(distributable) * room / total_room));
                next[i] += grant;
                remaining -= grant;
            }
        for (std::size_t i = 0; i < data_->groups.size() && remaining; ++i) {
            const auto room = data_->groups[i].maximum - next[i];
            const auto grant = std::min(room, remaining);
            next[i] += grant;
            remaining -= grant;
        }
    }
    std::vector<std::size_t> previous;
    previous.reserve(data_->groups.size());
    for (const auto& group : data_->groups)
        previous.push_back(group.limit);
    try {
        for (std::size_t i = 0; i < next.size(); ++i)
            if (next[i] < previous[i])
                set_limit(data_->groups[i].cache, next[i]);
        for (std::size_t i = 0; i < next.size(); ++i)
            if (next[i] > previous[i])
                set_limit(data_->groups[i].cache, next[i]);
    } catch (...) {
        const auto failure = std::current_exception();
        for (std::size_t i = 0; i < previous.size(); ++i)
            try {
                if (limit(data_->groups[i].cache) != previous[i])
                    set_limit(data_->groups[i].cache, previous[i]);
            } catch (...) {
            }
        for (auto& group : data_->groups)
            group.limit = limit(group.cache);
        std::rethrow_exception(failure);
    }
    for (std::size_t i = 0; i < next.size(); ++i) {
        data_->groups[i].limit = next[i];
    }
    data_->configured = bytes;
}
std::size_t Residency::Resources::shrink_experts(Residency& owner, std::size_t bytes) {
    const auto floor = owner.minimum();
    std::size_t current = 0;
    for (const auto& group : groups)
        current = add(current, group.limit);
    if (!bytes || current <= floor)
        return 0;
    std::size_t before = 0;
    for (const auto& group : groups)
        before = add(before, resident(group.cache));
    const auto previous = configured;
    owner.resize(current - std::min(bytes, current - floor));
    configured = previous;
    std::size_t after = 0;
    for (const auto& group : groups)
        after = add(after, resident(group.cache));
    return before > after ? before - after : 0;
}
std::size_t Residency::reserve(std::size_t bytes) {
    if (!bytes)
        return 0;
    // This is a free host memory target. Even a few bytes of session
    // metadata would otherwise switch a full GGUF bank to streaming.
    if (memory::sample_host_memory().headroom() >= bytes)
        return 0;
    memory::reclaim_host(bytes);
    if (data_->groups.empty())
        return 0;
    const auto available = memory::sample_host_memory().headroom();
    return available >= bytes ? 0 : data_->shrink_experts(*this, bytes - available);
}
std::size_t Residency::reclaim_host_duplicates(std::size_t) { return 0; }
std::size_t Residency::reserve_host_capacity(std::size_t bytes) { return reserve(bytes); }
void Residency::share_host(std::size_t) {}
void Residency::workspace(std::size_t bytes) {
    // A predictor can request a loan while its own execution scope is active.
    auto* owner = data_->owner;
    if (owner && owner->budget()) {
        auto scope = owner->enter();
        owner->budget()->reclaim(bytes);
    }
}
void Residency::release_workspace(std::size_t bytes, const char*) {
    if (bytes == std::numeric_limits<std::size_t>::max())
        return;
    // Explicit device pressure can exist despite ample host headroom.
    memory::reclaim_host(bytes);
    data_->shrink_experts(*this, bytes);
}
void Residency::clear_workspace() noexcept {}
void Residency::drain() const {
    if (data_->groups.empty())
        return;
    for (const auto& group : data_->groups)
        drain_cache(group.cache);
    mlx::core::synchronize();
}
void Residency::finish_exchange() const { drain(); }
void Residency::admit_routes(tensor::Device, bool) {}
void Residency::finish_route_admission() const {}
void Residency::schedule_route_admission(tensor::Device) {}
void Residency::retire_prefill() { drain(); }
void Residency::discard_prefill() {}
void Residency::settle() { drain(); }
void Residency::request(bool) { drain(); }
std::size_t Residency::storage_workspace_reserve() const { return 0; }
bool Residency::lend_decode_storage(std::size_t) { return false; }
void Residency::prepare(Stage, tensor::Device device, const weights::Source*, std::optional<std::size_t>) {
    require_metal(device);
}
void Residency::trace(const char*, bool wait, const weights::Source*) {
    if (wait)
        drain();
}
void Residency::retire_decode() { drain(); }
void Residency::retire() {
    drain();
    for (const auto& group : data_->groups)
        clear(group.cache);
    data_->groups.clear();
    data_->owner = nullptr;
    data_->source = nullptr;
    data_->ready = false;
    data_->configured.reset();
}
void Residency::reset() noexcept {
    try {
        retire();
    } catch (...) { /* Keep groups alive until an explicit drain or destruction. */
    }
}

// Metal expert caches own their pooled storage and do not lend it as KV or
// prefill workspace. An empty region/loan reports that no storage was lent.
struct KvRegion::Impl {};
KvRegion::KvRegion() noexcept = default;
KvRegion::KvRegion(KvRegion&&) noexcept = default;
KvRegion& KvRegion::operator=(KvRegion&&) = default;
KvRegion::~KvRegion() noexcept = default;
void KvRegion::reset() { impl_.reset(); }
void KvRegion::advance(std::int64_t) {}
void KvRegion::protect(std::int64_t) {}
std::size_t KvRegion::bytes() const { return 0; }
bool Residency::supports_graph_residency_restore(tensor::Device) const { return false; }
bool Residency::reserve_graph_residency(tensor::Device device, std::size_t, std::size_t) {
    require_metal(device);
    return false;
}
struct Residency::PinnedRecovery::Impl {};
Residency::PinnedRecovery::PinnedRecovery(Residency&, tensor::Device) {}
Residency::PinnedRecovery::~PinnedRecovery() = default;
std::size_t Residency::reclaim_host_pinning(std::size_t) { return 0; }

void Residency::reserve_host_pinning(tensor::Device, std::size_t pending) {
    if (pending)
        throw std::invalid_argument("Metal Graph storage does not use CUDA host pinning");
}
bool Residency::restore_graph_residency(tensor::Device device, std::size_t) {
    require_metal(device);
    return false;
}
void Residency::prepare_kv() {}
KvRegion Residency::lend_kv(const tensor::Tensor&, std::int64_t, std::size_t, bool, std::int64_t) { return {}; }
KvRegion Residency::lend_kv(const tensor::Tensor&) { return {}; }
void Residency::commit_kv() {}
void Residency::protect_kv(std::int64_t) {}
Residency::KvMetrics Residency::kv_metrics() const { return {}; }

struct Loan::Impl {
    Residency& cache;
};
Loan::Loan(Residency& cache) { cache.lend(*this); }
Loan::Loan(Residency& cache, std::size_t bytes) : Loan(cache) { begin(bytes); }
Loan::~Loan() = default;
void Residency::lend(Loan& loan) { loan.impl_ = std::make_unique<Loan::Impl>(Loan::Impl{*this}); }
std::size_t Loan::begin(std::size_t bytes, bool, std::size_t) {
    impl_->cache.workspace(bytes);
    return 0;
}
std::size_t Loan::predictor(std::size_t bytes) {
    impl_->cache.workspace(bytes);
    return 0;
}
std::size_t Loan::transfer_bytes() const { return 0; }
void Loan::suspend() {}
bool Loan::resume() { return false; }
void Loan::transfer_to_current(bool) {}
void Loan::set_route_hint(const std::shared_ptr<RoutedWeightPool>&, std::shared_ptr<const PrefillRouteJournal>) {}
void Loan::finish() {}
void Loan::finish(tensor::Tensor& output) {
    tensor::Tensor* slot = &output;
    finish(std::span<tensor::Tensor* const>(&slot, 1));
}
void Loan::finish(std::span<tensor::Tensor* const> outputs) { detach(outputs); }
void Loan::detach(std::span<tensor::Tensor* const> outputs) {
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (!outputs[i])
            throw std::invalid_argument("loan output slot is null");
        for (std::size_t j = 0; j < i; ++j)
            if (outputs[i] == outputs[j])
                throw std::invalid_argument("duplicate loan output slot");
    }
}

struct Residency::Routes::Impl {};
Residency::Routes::Routes() noexcept = default;
Residency::Routes::Routes(Routes&&) noexcept = default;
Residency::Routes::~Routes() = default;
void Residency::Routes::begin(Residency&, int) {}
void Residency::Routes::begin_prefill(Residency&, int) {}
bool Residency::Routes::begin_prefill(Residency&, std::span<const int>) { return false; }
void Residency::Routes::inherit_prefill_displacements(Routes&) noexcept {}
void Residency::Routes::detach_prefill() noexcept {}
void Residency::Routes::finish_loan(Loan& loan) const { loan.finish(); }
void Residency::Routes::finish_prefill(bool) {}
void Residency::Routes::finish_prefill(std::span<const std::uint8_t>) {}
void Residency::Routes::resolve(int, bool) {}
void Residency::Routes::resolve(std::span<const std::uint8_t>) {}

struct Residency::Warmup::Impl {
    Residency& cache;
};
Residency::Warmup::Warmup(Residency& cache, bool) : impl_(std::make_unique<Impl>(Impl{cache})) {}
Residency::Warmup::~Warmup() = default;
void Residency::Warmup::drain() { impl_->cache.drain(); }
void Residency::Warmup::release(tensor::Device device, bool) {
    require_metal(device);
    drain();
}

struct Residency::Priority::Impl {};
Residency::Priority::Priority(Residency&, int, int) : impl_(std::make_unique<Impl>()) {}
Residency::Priority::~Priority() = default;
void Residency::Priority::finish() {}

tensor::Tensor Residency::experts(const weights::Source& source, const std::string& name, int layer,
                                  const std::string&) {
    const auto& record = weights::require_tensor(source, name);
    using metal::ExpertRole;
    ExpertRole kind = ExpertRole::gate;
    std::string prefix;
    for (const auto& [suffix_role, value] :
         std::array{std::pair{"gate", ExpertRole::gate}, std::pair{"up", ExpertRole::up},
                    std::pair{"down", ExpertRole::down}, std::pair{"gate_up", ExpertRole::gate_up}}) {
        const auto suffix = std::string(".mlp.experts.") + suffix_role + ".weight";
        if (!name.ends_with(suffix))
            continue;
        prefix = name.substr(0, name.size() - suffix.size());
        kind = value;
        break;
    }
    if (prefix.empty())
        throw std::invalid_argument("unexpected Metal expert bank name: " + name);
    if (data_->source && data_->source != &source)
        throw std::invalid_argument("Metal expert cache belongs to a different source");

    if (!data_->source) {
        enum class Format { tq, gguf, affine };
        const auto classify = [](const std::string& dtype) -> std::optional<Format> {
            if (dtype == "TQ")
                return Format::tq;
            if (dtype.compare(0, 5, "GGUF_") == 0)
                return Format::gguf;
            if (dtype == "MLX-AFFINE")
                return Format::affine;
            return std::nullopt;
        };
        std::map<Format, std::vector<std::string>> prefixes;
        constexpr bool has_mfe = false;
        const std::string gate_suffix = ".mlp.experts.gate.weight";
        const std::string combined_suffix = ".mlp.experts.gate_up.weight";
        for (const auto& tensor : source.tensors()) {
            const bool combined = tensor.name.ends_with(combined_suffix);
            const auto& suffix = combined ? combined_suffix : gate_suffix;
            if (tensor.name.size() <= suffix.size() || !tensor.name.ends_with(suffix))
                continue;
            if (tensor.dtype == "F32" || tensor.dtype == "F16" || tensor.dtype == "BF16")
                continue;
            const auto base = tensor.name.substr(0, tensor.name.size() - suffix.size());
            const auto format = classify(tensor.dtype);
            if (!format)
                continue;
            if (combined && *format != Format::gguf)
                throw std::invalid_argument("combined Metal expert banks require GGUF storage");
            if (combined && (source.find_tensor(base + ".mlp.experts.gate.weight") ||
                             source.find_tensor(base + ".mlp.experts.up.weight")))
                throw std::invalid_argument("ambiguous Metal expert Gate/Up banks: " + base);
            const auto& up = combined ? tensor : weights::require_tensor(source, base + ".mlp.experts.up.weight");
            const auto& down = weights::require_tensor(source, base + ".mlp.experts.down.weight");
            if (classify(up.dtype) != format || classify(down.dtype) != format)
                throw std::invalid_argument("Metal expert banks use incompatible formats: " + base);
            prefixes[*format].push_back(base);
        }
        using TqPlan = metal::MlxTqExpertCache::Plan;
        using GgufPlan = metal::MlxGgufExpertCache::Plan;
        using AffinePlan = metal::MlxAffineExpertCache::Plan;
        struct Pending {
            Format format;
            std::vector<std::string> prefixes;
            std::size_t minimum, maximum, limit;
            std::variant<TqPlan, GgufPlan, AffinePlan> plan;
        };
        std::vector<Pending> pending;
        std::size_t total_minimum = 0, total_maximum = 0;
        for (auto& [format, names] : prefixes) {
            std::sort(names.begin(), names.end());
            if (format == Format::tq) {
                auto plan = metal::MlxTqExpertCache::plan(source, names, data_->policy.io_workers);
                const auto low = plan.minimum(), high = plan.maximum();
                pending.push_back({format, std::move(names), low, high, low, std::move(plan)});
            } else if (format == Format::gguf) {
                auto plan = metal::MlxGgufExpertCache::plan(source, names);
                const auto low = plan.minimum(), high = plan.capacity();
                pending.push_back({format, std::move(names), low, high, low, std::move(plan)});
            } else {
                auto plan = metal::MlxAffineExpertCache::plan(source, names);
                const auto low = plan.minimum(), high = plan.capacity();
                pending.push_back({format, std::move(names), low, high, low, std::move(plan)});
            }
            total_minimum = add(total_minimum, pending.back().minimum);
            total_maximum = add(total_maximum, pending.back().maximum);
        }
        const auto budget = data_->configured.value_or(total_maximum);
        if (budget < total_minimum)
            throw std::invalid_argument("Metal expert cache budget is below its minimum");
        if (!has_mfe) {
            auto remaining = budget - total_minimum;
            const auto room = total_maximum - total_minimum;
            const auto distributable = std::min(remaining, room);
            if (room)
                for (auto& group : pending) {
                    const auto available = group.maximum - group.minimum;
                    const auto grant =
                        std::min(available,
                                 static_cast<std::size_t>(static_cast<long double>(distributable) * available / room));
                    group.limit += grant;
                    remaining -= grant;
                }
            for (auto& group : pending) {
                const auto grant = std::min(remaining, group.maximum - group.limit);
                group.limit += grant;
                remaining -= grant;
            }
        }
        std::vector<Resources::Group> prepared;
        prepared.reserve(pending.size() + (has_mfe ? 1 : 0));
        for (auto& item : pending) {
            metal::ExpertCache cache;
            if (item.format == Format::tq) {
                // TQ cache reports its own metadata and pooled storage. Keep
                // those buffers out of the ordinary model-weight ledger.
                Memory cache_memory;
                LoadScope cache_scope(cache_memory);
                auto tq = std::make_shared<metal::MlxTqExpertCache>(std::move(std::get<TqPlan>(item.plan)), item.limit);
                item.minimum = tq->minimum();
                item.maximum = tq->maximum();
                cache = std::move(tq);
            } else if (item.format == Format::gguf)
                cache = std::shared_ptr<metal::MlxPackedExpertCache>(std::make_shared<metal::MlxGgufExpertCache>(
                    std::move(std::get<GgufPlan>(item.plan)), item.limit, data_->policy.io_workers));
            else
                cache = std::shared_ptr<metal::MlxPackedExpertCache>(std::make_shared<metal::MlxAffineExpertCache>(
                    std::move(std::get<AffinePlan>(item.plan)), item.limit, data_->policy.io_workers));
            std::vector<int> layer_ids(item.prefixes.size(), -1);
            prepared.push_back({std::move(cache), std::move(item.prefixes), std::move(layer_ids), item.minimum,
                                item.maximum, item.limit});
        }
        data_->groups = std::move(prepared);
        data_->source = &source;
        const auto configured = data_->configured;
        resize(budget);
        data_->configured = configured;
    }
    if (!data_->ready) {
        std::size_t full = 0;
        for (const auto& group : data_->groups)
            full = add(full, group.maximum);
        if (data_->preload && budget() < full)
            throw std::invalid_argument("Metal expert preload requires the complete cache budget");
        for (const auto& group : data_->groups) {
            if (data_->preload || group.limit >= group.maximum)
                preload_cache(group.cache);
        }
        data_->ready = true;
    }
    std::vector<std::int64_t> shape;
    if (record.dtype == "TQ")
        shape = weights::tq_shape(source, name);
    else if (record.shape)
        shape = *record.shape;
    else if (record.dtype == "MLX-AFFINE") {
        const auto header = source.read(name, 0, 8);
        const auto bytes = encoding::MlxAffineLayout::prefix_size(header.data(), header.size());
        const auto full = source.read(name, 0, bytes);
        shape = encoding::MlxAffineLayout::parse(full.data(), full.size()).shape;
    }
    if (shape.size() != 3)
        throw std::invalid_argument("Metal expert bank requires rank-3 geometry: " + name);
    for (auto& group : data_->groups) {
        const auto found = std::lower_bound(group.prefixes.begin(), group.prefixes.end(), prefix);
        if (found == group.prefixes.end() || *found != prefix)
            continue;
        const auto index = static_cast<std::size_t>(found - group.prefixes.begin());
        if (layer >= 0)
            group.layer_ids[index] = layer;
        return std::make_shared<metal::ExpertBank>(group.cache, index, kind,
                                                   std::array<std::int64_t, 3>{shape[0], shape[1], shape[2]});
    }
    throw std::invalid_argument("Metal expert cache has no bank: " + name);
}

} // namespace tyloi
