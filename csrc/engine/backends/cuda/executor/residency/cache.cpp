#include "engine/weights/moe/lru.h"
#include "engine/residency.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/weights/loader.h"
#include "engine/memory/host.h"
#include "engine/weights/moe/metrics.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/executor/residency/host.h"
#include "engine/backends/cuda/executor/residency/host/sources.h"
#include "engine/backends/cuda/executor/residency/eviction.h"
#include "engine/backends/cuda/executor/residency/admission_support.h"
#include "engine/backends/cuda/executor/residency/admission_exchange.h"
#include "engine/backends/cuda/executor/residency/admission_plan.h"
#include "engine/backends/cuda/executor/residency/workspace_scan.h"
#include "engine/backends/cuda/executor/residency/workspace_transfer.h"
#include "engine/backends/cuda/executor/residency/prefill_admission.h"
#include "engine/generation/prefill/budget.h"

#include "engine/error.h"
#include "engine/memory/parallel.h"
#include "engine/backends/cuda/executor/graph/routed_profile.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/weights/memory.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/dma_batch.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/routed_groups.h"
#include "engine/backends/cuda/executor/residency/prepare/prefill_uploads.h"
#include "engine/weights/moe/cost.h"
#include "engine/backends/cuda/executor/residency/startup.h"
#include "engine/backends/cuda/executor/residency/upload_slots.h"
#include "engine/weights/source/source.h"

#include <algorithm>
#include <cassert>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <exception>
#include <functional>
#include <iterator>
#include <map>
#include <unordered_set>

namespace tyloi::weights {
namespace {

constexpr std::size_t upload_packet_limit = std::size_t(64) << 20;
constexpr auto host_reserve = routed_host_reserve;

constexpr auto idle_pinned_block = [](const auto& image) -> const MoePinnedExpertArena::Block* {
    if (!image->mapped || image.use_count() != 1 || image->tensor.storage().use_count() != 1)
        return nullptr;
    const auto& owner = image->tensor.storage()->owner;
    return owner.use_count() == 1 ? static_cast<const MoePinnedExpertArena::Block*>(owner.get()) : nullptr;
};

void read_routed_images(const source::Source::TensorReader& read, const source::Source::TensorBatchReader& batch,
                        const std::vector<ReadSpan>& ranges, bool bulk) {
    // The retained image owns the copied bytes. Release the file working set
    // so it cannot compete with the bounded RAM cache for capacity.
    const MappedPrefetchScope copied(bulk, true);
    if (batch)
        batch(ranges);
    else
        for (const auto& range : ranges)
            read(range.offset, range.destination, range.size);
}

struct AdmissibleBanks {
    std::array<const RoutedExpertBank*, 3> images{};
    std::size_t count = 0;
    explicit AdmissibleBanks(RoutedBanks banks) {
        for (const auto* bank : banks) {
            if (bank->host_only() || bank->resident.defined() ||
                std::any_of(images.begin(), images.begin() + count,
                            [&](const auto* existing) { return existing->source_id == bank->source_id; }))
                continue;
            images[count++] = bank;
        }
    }
    RoutedBanks view() const { return std::span{images}.first(count); }
};

DenseTensor mapped_expert_tensor(std::shared_ptr<MoePinnedExpertArena::Block> block, std::size_t bytes) {
    auto storage = std::make_shared<TensorStorage>();
    storage->base = block->data();
    storage->bytes = bytes;
    storage->device = Device(kCPU);
    storage->pinned = true;
    storage->owner = std::move(block);
    const auto view =
        make_contiguous_view(storage->base, std::array{static_cast<std::int64_t>(bytes)}, kUInt8, storage->device);
    return DenseTensor(std::move(storage), view);
}

} // namespace

struct RoutedExpertCache::WorkspaceImages {
    using Image = RoutedWorkspaceImage<std::uint64_t, DeviceImage>;
    std::vector<Image> images;
    std::vector<std::pair<std::uint64_t, std::size_t>> index;
    const Image* find(std::uint64_t key) const {
        const auto found = std::lower_bound(index.begin(), index.end(), key,
                                            [](const auto& entry, auto value) { return entry.first < value; });
        return found != index.end() && found->first == key ? &images[found->second] : nullptr;
    }
};

struct RoutedExpertCache::Routes {
    struct Bundle {
        std::array<std::uint32_t, 3> sources;
        std::size_t first, count;
        std::array<std::uint32_t, 3> identity;
    };
    std::optional<std::size_t> register_bundle(RoutedBanks banks);
    engine::RouteHistory history{{}, engine::RouteHistory::HeatMode::count, engine::expert_usage_retention};
    std::vector<Bundle> bundles;
    std::unordered_set<std::uint32_t> bundle_sources;
    std::map<std::pair<bool, std::array<std::uint32_t, 3>>, std::size_t> bundle_index;
    std::vector<ExpertRetention> experts;
    std::vector<Lru<std::uint64_t, DeviceImage>::Touch> recency;
    std::vector<std::int32_t> observation_ids;
    RoutedAdmission admission;
    ExpertRetentionIndex retained;
};

struct RoutedExpertCache::AdmissionChanges {
    struct Victim {
        std::uint64_t key;
        DeviceImage image;
        std::size_t bytes;
    };
    RoutedExpertCache& cache;
    std::vector<Victim> victims;
    std::vector<std::uint64_t> inserted;

    void publish(std::span<const RoutedAdmission::Change> changes) {
        victims.clear();
        inserted.clear();
        cache.device_.reserve_entries(cache.device_.entries().size() + changes.size());
        victims.reserve(changes.size());
        inserted.reserve(changes.size());
        for (const auto& change : changes)
            if (change.outgoing) {
                const auto& entry = cache.device_.entries().at(change.outgoing);
                victims.push_back({change.outgoing, entry.value, entry.bytes});
                // Admission already owns each outgoing backup before publication.
                cache.evict_device(change.outgoing, false, nullptr, false);
            }
        for (const auto& change : changes) {
            auto source = std::static_pointer_cast<const HostImage>(change.source);
            auto target = change.target.narrow(0, 0, source->tensor.nbytes());
            auto completion = std::make_shared<UploadCompletion>(UploadCompletion{{}, change.ready});
            const auto charge = change.charge ? change.charge : change.capacity;
            cache.device_.put(change.incoming,
                              DeviceImage{std::move(target), std::move(completion), change.target.nbytes()}, charge);
            inserted.push_back(change.incoming);
            cache.record_resident_change(change.incoming);
        }
    }

    void rollback() {
        for (const auto key : inserted)
            cache.evict_device(key, false, nullptr, false);
        for (auto& [key, image, bytes] : victims) {
            cache.device_.put(key, std::move(image), bytes);
            cache.record_resident_change(key);
        }
    }
};

std::optional<std::size_t> RoutedExpertCache::Routes::register_bundle(RoutedBanks banks) {
    if (banks.empty() || !banks.front())
        return std::nullopt;
    std::array<std::uint32_t, 3> sources{}, identity{};
    const auto count = std::size_t(banks.front()->experts);
    const auto device = banks.front()->target;
    for (const auto* bank : banks)
        if (!bank || !bank->valid() || bank->target != device || std::size_t(bank->experts) != count)
            return std::nullopt;
    std::size_t identities = 0;
    bool host_only = false;
    for (const auto* bank : banks) {
        host_only |= bank->host_only();
        if (std::find(identity.begin(), identity.end(), bank->source_id) == identity.end())
            identity[identities++] = bank->source_id;
    }
    const AdmissibleBanks streamed(banks);
    banks = streamed.view();
    if (banks.empty() && !host_only)
        return std::nullopt;
    for (std::size_t i = 0; i < banks.size(); ++i)
        sources[i] = banks[i]->source_id;
    auto keys = sources.front() ? sources : identity;
    std::sort(keys.begin(), keys.end());
    const auto key = std::pair{sources.front() != 0, keys};
    if (const auto found = bundle_index.find(key); found != bundle_index.end())
        return found->second;
    for (const auto source : sources)
        if (source && bundle_sources.contains(source))
            return std::nullopt;
    bundles.reserve(bundles.size() + 1);
    experts.reserve(experts.size() + count);
    retained.reserve(sources);
    history.add_bundle({static_cast<int>(count), true});
    bundles.push_back({sources, experts.size(), count, identity});
    bundle_index.emplace(key, bundles.size() - 1);
    for (const auto source : sources)
        if (source)
            bundle_sources.insert(source);
    admission.invalidate();
    for (std::size_t expert = 0; expert < count; ++expert) {
        std::size_t bytes = 0;
        for (std::size_t role = 0; role < banks.size(); ++role)
            if (sources[role])
                bytes = engine::prefill_budget_add(bytes, banks[role]->bytes(expert));
        experts.push_back({(std::uint64_t(sources.front() ? sources.front() : identity.front()) << 32) | expert,
                           device.index, bytes, 0, false});
    }
    retained.bind(sources, bundles.back().first, count);
    return bundles.size() - 1;
}

RoutedExpertCache::HostImage::HostImage(DenseTensor value, std::shared_ptr<std::atomic_size_t> counter,
                                        const std::byte* alias)
    : tensor(std::move(value)), mapped(alias), physical(std::move(counter)) {
    if (!mapped)
        physical->fetch_add(tensor.nbytes(), std::memory_order_relaxed);
}

RoutedExpertCache::HostImage::~HostImage() {
    const auto bytes = tensor.nbytes();
    tensor = {};
    if (!mapped)
        physical->fetch_sub(bytes, std::memory_order_relaxed);
}

std::shared_ptr<RoutedExpertCache::HostImage> RoutedExpertCache::allocate_host_image(Device device, std::size_t bytes,
                                                                                     HostPin pin, bool locked) {
    const cuda::PinnedReclaimPause optional_cache;
    std::shared_ptr<MoePinnedExpertArena::Block> block;
    if (pinned_ && pin != HostPin::none) {
        std::unique_lock lock(mutex_, std::defer_lock);
        if (!locked)
            lock.lock();
        auto* profile = active_host_allocation_profile;
        const auto started = profile ? HostAllocationClock::now() : HostAllocationClock::time_point{};
        block = pinned_->allocate(device.index, bytes, *host_.limit(), host_limit_, pin == HostPin::grow);
        if (profile) {
            profile->pinned_ms +=
                std::chrono::duration<double, std::milli>(HostAllocationClock::now() - started).count();
            ++profile->pinned_calls;
        }
    }
    if (!block) {
        auto tensor = cuda::empty({static_cast<std::int64_t>(bytes)}, TensorOptions{}.device(kCPU).dtype(kUInt8));
        auto* profile = active_host_allocation_profile;
        const auto started = profile ? HostAllocationClock::now() : HostAllocationClock::time_point{};
        auto image = std::make_shared<HostImage>(std::move(tensor), host_physical_);
        if (profile) {
            profile->owner_ms +=
                std::chrono::duration<double, std::milli>(HostAllocationClock::now() - started).count();
            ++profile->owner_calls;
        }
        return image;
    }
    const auto* alias = reinterpret_cast<const std::byte*>(block->mapped_data());
    auto* profile = active_host_allocation_profile;
    const auto started = profile ? HostAllocationClock::now() : HostAllocationClock::time_point{};
    auto image = std::make_shared<HostImage>(mapped_expert_tensor(std::move(block), bytes), host_physical_, alias);
    if (profile) {
        profile->owner_ms += std::chrono::duration<double, std::milli>(HostAllocationClock::now() - started).count();
        ++profile->owner_calls;
    }
    return image;
}

bool RoutedExpertCache::UploadCompletion::pending(bool query, bool consumer) {
    // Callers hold the cache mutex. Every image from this packet shares this
    // state, so completed copies never add another CUDA Event dependency.
    if (query && ready && ready->ready())
        ready.reset();
    if (query && exchange && ((consumer && exchange->landed()) || exchange->ready()))
        exchange.reset();
    return bool(ready || exchange);
}

bool RoutedExpertCache::Upload::idle() const { return (!ready || ready->ready()) && (!exchange || exchange->ready()); }

void RoutedExpertCache::Upload::wait() const {
    if (ready)
        ready->synchronize();
    if (exchange)
        exchange->wait_recorded().synchronize();
}

RoutedExpertCache::RoutedExpertCache(std::size_t device_bytes, std::size_t host_bytes, std::size_t host_limit)
    : prefill_packets_(std::make_unique<PrefillHostPackets>()),
      pinned_(cuda::options::moe_direct_ram() ? std::make_unique<RoutedPinnedHost>() : nullptr),
      displaced_(std::make_unique<RoutedDisplacements>()), host_(routed_host_cache_budget(host_bytes, host_limit)),
      device_(device_bytes), host_limit_(host_limit), ordinary_host_budget_(*host_.limit()) {}

RoutedExpertCache::~RoutedExpertCache() {
    for (const auto& upload : staging_) {
        try {
            upload.wait();
        } catch (...) {
        }
    }
}

std::uint32_t RoutedExpertCache::register_source(const std::shared_ptr<RoutedExpertBank>& bank,
                                                 source::Source::TensorReader read,
                                                 source::Source::TensorBatchReader read_batch, bool permanent,
                                                 const std::function<void()>& prepare_views) {
    if (!bank || bank->source_id)
        throw std::invalid_argument("missing or already registered routed bank");
    bank->validate();
    permanent &= !bank->host_only();
    std::vector<std::shared_ptr<const HostImage>> fixed_host;
    std::size_t reserved_host = 0, host_budget_reduction = 0;
    try {
        if (bank->host_only()) {
            if (!read && !read_batch)
                throw std::invalid_argument("host-only expert images require a source reader");
            const auto bytes = bank->total_bytes();
            {
                std::lock_guard lock(mutex_);
                if (bytes > ordinary_host_budget_ - reserved_host_bytes_)
                    throw ResourceExhausted("host-only expert source exceeds the RAM budget: " + bank->name);
                if (source_registration_first_) {
                    const auto next = std::min(*host_.limit(), ordinary_host_budget_ - reserved_host_bytes_ - bytes);
                    reserve_distinct_routed_sources(host_, *host_.limit() - next, device_,
                                                    [](auto key) { return key; });
                    if (host_.used() > next)
                        throw ResourceExhausted("new host-only source cannot replace required RAM images: " +
                                                bank->name);
                }
                reserved_host_bytes_ += bytes;
                reserved_host = bytes;
                const auto previous_limit = *host_.limit();
                limit_routed_host(host_, std::min(*host_.limit(), ordinary_host_budget_ - reserved_host_bytes_),
                                  device_, [](auto key) { return key; });
                host_budget_reduction = previous_limit - *host_.limit();
            }
            // Register atomically: no source ID is visible until its complete RAM
            // backing and representation views are ready. Failed reads release it.
            reclaim_host(bytes, host_limit_);
            if (routed_host_headroom(host_limit_) < bytes)
                throw ResourceExhausted("insufficient RAM for host-only expert source: " + bank->name);
            fixed_host.reserve(bank->experts);
            const auto capacity = std::max(upload_packet_limit, bank->peak_bytes());
            for (std::int64_t first = 0; first < bank->experts;) {
                std::vector<ReadSpan> ranges;
                std::size_t used = 0;
                auto next = first;
                while (next < bank->experts && bank->bytes(next) <= capacity - used) {
                    auto image = allocate_host_image(bank->target, bank->bytes(next), HostPin::none);
                    ranges.push_back({bank->offset(next), image->tensor.data_ptr<std::byte>(), bank->bytes(next)});
                    fixed_host.push_back(std::move(image));
                    used += bank->bytes(next++);
                }
                read_routed_images(read, read_batch, ranges, true);
                first = next;
            }
            // The immutable RAM images now are the source. Retained readers are
            // unnecessary and may otherwise retain a second imported backing.
            read = {};
            read_batch = {};
        }
        if (permanent && !bank->resident.defined()) {
            if (!read && !read_batch)
                throw std::invalid_argument("resident expert images require a source reader");
            const cuda::DeviceGuard guard(bank->target.index);
            const tyloi::weights::AllocationScope weights;
            const cuda::ResidentAllocationScope fixed;
            auto storage = cuda::empty({static_cast<std::int64_t>(bank->total_bytes())},
                                       TensorOptions{}.device(bank->target).dtype(kUInt8));
            const auto capacity = std::min(bank->total_bytes(), std::max(upload_packet_limit, bank->peak_bytes()));
            auto host = cuda::empty({static_cast<std::int64_t>(capacity)}, TensorOptions{}.device(kCPU).dtype(kUInt8));
            for (std::int64_t first = 0; first < bank->experts;) {
                std::vector<ReadSpan> ranges;
                std::size_t bytes = 0;
                auto next = first;
                while (next < bank->experts && bank->bytes(next) <= capacity - bytes) {
                    ranges.push_back({bank->offset(next), host.data_ptr<std::byte>() + bytes, bank->bytes(next)});
                    bytes += bank->bytes(next++);
                }
                read_routed_images(read, read_batch, ranges, true);
                auto target = storage.narrow(0, bank->offset(first), bytes);
                cuda::copy_into(target, host.narrow(0, 0, bytes), false);
                first = next;
            }
            bank->resident = std::move(storage);
        }
        if (bank->resident.defined() && !bank->resident_addresses.defined()) {
            const cuda::DeviceGuard guard(bank->target.index);
            const tyloi::weights::AllocationScope weights;
            const cuda::ResidentAllocationScope fixed;
            auto addresses = cuda::empty({bank->experts}, TensorOptions{}.device(kCPU).dtype(kInt64));
            const auto base = reinterpret_cast<std::uintptr_t>(bank->resident.data_ptr());
            for (std::int64_t expert = 0; expert < bank->experts; ++expert)
                addresses.data_ptr<std::uint64_t>()[expert] = base + bank->offset(expert);
            bank->resident_addresses = addresses.to(bank->target);
        }
        // Representation views must be ready before source accounting is published.
        if (prepare_views)
            prepare_views();
        const bool resident = bank->resident.defined();
        const auto bytes = resident ? bank->resident.nbytes() : bank->total_bytes();
        std::size_t device_demand = 0;
        if (!resident && !bank->host_only())
            for (std::int64_t expert = 0; expert < bank->experts; ++expert)
                device_demand = engine::prefill_budget_add(device_demand, routed_upload_stride(bank->bytes(expert)));
        std::lock_guard lock(mutex_);
        auto& total = resident ? permanent_bytes_ : source_bytes_;
        if (sources_.size() == UINT32_MAX || bytes > SIZE_MAX - total || device_demand > SIZE_MAX - device_demand_)
            throw std::overflow_error("routed expert sources exceed cache limits");
        const auto images = device_demand ? std::size_t(bank->experts) : 0;
        const bool host_routes = !bank->resident_addresses.defined();
        sources_.push_back({.bank = bank,
                            .read = std::move(read),
                            .read_batch = std::move(read_batch),
                            .changed = std::vector<std::uint64_t>(std::size_t(bank->experts)),
                            .recency = std::vector<Lru<std::uint64_t, DeviceImage>::Lookup>(std::size_t(bank->experts)),
                            .fixed_host = std::move(fixed_host),
                            .source_bytes = resident ? 0 : bytes,
                            .permanent_bytes = resident ? bytes : 0,
                            .device_demand = device_demand,
                            .device_images = images,
                            .host_only_bytes = reserved_host,
                            .host_cap_reduction = host_budget_reduction,
                            .host_routes_required = host_routes});
        total += bytes;
        device_demand_ += device_demand;
        device_image_count_ += images;
        if (reserved_host) {
            host_only_bytes_ += reserved_host;
            fetched_ += reserved_host;
            reads_ += bank->experts;
            reserved_host = 0;
        }
        host_routes_required_ |= host_routes;
        return static_cast<std::uint32_t>(sources_.size());
    } catch (...) {
        fixed_host.clear();
        if (reserved_host) {
            std::lock_guard lock(mutex_);
            reserved_host_bytes_ -= reserved_host;
            host_.limit(std::min(ordinary_host_budget_ - reserved_host_bytes_, *host_.limit() + host_budget_reduction));
        }
        throw;
    }
}

std::size_t RoutedExpertCache::source_registration_count() const {
    std::lock_guard lock(mutex_);
    return sources_.size();
}

std::size_t RoutedExpertCache::begin_source_registration() {
    std::lock_guard lock(mutex_);
    if (source_registration_first_)
        throw std::logic_error("routed source registration is already active");
    source_registration_required_ = resident_required_;
    source_registration_first_ = sources_.size();
    return *source_registration_first_;
}

void RoutedExpertCache::commit_source_registration(std::size_t first, bool required, std::size_t workspace) {
    const bool trace = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
    const auto snapshot = [&] {
        std::array<std::size_t, 4> state{};
        {
            std::lock_guard lock(mutex_);
            state[0] = host_.used();
            state[2] = pinned_ ? pinned_->reserved_bytes() : 0;
            state[1] = host_physical_->load(std::memory_order_relaxed) + state[2];
        }
        state[3] = routed_host_headroom(host_limit_);
        return state;
    };
    const auto before = trace ? snapshot() : std::array<std::size_t, 4>{};
    std::vector<std::pair<Device, bool>> devices;
    {
        std::lock_guard lock(mutex_);
        if (source_registration_first_ != first)
            throw std::logic_error("routed source registration changed");
        for (std::size_t index = first; index < sources_.size(); ++index) {
            const auto bank = sources_[index].bank.lock();
            if (!bank || !bank->target.is_cuda())
                continue;
            if (std::ranges::find(devices, bank->target, &std::pair<Device, bool>::first) == devices.end())
                devices.emplace_back(bank->target, required || resident_required_.contains(bank->target.index));
        }
    }
    for (const auto& [device, require_coverage] : devices) {
        // Price and materialize only the unpublished additions. Existing
        // route history and startup ordering are never initialized again.
        prime_registered_sources(device, workspace, {}, first, false);
        if (require_coverage)
            require_resident(device);
    }
    {
        std::lock_guard lock(mutex_);
        source_registration_first_.reset();
        source_registration_required_.clear();
    }
    if (trace) {
        const auto after = snapshot();
        std::fprintf(
            stderr,
            "runtime_routed_source_commit devices=%zu logical_before=%zu logical_after=%zu physical_before=%zu "
            "physical_after=%zu pinned_before=%zu pinned_after=%zu free_before=%zu free_after=%zu\n",
            devices.size(), before[0], after[0], before[1], after[1], before[2], after[2], before[3], after[3]);
    }
}

void RoutedExpertCache::rollback_source_registrations(std::size_t first) noexcept {
    std::unique_lock residency(residency_);
    {
        std::lock_guard staging(staging_mutex_);
        for (auto& upload : staging_) {
            try {
                upload.wait();
                if (upload.idle())
                    upload.sources.clear();
            } catch (...) {
            }
        }
    }
    {
        std::lock_guard lock(mutex_);
        for (auto it = device_.entries().begin(); it != device_.entries().end();) {
            const auto key = (it++)->first;
            if ((key >> 32) > first)
                device_.evict(key);
        }
        for (auto it = host_.entries().begin(); it != host_.entries().end();) {
            const auto key = (it++)->first;
            if ((key >> 32) > first)
                host_.evict(key);
        }
    }
    for (auto index = source_registration_count(); index > first;) {
        Reader source;
        {
            std::lock_guard lock(mutex_);
            source = std::exchange(sources_[--index], Reader{});
        }
        // Newly registered weights have never run. Release the file and host
        // owners before returning the capacity, and leave their IDs retired.
        source.read = {};
        source.read_batch = {};
        source.fixed_host.clear();
        {
            std::lock_guard lock(mutex_);
            source_bytes_ -= source.source_bytes;
            permanent_bytes_ -= source.permanent_bytes;
            device_demand_ -= source.device_demand;
            device_image_count_ -= source.device_images;
            host_only_bytes_ -= source.host_only_bytes;
            reserved_host_bytes_ -= source.host_only_bytes;
            if (source.host_cap_reduction)
                host_.limit(std::min(ordinary_host_budget_ - reserved_host_bytes_,
                                     engine::prefill_budget_add(*host_.limit(), source.host_cap_reduction)));
        }
    }
    std::lock_guard lock(mutex_);
    host_routes_required_ = std::ranges::any_of(sources_, &Reader::host_routes_required);
    if (source_registration_first_)
        resident_required_.swap(source_registration_required_);
    source_registration_first_.reset();
    source_registration_required_.clear();
}

void RoutedExpertCache::observe_routes(RoutedBanks banks, const DenseTensor& ids, int row_offset, int row_total,
                                       bool prefill, std::int64_t visit, std::int64_t visits) {
    if (banks.size() < 2 || banks.size() > 3 || !ids.defined() || !ids.is_cpu() ||
        (ids.scalar_type() != kInt32 && ids.scalar_type() != kInt64) || ids.dim() != 2 || !ids.is_contiguous())
        throw std::invalid_argument("invalid routed route sample");
    std::lock_guard lock(mutex_);
    const bool fixed_host = std::ranges::any_of(banks, [](const auto* bank) { return bank && bank->host_only(); });
    if ((!*device_.limit() && !fixed_host) || (!learning_ && (!routes_ || !routes_->history.pending())))
        return;
    if (prefill_ && prefill_->empty())
        return;
    if (prefill && !prefill_)
        return;
    if (std::any_of(banks.begin(), banks.end(),
                    [this](const auto* bank) { return !bank || bank->cache.get() != this; }))
        return;
    if (!routes_)
        routes_ = std::make_unique<Routes>();
    auto& route = *routes_;
    const auto group = route.register_bundle(banks);
    if (!group)
        return;
    const auto bundle = *group;
    const auto& sources = route.bundles[bundle].sources;
    const std::array<std::uint64_t, 3> slots{sources[0], sources[1], sources[2]};
    if (sources.front())
        displaced_->register_banks(banks.front()->target.index, slots);
    std::span<const std::int32_t> ids_view;
    if (ids.scalar_type() == kInt32)
        ids_view = {ids.data_ptr<std::int32_t>(), std::size_t(ids.numel())};
    else {
        // Route observations are consumed on the host under this mutex. A
        // reusable CPU vector avoids allocating another pinned tensor per step.
        route.observation_ids.resize(std::size_t(ids.numel()));
        const auto* source = ids.data_ptr<std::int64_t>();
        for (std::size_t i = 0; i < route.observation_ids.size(); ++i) {
            if (source[i] < INT32_MIN || source[i] > INT32_MAX)
                throw std::out_of_range("routed expert identity exceeds the supported range");
            route.observation_ids[i] = static_cast<std::int32_t>(source[i]);
        }
        ids_view = route.observation_ids;
    }
    if (prefill_) {
        if (ids.size(0) > INT32_MAX)
            throw std::overflow_error("routed prefill route rows overflow");
        prefill_->observe(bundle, route.bundles[bundle].count, ids_view, static_cast<int>(ids.size(0)), row_offset,
                          row_total, visit, visits);
        return;
    }
    route.history.observe(bundle, ids_view, static_cast<int>(ids.size(0)), false, row_offset, row_total, learning_);
    if (!route.history.pending())
        route.admission.sample();
}

void RoutedExpertCache::attach_prefill(PrefillRouteJournal& journal) {
    std::lock_guard lock(mutex_);
    if (prefill_ || (routes_ && routes_->history.pending()))
        throw std::logic_error("invalid routed prompt route journal");
    prefill_ = &journal;
}

void RoutedExpertCache::detach_prefill(const PrefillRouteJournal& journal) noexcept {
    std::lock_guard lock(mutex_);
    if (prefill_ == &journal)
        prefill_ = nullptr;
}

void RoutedExpertCache::finish_prefill(PrefillRouteJournal& journal, std::span<const std::uint8_t> accepted) {
    std::lock_guard lock(mutex_);
    if (!learning_ || !routes_ || !journal.commit(routes_->history, accepted, !routes_->admission.has_decode_history()))
        return;
    auto& route = *routes_;
    observed_prefill_ = true;
    route.admission.prompt();
    displaced_->finish_prefill(journal);
}

void RoutedExpertCache::begin_routes(int rows) {
    std::lock_guard lock(mutex_);
    if (!routes_)
        routes_ = std::make_unique<Routes>();
    if (prefill_)
        throw std::logic_error("routed prompt routes are pending");
    routes_->history.begin(rows);
}

void RoutedExpertCache::commit_routes(std::span<const std::uint8_t> keep, bool single_sequence) {
    std::lock_guard lock(mutex_);
    if (!routes_)
        return;
    auto& route = *routes_;
    route.recency.clear();
    if (learning_)
        route.history.publish_recency(keep, single_sequence, [&](auto bundle, auto expert) {
            for (const auto source : route.bundles[bundle].sources)
                if (source)
                    route.recency.push_back(
                        {(std::uint64_t(source) << 32) | std::uint32_t(expert), &sources_[source - 1].recency[expert]});
        });
    device_.touch_all(route.recency);
    if (route.history.commit(keep, single_sequence, learning_).heat_routes)
        route.admission.sample();
}

void RoutedExpertCache::discard_routes() noexcept {
    std::lock_guard lock(mutex_);
    if (routes_)
        routes_->history.discard();
}

bool RoutedExpertCache::set_learning(bool enabled) {
    std::lock_guard lock(mutex_);
    learning_ = enabled && !route_warmup_depth_;
    return std::exchange(cpu_cost_learning_, enabled);
}

bool RoutedExpertCache::learning_enabled() const {
    std::lock_guard lock(mutex_);
    return learning_;
}

bool RoutedExpertCache::cpu_cost_learning_enabled() const {
    std::lock_guard lock(mutex_);
    return cpu_cost_learning_;
}

void RoutedExpertCache::record_cpu_execution(std::size_t experts, std::uint64_t nanoseconds) noexcept {
    cpu_experts_.fetch_add(experts, std::memory_order_relaxed);
    cpu_math_ns_.fetch_add(nanoseconds, std::memory_order_relaxed);
    cpu_math_batches_.fetch_add(1, std::memory_order_relaxed);
}

void RoutedExpertCache::record_cpu_observation(bool valid, std::uint64_t extra_wait_nanoseconds,
                                               bool gpu_waiting) noexcept {
    if (!valid) {
        cpu_observation_skipped_samples_.fetch_add(1, std::memory_order_relaxed);
        return;
    }
    cpu_extra_wait_ns_.fetch_add(extra_wait_nanoseconds, std::memory_order_relaxed);
    cpu_gpu_wait_samples_.fetch_add(gpu_waiting, std::memory_order_relaxed);
    cpu_observation_samples_.fetch_add(1, std::memory_order_relaxed);
}

void RoutedExpertCache::begin_route_warmup() {
    std::lock_guard lock(mutex_);
    ++route_warmup_depth_;
    learning_ = false;
}

void RoutedExpertCache::end_route_warmup() noexcept {
    std::lock_guard lock(mutex_);
    if (!route_warmup_depth_)
        return;
    --route_warmup_depth_;
    learning_ = cpu_cost_learning_ && !route_warmup_depth_;
}

bool RoutedExpertCache::refresh_retention() {
    std::lock_guard lock(mutex_);
    if (!routes_ || !learning_ || prefill_ || workspace_budget_ || routes_->history.pending())
        return false;
    auto& route = *routes_;
    const bool updated = route.admission.update(route.history, route.experts, *device_.limit(), route.bundles);
    if (updated && cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false)) {
        for (std::size_t index = 0; index < route.bundles.size(); ++index) {
            const auto& bundle = route.bundles[index];
            std::size_t resident = 0, selected = 0, missing_hot = 0, selected_missing = 0;
            float missing_heat = 0, resident_heat = std::numeric_limits<float>::max();
            for (std::size_t i = 0; i < bundle.count; ++i) {
                const auto& expert = route.experts[bundle.first + i];
                const bool present = bundle.sources[0] && device_.find((std::uint64_t(bundle.sources[0]) << 32) | i);
                resident += present;
                selected += expert.retained;
                selected_missing += expert.retained && !present;
                missing_hot += !present && expert.heat >= engine::expert_min_admission_heat;
                if (present)
                    resident_heat = std::min(resident_heat, expert.heat);
                else
                    missing_heat = std::max(missing_heat, expert.heat);
            }
            std::fprintf(stderr,
                         "runtime_routed_heat bundle=%zu experts=%zu resident=%zu selected=%zu "
                         "selected_missing=%zu missing_hot=%zu max_missing_heat=%.4f min_resident_heat=%.4f\n",
                         index, bundle.count, resident, selected, selected_missing, missing_hot, missing_heat,
                         resident ? resident_heat : 0.f);
        }
    }
    return updated;
}

void RoutedExpertCache::admit_routes(Device device, std::size_t workspace_reserve) {
    if (refresh_retention())
        exchange_resident_slots(device, workspace_reserve);
}

bool RoutedExpertCache::admission_due() {
    std::lock_guard lock(mutex_);
    return routes_ && learning_ && !prefill_ && !workspace_budget_ &&
           routes_->admission.due(routes_->history, *device_.limit());
}

void RoutedExpertCache::prime_sources(Device device, std::size_t workspace_reserve,
                                      const ExpertStartupProfile& profile) {
    prime_registered_sources(device, workspace_reserve, profile, 0, true);
}

void RoutedExpertCache::prime_registered_sources(Device device, std::size_t workspace_reserve,
                                                 const ExpertStartupProfile& profile, std::size_t first_source,
                                                 bool seed_routes) {
    const bool trace = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
    const auto started = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const cuda::DeviceGuard guard(device.index);
    const PrefillExpertResidency preserve;
    const auto context = cuda::default_context(device.index);
    std::vector<std::shared_ptr<const RoutedExpertBank>> banks;
    std::vector<RoutedStartupSource> sources;
    std::unordered_map<int, int> registered_layers;
    std::size_t device_room;
    std::array<std::uint64_t, 4> before{};
    {
        std::lock_guard lock(mutex_);
        before = {fetched_, unique_d2h_bytes_, unique_d2h_copies_, unique_d2h_ns_};
        device_room = device_.available();
        banks.reserve(sources_.size());
        for (std::size_t source_index = first_source; source_index < sources_.size(); ++source_index) {
            const auto& source = sources_[source_index];
            const auto bank = source.bank.lock();
            if (bank && profile.explicit_profile) {
                const auto layer = routed_startup_layer(bank->name, bank->layer);
                if (layer >= 0) {
                    if (bank->experts > INT_MAX)
                        throw std::invalid_argument("expert profile layer is too large");
                    const auto [entry, inserted] = registered_layers.emplace(layer, int(bank->experts));
                    if (!inserted && entry->second != int(bank->experts))
                        throw std::invalid_argument("expert profile layer has inconsistent expert counts");
                }
            }
            if (!bank || bank->target != device || bank->resident.defined() || bank->host_only())
                continue;
            banks.push_back(bank);
            sources.push_back({banks.size(), bank->name, {}, bank->layer});
            sources.back().images.reserve(bank->experts);
            for (std::int64_t expert = 0; expert < bank->experts; ++expert) {
                const auto bytes = bank->bytes(expert);
                sources.back().images.push_back({bytes, routed_upload_stride(bytes), false, false});
            }
        }
    }
    const auto refresh = [&] {
        for (auto& source : sources) {
            const auto& bank = *banks[source.id - 1];
            for (std::size_t expert = 0; expert < source.images.size(); ++expert) {
                const auto key = (std::uint64_t(bank.source_id) << 32) | expert;
                source.images[expert].in_device = device_.find(key) != nullptr;
                source.images[expert].in_host = host_.find(key) != nullptr;
            }
        }
    };
    {
        std::lock_guard lock(mutex_);
        refresh();
    }
    RoutedStartup plan(sources, profile, &registered_layers);
    const auto report = ExpertLoadProgressScope::current();
    std::size_t planned_bytes = 0, loaded_bytes = 0;
    if (report) {
        for (const auto& source : sources)
            for (const auto& image : source.images)
                if (!image.in_device && !image.in_host)
                    planned_bytes += image.host_bytes;
    }
    auto next_report = std::chrono::steady_clock::time_point{};
    const auto materialize = [&](RoutedStartupTier tier, std::uint64_t id, std::span<const std::int64_t> experts,
                                 std::span<const DenseTensor> slots) {
        try {
            const auto& bank = *banks[id - 1];
            const auto count = std::max<std::size_t>(1, upload_packet_limit / bank.peak_bytes());
            const auto use = tier == RoutedStartupTier::device ? ImageUse::prime_device : ImageUse::prime_host;
            while (!experts.empty()) {
                const auto batch = experts.first(std::min(count, experts.size()));
                const auto targets = slots.empty() ? slots : slots.first(batch.size());
                prepare_images(bank, batch, nullptr, use, nullptr, nullptr, nullptr, {}, targets);
                if (report && planned_bytes) {
                    for (const auto expert : batch) {
                        const auto& image = sources[id - 1].images[expert];
                        if (!image.in_device && !image.in_host)
                            loaded_bytes += image.host_bytes;
                    }
                    const auto now = std::chrono::steady_clock::now();
                    if (loaded_bytes && (now >= next_report || loaded_bytes == planned_bytes)) {
                        try {
                            report(std::min(loaded_bytes, planned_bytes), planned_bytes);
                        } catch (...) {
                        }
                        next_report = now + std::chrono::milliseconds(250);
                    }
                }
                experts = experts.subspan(batch.size());
                slots = slots.subspan(targets.size());
            }
        } catch (const ResourceExhausted&) {
            // Keep completed images when another allocator takes the spare bytes.
        }
    };
    const auto host_room = [&] {
        std::lock_guard lock(mutex_);
        // Price the entire cache before logical eviction turns mapped
        // mirrors into arena holes. Busy readers remain protected by the
        // ordinary reclamation path and are excluded from this quote.
        std::size_t reclaimable = pinned_ ? pinned_->free_bytes() : 0;
        for (const auto& [key, entry] : host_.entries()) {
            const auto& image = entry.value;
            if (!device_.find(key) || image.use_count() != 1 || image->tensor.storage().use_count() != 1)
                continue;
            if (image->mapped && image->tensor.storage()->owner.use_count() != 1)
                continue;
            reclaimable = engine::prefill_budget_add(reclaimable, entry.bytes);
        }
        reserve_distinct_routed_sources(host_, uncovered_bytes_locked(),
                                        [&](auto key) { return device_.find(key) != nullptr; });
        refresh();
        auto room = routed_startup_host_space(host_.available(), host_limit_);
        room.reclaimable_backing = reclaimable;
        return room;
    };
    const auto pinned_room = [&] {
        std::lock_guard lock(mutex_);
        return pinned_ ? pinned_->startup_room(device.index, *host_.limit(), host_limit_) : 0;
    };
    plan.warm(
        device, device_room, [&] { return context->available_routed_weight_memory(workspace_reserve); }, host_room,
        pinned_room, materialize, workspace_reserve,
        [&](auto bytes) {
            reclaim_duplicates(bytes);
            trim_host_cache();
        });
    std::lock_guard lock(mutex_);
    release_mirrors_if_resident();
    if (seed_routes)
        plan.register_routes([&](std::span<const std::uint64_t> sources, std::span<const float> heat) {
            std::array<const RoutedExpertBank*, 3> group{};
            for (std::size_t role = 0; role < sources.size(); ++role)
                group[role] = banks[sources[role] - 1].get();
            if (!routes_)
                routes_ = std::make_unique<Routes>();
            if (const auto bundle = routes_->register_bundle(std::span{group}.first(sources.size()))) {
                const auto& keys = routes_->bundles[*bundle].sources;
                const std::array<std::uint64_t, 3> physical{keys[0], keys[1], keys[2]};
                displaced_->register_banks(device.index, physical);
                if (!heat.empty())
                    routes_->history.seed(*bundle, heat);
                routes_->admission.invalidate();
            }
        });
    if (trace)
        std::fprintf(stderr,
                     "runtime_routed_prime_sources device=%d banks=%zu elapsed_ms=%.3f resident_bytes=%zu "
                     "ram_bytes=%zu source_read_bytes=%llu d2h_bytes=%llu d2h_copies=%llu d2h_ms=%.3f\n",
                     device.index, banks.size(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count(),
                     device_.used(), host_.used(), static_cast<unsigned long long>(fetched_ - before[0]),
                     static_cast<unsigned long long>(unique_d2h_bytes_ - before[1]),
                     static_cast<unsigned long long>(unique_d2h_copies_ - before[2]),
                     (unique_d2h_ns_ - before[3]) * 1e-6);
}

void RoutedExpertCache::restore_decode(Device device, std::size_t workspace_reserve, bool restore_displaced) {
    refresh_retention();
    exchange_resident_slots(device, workspace_reserve, true, restore_displaced);
}

void RoutedExpertCache::exchange_resident_slots(Device device, std::size_t workspace_reserve, bool boundary,
                                                bool restore_displaced) {
    const cuda::DeviceGuard guard(device.index);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(cuda::current_stream(device.index).stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone)
        return;
    std::unique_lock residency(residency_, std::try_to_lock);
    if (!residency)
        return;
    std::lock_guard lock(mutex_);
    if (!routes_ || prefill_ || workspace_budget_ || routes_->history.pending() || fixed_graph_views_.use_count() > 1)
        return;
    auto& route = *routes_;
    if (boundary) {
        std::lock_guard staging_lock(staging_mutex_);
        for (auto& upload : staging_)
            if (upload.packet.defined() && upload.idle())
                route.admission.reuse_upload_packet(upload.packet);
    }
    const auto* displaced =
        boundary && restore_displaced
            ? displaced_->pending(device.index,
                                  [&](auto key) {
                                      const auto* image = device_.find(key);
                                      return image && (!image->completion || !image->completion->pending(true));
                                  })
            : nullptr;
    const auto* prompt = displaced ? displaced_->prompt_images(device.index) : nullptr;
    const auto context = cuda::default_context(device.index);
    const bool no_refill_room =
        boundary && !displaced && (!device_.available() || !context->available_routed_weight_memory(workspace_reserve));
    route.admission.collect([&](const RoutedAdmission::Backup& backup) {
        if (host_.find(backup.key))
            return true;
        if (backup.target.nbytes() > host_.available())
            return false;
        host_.put(backup.key, std::static_pointer_cast<const HostImage>(backup.owner), backup.target.nbytes(), true);
        return true;
    });
    const auto retire_prompt = [&] {
        for (std::size_t bundle = 0; bundle < route.bundles.size(); ++bundle) {
            const auto& group = route.bundles[bundle];
            if (group.count && route.experts[group.first].device == device.index)
                route.history.clear_refill_heat(bundle);
        }
        displaced_->retire_prompt(device.index);
    };
    const auto accepted_prompt = [&](std::size_t bundle) {
        return boundary && restore_displaced && learning_ && route.history.has_accepted_prefill(bundle);
    };
    if (no_refill_room) {
        bool exchange = false;
        for (std::size_t bundle = 0; !exchange && bundle < route.bundles.size(); ++bundle) {
            const auto& group = route.bundles[bundle];
            exchange = group.count && route.experts[group.first].device == device.index && accepted_prompt(bundle);
        }
        if (!exchange) {
            retire_prompt();
            return;
        }
    }
    auto candidate_scope = route.admission.candidates();
    auto& candidates = candidate_scope.values;
    std::vector<RoutedAdmission::Candidate> prompt_exchanges;
    const auto resident = boundary ? std::span<const RoutedAdmission::ResidentRoles>{}
                                   : route.admission.resident_roles(
                                         route.retained, device_.revision(), route.experts.size(), device_.entries(),
                                         [](auto key) { return std::optional{key}; },
                                         [](const auto& item) -> const auto& { return item.value; });
    const auto inspect = [](std::uint64_t key, std::size_t bytes, const DeviceImage* resident) {
        RoutedAdmission::Image image;
        image.key = key;
        image.bytes = bytes;
        image.capacity = routed_upload_stride(bytes);
        if (resident) {
            image.resident = true;
            image.capacity = resident->slot_capacity();
            image.charge = image.capacity;
            image.ready = !resident->completion || !resident->completion->pending(true);
        }
        return image;
    };
    const auto inspect_source = [&](RoutedAdmission::Image& image, bool restore) {
        const auto key = image.key;
        if (const auto* host = host_.find(key)) {
            image.source = true;
            image.mapped = (*host)->mapped != nullptr;
        } else if (auto backup = std::static_pointer_cast<const HostImage>(route.admission.completed_backup(key))) {
            image.source = true;
            image.mapped = backup->mapped != nullptr;
        }
        if (restore && !image.resident && !image.source) {
            const auto& reader = sources_.at((key >> 32) - 1);
            const bool backup = route.admission.has_backup(key);
            image.source = backup || bool(reader.read) || bool(reader.read_batch);
            if (image.source && !backup)
                image.recovery_bytes = image.bytes;
        }
    };
    candidates.reserve(route.experts.size());
    for (std::size_t bundle = 0; bundle < route.bundles.size(); ++bundle) {
        const auto& group = route.bundles[bundle];
        const auto roles = RoutedAdmission::role_count(group.sources);
        if (!roles)
            continue;
        const auto exchange_prompt = accepted_prompt(bundle);
        const auto margin = prompt && displaced_->prompt_bundle(bundle) ? route.history.refill_margin(bundle) : 0.f;
        const auto challenger =
            boundary ? 0.f
                     : RoutedAdmission::hottest_missing(std::span(route.experts).subspan(group.first, group.count),
                                                        resident.subspan(group.first, group.count), device.index);
        std::array<std::shared_ptr<const RoutedExpertBank>, 3> banks{};
        for (std::size_t role = 0; role < group.sources.size(); ++role)
            if (const auto source = group.sources[role])
                banks[role] = sources_.at(source - 1).bank.lock();
        for (std::size_t expert = 0; expert < group.count; ++expert) {
            const auto& retention = route.experts[group.first + expert];
            if (retention.device != device.index)
                continue;
            const auto* occupied = boundary ? nullptr : &resident[group.first + expert];
            if (occupied && !RoutedAdmission::live_candidate(retention, occupied->count, roles, challenger))
                continue;
            const auto heat = boundary ? route.history.refill_heat(bundle, static_cast<int>(expert)) : retention.heat;
            RoutedAdmission::Candidate candidate{bundle, expert, heat, retention.retained, {}};
            candidate.displaced = RoutedDisplacements::contains(displaced, group.sources, expert);
            candidate.refill_margin = margin;
            const bool refill = !boundary || (!no_refill_room && candidate.select_for_refill(restore_displaced));
            const bool exchange = exchange_prompt && !candidate.displaced;
            if (!refill && !exchange)
                continue;
            for (std::size_t role = 0; role < group.sources.size(); ++role) {
                const auto source = group.sources[role];
                if (!source)
                    continue;
                const auto& bank = banks[role];
                if (!bank) {
                    candidate.images.clear();
                    break;
                }
                const auto key = (std::uint64_t(source) << 32) | expert;
                const auto* image = occupied ? static_cast<const DeviceImage*>(occupied->slots[candidate.images.size()])
                                             : device_.find(key);
                candidate.images.push_back(inspect(key, bank->bytes(expert), image));
            }
            const auto missing = candidate.missing();
            if (exchange && candidate.images.size() == roles &&
                (!missing || std::ranges::none_of(candidate.images, &RoutedAdmission::Image::resident)))
                prompt_exchanges.push_back(candidate);
            if (!refill || (boundary && !missing))
                continue;
            candidate.refill_slot =
                margin > 0 && candidate.displaced &&
                std::ranges::all_of(candidate.images, [&](const auto& image) { return prompt->contains(image.key); });
            if (candidate.needs_sources())
                for (auto& image : candidate.images)
                    if (!image.resident)
                        inspect_source(image, candidate.displaced);
            candidates.push_back(std::move(candidate));
        }
    }
    const auto before_recovery = fetched_;
    AdmissionChanges placement{*this, {}, {}};
    try {
        const auto retain = [&](const RoutedAdmission::Image& source) {
            auto image = lookup_host_image(source.key);
            if (!image) {
                if (resident_required_.contains(device.index))
                    throw std::runtime_error("required routed residency forbids source reads after startup");
                if (!source.recovery_bytes || routed_host_headroom(host_limit_) < source.recovery_bytes)
                    throw ResourceExhausted("insufficient RAM to recover a displaced expert");
                auto recovered = allocate_host_image(device, source.bytes, HostPin::reuse, true);
                const auto& reader = sources_.at((source.key >> 32) - 1);
                const auto bank = reader.bank.lock();
                if (!bank)
                    throw std::runtime_error("routed source was released before recovery");
                read_routed_images(
                    reader.read, reader.read_batch,
                    {{bank->offset(std::uint32_t(source.key)), recovered->tensor.data_ptr<std::byte>(), source.bytes}},
                    false);
                ++reads_;
                fetched_ += source.bytes;
                image = std::move(recovered);
            }
            return RoutedAdmission::Source{image->tensor.data_ptr<std::byte>(), image->mapped, image};
        };
        const auto victim_slot = [&](const RoutedAdmission::Image& image) { return device_.at(image.key).slot(); };
        const auto host_occupied = [&] { return host_physical_->load() + (pinned_ ? pinned_->reserved_bytes() : 0); };
        const auto allocate_backup = [&](const RoutedAdmission::Image& image) {
            auto owner = routed_host_backup(*host_.limit(), host_occupied, [&] {
                return allocate_host_image(device, image.bytes, HostPin::reuse, true);
            });
            if (!owner)
                return RoutedAdmission::Backup{};
            return RoutedAdmission::Backup{image.key, owner->tensor, owner, {}, owner->mapped != nullptr, {}, false, {}};
        };
        const auto publish = [&](const auto& changes) { placement.publish(changes); };
        const auto rollback = [&](const auto&) { placement.rollback(); };
        const auto space = [&] {
            const auto pending = route.admission.backup_bytes();
            const auto logical_host = host_.available() - std::min(host_.available(), pending);
            const auto physical = host_occupied();
            const auto physical_cap = *host_.limit() - std::min(*host_.limit(), physical);
            const auto reusable = pinned_ ? pinned_->free_bytes() : 0;
            const auto logical = device_.available();
            const auto new_image_room = RoutedAdmission::device_headroom(
                candidates, logical, [&] { return context->available_routed_weight_memory(workspace_reserve); });
            return std::array{logical, new_image_room, std::min(logical_host, physical_cap + reusable),
                              routed_startup_host_room(host_limit_), reusable};
        };
        const auto available = space();
        const auto reserve_backup = [&](std::size_t shortage, const auto& protected_keys) {
            reserve_routed_backup_room(host_, host_.available() + std::min(shortage, host_.used()), protected_keys,
                                       [&](auto key) { return device_.find(key) != nullptr; });
            const auto updated = space();
            return std::array{updated[2], updated[3], updated[4]};
        };
        const auto bytes =
            boundary ? route.admission.restore(candidates, device, space, retain, victim_slot, allocate_backup, publish,
                                               rollback, [&](auto keys) { displaced_->consume(device.index, keys); })
                     : route.admission.admit(candidates, device, available[0], available[1], available[2], available[3],
                                             retain, victim_slot, allocate_backup, publish, rollback,
                                             engine::expert_replacements_per_window, true, available[4], *host_.limit(),
                                             reserve_backup, [&](auto& victim) { inspect_source(victim, false); });
        transferred_ += bytes;
        if (boundary)
            restored_bytes_ += bytes;
        if (!placement.victims.empty())
            exchanged_bytes_ += bytes;
        if (!prompt_exchanges.empty()) {
            for (auto& candidate : prompt_exchanges) {
                if (!candidate.missing())
                    continue;
                // The regular refill has priority. Its newly installed or
                // still-uploading experts cannot be donors in the same pass.
                if (std::ranges::any_of(candidate.images,
                                        [&](const auto& image) { return device_.find(image.key) != nullptr; })) {
                    candidate.images.clear();
                    continue;
                }
                for (auto& image : candidate.images)
                    inspect_source(image, false);
            }
            const auto room = space();
            const auto exchanged = route.admission.exchange_prompt_residents(
                prompt_exchanges, device, room[2], room[3], room[4], *host_.limit(), retain, victim_slot,
                allocate_backup, publish, rollback, reserve_backup,
                [&](auto& victim) { inspect_source(victim, false); });
            transferred_ += exchanged;
            exchanged_bytes_ += exchanged;
        }
    } catch (const ResourceExhausted&) {
    } catch (...) {
        if (boundary)
            retire_prompt();
        throw;
    }
    if (boundary)
        retire_prompt();
    release_mirrors_if_resident();
    if (boundary && fetched_ != before_recovery && cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
        std::fprintf(stderr, "runtime_routed_source_recovery bytes=%llu\n",
                     static_cast<unsigned long long>(fetched_ - before_recovery));
}

void RoutedExpertCache::record_graph_packing(std::uint64_t nanoseconds) {
    std::lock_guard lock(mutex_);
    graph_packing_ns_ += nanoseconds;
}

bool RoutedExpertCache::prepare_resident_batch(RoutedBanks banks, std::span<const std::int64_t> ids,
                                               std::span<const std::span<std::uint64_t>> addresses,
                                               std::span<RoutedImages> prepared) {
    std::lock_guard lock(mutex_);
    const auto key = [](const auto& bank, std::int64_t expert) {
        return (std::uint64_t(bank.source_id) << 32) | std::uint32_t(expert);
    };
    for (std::size_t role = 0; role < banks.size(); ++role) {
        const auto& bank = *banks[role];
        if (bank.cache.get() != this || addresses[role].size() != std::size_t(bank.experts))
            return false;
        for (const auto expert : ids) {
            const auto* image = device_.find(key(bank, expert));
            if (!image || (image->completion && image->completion->pending(true)))
                return false;
        }
    }
    const bool speculative = routes_ && routes_->history.pending();
    for (std::size_t role = 0; role < banks.size(); ++role) {
        const auto& bank = *banks[role];
        auto& images = prepared[role].graph_images_;
        images.reserve(ids.size());
        for (const auto expert : ids) {
            const auto id = key(bank, expert);
            const auto& image = *(speculative ? device_.find(id) : device_.get(id));
            images.push_back(image.tensor);
            if (auto* profile = cuda::routed_replay_profile)
                profile->record_device_hit(bank.bytes(expert));
            addresses[role][expert] = reinterpret_cast<std::uintptr_t>(image.tensor.data_ptr());
        }
    }
    device_hits_ += ids.size() * banks.size();
    ++resident_graph_batches_;
    return true;
}

std::shared_lock<std::shared_mutex> RoutedExpertCache::lock_residency() const { return std::shared_lock(residency_); }

std::shared_ptr<const RoutedLayerUpload> RoutedExpertCache::graph_upload(int device,
                                                                         std::span<const std::uint64_t> sources) const {
    std::lock_guard guard(mutex_);
    return routes_ ? routes_->admission.graph_upload(device, sources) : nullptr;
}

void RoutedExpertCache::refresh_resident(RoutedBanks banks, std::span<std::uint64_t> addresses,
                                         RoutedResidentSnapshot& snapshot) {
    if (banks.empty() || addresses.size() != banks.size() * std::size_t(banks.front()->experts))
        throw std::invalid_argument("invalid resident address table");
    visit_resident(banks, snapshot, [&](auto role, auto expert, const DenseTensor* image) {
        addresses[role * banks.front()->experts + expert] =
            image ? reinterpret_cast<std::uintptr_t>(image->data_ptr()) : 0;
    });
}

void RoutedExpertCache::visit_resident(
    RoutedBanks banks, RoutedResidentSnapshot& snapshot,
    const std::function<void(std::size_t, std::size_t, const DenseTensor*)>& publish) {
    if (banks.size() < 2 || banks.size() > 3 || !banks.front())
        throw std::invalid_argument("resident snapshot needs two or three projections");
    const auto experts = std::size_t(banks[0]->experts);
    std::lock_guard lock(mutex_);
    std::array<std::span<const std::uint64_t>, 3> revisions;
    std::uint64_t revision = 0;
    for (std::size_t role = 0; role < banks.size(); ++role) {
        if (!banks[role] || banks[role]->cache.get() != this || std::size_t(banks[role]->experts) != experts ||
            banks[role]->target != banks[0]->target)
            throw std::invalid_argument("resident snapshot projection banks differ");
        const auto& bank = sources_.at(banks[role]->source_id - 1);
        assert(bank.changed.size() == experts);
        revisions[role] = bank.changed;
        revision = std::max(revision, bank.revision);
    }

    snapshot.refresh(revision, std::span{revisions}.first(banks.size()), [&](std::size_t expert) {
        std::array<DeviceImage, 3> permanent;
        std::array<const DeviceImage*, 3> images{};
        for (std::size_t role = 0; role < banks.size(); ++role) {
            const auto& bank = *banks[role];
            if (bank.resident.defined()) {
                permanent[role].tensor = bank.resident.narrow(0, bank.offset(expert), bank.bytes(expert));
                images[role] = &permanent[role];
            } else {
                const auto key = (std::uint64_t(bank.source_id) << 32) | std::uint32_t(expert);
                images[role] = device_.find(key);
            }
        }
        const auto state = snapshot.prepare(
            expert, std::span{images}.first(banks.size()),
            [](const auto* image) { return image->completion && image->completion->pending(true, true); },
            [](const auto* image) { return image->completion->exchange; });
        for (std::size_t role = 0; role < banks.size(); ++role)
            publish(role, expert, RoutedResidentSnapshot::usable(state) ? &images[role]->tensor : nullptr);
        return state;
    });
}

RoutedImages RoutedExpertCache::prepare(const RoutedExpertBank& bank, std::span<const std::int64_t> ids,
                                        const RoutedUpload* graph_upload, bool admit) {
    return prepare_images(bank, ids, graph_upload, admit ? ImageUse::demand : ImageUse::transient);
}

RoutedImages RoutedExpertCache::prepare_prefill_group(const RoutedExpertBank& bank, std::span<const std::int64_t> ids) {
    return prepare_images(bank, ids, nullptr, ImageUse::prefill_group);
}

RoutedImages RoutedExpertCache::prepare_on_stream(const RoutedExpertBank& bank, std::span<const std::int64_t> ids,
                                                  const DenseTensor& destination, const cuda::StreamHandle& upload,
                                                  PrefillHostPacket* host_packet, std::span<const std::size_t> packed) {
    if (!upload || upload.device_index() != bank.target.index)
        throw std::invalid_argument("invalid routed expert upload stream");
    std::size_t capacity = 0;
    for (const auto id : ids)
        capacity = engine::prefill_budget_add(capacity, routed_upload_stride(bank.bytes(id)));
    if (destination.defined() &&
        (!destination.is_cuda() || destination.device() != bank.target || destination.dim() != 1 ||
         !destination.is_contiguous() || destination.scalar_type() != kUInt8 || capacity > destination.nbytes() ||
         reinterpret_cast<std::uintptr_t>(destination.data_ptr()) % 16))
        throw std::invalid_argument("invalid routed expert upload destination");
    const cuda::DeviceGuard guard(bank.target.index);
    const cuda::StreamGuard transfer(upload);
    return prepare_images(bank, ids, nullptr, ImageUse::demand, destination.defined() ? &destination : nullptr, &upload,
                          host_packet, packed);
}

RoutedExpertCache::StagedPrefill RoutedExpertCache::stage_prefill(const RoutedExpertBank& bank,
                                                                  std::span<const std::int64_t> ids) {
    if (bank.cache.get() != this || !bank.valid() || bank.resident.defined())
        return {};
    std::size_t used = 0;
    std::vector<PrefillHostPacket::Range> ranges;
    std::vector<std::size_t> missing;
    {
        std::lock_guard lock(mutex_);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= bank.experts)
                return {};
            const auto key = (std::uint64_t(bank.source_id) << 32) | std::uint32_t(ids[i]);
            if (device_.find(key))
                continue;
            auto image = fixed_host_image(key);
            if (!image)
                if (const auto* cached = host_.find(key))
                    image = *cached;
            // Leave storage reads and pinned direct sources to normal preparation.
            const auto bytes = bank.bytes(ids[i]);
            if (!image || image->mapped || bytes > upload_packet_limit || used > upload_packet_limit - bytes)
                return {};
            ranges.push_back({image, image->tensor.data_ptr<std::byte>(), used, bytes});
            used += routed_upload_stride(bytes);
            missing.push_back(i);
        }
    }
    if (missing.empty())
        return {};
    auto packet = prefill_packets_->acquire();
    if (!packet)
        return {};
    const auto packet_bytes = ranges.back().offset + bank.bytes(ids[missing.back()]);
    const auto available = packet->capacity() >= packet_bytes ? 0 : routed_host_headroom(host_limit_);
    if (!packet->issue(packet_bytes, available - std::min(available, host_reserve), std::move(ranges)))
        return {};
    return {std::move(packet), std::move(missing)};
}

void RoutedExpertCache::exchange_prefill_slots(RoutedBanks banks, std::span<const std::int64_t> ordered_ids,
                                               std::span<const std::size_t> route_counts, std::size_t prompt_rows) {
    if (!workspace_images_ || fixed_graph_views_.use_count() > 1)
        return;
    if (!routes_)
        routes_ = std::make_unique<Routes>();
    auto& route = *routes_;
    const auto& first = *banks.front();
    const auto registered = route.register_bundle(banks);
    if (!registered)
        return;
    const auto bundle_id = *registered;
    const auto& bundle = route.bundles[bundle_id];
    const auto& sources = bundle.sources;
    if (!sources.front())
        return;
    const std::array<std::uint64_t, 3> physical{sources[0], sources[1], sources[2]};
    displaced_->register_banks(first.target.index, physical);
    // Preserve the first registration's physical slot order even when a
    // later caller presents aliases or roles in another order.
    std::array<const RoutedExpertBank*, 3> canonical{};
    std::size_t roles = 0;
    for (const auto source : sources)
        if (source)
            canonical[roles++] =
                *std::find_if(banks.begin(), banks.end(), [&](const auto* bank) { return bank->source_id == source; });
    banks = RoutedBanks(std::span{canonical}.first(roles));
    const auto count = bundle.count;
    std::vector<bool> borrowed(count);
    for (const auto& image : workspace_images_->images)
        if (std::find(sources.begin(), sources.end(), std::uint32_t(image.key >> 32)) != sources.end() &&
            std::uint32_t(image.key) < count)
            borrowed[std::uint32_t(image.key)] = true;
    auto scope = route.admission.candidates();
    auto& candidates = scope.values;
    candidates.resize(count);
    for (std::size_t expert = 0; expert < count; ++expert) {
        auto& candidate = candidates[expert];
        candidate.bundle = bundle_id;
        candidate.expert = expert;
        if (borrowed[expert])
            continue;
        candidate.heat = route.history.heat(bundle_id, static_cast<int>(expert));
        for (const auto* bank : banks) {
            const auto key = (std::uint64_t(bank->source_id) << 32) | expert;
            const auto resident = device_.entries().find(key);
            const auto source = workspace_source(key);
            const auto bytes = bank->bytes(expert);
            RoutedAdmission::Image image;
            image.key = key;
            image.bytes = bytes;
            image.capacity = routed_upload_stride(bytes);
            image.source = source && source->tensor.nbytes() == bytes;
            image.mapped = image.source && source->mapped;
            image.resident = resident != device_.entries().end();
            if (image.resident) {
                const auto& entry = resident->second;
                image.charge = entry.bytes;
                image.capacity = entry.value.slot_capacity();
                image.ready = !entry.value.completion || !entry.value.completion->pending(true);
            }
            candidate.images.push_back(image);
        }
    }
    AdmissionChanges placement{*this, {}, {}};
    const auto retain = [&](const RoutedAdmission::Image& image) {
        const auto source = workspace_source(image.key);
        if (!source || !source->mapped)
            return RoutedAdmission::Source{};
        return RoutedAdmission::Source{source->tensor.data_ptr<std::byte>(), source->mapped, source};
    };
    const auto slot = [&](const RoutedAdmission::Image& image) { return device_.at(image.key).slot(); };
    const auto publish = [&](const auto& changes) { placement.publish(changes); };
    const auto rollback = [&](const auto&) { placement.rollback(); };
    const auto bytes = route.admission.exchange_prefill(candidates, first.target, ordered_ids, route_counts,
                                                        prompt_rows, retain, slot, publish, rollback);
    transferred_ += bytes;
    exchanged_bytes_ += bytes;
}

RoutedExpertCache::ResidentViewAvailability
RoutedExpertCache::resident_view_availability_locked(RoutedBanks banks, ResidentViews* views) const {
    if (banks.size() < 2 || !banks.front() || std::ranges::any_of(banks, [&](const auto* bank) {
            return !bank || !bank->valid() || bank->cache.get() != this || bank->host_only() ||
                   bank->target != banks.front()->target || bank->experts != banks.front()->experts;
        }))
        return ResidentViewAvailability::none;
    if (std::ranges::all_of(banks, [](const auto* bank) { return bank->resident_addresses.defined(); }))
        return ResidentViewAvailability::fixed;
    if (workspace_budget_ || device_.entries().size() != device_image_count_)
        return ResidentViewAvailability::none;
    for (std::size_t i = 0; i < banks.size(); ++i) {
        const auto& bank = *banks[i];
        if (bank.resident_addresses.defined())
            continue;
        if (views)
            views->images[i].reserve(bank.experts);
        for (std::int64_t expert = 0; expert < bank.experts; ++expert) {
            const auto key = (std::uint64_t(bank.source_id) << 32) | expert;
            const auto found = device_.entries().find(key);
            if (found == device_.entries().end())
                return ResidentViewAvailability::none;
            const auto& image = found->second.value;
            if (image.completion && image.completion->pending(true))
                return ResidentViewAvailability::none;
            if (views)
                views->images[i].push_back(image.tensor);
        }
    }
    return ResidentViewAvailability::reclaimable;
}

RoutedExpertCache::ResidentViewAvailability RoutedExpertCache::resident_view_availability(RoutedBanks banks) const {
    std::lock_guard lock(mutex_);
    return resident_view_availability_locked(banks, nullptr);
}

RoutedExpertCache::ResidentViews RoutedExpertCache::pin_resident_views(RoutedBanks banks,
                                                                       ResidentViewContents contents) {
    std::lock_guard lock(mutex_);
    ResidentViews views;
    views.availability = resident_view_availability_locked(banks, &views);
    if (views.availability == ResidentViewAvailability::none)
        return {};
    if (views.availability == ResidentViewAvailability::reclaimable || contents == ResidentViewContents::addresses)
        views.residency = fixed_graph_views_;
    if (contents == ResidentViewContents::images)
        return views;
    try {
        const cuda::ResidentAllocationScope fixed;
        for (std::size_t i = 0; i < banks.size(); ++i) {
            const auto& bank = *banks[i];
            if (bank.resident_addresses.defined()) {
                views.addresses[i] = bank.resident_addresses;
                continue;
            }
            auto host = cuda::empty({bank.experts}, TensorOptions{}.device(kCPU).dtype(kInt64));
            std::ranges::transform(views.images[i], host.data_ptr<std::uint64_t>(), [](const auto& image) {
                return reinterpret_cast<std::uintptr_t>(image.data_ptr());
            });
            views.addresses[i] = host.to(bank.target);
        }
    } catch (const ResourceExhausted&) {
        (void)cudaGetLastError();
        return {};
    }
    return views;
}

std::size_t RoutedExpertCache::refine_startup_prefill(RoutedBanks banks, std::span<const std::int64_t> ordered_ids,
                                                      std::span<const std::size_t> route_counts,
                                                      std::size_t prompt_rows) {
    if (banks.empty() || ordered_ids.empty() || !banks.front())
        return 0;
    const auto& first = *banks.front();
    if (first.experts <= 0 || std::any_of(banks.begin(), banks.end(), [&](const auto* bank) {
            return !bank || bank->cache.get() != this || !bank->valid() || bank->target != first.target ||
                   bank->experts != first.experts;
        }))
        return 0;
    const AdmissibleBanks streamed(banks);
    const bool host_only = std::ranges::any_of(banks, [](const auto* bank) { return bank->host_only(); });
    banks = streamed.view();
    if (banks.empty())
        return 0;

    std::unique_lock resident(residency_);
    std::lock_guard lock(mutex_);
    const auto key = [](const RoutedExpertBank* bank, std::int64_t expert) {
        return (std::uint64_t(bank->source_id) << 32) | std::uint32_t(expert);
    };
    // Residency and free cache space are independent. A full cache can serve
    // the entire wave without reserving upload arenas. Normal image preparation
    // still retains each allocation and waits for any pending copy.
    if (!host_only && std::ranges::all_of(ordered_ids, [&](std::int64_t expert) {
            return expert >= 0 && expert < first.experts &&
                   std::ranges::all_of(banks, [&](const auto* bank) { return device_.find(key(bank, expert)); });
        }))
        return ordered_ids.size();
    const bool prompt = prefill_ && !prefill_->empty();
    if (workspace_budget_) {
        if (prompt && learning_)
            try {
                exchange_prefill_slots(banks, ordered_ids, route_counts, prompt_rows);
            } catch (const ResourceExhausted&) {
                // The prefill arena can still stage all demanded experts.
            }
        return 0;
    }
    if (!can_refine_startup_prefill(prompt, learning_, false))
        return 0;

    const auto plan = plan_startup_prefill(
        first.experts, ordered_ids, device_.available(),
        [&](std::int64_t expert) {
            return std::ranges::all_of(banks, [&](const auto* bank) { return device_.find(key(bank, expert)); });
        },
        [&](std::int64_t expert) {
            std::size_t bytes = 0;
            for (const auto* bank : banks)
                if (!device_.find(key(bank, expert)))
                    bytes = engine::prefill_budget_add(bytes, routed_upload_stride(bank->bytes(expert)));
            return bytes;
        },
        [&](std::int64_t expert) -> std::size_t {
            std::size_t bytes = 0;
            for (const auto* bank : banks) {
                const auto index = key(bank, expert);
                const auto entry = device_.entries().find(index);
                const auto* image = entry == device_.entries().end() ? nullptr : &entry->second.value;
                if (!image || image->tensor.storage().use_count() != 1 || !host_.find(index) ||
                    (routes_ && routes_->retained.contains(index, routes_->experts)) ||
                    (image->completion && image->completion->pending(true)))
                    return 0;
                bytes = engine::prefill_budget_add(bytes, entry->second.bytes);
            }
            return bytes;
        });
    for (const auto expert : plan.victims)
        for (const auto* bank : banks)
            evict_device(key(bank, expert));
    return plan.prefix;
}

struct RoutedExpertCache::ImageSources {
    RoutedSourceSnapshot<const HostImage> snapshot;
    std::vector<std::shared_ptr<const RoutedLayerUpload>> dependencies;
    source::Source::TensorReader read;
    source::Source::TensorBatchReader read_batch;
    bool upload_only = false;
    std::size_t packet_reads = 0, packet_read_bytes = 0;

    void read_packet(std::byte* packet, const RoutedExpertBank& bank, std::span<const std::int64_t> ids,
                     std::span<const std::size_t> uploads, std::span<const std::size_t> offsets) {
        std::vector<ReadSpan> reads;
        reads.reserve(snapshot.missing.size());
        for (std::size_t slot = 0; slot < uploads.size(); ++slot) {
            const auto i = uploads[slot];
            if (snapshot.host[i])
                continue;
            const auto bytes = bank.bytes(ids[i]);
            reads.push_back({bank.offset(ids[i]), packet + offsets[slot], bytes});
            packet_read_bytes += bytes;
        }
        if (reads.empty())
            return;
        read_routed_images(read, read_batch, reads, true);
        packet_reads = reads.size();
        if (auto* profile = cuda::routed_replay_profile)
            profile->source_bytes += packet_read_bytes;
    }
};

void RoutedExpertCache::use_device_image(const RoutedExpertBank& bank, std::int64_t id, std::size_t index,
                                         const DeviceImage& image, const RoutedUpload* graph_upload,
                                         RoutedImages& result, std::optional<bool>& query_events) {
    if (graph_upload) {
        graph_upload->addresses[id] = reinterpret_cast<std::uintptr_t>(image.tensor.data_ptr());
        result.graph_images_.push_back(image.tensor);
        if (graph_upload->backing.defined())
            result.images[index] = image.tensor;
    } else {
        result.images[index] = image.tensor;
    }
    if (image.completion && (image.completion->ready || image.completion->exchange)) {
        if (!query_events) {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            if (!graph_upload)
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaStreamIsCapturing(cuda::current_stream(bank.target.index).stream(), &capture));
            query_events = !cuda::WaitingComputeScope::active() && capture == cudaStreamCaptureStatusNone;
        }
        if (image.completion->pending(*query_events)) {
            if (image.completion->exchange)
                result.fences().exchanges.insert(image.completion->exchange);
            else
                result.fences().ready.insert(image.completion->ready);
        }
    }
}

std::shared_ptr<const RoutedExpertCache::HostImage> RoutedExpertCache::fixed_host_image(std::uint64_t key) const {
    const auto& source = sources_.at((key >> 32) - 1);
    return source.fixed_host.empty() ? nullptr : source.fixed_host.at(std::uint32_t(key));
}

std::shared_ptr<const RoutedExpertCache::HostImage>
RoutedExpertCache::lookup_host_image(std::uint64_t key,
                                     std::vector<std::shared_ptr<const RoutedLayerUpload>>* dependencies) {
    if (auto image = fixed_host_image(key))
        return image;
    if (auto* image = host_.get(key))
        return *image;
    if (workspace_images_)
        if (const auto* image = workspace_images_->find(key); image && image->source.owner)
            return std::static_pointer_cast<const HostImage>(image->source.owner);
    return routes_ ? std::static_pointer_cast<const HostImage>(routes_->admission.backup_source(key, dependencies))
                   : nullptr;
}

void RoutedExpertCache::pin_graph_sources(const RoutedExpertBank& bank, std::span<const std::int64_t> ids,
                                          ImageSources& sources) {
    const std::array banks{&bank};
    pin_graph_sources(banks, ids, std::span{&sources, 1}, {});
}

void RoutedExpertCache::pin_graph_sources(std::span<const RoutedExpertBank* const> banks,
                                          std::span<const std::int64_t> ids, std::span<ImageSources> sources,
                                          std::span<const RoutedUpload* const> uploads) {
    using Clock = std::chrono::steady_clock;
    const cuda::RoutedProfileScope profile(&cuda::RoutedReplayProfile::source_pinning);
    assert(banks.size() == sources.size() && (uploads.empty() || uploads.size() == banks.size()));
    std::size_t count = 0;
    for (std::size_t role = 0; role < sources.size(); ++role)
        if (uploads.empty() || (uploads[role] && uploads[role]->mapped_host))
            count += std::ranges::count_if(sources[role].snapshot.host,
                                           [](const auto& source) { return source && !source->mapped; });
    if (!count)
        return;
    auto* measured = cuda::routed_replay_profile;
    const auto lock_started = measured ? Clock::now() : Clock::time_point{};
    // Reserve and publish under one lock. Copy workers only touch the retained
    // byte ranges; another cache operation cannot acquire a half-written slot.
    std::lock_guard lock(mutex_);
    const auto prepare_started = measured ? Clock::now() : Clock::time_point{};
    if (measured)
        measured->source_pin_lock += prepare_started - lock_started;
    if (!pinned_)
        return;
    RoutedPinnedSources<HostImage> pending(count);
    struct RetireSources {
        RoutedPinnedSources<HostImage>& pending;
        cuda::RoutedReplayProfile* measured;
        ~RetireSources() {
            if (!measured)
                return;
            const auto started = Clock::now();
            measured->source_pin_release.release_enabled = true;
            const HostAllocationProbe allocations(measured->source_pin_release);
            // At scope exit only: all copy/publish work has finished and
            // other cache, snapshot or consumer leases remain unchanged.
            pending.retire_old_sources();
            measured->source_pin_retire += Clock::now() - started;
        }
    } retirement{pending, measured};
    using Source = RoutedPinnedSources<HostImage>::Owner;
    struct Request {
        std::uint64_t key;
        Device target;
        Source* source;
        std::size_t order;
    };
    const auto add = [&](const Request& request, const Source& replacement) {
        auto& source = *request.source;
        pending.add(request.key, source, replacement,
                    {replacement->tensor.data_ptr(), source->tensor.data_ptr(), source->tensor.nbytes()}, source);
    };
    const auto allocate = [&](const Request& request) -> Source {
        const auto bytes = (*request.source)->tensor.nbytes();
        auto block = pinned_->allocate(request.target.index, bytes, *host_.limit(), host_limit_, false);
        if (!block)
            return {};
        const auto* alias = reinterpret_cast<const std::byte*>(block->mapped_data());
        return std::make_shared<HostImage>(mapped_expert_tensor(std::move(block), bytes), host_physical_, alias);
    };
    std::vector<Request> failed;
    for (std::size_t role = 0; role < sources.size(); ++role) {
        if (!uploads.empty() && (!uploads[role] || !uploads[role]->mapped_host))
            continue;
        const auto& bank = *banks[role];
        auto& host = sources[role].snapshot.host;
        for (std::size_t index = 0; index < host.size(); ++index) {
            auto& source = host[index];
            if (!source || source->mapped)
                continue;
            const auto key = (std::uint64_t(bank.source_id) << 32) | std::uint32_t(ids[index]);
            if (pending.alias(key, source))
                continue;
            const auto* cached = host_.find(key);
            if (!cached || *cached != source)
                continue;
            const Request request{key, bank.target, &source, failed.size()};
            try {
                if (auto replacement = allocate(request))
                    add(request, replacement);
                else {
                    if (failed.empty())
                        failed.reserve(count);
                    failed.push_back(request);
                }
            } catch (const std::bad_alloc&) {
                // Optional pinning can fall back to the existing upload packet.
            }
        }
    }
    const auto match_donors = [&] {
        // A projection alias needs one pin allocation, one payload copy and
        // one updated view per consumer.
        std::ranges::sort(failed, {}, [](const Request& request) { return std::pair{request.key, request.order}; });
        struct Demand {
            std::span<const Request> aliases;
            Device target;
            std::size_t bytes;
        };
        std::vector<Demand> demands;
        demands.reserve(failed.size());
        for (auto group = std::span(failed); !group.empty();) {
            const auto& first = group.front();
            const auto last = std::ranges::upper_bound(group, first.key, {}, &Request::key);
            const auto matching = group.first(static_cast<std::size_t>(last - group.begin()));
            if (pending.alias(first.key, *first.source)) {
                for (const auto& other : matching.subspan(1))
                    pending.alias(other.key, *other.source);
            } else {
                demands.push_back({matching, first.target, (*first.source)->tensor.nbytes()});
            }
            group = group.subspan(matching.size());
        }

        const auto device_key = [](Device target) { return std::pair{target.type, target.index}; };
        const auto target = [&](const auto& entry) { return device_key(entry.target); };
        const auto by_size = [&](const auto& a, const auto& b) {
            return target(a) == target(b) ? a.bytes > b.bytes : target(a) < target(b);
        };
        std::ranges::sort(demands, [&](const Demand& a, const Demand& b) {
            if (a.target != b.target || a.bytes != b.bytes)
                return by_size(a, b);
            return a.aliases.front().order < b.aliases.front().order;
        });
        struct Donor {
            std::uint64_t key;
            Device target;
            std::size_t bytes;
        };
        std::vector<Donor> donors;
        const auto probes = std::min(demands.size(), device_.entries().size());
        donors.reserve(probes);
        for (std::size_t i = 0; i < probes; ++i) {
            if (measured)
                ++measured->source_pin_donor_probes;
            const auto key = *device_.next_recent(pinned_reuse_cursor_);
            const auto* donor = host_.find(key);
            const auto& resident = device_.at(key);
            const auto device = resident.tensor.device();
            const auto first = std::ranges::lower_bound(demands, device_key(device), {}, target);
            if (!donor || !(*donor)->mapped || first == demands.end() || first->target != device ||
                resident.tensor.nbytes() != (*donor)->tensor.nbytes()) {
                if (measured)
                    ++measured->source_pin_donor_missing;
                continue;
            }
            const auto& storage = (*donor)->tensor.storage();
            if (donor->use_count() != 1 || storage.use_count() != 1 || storage->owner.use_count() != 1 ||
                (resident.completion && resident.completion->pending(false))) {
                if (measured)
                    ++measured->source_pin_donor_busy;
                continue;
            }
            const auto* slot = static_cast<const MoePinnedExpertArena::Block*>(storage->owner.get());
            const auto last = std::ranges::upper_bound(demands, device_key(device), {}, target);
            if (slot->bytes() < std::prev(last)->bytes) {
                if (measured)
                    ++measured->source_pin_donor_capacity;
                continue;
            }
            donors.push_back({key, device, slot->bytes()});
        }
        std::stable_sort(donors.begin(), donors.end(), by_size);
        auto donor = donors.begin();
        bool released_tail = false;
        for (const auto& demand : demands) {
            const auto& request = demand.aliases.front();
            try {
                // Reusing a newly released tail first avoids discarding a
                // second valid RAM copy to fit this request.
                Source replacement = released_tail ? allocate(request) : Source{};
                if (!replacement) {
                    while (donor != donors.end() && target(*donor) < target(demand))
                        ++donor;
                    if (donor == donors.end() || donor->target != demand.target || donor->bytes < demand.bytes)
                        continue;
                    const auto donor_key = (donor++)->key;
                    const auto& source = host_.at(donor_key);
                    auto slot = std::static_pointer_cast<MoePinnedExpertArena::Block>(source->tensor.storage()->owner);
                    replacement = std::make_shared<HostImage>(mapped_expert_tensor(slot, demand.bytes), host_physical_,
                                                              source->mapped);
                    released_tail |= slot->retain_range(0, demand.bytes) != 0;
                    // A partial copy must never leave the old RAM key
                    // readable. Its completed GPU image remains valid.
                    host_.evict(donor_key);
                }
                add(request, replacement);
                for (const auto& alias : demand.aliases.subspan(1))
                    pending.alias(alias.key, *alias.source);
            } catch (const std::bad_alloc&) {
                // The original source remains pageable if metadata allocation fails.
            }
        }
    };
    if (!failed.empty()) {
        try {
            match_donors();
        } catch (const std::bad_alloc&) {
            // A failed optional plan leaves the unassigned sources pageable.
        }
    }
    pending.prepare_returns(
        [&](const auto& change) {
            const auto* cached = host_.find(change.key);
            return cached && *cached == change.before;
        },
        [](const HostImage& image) -> const auto& { return image.tensor.storage(); });
    if (measured)
        measured->source_pin_prepare += Clock::now() - prepare_started;
    auto publish_started = Clock::time_point{};
    try {
        pending.complete(
            [&](const auto& change) {
                auto& cached = host_.at(change.key);
                assert(cached == change.before);
                cached = change.after;
            },
            [&](const auto& copies) {
                {
                    const cuda::RoutedProfileScope copy_profile(&cuda::RoutedReplayProfile::source_pin_copy);
                    cuda::routed_copy_host_ranges(copies, &cuda::RoutedReplayProfile::pin_copies);
                }
                if (measured)
                    publish_started = Clock::now();
            });
        if (measured && pending.size())
            measured->source_pin_publish += Clock::now() - publish_started;
    } catch (const std::bad_alloc&) {
        // Sources are still pageable; donor keys were invalidated before the
        // synchronous copy, and their GPU owners were never changed.
        return;
    }
    if (pending.size())
        if (auto* measured = cuda::routed_replay_profile) {
            measured->source_pin_bytes += pending.bytes();
            measured->source_pin_images += pending.size();
            ++measured->source_pin_batches;
        }
}

std::size_t RoutedExpertCache::graph_transfer_bytes(RoutedBanks banks, std::span<const std::int64_t> ids,
                                                    std::span<RoutedUploadSlots> slots) {
    std::lock_guard lock(mutex_);
    std::size_t bytes = 0;
    for (std::size_t role = 0; role < banks.size(); ++role) {
        const auto* bank = banks[role];
        if (bank->resident.defined())
            continue;
        for (const auto expert : ids) {
            const auto key = (std::uint64_t(bank->source_id) << 32) | std::uint32_t(expert);
            if (device_.find(key))
                continue;
            if (workspace_images_) {
                const auto* image = workspace_images_->find(key);
                if (image && !image->writable)
                    continue;
            }
            if (role < slots.size()) {
                const auto* slot = slots[role].find(expert);
                if (slot && slot->available)
                    continue;
            }
            bytes += bank->bytes(expert);
        }
    }
    return bytes;
}

std::array<std::shared_ptr<const std::byte>, 3>
RoutedExpertCache::retain_ram_expert(RoutedBanks banks, std::int64_t expert, std::size_t& pageable_bytes) {
    std::lock_guard lock(mutex_);
    std::array<std::shared_ptr<const std::byte>, 3> result;
    for (std::size_t role = 0; role < banks.size(); ++role) {
        const auto key = (std::uint64_t(banks[role]->source_id) << 32) | std::uint32_t(expert);
        // A partially resident expert would repeat reads already served by VRAM.
        if (device_.find(key))
            return {};
        auto image = fixed_host_image(key);
        if (!image)
            if (const auto* cached = host_.find(key))
                image = *cached;
        if (!image && routes_) {
            // Only reuse published CPU bytes. Demanding a pending backup here
            // would pull its completion into the route-selection critical path.
            image = std::static_pointer_cast<const HostImage>(routes_->admission.completed_backup(key));
        }
        if (!image)
            return {};
        if (!image->mapped)
            pageable_bytes += banks[role]->bytes(expert);
        result[role] = std::shared_ptr<const std::byte>(image, image->tensor.data_ptr<std::byte>());
    }
    return result;
}

RoutedExpertCache::ImageSources RoutedExpertCache::snapshot_sources(const RoutedExpertBank& bank,
                                                                    std::span<const std::int64_t> ids,
                                                                    const RoutedUpload* graph_upload,
                                                                    RoutedImages& result, bool preserve_residents,
                                                                    std::optional<bool>& query_events) {
    ImageSources sources;
    const auto key = [&](auto i) { return (std::uint64_t(bank.source_id) << 32) | std::uint32_t(ids[i]); };
    sources.snapshot = snapshot_routed_sources<const HostImage>(
        ids.size(),
        [&](auto i) {
            if (const auto* image = preserve_residents ? device_.find(key(i)) : device_.get(key(i))) {
                ++device_hits_;
                if (auto* profile = cuda::routed_replay_profile)
                    profile->record_device_hit(bank.bytes(ids[i]));
                use_device_image(bank, ids[i], i, *image, graph_upload, result, query_events);
                return true;
            }
            if (workspace_images_)
                if (const auto* image = workspace_images_->find(key(i)); image && !image->writable) {
                    ++device_hits_;
                    if (auto* profile = cuda::routed_replay_profile)
                        profile->record_device_hit(bank.bytes(ids[i]));
                    use_device_image(bank, ids[i], i, image->image, graph_upload, result, query_events);
                    return true;
                }
            if (graph_upload && graph_upload->slots) {
                const auto* slot = graph_upload->slots->find(ids[i]);
                if (slot && slot->available) {
                    graph_upload->addresses[ids[i]] = reinterpret_cast<std::uintptr_t>(
                        graph_upload->device.data() + (slot->offset - graph_upload->arena_offset));
                    if (graph_upload->backing.defined())
                        result.images[i] = graph_upload->backing.narrow(0, slot->offset - graph_upload->arena_offset,
                                                                        bank.bytes(ids[i]));
                    if (auto* profile = cuda::routed_replay_profile) {
                        ++profile->reused_payload_images;
                        profile->reused_payload_bytes += bank.bytes(ids[i]);
                    }
                    return true;
                }
            }
            return false;
        },
        [&](auto i) {
            auto cached = lookup_host_image(key(i), &sources.dependencies);
            if (cached)
                ++host_hits_;
            return cached;
        });
    if (!sources.snapshot.missing.empty()) {
        const auto& reader = sources_.at(bank.source_id - 1);
        sources.read = reader.read;
        sources.read_batch = reader.read_batch;
    }
    return sources;
}

void RoutedExpertCache::read_missing_images(const RoutedExpertBank& bank, std::span<const std::int64_t> ids,
                                            ImageSources& sources, bool serving_graph, bool scratch_upload,
                                            ImageUse use) {
    auto& [host, missing] = sources.snapshot;
    if (serving_graph && !missing.empty()) {
        // A previously prepared bank may share this source.
        std::lock_guard lock(mutex_);
        std::erase_if(missing, [&](std::size_t i) {
            const auto key = (std::uint64_t(bank.source_id) << 32) | std::uint32_t(ids[i]);
            if (const auto cached = lookup_host_image(key, &sources.dependencies)) {
                host[i] = cached;
                ++host_hits_;
                return true;
            }
            return false;
        });
    }
    // Keep the source snapshot stable, but synchronize only when this phase
    // needs the bytes, after the cache mutex has been released.
    wait_routed_sources(sources.dependencies);
    if (missing.empty())
        return;
    if (bank.host_only())
        throw std::logic_error("host-only expert source lost its RAM backing: " + bank.name);
    const bool trace = (use == ImageUse::prime_device || use == ImageUse::prime_host) &&
                       cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
    using Clock = std::chrono::steady_clock;
    const auto started = trace ? Clock::now() : Clock::time_point{};
    std::size_t requested = 0;
    for (const auto i : missing)
        requested = engine::prefill_budget_add(requested, bank.bytes(ids[i]));
    const auto image_key = [](auto key) { return key; };
    bool transient, registering_source;
    {
        std::lock_guard lock(mutex_);
        registering_source = source_registration_first_ && bank.source_id > *source_registration_first_;
        if (resident_required_.contains(bank.target.index) && !registering_source)
            throw std::runtime_error("required routed residency forbids source reads after startup: " + bank.name);
        // New unpublished sources may spend spare capacity and redundant
        // mirrors, never an old source's only RAM or device image.
        scratch_upload |= registering_source;
        const bool fits = *device_.limit() >= device_demand_;
        sources.upload_only = fits && use == ImageUse::prime_device;
        if (sources.upload_only || (fits && route_warmup_depth_)) {
            transient = true;
        } else {
            transient = prepare_routed_host_sources(host_, device_, requested, requested,
                                                    routed_host_headroom(host_limit_), scratch_upload, image_key,
                                                    [&](auto deficit) { reclaim_host_locked(deficit, true); });
        }
    }
    if (registering_source) {
        trim_host_cache();
        if (requested > routed_host_headroom(host_limit_))
            throw ResourceExhausted("insufficient RAM to initialize a required routed source: " + bank.name);
    } else if (!transient || sources.upload_only)
        reclaim_host(requested, host_limit_);
    // GPU slots are already allocated. Read missing images directly into the upload packet.
    if (sources.upload_only)
        return;
    const auto reserved = trace ? Clock::now() : Clock::time_point{};
    std::vector<ReadSpan> reads;
    reads.reserve(missing.size());
    // Preserve page-locked capacity for the host tier. The startup mirrors
    // of device-resident weights are recoverable through the upload arena.
    const auto pin = use == ImageUse::prime_device ? HostPin::none
                     : serving_graph || transient  ? HostPin::reuse
                                                   : HostPin::grow;
    for (const auto i : missing) {
        const auto bytes = bank.bytes(ids[i]);
        auto image = allocate_host_image(bank.target, bytes, pin);
        reads.push_back({bank.offset(ids[i]), image->tensor.data_ptr<std::byte>(), bytes});
        host[i] = std::move(image);
    }
    const auto allocated = trace ? Clock::now() : Clock::time_point{};
    const bool bulk = use == ImageUse::prime_device || use == ImageUse::prime_host || use == ImageUse::prefill_group ||
                      scratch_upload;
    read_routed_images(sources.read, sources.read_batch, reads, bulk);
    const auto read = trace ? Clock::now() : Clock::time_point{};
    if (auto* profile = cuda::routed_replay_profile)
        profile->source_bytes += requested;

    std::lock_guard lock(mutex_);
    reads_ += reads.size();
    fetched_ += requested;
    if (transient) {
        if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
            static std::atomic<bool> reported{};
            if (!reported.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "native_prefill_temporary_source bytes=%zu\n", requested);
        }
        return;
    }
    cache_routed_host_sources(
        host_, device_, missing, image_key,
        [&](auto i) { return (std::uint64_t(bank.source_id) << 32) | std::uint32_t(ids[i]); },
        [&](auto i) { return host[i]; }, [&](auto i) { return bank.bytes(ids[i]); }, scratch_upload);
    if (trace) {
        const auto ms = [](auto from, auto to) { return std::chrono::duration<double, std::milli>(to - from).count(); };
        std::fprintf(stderr,
                     "runtime_routed_source_batch images=%zu bytes=%zu reserve_ms=%.3f allocate_ms=%.3f read_ms=%.3f "
                     "publish_ms=%.3f\n",
                     reads.size(), requested, ms(started, reserved), ms(reserved, allocated), ms(allocated, read),
                     ms(read, Clock::now()));
    }
}

namespace {
void plan_graph_upload(const RoutedExpertBank& bank, std::span<const std::int64_t> ids, const RoutedUpload* upload) {
    if (!upload || !upload->slots)
        return;
    std::vector<RoutedUploadSlots::Request> requests;
    requests.reserve(ids.size());
    for (const auto expert : ids)
        requests.push_back({static_cast<std::uint64_t>(expert), routed_upload_stride(bank.bytes(expert))});
    upload->slots->plan(std::move(requests), upload->arena_offset, std::min(upload->host.size(), upload->device.size()),
                        256);
}
} // namespace

void RoutedExpertCache::prepare_graph_upload(const RoutedExpertBank& bank, std::span<const std::int64_t> ids,
                                             const RoutedUpload& upload, ImageSources& sources,
                                             std::span<std::size_t> uploads, RoutedImages& result) {
    const cuda::RoutedProfileScope profile(&cuda::RoutedReplayProfile::transfer_plan);
    if (uploads.empty())
        return;
    auto& host = sources.snapshot.host;
    const auto& [packet, arena, addresses, mapped, packing, slots, arena_offset, backing] = upload;
    std::vector<std::size_t> offsets(uploads.size());
    std::size_t total = 0;
    for (std::size_t i = 0; i < uploads.size(); ++i) {
        offsets[i] = total;
        total = engine::prefill_budget_add(total, routed_upload_stride(bank.bytes(ids[uploads[i]])));
    }
    if (total > std::min(packet.size(), arena.size()))
        throw std::logic_error("routed graph transfer exceeded its workspace");
    std::size_t cursor = 0, direct = 0, packed = 0, high_water = 0;
    std::optional<std::size_t> last_packed_end;
    const auto stage = [&](const auto index, bool registered) {
        const auto bytes = bank.bytes(ids[index]);
        if (auto* profile = cuda::routed_replay_profile)
            profile->record_upload(&bank, ids[index], bytes);
        auto* placement = slots ? slots->find(ids[index]) : nullptr;
        const auto offset = placement ? placement->offset - arena_offset : cursor;
        if (!placement)
            cursor += routed_upload_stride(bytes);
        high_water = std::max(high_water, offset + bytes);
        const auto& image = host[index];
        const auto* source = image->tensor.template data_ptr<std::byte>();
        result.graph_host_images_.push_back(image);
        if (registered) {
            result.graph_copies.push_back({source, image->mapped, arena.data() + offset, bytes});
            direct += bytes;
        } else {
            packing.push_back({packet.data() + offset, source, bytes});
            if (mapped) {
                auto& copies = result.graph_copies;
                if (last_packed_end && *last_packed_end == offset)
                    copies.back().bytes = offset + bytes - std::size_t(copies.back().destination - arena.data());
                else
                    copies.push_back({packet.data() + offset, mapped + offset, arena.data() + offset, bytes, true});
                last_packed_end = offset + routed_upload_stride(bytes);
            }
            packed += bytes;
        }
        addresses[ids[index]] = reinterpret_cast<std::uintptr_t>(arena.data() + offset);
        if (backing.defined())
            result.images[index] = backing.narrow(0, offset, bytes);
        if (placement)
            placement->available = true;
    };
    // Contiguous staged images share one copy descriptor. The address table
    // keeps each expert's original route identity.
    for (const auto index : uploads)
        if (!mapped || !host[index]->mapped)
            stage(index, false);
    if (mapped)
        for (const auto index : uploads)
            if (host[index]->mapped)
                stage(index, true);
    if (!mapped)
        result.upload_bytes = high_water;
    std::lock_guard lock(mutex_);
    transferred_ += packed + direct;
    graph_packed_bytes_ += packed;
    graph_direct_bytes_ += direct;
}

void RoutedExpertCache::prepare_graph_layer(RoutedBanks banks, std::span<const std::int64_t> ids,
                                            std::span<const std::int64_t> resident_ids,
                                            std::span<const RoutedUpload* const> uploads,
                                            std::span<RoutedImages> prepared,
                                            const std::function<void(RoutedPhase)>& publish) {
    std::array<ImageSources, 3> sources;
    if (banks.size() < 2 || banks.size() > sources.size() || banks.size() != uploads.size() ||
        banks.size() != prepared.size())
        throw std::invalid_argument("invalid routed graph layer banks");
    const auto record_hits = [&](bool speculative) {
        // Both callers hold mutex_; the worker copies only this mode bit.
        if (routes_)
            routes_->admission.set_replay_diagnostic(cuda::routed_replay_profile != nullptr);
        for (const auto expert : resident_ids) {
            for (const auto* bank : banks) {
                const auto key = (std::uint64_t(bank->source_id) << 32) | std::uint32_t(expert);
                if (speculative ? device_.find(key) : device_.get(key)) {
                    ++device_hits_;
                    if (auto* profile = cuda::routed_replay_profile)
                        profile->record_device_hit(bank->bytes(expert));
                }
            }
        }
    };
    if (ids.empty() && std::ranges::none_of(uploads, [](const auto* upload) { return upload != nullptr; })) {
        // The empty copy packets can release the decoder before the host
        // updates its counters. The replay still holds the residency lease.
        publish(RoutedPhase::gate_up);
        publish(RoutedPhase::down);
        std::lock_guard lock(mutex_);
        record_hits(routes_ && routes_->history.pending());
        if (!resident_ids.empty())
            ++resident_graph_batches_;
        return;
    }
    bool resident = !ids.empty();
    {
        const cuda::RoutedProfileScope profile(&cuda::RoutedReplayProfile::source_snapshot);
        std::lock_guard lock(mutex_);
        const bool speculative = routes_ && routes_->history.pending();
        record_hits(speculative);
        std::optional<bool> query_events;
        for (std::size_t role = 0; role < banks.size(); ++role) {
            if (!uploads[role]) {
                resident = false;
                continue;
            }
            if (!banks[role])
                throw std::invalid_argument("missing routed graph transfer bank");
            const auto& bank = *banks[role];
            if (!bank.valid() || bank.cache.get() != this || bank.resident.defined() ||
                uploads[role]->addresses.size() != std::size_t(bank.experts) ||
                std::any_of(ids.begin(), ids.end(), [&](auto id) { return id < 0 || id >= bank.experts; }))
                throw std::invalid_argument("invalid routed graph transfer address table or expert IDs");
            auto& result = prepared[role];
            result.device = bank.target;
            if (uploads[role]->backing.defined())
                result.images.resize(ids.size());
            plan_graph_upload(bank, ids, uploads[role]);
            sources[role] = snapshot_sources(bank, ids, uploads[role], result, speculative, query_events);
            resident &= result.graph_images_.size() == ids.size() && !result.uploads_pending();
        }
        if (resident || (ids.empty() && !resident_ids.empty()))
            ++resident_graph_batches_;
    }
    const std::span<const RoutedExpertBank* const> phase_banks{banks.begin(), banks.size()};
    prepare_routed_projections(
        banks.size(),
        [&](std::size_t role) {
            if (role == 0 || role + 1 == banks.size()) {
                const auto first = role == 0 ? 0 : role;
                const auto count = role == 0 ? banks.size() - 1 : 1;
                pin_graph_sources(phase_banks.subspan(first, count), ids, std::span{sources}.subspan(first, count),
                                  uploads.subspan(first, count));
            }
            if (!uploads[role])
                return;
            // Residency is frozen for this replay. Only sources missing from the
            // snapshot need a read. Down can read while Gate/Up copies run.
            auto& source = sources[role];
            {
                const cuda::RoutedProfileScope profile(&cuda::RoutedReplayProfile::source_read);
                read_missing_images(*banks[role], ids, source, true);
            }
            std::vector<std::size_t> copies;
            const auto& host = source.snapshot.host;
            for (std::size_t i = 0; i < host.size(); ++i)
                if (host[i])
                    copies.push_back(i);
            prepare_graph_upload(*banks[role], ids, *uploads[role], source, copies, prepared[role]);
        },
        publish);
}

RoutedImages RoutedExpertCache::prepare_images(const RoutedExpertBank& bank, std::span<const std::int64_t> ids,
                                               const RoutedUpload* graph_upload, ImageUse use,
                                               const DenseTensor* prefill, const cuda::StreamHandle* upload,
                                               PrefillHostPacket* host_packet, std::span<const std::size_t> packed,
                                               std::span<const DenseTensor> slots) {
    if (use == ImageUse::prime_device && slots.size() != ids.size())
        throw std::invalid_argument("resident expert slot count differs from the upload batch");
    if (!bank.valid() || bank.cache.get() != this ||
        std::any_of(ids.begin(), ids.end(), [&](auto id) { return id < 0 || id >= bank.experts; }))
        throw std::out_of_range("routed routed expert ID is out of bounds");
    // Grouped prefill already supplies distinct IDs. Check this in linear
    // time with at most one word per request before building an inverse map.
    const auto distinct = [&] {
        if (ids.size() <= 1)
            return true;
        const auto words = (std::size_t(bank.experts) + 63) / 64;
        if (words > ids.size() || ids.size() > std::size_t(bank.experts))
            return false;
        std::vector<std::uint64_t> seen(words);
        for (const auto id : ids) {
            auto& word = seen[id / 64];
            const auto mask = std::uint64_t{1} << (id % 64);
            if (word & mask)
                return false;
            word |= mask;
        }
        return true;
    };
    if (!distinct()) {
        std::unordered_map<std::int64_t, std::size_t> positions;
        std::vector<std::int64_t> unique;
        std::vector<std::size_t> inverse;
        unique.reserve(ids.size());
        inverse.reserve(ids.size());
        for (const auto id : ids) {
            const auto [it, inserted] = positions.try_emplace(id, unique.size());
            if (inserted)
                unique.push_back(id);
            inverse.push_back(it->second);
        }
        if (unique.size() != ids.size()) {
            if (!slots.empty())
                throw std::invalid_argument("duplicate expert IDs in resident slot initialization");
            auto result = prepare_images(bank, unique, graph_upload, use, prefill, upload, nullptr, {}, {});
            if (!result.images.empty()) {
                auto selected = std::move(result.images);
                result.images.reserve(ids.size());
                for (const auto index : inverse)
                    result.images.push_back(selected.at(index));
            }
            return result;
        }
    }
    RoutedImages result;
    result.device = bank.target;
    auto& images = result.images;
    const auto initialize_images = [&] {
        images.resize(ids.size());
        if (bank.resident.defined())
            for (std::size_t i = 0; i < ids.size(); ++i)
                images[i] = bank.resident.narrow(0, bank.offset(ids[i]), bank.bytes(ids[i]));
    };
    if (graph_upload) {
        if (graph_upload->backing.defined())
            images.resize(ids.size());
        if (bank.resident.defined() || graph_upload->addresses.size() != std::size_t(bank.experts))
            throw std::invalid_argument("routed graph transfer address table differs from its bank");
    } else if (use != ImageUse::prefill_group || bank.resident.defined()) {
        initialize_images();
        if (bank.resident.defined())
            return result;
    }

    const auto key = [&](std::size_t i) {
        return (std::uint64_t(bank.source_id) << 32) | static_cast<std::uint32_t>(ids[i]);
    };
    bool preserve_residents =
        bank.host_only() || prefill || use == ImageUse::transient || PrefillExpertResidency::active();
    bool speculative = false;
    std::optional<bool> query_events;
    ImageSources sources;
    {
        std::lock_guard lock(mutex_);
        preserve_residents |= source_registration_first_.has_value();
        speculative = routes_ && routes_->history.pending();
        preserve_residents |= speculative;
        if (use == ImageUse::prefill_group) {
            std::size_t missing = 0, capacity = 0;
            for (std::size_t i = 0; i < ids.size(); ++i) {
                if (device_.find(key(i)))
                    continue;
                const auto bytes = bank.bytes(ids[i]);
                if (!missing) {
                    const auto available = cuda::default_context(bank.target.index)->available_memory();
                    capacity = routed_prefill_group_capacity(ids.size(), bytes, available) * bytes;
                }
                if (missing && bytes > capacity - std::min(capacity, missing)) {
                    ids = ids.first(i);
                    break;
                }
                missing += bytes;
            }
            initialize_images();
        }
        plan_graph_upload(bank, ids, graph_upload);
        sources = snapshot_sources(bank, ids, graph_upload, result, preserve_residents, query_events);
    }
    if (graph_upload && graph_upload->mapped_host)
        pin_graph_sources(bank, ids, sources);
    read_missing_images(bank, ids, sources, graph_upload != nullptr, prefill != nullptr, use);
    if (use == ImageUse::prime_host)
        return result;
    auto& host = sources.snapshot.host;
    std::vector<std::size_t> uploads;
    {
        std::lock_guard lock(mutex_);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (graph_upload ? graph_upload->addresses[ids[i]] != 0 : images[i].defined())
                continue;
            const auto* image = preserve_residents ? device_.find(key(i)) : device_.get(key(i));
            if (image)
                use_device_image(bank, ids[i], i, *image, graph_upload, result, query_events);
            else
                uploads.push_back(i);
        }
    }
    if (uploads.empty())
        return result;

    if (graph_upload) {
        prepare_graph_upload(bank, ids, *graph_upload, sources, uploads, result);
        return result;
    }

    const cuda::DeviceGuard guard(bank.target.index);
    const auto stream = upload ? *upload : cuda::stream_from_pool(false, bank.target.index);
    const cuda::StreamGuard transfer(stream);
    // Warmup uploads transient expert images on a separate stream. The captured
    // path uses fixed transfer arenas, so these images are not graph scratch.
    const bool graph_warmup = cuda::GraphAllocationPlan::current() || cuda::GraphAllocationPlan::warming();
    std::size_t upload_bytes = 0;
    for (const auto i : uploads)
        upload_bytes = engine::prefill_budget_add(upload_bytes, bank.bytes(ids[i]));
    if (!prefill && slots.empty() && !graph_warmup && !preserve_residents) {
        const auto context = cuda::default_context(bank.target.index);
        if (context->available_routed_weight_memory(0) < upload_bytes)
            reclaim_device(bank.target, upload_bytes, false);
    }
    std::size_t retained = 0;
    if (!bank.host_only() && !prefill && !speculative && use != ImageUse::transient) {
        std::unique_lock residency(residency_);
        std::lock_guard lock(mutex_);
        const auto limit = *device_.limit();
        if (routes_ && !preserve_residents) {
            const auto protect = [&](auto image) { return routes_->retained.contains(image, routes_->experts); };
            std::stable_partition(uploads.begin(), uploads.end(), [&](auto i) { return protect(key(i)); });
        }
        const auto available = preserve_residents ? device_.available() : limit;
        std::size_t retained_bytes = 0;
        for (const auto i : uploads) {
            const auto bytes = routed_upload_stride(bank.bytes(ids[i]));
            if (bytes > available - retained_bytes)
                break;
            retained_bytes += bytes;
            ++retained;
        }
        if (!preserve_residents) {
            const auto protect = [&](auto image) {
                return routes_ && routes_->retained.contains(image, routes_->experts);
            };
            RoutedBackupPlan<std::uint64_t> backups;
            trim_routed_lru(
                device_, limit - retained_bytes, [this](auto key) { return recoverable_device(key, false); }, protect,
                [&](auto victim) {
                    // Optional admission must not exchange the last cached
                    // source for a duplicate of its incoming RAM image.
                    if (!recoverable_device(victim, false) &&
                        !preserve_device_source(victim, device_.at(victim), {victim}, &backups))
                        return;
                    evict_device(victim, false, nullptr, false);
                });
            while (retained_bytes > device_.available() && retained)
                retained_bytes -= routed_upload_stride(bank.bytes(ids[uploads[--retained]]));
        }
    }
    std::vector<std::size_t> offsets;
    offsets.reserve(uploads.size());
    std::size_t packet_bytes = 0, cursor = 0;
    for (const auto i : uploads) {
        offsets.push_back(cursor);
        const auto bytes = bank.bytes(ids[i]);
        packet_bytes = engine::prefill_budget_add(cursor, bytes);
        cursor = engine::prefill_budget_add(cursor, routed_upload_stride(bytes));
    }
    if (prefill) {
        if (packet_bytes > prefill->nbytes())
            throw std::invalid_argument("routed upload destination is too small");
        prefill->record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        for (std::size_t slot = 0; slot < uploads.size(); ++slot)
            images[uploads[slot]] = prefill->narrow(0, offsets[slot], bank.bytes(ids[uploads[slot]]));
    }
    std::vector<DenseTensor> allocations(uploads.size());
    const auto allocate_target = [&](std::size_t index) -> DenseTensor& {
        auto& target = images[uploads[index]];
        const auto bytes = bank.bytes(ids[uploads[index]]);
        if (!prefill) {
            if (!slots.empty()) {
                allocations[index] = slots[uploads[index]];
                target = allocations[index].narrow(0, 0, bytes);
                target.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
            } else {
                const cuda::RoutedWeightAllocationScope allocation(graph_warmup || index < retained);
                const auto allocate = [&] {
                    allocations[index] = cuda::empty({static_cast<std::int64_t>(routed_upload_stride(bytes))},
                                                     TensorOptions{}.device(bank.target).dtype(kUInt8));
                    return allocations[index].narrow(0, 0, bytes);
                };
                try {
                    target = allocate();
                } catch (const ResourceExhausted&) {
                    if (graph_warmup)
                        throw;
                    reclaim_device(bank.target, upload_bytes, false);
                    target = allocate();
                }
            }
        }
        return target;
    };
    const bool direct =
        !sources.upload_only && std::all_of(uploads.begin(), uploads.end(), [&](auto i) { return host[i]->mapped; });
    std::shared_ptr<cuda::Event> ready;
    std::size_t direct_bytes = 0;
    bool staging_wait = false;
    if (prefill && host_packet && std::ranges::equal(uploads, packed))
        ready = host_packet->upload(*prefill, packet_bytes, stream);
    if (!ready && (direct || packet_bytes <= upload_packet_limit)) {
        std::lock_guard lock(staging_mutex_);
        auto slot = staging_.end();
        for (auto candidate = staging_.begin(); candidate != staging_.end(); ++candidate) {
            if (!candidate->idle())
                continue;
            if (direct) {
                slot = candidate;
                break;
            }
            const auto capacity = candidate->packet.defined() ? candidate->packet.nbytes() : 0;
            const auto selected = slot != staging_.end() && slot->packet.defined() ? slot->packet.nbytes() : 0;
            // Prefer a fitting idle packet, then the largest reusable packet.
            if (slot == staging_.end() ||
                (capacity >= packet_bytes && (selected < packet_bytes || capacity < selected)) ||
                (capacity < packet_bytes && selected < packet_bytes && capacity > selected))
                slot = candidate;
        }
        if (slot == staging_.end() && uploads.size() > 1) {
            slot = direct ? staging_.begin()
                          : std::find_if(staging_.begin(), staging_.end(), [packet_bytes](const Upload& upload) {
                                return upload.packet.defined() && upload.packet.nbytes() >= packet_bytes;
                            });
            if (slot == staging_.end())
                slot = staging_.begin();
            // Reuse an in-flight pinned packet once its transfer finishes.
            // Per-image pageable copies would synchronize a whole wave.
            slot->wait();
            staging_wait = true;
        }
        if (slot != staging_.end()) {
            slot->sources.clear();
            if (!direct && (!slot->packet.defined() || slot->packet.nbytes() < packet_bytes) &&
                routed_host_headroom(host_limit_) >= packet_bytes) {
                try {
                    const cuda::PinnedReclaimPause optional_packet;
                    const auto capacity =
                        std::min({std::bit_ceil(packet_bytes), upload_packet_limit, routed_host_headroom(host_limit_)});
                    if (capacity < packet_bytes)
                        throw ResourceExhausted("insufficient RAM for expert upload staging");
                    slot->packet = cuda::empty({static_cast<std::int64_t>(capacity)},
                                               TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(true));
                } catch (const ResourceExhausted&) {
                }
            }
            if (direct || (slot->packet.defined() && slot->packet.nbytes() >= packet_bytes)) {
                ready = cuda::make_graph_resource<cuda::Event>();
                try {
                    auto* packet = slot->packet.defined() ? slot->packet.data_ptr<std::byte>() : nullptr;
                    if (sources.upload_only)
                        sources.read_packet(packet, bank, ids, uploads, offsets);
                    const auto* option = cuda::env_lookup("TYLOINFER_MOE_NATIVE_DMA_BATCH");
                    const auto mode = option ? std::clamp(std::atoi(option), 0, 2) : 2;
                    const bool native = mode && uploads.size() > 1 && cuda::NativeDmaBatch::available();
                    const bool mixed = native && prefill && !direct &&
                                       std::ranges::any_of(uploads, [&](auto i) { return host[i]->mapped != nullptr; });
                    std::vector<cuda::DmaCopy> copies;
                    copies.reserve(uploads.size());
                    std::unordered_map<const void*, CUdeviceptr> aliases;
                    std::vector<std::shared_ptr<const HostImage>> owners;
                    if (direct || mixed) {
                        if (native)
                            aliases.reserve(uploads.size());
                        owners.reserve(uploads.size());
                    }
                    std::vector<HostCopy> packing;
                    if (!direct)
                        packing.reserve(uploads.size());
                    for (std::size_t index = 0; index < uploads.size(); ++index) {
                        auto& target = allocate_target(index);
                        const auto& image = host[uploads[index]];
                        const auto bytes = bank.bytes(ids[uploads[index]]);
                        if (!image) {
                            copies.push_back({target.data_ptr(), packet + offsets[index], bytes});
                            continue;
                        }
                        const auto* source = image->tensor.data_ptr<std::byte>();
                        if (direct || (mixed && image->mapped)) {
                            copies.push_back({target.data_ptr(), source, bytes});
                            if (native)
                                aliases.emplace(source, reinterpret_cast<CUdeviceptr>(image->mapped));
                            owners.push_back(image);
                            direct_bytes += bytes;
                        } else {
                            auto* packed = packet + offsets[index];
                            packing.push_back({packed, source, bytes});
                            if (!prefill || mixed)
                                copies.push_back({target.data_ptr(), packed, bytes});
                            else if (index + 1 < uploads.size())
                                std::memset(packed + bytes, 0, offsets[index + 1] - offsets[index] - bytes);
                        }
                    }
                    if (!packing.empty())
                        copy_host_ranges(packing);
                    if (!direct && prefill && !mixed)
                        copies.push_back({prefill->data_ptr(), packet, packet_bytes});

                    cudaPointerAttributes attributes{};
                    if (!direct && native && copies.size() > 1)
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaPointerGetAttributes(&attributes, packet));
                    const auto base = reinterpret_cast<CUdeviceptr>(attributes.devicePointer);
                    if (!native || copies.size() == 1 ||
                        !cuda::NativeDmaBatch::submit(
                            copies, stream.stream(), mode, [&](const void* source, std::size_t) -> CUdeviceptr {
                                if (const auto alias = aliases.find(source); alias != aliases.end())
                                    return alias->second;
                                return base ? base + (static_cast<const std::byte*>(source) - packet) : 0;
                            })) {
                        for (const auto& copy : copies)
                            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(copy.destination, copy.source, copy.bytes,
                                                                        cudaMemcpyHostToDevice, stream.stream()));
                    }
                    ready->record(stream.stream());
                    if (mixed && cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
                        static std::atomic<bool> reported{};
                        if (!reported.exchange(true, std::memory_order_relaxed))
                            std::fprintf(stderr, "native_prefill_mixed_source direct=%zu staged=%zu\n", owners.size(),
                                         packing.size());
                    }
                    slot->sources = std::move(owners);
                    slot->ready = ready;
                    slot->exchange.reset();
                } catch (...) {
                    if (cudaStreamSynchronize(stream.stream()) != cudaSuccess)
                        std::terminate();
                    throw;
                }
            }
        }
    }
    if (ready)
        result.fences().ready.insert(ready);
    else {
        DenseTensor packet;
        if (sources.upload_only) {
            packet = cuda::empty({static_cast<std::int64_t>(packet_bytes)}, TensorOptions{}.device(kCPU).dtype(kUInt8));
            sources.read_packet(packet.data_ptr<std::byte>(), bank, ids, uploads, offsets);
        }
        for (std::size_t slot = 0; slot < uploads.size(); ++slot) {
            auto& target = allocate_target(slot);
            const auto& image = host[uploads[slot]];
            cuda::copy_into(target, image ? image->tensor : packet.narrow(0, offsets[slot], target.nbytes()), false);
        }
    }
    auto completion = ready ? std::make_shared<UploadCompletion>(UploadCompletion{ready, {}}) : nullptr;
    std::unique_lock residency(residency_);
    std::lock_guard lock(mutex_);
    transferred_ += upload_bytes;
    reads_ += sources.packet_reads;
    fetched_ += sources.packet_read_bytes;
    staging_waits_ += staging_wait;
    direct_upload_bytes_ += direct_bytes;
    for (std::size_t slot = 0; slot < retained; ++slot) {
        const auto i = uploads[slot];
        const auto bytes = routed_upload_stride(bank.bytes(ids[i]));
        if (bytes <= *device_.limit() - device_.used() && !device_.find(key(i))) {
            device_.put(key(i), DeviceImage{images[i], completion, allocations[slot].nbytes()}, bytes,
                        preserve_residents);
            record_resident_change(key(i));
        }
    }
    return result;
}

void RoutedExpertCache::release_mirrors_if_resident() {
    // Fixed CPU sources live outside the LRU. In-flight transfers own their own references.
    if (device_.entries().size() == device_image_count_ && !host_.empty())
        host_.clear();
}

void RoutedExpertCache::record_resident_change(std::uint64_t key) {
    auto& bank = sources_.at((key >> 32) - 1);
    bank.revision = ++resident_revision_;
    bank.changed.at(std::uint32_t(key)) = bank.revision;
    if (routes_)
        routes_->admission.resident_changed(routes_->retained, device_.revision(), key,
                                            [&] { return device_.find(key); });
}

bool RoutedExpertCache::recoverable_device(std::uint64_t key, bool grouped) const {
    const auto image = device_.entries().find(key);
    if (image == device_.entries().end())
        return true;
    const auto backed = [&](auto member) {
        return !member || !device_.entries().contains(member) || host_.entries().contains(member) ||
               (routes_ && routes_->admission.has_backup(member));
    };
    return grouped ? std::ranges::all_of(displaced_->members(image->second.value.tensor.get_device(), key), backed)
                   : backed(key);
}

bool RoutedExpertCache::preserve_device_source(std::uint64_t key, const DeviceImage& image,
                                               const std::unordered_set<std::uint64_t>& protected_keys,
                                               RoutedBackupPlan<std::uint64_t>* backups) {
    if (host_.find(key) || (routes_ && routes_->admission.has_backup(key)))
        return true;
    const auto bytes = image.tensor.nbytes();
    if (bytes > *host_.limit())
        return false;
    const auto resident = [&](auto candidate) { return device_.find(candidate) != nullptr; };
    if (backups)
        backups->reserve(host_, bytes, protected_keys, resident);
    else
        reserve_routed_backup_room(host_, bytes, protected_keys, resident);
    const auto pending = routes_ ? routes_->admission.backup_bytes() : 0;
    if (bytes > host_.available() - std::min(host_.available(), pending))
        return false;
    const auto reusable = pinned_ ? pinned_->free_bytes() : 0;
    if (bytes > reusable && bytes - reusable > routed_host_headroom(host_limit_))
        return false;
    const auto occupied = [&] { return host_physical_->load() + (pinned_ ? pinned_->reserved_bytes() : 0); };
    try {
        auto backup = routed_host_backup(*host_.limit(), occupied, [&] {
            return allocate_host_image(image.tensor.device(), bytes, HostPin::reuse, true);
        });
        if (!backup)
            return false;
        // Wall time includes stream setup, producer waits and the blocking
        // D2H copy, excluding host allocation and deferred stream retirement.
        const auto started = std::chrono::steady_clock::now();
        {
            const cuda::DeviceGuard guard(image.tensor.get_device());
            // A graph may wait for host service on its compute stream. Use an
            // independent stream and join only this immutable image's producer.
            auto& owner = readback_streams_[image.tensor.get_device()];
            if (!owner)
                owner = std::make_shared<cuda::Stream>(image.tensor.get_device());
            const cuda::StreamHandle stream(image.tensor.get_device(), owner->get(), owner);
            const cuda::StreamGuard transfer(stream);
            if (image.completion) {
                if (image.completion->ready)
                    TYLOINFER_NATIVE_CUDA_CHECK(
                        cudaStreamWaitEvent(stream.stream(), image.completion->ready->get(), 0));
                if (image.completion->exchange)
                    TYLOINFER_NATIVE_CUDA_CHECK(
                        cudaStreamWaitEvent(stream.stream(), image.completion->exchange->wait_recorded().get(), 0));
            }
            cuda::copy_into(backup->tensor, image.tensor, false);
        }
        unique_d2h_ns_ +=
            std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - started).count();
        unique_d2h_bytes_ += bytes;
        ++unique_d2h_copies_;
        host_.put(key, std::move(backup), bytes, true);
        return true;
    } catch (const ResourceExhausted&) {
        return false;
    }
}

void RoutedExpertCache::evict_device(std::uint64_t key, bool remember_displaced, PrefillRouteJournal* prompt,
                                     bool preserve_source, RoutedBackupPlan<std::uint64_t>* backups) {
    const auto release = [&](auto image) {
        if (!device_.find(image))
            return;
        device_.evict(image);
        record_resident_change(image);
    };
    const auto* image = device_.find(key);
    if (!image)
        return;
    if (preserve_source && !recoverable_device(key, remember_displaced)) {
        const auto members = remember_displaced ? displaced_->members(image->tensor.get_device(), key)
                                                : std::array<std::uint64_t, 3>{key, 0, 0};
        const std::unordered_set<std::uint64_t> protected_keys(members.begin(), members.end());
        for (const auto member : members)
            if (const auto* victim = member ? device_.find(member) : nullptr) {
                if (!preserve_device_source(member, *victim, protected_keys, backups) &&
                    resident_required_.contains(victim->tensor.get_device()))
                    throw ResourceExhausted("required routed residency cannot discard the last expert copy");
            }
    }
    if (remember_displaced) {
        displaced_->displace(
            image->tensor.device().index, key, [&](auto member) { return device_.find(member) != nullptr; }, release,
            prompt);
    } else
        release(key);
}

void RoutedExpertCache::trim_device(std::size_t bytes, bool remember_displaced) {
    if (device_.used() <= bytes)
        return;
    const bool trace = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
    const auto started = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto resident = device_.used();
    const std::array before{unique_d2h_bytes_, unique_d2h_copies_, unique_d2h_ns_};
    RoutedBackupPlan<std::uint64_t> backups;
    trim_routed_lru(
        device_, bytes, [this, remember_displaced](auto key) { return recoverable_device(key, remember_displaced); },
        [](auto) { return false; }, [&](auto key) { evict_device(key, remember_displaced, prefill_, true, &backups); });
    if (trace)
        std::fprintf(stderr,
                     "runtime_routed_trim target_bytes=%zu resident_before=%zu resident_after=%zu elapsed_ms=%.3f "
                     "d2h_bytes=%llu d2h_copies=%llu d2h_ms=%.3f\n",
                     bytes, resident, device_.used(),
                     std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count(),
                     static_cast<unsigned long long>(unique_d2h_bytes_ - before[0]),
                     static_cast<unsigned long long>(unique_d2h_copies_ - before[1]),
                     (unique_d2h_ns_ - before[2]) * 1e-6);
}

void RoutedExpertCache::set_device_limit(std::size_t bytes, bool remember_displaced) {
    trim_device(bytes, remember_displaced);
    device_.limit(bytes);
}

void RoutedExpertCache::resize(std::size_t bytes, bool remember_displaced) {
    std::unique_lock residency(residency_);
    std::lock_guard lock(mutex_);
    if (workspace_budget_) {
        workspace_budget_ = bytes;
        bytes = std::min(bytes, device_.used());
    }
    set_device_limit(bytes, remember_displaced);
}

std::shared_ptr<const RoutedExpertCache::HostImage> RoutedExpertCache::workspace_source(std::uint64_t key) const {
    const auto found = host_.entries().find(key);
    if (found != host_.entries().end())
        return found->second.value;
    if (workspace_images_)
        if (const auto* image = workspace_images_->find(key); image && image->source.owner)
            return std::static_pointer_cast<const HostImage>(image->source.owner);
    return routes_ ? std::static_pointer_cast<const HostImage>(routes_->admission.completed_backup(key)) : nullptr;
}

std::vector<RoutedWorkspaceBacking<std::uint64_t>>
RoutedExpertCache::workspace_backing(Device device, std::size_t minimum, std::size_t* capacity) const {
    const bool trace = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false) ||
                       cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_MEMORY", false);
    RoutedWorkspaceProbe probe;
    auto result = find_routed_workspace(
        device_, device, minimum, 1, [](const DeviceImage& image) -> const auto& { return image.tensor.storage(); },
        [](const DeviceImage& image) { return !image.completion || !image.completion->pending(true); },
        [this](auto key) { return routes_ && routes_->retained.contains(key, routes_->experts); },
        [this](auto key) { return recoverable_device(key, true); }, capacity, trace ? &probe : nullptr,
        !resident_required_.contains(device.index));
    if (trace)
        std::fprintf(stderr,
                     "runtime_routed_workspace_probe device=%d capacity_query=%d minimum_bytes=%zu "
                     "total_backing_bytes=%zu eligible_backing_bytes=%zu pending_backing_bytes=%zu "
                     "aliased_backing_bytes=%zu pending_aliased_backing_bytes=%zu backings=%zu "
                     "pending_backings=%zu aliased_backings=%zu selected_backings=%zu\n",
                     device.index, int(capacity != nullptr), minimum, probe.total_bytes, probe.eligible_bytes,
                     probe.pending_bytes, probe.aliased_bytes, probe.pending_aliased_bytes, probe.backings,
                     probe.pending_backings, probe.aliased_backings, result.size());
    return result;
}

std::size_t RoutedExpertCache::lendable_bytes(Device device) const {
    std::lock_guard lock(mutex_);
    if (workspace_budget_)
        return 0;
    std::size_t capacity = 0;
    workspace_backing(device, 0, &capacity);
    return capacity;
}

std::vector<std::shared_ptr<TensorStorage>> RoutedExpertCache::take_workspace(Device device, std::size_t bytes) {
    if (!bytes)
        return {};
    std::unique_lock residency(residency_);
    std::lock_guard lock(mutex_);
    if (workspace_budget_)
        return {};
    const auto backings = workspace_backing(device, bytes);
    if (backings.empty())
        return {};
    std::unordered_set<std::uint64_t> protected_keys;
    for (const auto& backing : backings)
        for (const auto key : backing.images)
            for (const auto member : displaced_->members(device.index, key))
                if (member && device_.find(member))
                    protected_keys.insert(member);
    RoutedBackupPlan<std::uint64_t> backups;
    for (const auto key : protected_keys) {
        const auto& image = device_.at(key);
        if (!preserve_device_source(key, image, protected_keys, &backups) && resident_required_.contains(device.index))
            throw ResourceExhausted("required routed residency cannot lend an unbacked expert image");
    }
    auto saved = std::make_unique<WorkspaceImages>();
    saved->index.reserve(device_.entries().size());
    auto [owners, images] = detach_routed_workspace(
        backings, device_,
        [&](auto key) {
            std::array<std::optional<std::uint64_t>, 3> result;
            const auto members = displaced_->members(device.index, key);
            for (std::size_t i = 0; i < members.size(); ++i)
                if (members[i])
                    result[i] = members[i];
            return result;
        },
        [](const auto& image) { return image.tensor; },
        [this](auto key) {
            auto source = workspace_source(key);
            return source ? RoutedWorkspaceSource{source, source->tensor.template data_ptr<std::byte>(), source->mapped}
                          : RoutedWorkspaceSource{};
        },
        [this](auto key) { evict_device(key, true, nullptr, false); });
    if (owners.empty())
        return {};
    saved->images = std::move(images);
    for (std::size_t i = 0; i < saved->images.size(); ++i)
        saved->index.emplace_back(saved->images[i].key, i);
    std::ranges::sort(saved->index);
    workspace_images_ = std::move(saved);
    // Borrowed backing still occupies VRAM until the loan finishes.
    workspace_budget_ = *device_.limit();
    set_device_limit(device_.used());
    return owners;
}

void RoutedExpertCache::return_workspace(std::optional<WorkspaceRegions> writes, const PrefillRouteJournal* hint) {
    std::unique_lock residency(residency_);
    std::lock_guard lock(mutex_);
    if (!workspace_budget_)
        return;
    const auto budget = *std::exchange(workspace_budget_, {});
    auto saved = std::move(workspace_images_);
    // A loan may outlive a host budget reduction. Reattach its retained
    // sources before replacing or discarding the borrowed device identities.
    std::unordered_set<std::uint64_t> protected_keys;
    for (const auto& image : saved->images)
        protected_keys.insert(image.key);
    RoutedBackupPlan<std::uint64_t> backups;
    for (const auto& image : saved->images) {
        if (!image.source.owner || host_.find(image.key))
            continue;
        const auto source = std::static_pointer_cast<const HostImage>(image.source.owner);
        backups.reserve(host_, source->tensor.nbytes(), protected_keys,
                        [&](auto key) { return device_.find(key) != nullptr; });
        if (source->tensor.nbytes() <= host_.available())
            host_.put(image.key, source, source->tensor.nbytes(), true);
    }
    std::vector<std::pair<std::uint64_t, std::uint64_t>> replacements;
    if (writes && !writes->empty() && hint && routes_ && learning_ && !saved->images.empty())
        try {
            const auto device = saved->images.front().view.get_device();
            const auto layers = routed_workspace_layer_heat(
                *hint, routes_->history, routes_->bundles, routes_->admission.has_decode_history(),
                [&](const auto& bundle) {
                    return bundle.sources.front() && bundle.count && routes_->experts[bundle.first].device == device;
                });
            const auto replace = [&](std::uint64_t key,
                                     const auto& old) -> std::optional<RoutedWorkspaceReplacement<DeviceImage>> {
                // The loan's saved source expires when its slot changes identity.
                // Keep the original identity if that source is its last copy.
                if (!host_.find(old.key) && !routes_->admission.has_backup(old.key))
                    return std::nullopt;
                const auto source = workspace_source(key);
                if (!source || !source->tensor.nbytes() || source->tensor.nbytes() > old.view.nbytes())
                    return std::nullopt;
                auto view = old.view.narrow(0, 0, source->tensor.nbytes());
                auto image = old.image;
                image.capacity = image.capacity ? image.capacity : old.view.nbytes();
                image.tensor = view;
                return RoutedWorkspaceReplacement<DeviceImage>{
                    std::move(image), std::move(view), {source, source->tensor.data_ptr<std::byte>(), source->mapped}};
            };
            const auto identity = [](auto key) { return key; };
            replacements =
                refine_routed_workspace(device_, saved->images, *writes, layers, identity, identity, replace);
        } catch (const std::bad_alloc&) {
            // The original images are still available for return.
        }
    return_routed_workspace(
        device_, budget, std::move(saved->images), writes, [this](auto key) { record_resident_change(key); },
        [this](auto bytes) {
            transferred_ += bytes;
            restored_bytes_ += bytes;
        });
    release_mirrors_if_resident();
    std::size_t replaced = 0;
    for (const auto& [outgoing, incoming] : replacements) {
        if (const auto* image = device_.find(incoming)) {
            displaced_->consume(image->tensor.get_device(), {&outgoing, 1});
            ++replaced;
        }
    }
    if (replaced && cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
        std::fprintf(stderr, "runtime_prefill_loan_refine projections=%zu\n", replaced);
}

void RoutedExpertCache::reclaim_device(Device device, std::size_t available, bool remember_displaced) {
    std::unique_lock residency(residency_);
    std::lock_guard lock(mutex_);
    if (!available)
        return;
    const auto context = cuda::default_context(device.index);
    const auto free_before = context->available_memory();
    if (free_before >= available)
        return;
    const bool trace = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
    const auto started = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    const auto resident = device_.used();
    const std::array before{unique_d2h_bytes_, unique_d2h_copies_, unique_d2h_ns_};
    context->reclaim_idle_memory();

    auto free = context->available_memory();
    if (free < available) {
        RoutedBackupPlan<std::uint64_t> backups;
        reclaim_routed_backing(
            device_, device, available - free, 1,
            [](const DeviceImage& image) -> const auto& { return image.tensor.storage(); },
            [this](auto key) { return routes_ && routes_->retained.contains(key, routes_->experts); },
            [&](auto key) { return recoverable_device(key, remember_displaced); },
            [&](auto key) { evict_device(key, remember_displaced, prefill_, true, &backups); }, false,
            [&] {
                if (workspace_budget_)
                    device_.limit(device_.used());
                context->reclaim_idle_memory();
                free = context->available_memory();
                return available - std::min(available, free);
            });
    }
    if (trace)
        std::fprintf(
            stderr,
            "runtime_routed_reclaim device=%d requested_free=%zu free_before=%zu free_after=%zu resident_before=%zu "
            "resident_after=%zu elapsed_ms=%.3f d2h_bytes=%llu d2h_copies=%llu d2h_ms=%.3f\n",
            device.index, available, free_before, free, resident, device_.used(),
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count(),
            static_cast<unsigned long long>(unique_d2h_bytes_ - before[0]),
            static_cast<unsigned long long>(unique_d2h_copies_ - before[1]), (unique_d2h_ns_ - before[2]) * 1e-6);
}

void RoutedExpertCache::share_host(std::size_t available) {
    if (available && routed_host_headroom(host_limit_) < available)
        trim_host_cache();
    std::unique_lock lock(mutex_);
    auto limit = shared_host_cache_limit(ordinary_host_budget_ - reserved_host_bytes_, host_.used(),
                                         routed_host_headroom(host_limit_), available);
    // Existing GPU mirrors release RAM first. Evacuation uses only the
    // remaining unique RAM images and never exchanges a resident expert.
    if (host_.used() > limit) {
        reclaim_host_locked(host_.used() - limit, true);
        const auto deficit = host_.used() - std::min(host_.used(), limit);
        lock.unlock();
        trim_host_cache();
        bool interrupted = false;
        evacuate_host(deficit, interrupted);
        if (interrupted)
            return;
        trim_host_cache();
        lock.lock();
        limit = shared_host_cache_limit(ordinary_host_budget_ - reserved_host_bytes_, host_.used(),
                                        routed_host_headroom(host_limit_), available);
    }
    limit_routed_host(host_, limit, device_, [](auto key) { return key; });
    if (reserved_host_bytes_ && available) {
        const auto free = routed_host_headroom(host_limit_);
        if (available > free) {
            reclaim_host_locked(available - free, false);
            lock.unlock();
            trim_host_cache();
            lock.lock();
        }
        if (routed_host_headroom(host_limit_) < available)
            throw ResourceExhausted("host-only expert sources leave insufficient RAM for the requested reservation");
    }
}

std::size_t RoutedExpertCache::reclaim_upload_packets(std::size_t bytes) {
    auto staged = prefill_packets_->reclaim(bytes);
    decltype(staging_) retired;
    if (staged < bytes) {
        // Allocation from a staging slot can itself request host reclamation.
        std::unique_lock lock(staging_mutex_, std::try_to_lock);
        if (!lock)
            return staged;
        auto registration = cuda::try_host_registration();
        if (registration.owns_lock()) {
            for (std::size_t i = 0; i < staging_.size() && staged < bytes; ++i) {
                auto& upload = staging_[i];
                if (!upload.idle())
                    continue;
                auto& saved = retired[i];
                if (upload.packet.defined() && upload.packet.storage().use_count() != 1) {
                    // The upload completed, but the packet's storage is still leased.
                    saved.sources = std::move(upload.sources);
                    continue;
                }
                saved = std::exchange(upload, {});
                if (saved.packet.defined())
                    staged += saved.packet.nbytes();
                // Release pinned storage before another graph can enter. The
                // remaining owners may use the graph retirement queue.
                saved.packet = {};
            }
        }
    }
    return staged;
}

std::size_t RoutedExpertCache::reclaim(std::size_t bytes) {
    auto staged = reclaim_upload_packets(bytes);
    if (staged >= bytes)
        return staged;
    std::unique_lock lock(mutex_);
    staged += reclaim_host_locked(bytes - staged, true);
    if (staged >= bytes)
        return staged;
    lock.unlock();
    bool interrupted = false;
    staged += evacuate_host(bytes - staged, interrupted);
    if (staged >= bytes || interrupted)
        return staged;
    lock.lock();
    return staged + reclaim_host_locked(bytes - staged, false);
}

std::size_t RoutedExpertCache::evacuate_host(std::size_t bytes, bool& interrupted) {
    if (!bytes)
        return 0;
    std::vector<Device> devices;
    {
        std::lock_guard lock(mutex_);
        if (workspace_budget_ || prefill_ || fixed_graph_views_.use_count() > 1 || !device_.available())
            return 0;
        for (const auto& reader : sources_) {
            const auto bank = reader.bank.lock();
            if (!bank || !bank->target.is_cuda() || bank->host_only() || bank->resident.defined())
                continue;
            if (std::ranges::find(devices, bank->target) == devices.end())
                devices.push_back(bank->target);
        }
    }
    std::size_t released = 0;
    for (std::size_t next = 0; next < devices.size(); ++next) {
        const auto device = devices[next];
        if (released >= bytes)
            break;
        const cuda::DeviceGuard guard(device.index);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(cuda::current_stream(device.index).stream(), &capture));
        if (capture != cudaStreamCaptureStatusNone)
            continue;
        std::unique_lock residency(residency_, std::try_to_lock);
        if (!residency)
            continue;
        std::unique_lock lock(mutex_);
        if (workspace_budget_ || prefill_ || fixed_graph_views_.use_count() > 1 || !device_.available())
            continue;
        const auto physical = cuda::default_context(device.index)->available_routed_weight_memory(0);
        auto remaining = std::min(device_.available(), physical);
        if (!remaining)
            continue;
        std::vector<RoutedAdmission::Candidate> candidates;
        std::unordered_map<std::uint64_t, std::shared_ptr<const HostImage>> sources;
        std::size_t selected = 0;
        for (auto it = host_.keys().rbegin(); it != host_.keys().rend() && selected < bytes - released; ++it) {
            const auto key = *it;
            if (device_.find(key))
                continue;
            const auto bank = sources_.at((key >> 32) - 1).bank.lock();
            if (!bank || bank->target != device || bank->host_only() || bank->resident.defined())
                continue;
            const auto& source = host_.at(key);
            if (source.use_count() != 1 || source->tensor.storage().use_count() != 1)
                continue;
            const auto size = source->tensor.nbytes();
            const auto capacity = routed_upload_stride(size);
            if (capacity > remaining)
                continue;
            RoutedAdmission::Candidate candidate{std::size_t(key >> 32), std::uint32_t(key), 0.f, true, {}};
            candidate.images.push_back({key, size, capacity, true, source->mapped != nullptr});
            candidates.push_back(std::move(candidate));
            sources.emplace(key, source);
            selected += size;
            remaining -= capacity;
        }
        if (candidates.empty())
            continue;
        if (!routes_)
            routes_ = std::make_unique<Routes>();
        auto& admission = routes_->admission;
        AdmissionChanges placement{*this, {}, {}};
        std::vector<RoutedAdmission::Change> published;
        const auto before = host_physical_->load(std::memory_order_relaxed) + (pinned_ ? pinned_->reserved_bytes() : 0);
        const auto host_free = routed_host_headroom(host_limit_);
        const auto submitted = admission.admit(
            candidates, device, device_.available(), physical, 0, host_free,
            [&](const RoutedAdmission::Image& image) {
                const auto& owner = sources.at(image.key);
                return RoutedAdmission::Source{owner->tensor.data_ptr<std::byte>(), owner->mapped, owner};
            },
            [](const auto&) { return DenseTensor{}; }, [](const auto&) { return RoutedAdmission::Backup{}; },
            [&](std::span<const RoutedAdmission::Change> changes) {
                published.assign(changes.begin(), changes.end());
                placement.publish(changes);
                for (const auto& change : changes) {
                    const auto& image = sources.at(change.incoming);
                    admission.retain_host_source(
                        {change.incoming, image->tensor, image, change.ready, image->mapped != nullptr, {}, false, {}});
                }
            },
            [&](auto) {
                placement.rollback();
                for (const auto& change : published)
                    admission.finish_host_source(change.incoming, change.source.get(), false);
            },
            candidates.size(), false, 0, *host_.limit(),
            [&](auto, const auto&) { return std::array<std::size_t, 3>{0, host_free, 0}; }, [](auto&) {}, nullptr,
            nullptr, {}, true);
        if (!submitted)
            continue;
        transferred_ += submitted;
        // Publication owns all source and target storage before either lock
        // is released. Only this pressure operation waits for its own upload.
        lock.unlock();
        residency.unlock();
        std::exception_ptr error;
        try {
            for (const auto& change : published)
                change.ready->wait();
        } catch (...) {
            error = std::current_exception();
        }
        lock.lock();
        bool lost = false;
        for (const auto& change : published) {
            const auto* current = device_.find(change.incoming);
            const bool same = current && current->tensor.storage() == change.target.storage() &&
                              current->tensor.data_ptr() == change.target.data_ptr();
            if (error) {
                // A concurrently replaced image belongs to its new owner.
                if (same)
                    evict_device(change.incoming, false, nullptr, false);
                admission.finish_host_source(change.incoming, change.source.get(), !host_.find(change.incoming));
                continue;
            }
            if (!same) {
                lost = true;
                admission.finish_host_source(change.incoming, change.source.get(), !host_.find(change.incoming));
                continue;
            }
            const auto* host = host_.find(change.incoming);
            if (host && host->get() == change.source.get())
                host_.evict(change.incoming);
            admission.finish_host_source(change.incoming, change.source.get(), false);
            host_evacuated_bytes_ += sources.at(change.incoming)->tensor.nbytes();
            ++host_evacuated_images_;
        }
        for (const auto& change : published)
            admission.retire_upload(change.ready);
        published.clear();
        sources.clear();
        if (error)
            std::rethrow_exception(error);
        // Do not let this pressure call discard a source whose new GPU image
        // was borrowed or removed while DMA was running.
        if (lost) {
            interrupted = true;
            const auto after =
                host_physical_->load(std::memory_order_relaxed) + (pinned_ ? pinned_->reserved_bytes() : 0);
            return released + before - std::min(before, after);
        }
        reclaim_host_locked(bytes - released, true);
        const auto after = host_physical_->load(std::memory_order_relaxed) + (pinned_ ? pinned_->reserved_bytes() : 0);
        released += before - std::min(before, after);
        // Admission bounds pageable packets. Continue in that same bounded
        // pipeline while another unique image can use the remaining capacity.
        if (released < bytes && device_.available())
            devices.push_back(device);
    }
    return released;
}

std::size_t RoutedExpertCache::reclaim_duplicates(std::size_t bytes) {
    // Reusable transfer packets are small execution resources. Release
    // redundant weight mirrors before forcing the next layer to pin again.
    std::size_t released;
    {
        std::lock_guard lock(mutex_);
        released = reclaim_host_locked(bytes, true);
    }
    return released >= bytes ? released : released + reclaim_upload_packets(bytes - released);
}

std::size_t RoutedExpertCache::compact_pinned(std::size_t bytes) {
    if (!pinned_)
        return 0;
    return pinned_->compact(bytes, host_, idle_pinned_block, [&](auto& image, auto block) {
        const auto* alias = reinterpret_cast<const std::byte*>(block->mapped_data());
        image = std::make_shared<HostImage>(mapped_expert_tensor(std::move(block), image->tensor.nbytes()),
                                            host_physical_, alias);
    });
}

std::size_t RoutedExpertCache::reclaim_pinned(std::size_t bytes) {
    auto released = reclaim_upload_packets(bytes);
    if (released >= bytes)
        return released;
    std::lock_guard lock(mutex_);
    if (routes_)
        released = engine::prefill_budget_add(released, routes_->admission.reclaim_idle_packets(bytes - released));
    if (released >= bytes || !pinned_)
        return released;
    released = engine::prefill_budget_add(released, pinned_->trim(bytes - released));
    if (released >= bytes)
        return released;
    released = engine::prefill_budget_add(released, compact_pinned(bytes - released));
    if (released >= bytes)
        return released;

    const auto has_room = [&](std::size_t copy_bytes) { return routed_host_headroom(host_limit_) >= copy_bytes; };
    const auto copy_pageable = [&](const auto& image) -> std::shared_ptr<const HostImage> {
        const auto size = image->tensor.nbytes();
        if (!has_room(size))
            return {};
        auto copy = allocate_host_image(Device(kCPU), size, HostPin::none, true);
        copy_host_range({copy->tensor.data_ptr(), image->tensor.data_ptr(), size});
        return copy;
    };
    return engine::prefill_budget_add(
        released, pinned_->demote(bytes - released, host_, idle_pinned_block, has_room, copy_pageable));
}

std::size_t RoutedExpertCache::pinned_expert_bytes() const {
    std::lock_guard lock(mutex_);
    return pinned_ ? pinned_->reserved_bytes() : 0;
}

std::size_t RoutedExpertCache::reclaim_host_locked(std::size_t bytes, bool duplicates_only) {
    if (!bytes)
        return 0;
    duplicates_only |= source_registration_first_.has_value();
    const auto occupied = [&] {
        return host_physical_->load(std::memory_order_relaxed) + (pinned_ ? pinned_->reserved_bytes() : 0);
    };
    const auto before = occupied();
    // An idle packet may still own its former RAM sources. Release those
    // completed leases before deciding whether a cache handle can free RAM.
    {
        std::unique_lock staging(staging_mutex_, std::try_to_lock);
        if (staging)
            for (auto& upload : staging_)
                if (upload.idle())
                    upload.sources.clear();
    }
    const auto staged = routes_ ? routes_->admission.reclaim_idle_packets(bytes) : 0;
    const auto released = engine::prefill_budget_add(staged, before - std::min(before, occupied()));
    if (released >= bytes)
        return released;
    return released + reclaim_routed_host(
                          host_, device_, bytes - released, duplicates_only, [](auto key) { return key; }, occupied,
                          [](const auto& image) {
                              return !image->mapped && image.use_count() == 1 &&
                                     image->tensor.storage().use_count() == 1;
                          },
                          [&](auto remaining) {
                              if (pinned_)
                                  pinned_->trim(remaining);
                          },
                          [&](auto remaining) { compact_pinned(remaining); });
}

std::size_t RoutedExpertCache::budget() const {
    std::lock_guard lock(mutex_);
    return workspace_budget_.value_or(*device_.limit());
}

std::size_t RoutedExpertCache::resident_bytes() const {
    std::lock_guard lock(mutex_);
    return device_.used();
}

std::size_t RoutedExpertCache::cache_demand() const {
    std::lock_guard lock(mutex_);
    return device_demand_;
}

bool RoutedExpertCache::host_routes_required() const {
    std::lock_guard lock(mutex_);
    return host_routes_required_;
}

std::uint64_t RoutedExpertCache::streamed_bytes() const {
    std::lock_guard lock(mutex_);
    return transferred_;
}

std::unordered_set<std::uint64_t> RoutedExpertCache::retained_source_keys() const {
    std::unordered_set<std::uint64_t> result;
    if (routes_)
        for (const auto& backup : routes_->admission.backup_images())
            if (backup.owner)
                result.insert(backup.key);
    if (workspace_images_)
        for (const auto& image : workspace_images_->images)
            if (image.source.owner || !image.writable)
                result.insert(image.key);
    return result;
}

std::size_t RoutedExpertCache::uncovered_bytes_locked() const {
    std::size_t coverage = host_only_bytes_;
    for (const auto& [key, entry] : device_.entries())
        coverage += entry.value.tensor.nbytes();
    for (const auto& [key, entry] : host_.entries())
        if (!device_.entries().contains(key))
            coverage += entry.bytes;
    for (const auto key : retained_source_keys()) {
        if (device_.entries().contains(key) || host_.entries().contains(key))
            continue;
        if (const auto bank = sources_.at((key >> 32) - 1).bank.lock())
            coverage += bank->bytes(std::uint32_t(key));
    }
    return source_bytes_ - std::min(coverage, source_bytes_);
}

std::size_t RoutedExpertCache::uncovered_bytes(Device device) const {
    std::lock_guard lock(mutex_);
    return uncovered_bytes_locked(device);
}

void RoutedExpertCache::require_resident(Device device) {
    if (!device.is_cuda() || device.index < 0)
        throw std::invalid_argument("required routed residency needs a CUDA device");
    std::lock_guard lock(mutex_);
    const auto missing = uncovered_bytes_locked(device);
    if (missing)
        throw ResourceExhausted("routed expert residency required; " + std::to_string(missing) +
                                " bytes remain outside RAM and VRAM");
    resident_required_.insert(device.index);
}

std::size_t RoutedExpertCache::uncovered_bytes_locked(Device device) const {
    std::size_t bytes = 0;
    const auto retained = retained_source_keys();
    for (const auto& source : sources_) {
        const auto bank = source.bank.lock();
        if (!bank || bank->target != device || bank->resident.defined() || bank->host_only())
            continue;
        for (std::int64_t expert = 0; expert < bank->experts; ++expert) {
            const auto key = (std::uint64_t(bank->source_id) << 32) | expert;
            if (!device_.entries().contains(key) && !host_.entries().contains(key) && !retained.contains(key))
                bytes += bank->bytes(expert);
        }
    }
    return bytes;
}

RoutedTimings RoutedExpertCache::timings() const {
    std::lock_guard lock(mutex_);
    return {graph_packing_ns_, cpu_math_ns_.load(std::memory_order_relaxed),
            cpu_extra_wait_ns_.load(std::memory_order_relaxed), unique_d2h_ns_};
}

ExpertActivitySnapshot RoutedExpertCache::expert_activity() const {
    std::lock_guard lock(mutex_);
    ExpertActivitySnapshot result;
    if (!routes_)
        return result;
    for (std::size_t index = 0; index < routes_->bundles.size(); ++index) {
        const auto& group = routes_->bundles[index];
        std::vector<std::shared_ptr<const RoutedExpertBank>> banks;
        for (auto source : group.identity)
            if (source && source <= sources_.size())
                if (auto bank = sources_[source - 1].bank.lock())
                    banks.push_back(std::move(bank));
        if (banks.empty())
            continue;
        ExpertActivity row;
        row.id = std::to_string(index);
        row.layer = routed_startup_layer(banks.front()->name, banks.front()->layer);
        row.device = banks.front()->target.index;
        row.sampled = true;
        row.heat.reserve(group.count);
        row.resident.reserve(group.count);
        for (std::size_t expert = 0; expert < group.count; ++expert) {
            row.heat.push_back(std::max(0.f, routes_->history.total_heat(index, static_cast<int>(expert))));
            std::size_t bytes = 0, resident = 0;
            for (const auto& bank : banks) {
                const auto size = bank->bytes(expert);
                bytes += size;
                const auto key = (std::uint64_t(bank->source_id) << 32) | expert;
                if (bank->resident.defined() || device_.entries().contains(key))
                    resident += size;
            }
            row.resident.push_back(bytes ? static_cast<std::uint8_t>(255.0 * resident / bytes) : 0);
        }
        result.push_back(std::move(row));
    }
    return result;
}

std::vector<std::pair<std::string, double>> RoutedExpertCache::metrics() const {
    std::lock_guard lock(mutex_);
    const auto cold = uncovered_bytes_locked();
    std::size_t mirrored = 0, retained_host = 0;
    for (const auto& [key, entry] : host_.entries())
        if (device_.entries().contains(key))
            mirrored += entry.bytes;
    if (routes_)
        for (const auto& image : routes_->admission.backup_images())
            if (image.host_ready && !host_.entries().contains(image.key)) {
                retained_host += image.target.nbytes();
                if (device_.entries().contains(image.key))
                    mirrored += image.target.nbytes();
            }
    return {{"resident_expert_cache_bytes", double(device_.used())},
            {"expert_cache_budget_bytes", double(*device_.limit())},
            {"routed_permanent_expert_bytes", double(permanent_bytes_)},
            {"ram_expert_enabled", double(host_.used() != 0 || host_only_bytes_ != 0 || retained_host != 0)},
            {"ram_expert_payload_bytes", double(host_.used() + retained_host + host_only_bytes_)},
            {"ram_expert_unique_payload_bytes", double(host_.used() + retained_host - mirrored + host_only_bytes_)},
            {"ram_expert_duplicate_payload_bytes", double(mirrored)},
            {"ram_expert_physical_bytes",
             double(host_physical_->load(std::memory_order_relaxed) + (pinned_ ? pinned_->reserved_bytes() : 0))},
            {"ram_expert_pinned_reserved_bytes", double(pinned_ ? pinned_->reserved_bytes() : 0)},
            {"ram_expert_cache_budget_bytes", double(*host_.limit() + reserved_host_bytes_)},
            {"ram_expert_pcie_read_bytes", double(transferred_)},
            {"ram_expert_cache_hits", double(host_hits_)},
            {"ram_expert_cache_misses", double(reads_)},
            {"ram_expert_cache_evictions", double(host_.evictions())},
            {"ssd_expert_enabled", double(cold != 0)},
            {"ssd_expert_payload_bytes", double(cold)},
            {"ssd_expert_bytes_read", double(fetched_)},
            {"ssd_expert_read_count", double(reads_)},
            {"expert_logical_transfer_bytes", double(transferred_)},
            {"expert_cpu_experts", double(cpu_experts_.load(std::memory_order_relaxed))},
            {"expert_cpu_math_batches", double(cpu_math_batches_.load(std::memory_order_relaxed))},
            {"expert_cpu_math_ms", double(cpu_math_ns_.load(std::memory_order_relaxed)) * 1e-6},
            {"expert_cpu_extra_wait_ms", double(cpu_extra_wait_ns_.load(std::memory_order_relaxed)) * 1e-6},
            {"expert_cpu_observation_samples", double(cpu_observation_samples_.load(std::memory_order_relaxed))},
            {"expert_cpu_observation_skipped_samples",
             double(cpu_observation_skipped_samples_.load(std::memory_order_relaxed))},
            {"expert_cpu_gpu_wait_samples", double(cpu_gpu_wait_samples_.load(std::memory_order_relaxed))},
            {"routed_unique_d2h_bytes", double(unique_d2h_bytes_)},
            {"routed_unique_d2h_copies", double(unique_d2h_copies_)},
            {"routed_unique_d2h_ms", double(unique_d2h_ns_) * 1e-6},
            {"routed_host_evacuated_bytes", double(host_evacuated_bytes_)},
            {"routed_host_evacuated_images", double(host_evacuated_images_)},
            {"gguf_decode_residency_restored_bytes", double(restored_bytes_)},
            {"gguf_graph_expert_exchange_bytes", double(exchanged_bytes_)},
            {"gguf_graph_resident_batches", double(resident_graph_batches_)},
            {"gguf_staging_waits", double(staging_waits_)},
            {"gguf_eager_pinned_source_bytes", double(direct_upload_bytes_)},
            {"gguf_graph_pageable_pack_bytes", double(graph_packed_bytes_)},
            {"gguf_graph_pageable_pack_ms", double(graph_packing_ns_) * 1e-6},
            {"gguf_graph_pinned_source_bytes", double(graph_direct_bytes_)},
            {"expert_cache_hits", double(device_hits_)},
            {"expert_cache_misses", double(host_hits_) + double(reads_)},
            {"expert_cache_evictions", double(device_.evictions())}};
}

} // namespace tyloi::weights
