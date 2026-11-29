#include "engine/weights/cache/ggml.h"
#include "engine/weights/moe/residency/prefill_routes.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/cache/routed_host.h"
#include "engine/weights/cache/routed_admission.h"
#include "engine/weights/cache/routed_prefill_admission.h"
#include "engine/generation/prefill/budget.h"

#include "components/error.h"
#include "engine/backends/cpu/native/host_copy.h"
#include "engine/backends/cuda/executor/graph/routed_profile.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/dma_batch.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/weights/moe/prepare/projection.h"
#include "engine/weights/moe/routed_groups.h"
#include "engine/weights/moe/prepare/prefill_uploads.h"
#include "engine/weights/moe/residency/ranker.h"
#include "engine/weights/moe/residency/retention.h"
#include "engine/weights/moe/residency/routes.h"
#include "engine/weights/cache/routed_startup.h"
#include "engine/weights/cache/routed_upload_slots.h"

#include <algorithm>
#include <cassert>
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

DenseTensor mapped_expert_tensor(std::shared_ptr<MoePinnedExpertArena::Block> block, std::size_t bytes) {
    auto storage = std::make_shared<TensorStorage>();
    storage->base = block->data();
    storage->bytes = bytes;
    storage->device = Device(kCPU);
    storage->pinned = true;
    storage->owner = std::move(block);
    const auto view = make_contiguous_view(
        storage->base, std::array{static_cast<std::int64_t>(bytes)}, kUInt8, storage->device);
    return DenseTensor(std::move(storage), view);
}

} // namespace

struct GgmlExpertCache::WorkspaceImages {
    std::vector<RoutedWorkspaceImage<std::uint64_t, DeviceImage>> images;
};

struct GgmlExpertCache::Routes {
    struct Bundle {
        std::array<std::uint32_t, 3> sources;
        std::size_t first, count;
    };
    std::optional<std::size_t> register_bundle(std::span<const GgmlExpertBank* const> banks);
    engine::RouteHistory history{{}, engine::RouteHistory::HeatMode::count, engine::expert_usage_retention};
    std::vector<Bundle> bundles;
    std::vector<ExpertRetention> experts;
    RoutedAdmission admission;
    ExpertRetentionIndex retained;
};

struct GgmlExpertCache::AdmissionChanges {
    struct Victim {
        std::uint64_t key;
        DeviceImage image;
        std::size_t bytes;
    };
    GgmlExpertCache& cache;
    std::vector<Victim> victims;
    std::vector<std::uint64_t> inserted;

    void publish(std::span<const RoutedAdmission::Change> changes) {
        victims.clear();
        inserted.clear();
        cache.device_.reserve_entries(cache.device_.entries().size() + changes.size());
        victims.reserve(changes.size());
        inserted.reserve(changes.size());
        for (const auto& change : changes) if (change.outgoing) {
            const auto& entry = cache.device_.entries().at(change.outgoing);
            victims.push_back({change.outgoing, entry.value, entry.bytes});
            cache.evict_device(change.outgoing);
        }
        for (const auto& change : changes) {
            auto source = std::static_pointer_cast<const HostImage>(change.source);
            auto target = change.target.narrow(0, 0, source->tensor.nbytes());
            auto completion = std::make_shared<UploadCompletion>(UploadCompletion{{}, change.ready});
            const auto charge = change.charge ? change.charge : change.capacity;
            cache.device_.put(change.incoming, DeviceImage{std::move(target), std::move(completion)}, charge);
            inserted.push_back(change.incoming);
            cache.record_resident_change(change.incoming);
        }
    }

    void rollback() {
        for (const auto key : inserted) cache.evict_device(key);
        for (auto& [key, image, bytes] : victims) {
            cache.device_.put(key, std::move(image), bytes);
            cache.record_resident_change(key);
        }
    }
};

std::optional<std::size_t> GgmlExpertCache::Routes::register_bundle(
        std::span<const GgmlExpertBank* const> banks) {
    std::array<std::uint32_t, 3> sources{};
    std::size_t bytes = 0;
    const auto count = std::size_t(banks.front()->experts);
    const auto device = banks.front()->target;
    for (std::size_t i = 0; i < banks.size(); ++i) {
        const auto* bank = banks[i];
        if (!bank || bank->target != device || std::size_t(bank->experts) != count ||
            bank->image.packed.defined() ||
            std::find(sources.begin(), sources.begin() + i, bank->source_id) != sources.begin() + i)
            return std::nullopt;
        if (std::size_t(bank->expert_bytes) > SIZE_MAX - bytes)
            throw std::overflow_error("GGML expert group size overflows");
        bytes += bank->expert_bytes;
        sources[i] = bank->source_id;
    }
    const auto selected = std::find_if(bundles.begin(), bundles.end(),
        [&](const auto& group) { return group.sources == sources; });
    if (selected != bundles.end()) return std::size_t(selected - bundles.begin());
    for (const auto& group : bundles)
        for (const auto source : sources)
            if (source && std::find(group.sources.begin(), group.sources.end(), source) != group.sources.end())
                return std::nullopt;
    bundles.reserve(bundles.size() + 1);
    experts.reserve(experts.size() + count);
    retained.reserve(sources);
    history.add_bundle({static_cast<int>(count), true});
    bundles.push_back({sources, experts.size(), count});
    admission.invalidate();
    for (std::size_t expert = 0; expert < count; ++expert)
        experts.push_back({(std::uint64_t(sources.front()) << 32) | expert,
            device.index, bytes, 0, false});
    retained.bind(sources, bundles.back().first, count);
    return bundles.size() - 1;
}

GgmlExpertCache::HostImage::HostImage(DenseTensor value, std::atomic_size_t& counter, const std::byte* alias)
    : tensor(std::move(value)), mapped(alias), physical(counter) {
    if (!mapped) physical.fetch_add(tensor.nbytes(), std::memory_order_relaxed);
}

GgmlExpertCache::HostImage::~HostImage() {
    const auto bytes = tensor.nbytes();
    tensor = {};
    if (!mapped) physical.fetch_sub(bytes, std::memory_order_relaxed);
}

std::shared_ptr<GgmlExpertCache::HostImage> GgmlExpertCache::allocate_host_image(
        Device device, std::size_t bytes, HostPin pin, bool locked) {
    std::shared_ptr<MoePinnedExpertArena::Block> block;
    if (pinned_ && pin != HostPin::none) {
        std::unique_lock lock(mutex_, std::defer_lock);
        if (!locked) lock.lock();
        block = pinned_->allocate(device.index, bytes, *host_.limit(), host_limit_, pin == HostPin::grow);
    }
    if (!block) {
        auto tensor = cuda::empty({static_cast<std::int64_t>(bytes)}, TensorOptions{}.device(kCPU).dtype(kUInt8));
        return std::make_shared<HostImage>(std::move(tensor), host_physical_);
    }
    const auto* alias = reinterpret_cast<const std::byte*>(block->mapped_data());
    return std::make_shared<HostImage>(mapped_expert_tensor(std::move(block), bytes), host_physical_, alias);
}

bool GgmlExpertCache::UploadCompletion::pending(bool query, bool consumer) {
    // Callers hold the cache mutex. Every image from this packet shares this
    // state, so completed copies never add another CUDA Event dependency.
    if (query && ready && ready->ready()) ready.reset();
    if (query && exchange && ((consumer && exchange->landed()) || exchange->ready())) exchange.reset();
    return bool(ready || exchange);
}

bool GgmlExpertCache::Upload::idle() const {
    return (!ready || ready->ready()) && (!exchange || exchange->ready());
}

void GgmlExpertCache::Upload::wait() const {
    if (ready) ready->synchronize();
    if (exchange) exchange->wait_recorded().synchronize();
}

GgmlExpertCache::GgmlExpertCache(std::size_t device_bytes, std::size_t host_bytes, std::size_t host_limit)
    : prefill_packets_(std::make_unique<PrefillHostPackets>()),
      pinned_(cuda::options::moe_direct_ram() ? std::make_unique<RoutedPinnedHost>() : nullptr),
      displaced_(std::make_unique<RoutedDisplacements>()),
      host_(routed_host_cache_budget(host_bytes, host_limit)),
      device_(device_bytes), host_limit_(host_limit), ordinary_host_budget_(*host_.limit()) {}

GgmlExpertCache::~GgmlExpertCache() {
    for (const auto& upload : staging_) {
        try { upload.wait(); } catch (...) {}
    }
}

std::uint32_t GgmlExpertCache::register_source(const std::shared_ptr<const GgmlExpertBank>& bank,
        source::Source::TensorReader read, source::Source::TensorBatchReader read_batch) {
    std::lock_guard lock(mutex_);
    const bool resident = bank->image.packed.defined();
    const auto bytes = resident ? bank->backing_nbytes() :
        static_cast<std::size_t>(bank->expert_bytes * bank->experts);
    auto& total = resident ? permanent_bytes_ : source_bytes_;
    if (sources_.size() == UINT32_MAX || bytes > SIZE_MAX - total)
        throw std::overflow_error("GGML expert sources exceed cache limits");
    sources_.push_back({bank, std::move(read), std::move(read_batch), 0,
        std::vector<std::uint64_t>(resident ? 0 : std::size_t(bank->experts))});
    total += bytes;
    host_routes_required_ |= !bank->resident_addresses.defined();
    return static_cast<std::uint32_t>(sources_.size());
}

void GgmlExpertCache::observe_routes(std::span<const GgmlExpertBank* const> banks, const DenseTensor& ids,
        int row_offset, int row_total, bool prefill, std::int64_t visit, std::int64_t visits) {
    if (banks.size() < 2 || banks.size() > 3 || !ids.defined() || !ids.is_cpu() || ids.scalar_type() != kInt32 ||
        ids.dim() != 2 || !ids.is_contiguous()) throw std::invalid_argument("invalid GGML route sample");
    std::lock_guard lock(mutex_);
    if (!*device_.limit() || (!learning_ && (!routes_ || !routes_->history.pending()))) return;
    if (prefill_ && prefill_->empty()) return;
    if (prefill && !prefill_) return;
    if (std::any_of(banks.begin(), banks.end(), [this](const auto* bank) {
            return !bank || bank->cache.get() != this;
        })) return;
    if (!routes_) routes_ = std::make_unique<Routes>();
    auto& route = *routes_;
    const auto group = route.register_bundle(banks);
    if (!group) return;
    const auto bundle = *group;
    const auto& sources = route.bundles[bundle].sources;
    const std::array<std::uint64_t, 3> slots{sources[0], sources[1], sources[2]};
    displaced_->register_banks(banks.front()->target.index, slots);
    const std::span ids_view{ids.data_ptr<std::int32_t>(), std::size_t(ids.numel())};
    if (prefill_) {
        if (ids.size(0) > INT32_MAX) throw std::overflow_error("GGML prefill route rows overflow");
        prefill_->observe(bundle, route.bundles[bundle].count, ids_view, static_cast<int>(ids.size(0)),
            row_offset, row_total, visit, visits);
        return;
    }
    route.history.observe(bundle, ids_view, static_cast<int>(ids.size(0)), false, row_offset, row_total, learning_);
    if (!route.history.pending()) route.admission.sample();
}

void GgmlExpertCache::attach_prefill(PrefillRouteJournal& journal) {
    std::lock_guard lock(mutex_);
    if (prefill_ || (routes_ && routes_->history.pending()))
        throw std::logic_error("invalid GGML prompt route journal");
    prefill_ = &journal;
}

void GgmlExpertCache::detach_prefill(const PrefillRouteJournal& journal) noexcept {
    std::lock_guard lock(mutex_);
    if (prefill_ == &journal) prefill_ = nullptr;
}

void GgmlExpertCache::finish_prefill(PrefillRouteJournal& journal, std::span<const std::uint8_t> accepted) {
    std::lock_guard lock(mutex_);
    if (!learning_ || !routes_ ||
            !journal.commit(routes_->history, accepted, !routes_->admission.has_decode_history())) return;
    auto& route = *routes_;
    observed_prefill_ = true;
    route.admission.prompt();
    displaced_->finish_prefill(journal);
}

void GgmlExpertCache::begin_routes(int rows) {
    std::lock_guard lock(mutex_);
    if (!routes_) routes_ = std::make_unique<Routes>();
    if (prefill_) throw std::logic_error("GGML prompt routes are pending");
    routes_->history.begin(rows);
}

void GgmlExpertCache::commit_routes(std::span<const std::uint8_t> keep, bool single_sequence) {
    std::lock_guard lock(mutex_);
    if (!routes_) return;
    auto& route = *routes_;
    if (learning_) route.history.publish_recency(keep, single_sequence, [&](auto bundle, auto expert) {
        for (const auto source : route.bundles[bundle].sources)
            if (source) device_.get((std::uint64_t(source) << 32) | std::uint32_t(expert));
    });
    if (route.history.commit(keep, single_sequence, learning_).heat_routes) route.admission.sample();
}

void GgmlExpertCache::discard_routes() noexcept {
    std::lock_guard lock(mutex_);
    if (routes_) routes_->history.discard();
}

bool GgmlExpertCache::set_learning(bool enabled) {
    std::lock_guard lock(mutex_);
    return std::exchange(learning_, enabled);
}

bool GgmlExpertCache::refresh_retention() {
    std::lock_guard lock(mutex_);
    if (!routes_ || !learning_ || prefill_ || workspace_budget_ || routes_->history.pending()) return false;
    auto& route = *routes_;
    return route.admission.update(route.history, route.experts, *device_.limit(), route.bundles);
}

void GgmlExpertCache::admit_routes(Device device, std::size_t workspace_reserve) {
    if (refresh_retention()) exchange_resident_slots(device, workspace_reserve);
}

bool GgmlExpertCache::admission_due() {
    std::lock_guard lock(mutex_);
    return routes_ && learning_ && !prefill_ && !workspace_budget_ &&
        routes_->admission.due(routes_->history, *device_.limit());
}

void GgmlExpertCache::prime_sources(Device device, std::size_t workspace_reserve,
        const ExpertStartupProfile& profile) {
    const cuda::DeviceGuard guard(device.index);
    const PrefillExpertResidency preserve;
    const auto context = cuda::default_context(device.index);
    std::vector<std::shared_ptr<const GgmlExpertBank>> banks;
    std::vector<RoutedStartupSource> sources;
    std::size_t device_room;
    {
        std::lock_guard lock(mutex_);
        device_room = device_.available();
        banks.reserve(sources_.size());
        for (const auto& source : sources_) {
            const auto bank = source.bank.lock();
            if (!bank || bank->target != device || bank->image.packed.defined()) continue;
            banks.push_back(bank);
            sources.push_back({banks.size(), bank->name, {}});
            const auto bytes = static_cast<std::size_t>(bank->expert_bytes);
            sources.back().images.resize(bank->experts, {bytes,
                static_cast<std::size_t>(ggml_upload_stride(bank->expert_bytes)), false, false});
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
    RoutedStartup plan(sources, profile);
    const auto materialize = [&](RoutedStartupTier tier, std::uint64_t id, std::span<const std::int64_t> experts,
            std::span<const DenseTensor> slots) {
        try {
            const auto& bank = *banks[id - 1];
            const auto count = std::max<std::size_t>(1, upload_packet_limit / bank.expert_bytes);
            const auto use = tier == RoutedStartupTier::device ? ImageUse::prime_device : ImageUse::prime_host;
            while (!experts.empty()) {
                const auto batch = experts.first(std::min(count, experts.size()));
                const auto targets = slots.empty() ? slots : slots.first(batch.size());
                prepare_images(bank, batch, nullptr, use, nullptr, nullptr, nullptr, {}, targets);
                experts = experts.subspan(batch.size());
                slots = slots.subspan(targets.size());
            }
        } catch (const MfqResourceExhausted&) {
            // Keep completed images when another allocator takes the spare bytes.
        }
    };
    const auto host_room = [&] {
        std::lock_guard lock(mutex_);
        reserve_distinct_routed_sources(host_, uncovered_bytes_locked(), [&](auto key) {
            return device_.find(key) != nullptr;
        });
        refresh();
        return routed_startup_host_space(host_.available(), host_limit_);
    };
    const auto pinned_room = [&] {
        std::lock_guard lock(mutex_);
        return pinned_ ? pinned_->startup_room(device.index, *host_.limit(), host_limit_) : 0;
    };
    plan.warm(device, device_room,
        [&] { return context->available_routed_weight_memory(workspace_reserve); },
        host_room, pinned_room, materialize, workspace_reserve, [&](auto bytes) {
            std::lock_guard lock(mutex_);
            reclaim_host_locked(bytes, true);
        });
    std::lock_guard lock(mutex_);
    plan.register_routes([&](std::span<const std::uint64_t> sources, std::span<const float> heat) {
        displaced_->register_banks(device.index, sources);
        std::array<const GgmlExpertBank*, 3> group{};
        for (std::size_t role = 0; role < sources.size(); ++role)
            group[role] = banks[sources[role] - 1].get();
        if (!routes_) routes_ = std::make_unique<Routes>();
        if (const auto bundle = routes_->register_bundle(std::span{group}.first(sources.size()))) {
            if (!heat.empty()) routes_->history.seed(*bundle, heat);
            routes_->admission.invalidate();
        }
    });
}

void GgmlExpertCache::restore_decode(Device device, std::size_t workspace_reserve, bool restore_displaced) {
    refresh_retention();
    exchange_resident_slots(device, workspace_reserve, true, restore_displaced);
}

void GgmlExpertCache::exchange_resident_slots(Device device, std::size_t workspace_reserve,
        bool boundary, bool restore_displaced) {
    const cuda::DeviceGuard guard(device.index);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(cuda::current_stream(device.index).stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone) return;
    std::unique_lock residency(residency_, std::try_to_lock);
    if (!residency) return;
    std::lock_guard lock(mutex_);
    if (!routes_ || prefill_ || workspace_budget_ || routes_->history.pending() || fixed_graph_views_.use_count() > 1) return;
    auto& route = *routes_;
    if (boundary) {
        std::lock_guard staging_lock(staging_mutex_);
        for (auto& upload : staging_)
            if (upload.packet.defined() && upload.idle()) route.admission.reuse_upload_packet(upload.packet);
    }
    const auto* displaced = boundary && restore_displaced ? displaced_->pending(device.index, [&](auto key) {
        const auto* image = device_.find(key);
        return image && (!image->completion || !image->completion->pending(true));
    }) : nullptr;
    const auto* prompt = displaced ? displaced_->prompt_images(device.index) : nullptr;
    const auto context = cuda::default_context(device.index);
    const bool no_refill_room = boundary && !displaced && (!device_.available() ||
        !context->available_routed_weight_memory(workspace_reserve));
    route.admission.collect([&](const RoutedAdmission::Backup& backup) {
        if (host_.find(backup.key)) return true;
        if (backup.target.nbytes() > host_.available()) return false;
        host_.put(backup.key, std::static_pointer_cast<const HostImage>(backup.owner), backup.target.nbytes(), true);
        return true;
    });
    if (no_refill_room) {
        for (std::size_t bundle = 0; bundle < route.bundles.size(); ++bundle) {
            const auto& group = route.bundles[bundle];
            if (group.count && route.experts[group.first].device == device.index)
                route.history.clear_refill_heat(bundle);
        }
        displaced_->retire_prompt(device.index);
        return;
    }
    auto candidate_scope = route.admission.candidates();
    auto& candidates = candidate_scope.values;
    const auto resident = boundary ? std::span<const RoutedAdmission::ResidentRoles>{} :
        route.admission.resident_roles(route.retained, device_.revision(), route.experts.size(), device_.entries(),
            [](auto key) { return std::optional{key}; }, [](const auto& item) -> const auto& { return item.value; });
    const auto inspect = [](std::uint64_t key, std::size_t bytes, const DeviceImage* resident) {
        RoutedAdmission::Image image;
        image.key = key;
        image.bytes = bytes;
        image.capacity = static_cast<std::size_t>(ggml_upload_stride(static_cast<std::int64_t>(bytes)));
        if (resident) {
            image.resident = true;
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
            image.source = backup || bool(reader.read);
            if (image.source && !backup) image.recovery_bytes = image.bytes;
        }
    };
    candidates.reserve(route.experts.size());
    for (std::size_t bundle = 0; bundle < route.bundles.size(); ++bundle) {
        const auto& group = route.bundles[bundle];
        const auto roles = RoutedAdmission::role_count(group.sources);
        const auto margin = prompt && displaced_->prompt_bundle(bundle) ? route.history.refill_margin(bundle) : 0.f;
        const auto challenger = boundary ? 0.f : RoutedAdmission::hottest_missing(
            std::span(route.experts).subspan(group.first, group.count),
            resident.subspan(group.first, group.count), device.index);
        std::array<std::shared_ptr<const GgmlExpertBank>, 3> banks{};
        for (std::size_t role = 0; role < group.sources.size(); ++role)
            if (const auto source = group.sources[role]) banks[role] = sources_.at(source - 1).bank.lock();
        for (std::size_t expert = 0; expert < group.count; ++expert) {
            const auto& retention = route.experts[group.first + expert];
            if (retention.device != device.index) continue;
            const auto* occupied = boundary ? nullptr : &resident[group.first + expert];
            if (occupied && !RoutedAdmission::live_candidate(retention, occupied->count, roles, challenger))
                continue;
            const auto heat = boundary ? route.history.refill_heat(bundle, static_cast<int>(expert)) : retention.heat;
            RoutedAdmission::Candidate candidate{bundle, expert, heat, retention.retained, {}};
            candidate.displaced = RoutedDisplacements::contains(displaced, group.sources, expert);
            candidate.refill_margin = margin;
            if (boundary && !candidate.select_for_refill(restore_displaced)) continue;
            for (std::size_t role = 0; role < group.sources.size(); ++role) {
                const auto source = group.sources[role];
                if (!source) continue;
                const auto& bank = banks[role];
                if (!bank) { candidate.images.clear(); break; }
                const auto key = (std::uint64_t(source) << 32) | expert;
                const auto* image = occupied ? static_cast<const DeviceImage*>(occupied->slots[candidate.images.size()])
                                             : device_.find(key);
                candidate.images.push_back(inspect(key, static_cast<std::size_t>(bank->expert_bytes), image));
            }
            if (boundary && !candidate.missing()) continue;
            candidate.refill_slot = margin > 0 && candidate.displaced &&
                std::ranges::all_of(candidate.images, [&](const auto& image) { return prompt->contains(image.key); });
            if (candidate.needs_sources())
                for (auto& image : candidate.images)
                    if (!image.resident) inspect_source(image, candidate.displaced);
            candidates.push_back(std::move(candidate));
        }
        if (boundary && group.count && route.experts[group.first].device == device.index)
            route.history.clear_refill_heat(bundle);
    }
    if (boundary) displaced_->retire_prompt(device.index);
    const auto before_recovery = fetched_;
    AdmissionChanges placement{*this};
    try {
        const auto retain = [&](const RoutedAdmission::Image& source) {
            auto image = lookup_host_image(source.key);
            if (!image) {
                if (!source.recovery_bytes || routed_host_headroom(host_limit_) < source.recovery_bytes)
                    throw MfqResourceExhausted("insufficient RAM to recover a displaced expert");
                auto recovered = allocate_host_image(device, source.bytes, HostPin::reuse, true);
                const auto& reader = sources_.at((source.key >> 32) - 1);
                reader.read(std::uint64_t(std::uint32_t(source.key)) * source.bytes,
                    recovered->tensor.data_ptr<std::byte>(), source.bytes);
                ++reads_;
                fetched_ += source.bytes;
                image = std::move(recovered);
            }
            return RoutedAdmission::Source{image->tensor.data_ptr<std::byte>(), image->mapped, image};
        };
        const auto victim_slot = [&](const RoutedAdmission::Image& image) { return device_.at(image.key).tensor; };
        const auto host_occupied = [&] {
            return host_physical_.load() + (pinned_ ? pinned_->reserved_bytes() : 0);
        };
        const auto allocate_backup = [&](const RoutedAdmission::Image& image) {
                auto owner = routed_host_backup(*host_.limit(), host_occupied,
                    [&] { return allocate_host_image(device, image.bytes, HostPin::reuse, true); });
                if (!owner) return RoutedAdmission::Backup{};
                return RoutedAdmission::Backup{image.key, owner->tensor, owner, {}, owner->mapped != nullptr};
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
            const auto new_image_room = RoutedAdmission::device_headroom(candidates, logical, [&] {
                return context->available_routed_weight_memory(workspace_reserve);
            });
            return std::array{logical, new_image_room,
                std::min(logical_host, physical_cap + reusable), routed_host_headroom(host_limit_), reusable};
        };
        const auto available = space();
        const auto reserve_backup = [&](std::size_t shortage, const auto& protected_keys) {
            reserve_routed_backup_room(host_, host_.available() + std::min(shortage, host_.used()),
                protected_keys, [&](auto key) { return device_.find(key) != nullptr; });
            const auto updated = space();
            return std::array{updated[2], updated[3], updated[4]};
        };
        const auto bytes = boundary ? route.admission.restore(candidates, device, space, retain, victim_slot,
                allocate_backup, publish, rollback, [&](auto keys) { displaced_->consume(device.index, keys); })
            : route.admission.admit(candidates, device, available[0], available[1], available[2], available[3],
                retain, victim_slot, allocate_backup, publish, rollback, engine::expert_replacements_per_window, true,
                available[4], *host_.limit(), reserve_backup, [&](auto& victim) { inspect_source(victim, false); });
        transferred_ += bytes;
        if (boundary) restored_bytes_ += bytes;
        if (!placement.victims.empty()) exchanged_bytes_ += bytes;
    } catch (const MfqResourceExhausted&) {}
    if (boundary && fetched_ != before_recovery && cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false))
        std::fprintf(stderr, "runtime_routed_source_recovery bytes=%llu\n",
            static_cast<unsigned long long>(fetched_ - before_recovery));
}

void GgmlExpertCache::record_graph_packing(std::uint64_t nanoseconds) {
    std::lock_guard lock(mutex_);
    graph_packing_ns_ += nanoseconds;
}

bool GgmlExpertCache::prepare_resident_batch(std::span<const GgmlExpertBank* const> banks,
        std::span<const std::int64_t> ids, std::span<const std::span<std::uint64_t>> addresses,
        std::span<PreparedExperts> prepared) {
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
            if (!image || (image->completion && image->completion->pending(true))) return false;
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
            addresses[role][expert] = reinterpret_cast<std::uintptr_t>(image.tensor.data_ptr());
        }
    }
    device_hits_ += ids.size() * banks.size();
    ++resident_graph_batches_;
    return true;
}

std::shared_lock<std::shared_mutex> GgmlExpertCache::lock_residency() const {
    return std::shared_lock(residency_);
}

std::shared_ptr<const RoutedLayerUpload> GgmlExpertCache::graph_upload(int device,
        std::span<const std::uint64_t> sources) const {
    std::lock_guard guard(mutex_);
    return routes_ ? routes_->admission.graph_upload(device, sources) : nullptr;
}

void GgmlExpertCache::refresh_resident(std::span<const GgmlExpertBank* const> banks,
        std::span<std::uint64_t> addresses, RoutedResidentSnapshot& snapshot) {
    const auto experts = std::size_t(banks[0]->experts);
    assert(banks.size() == 3 && addresses.size() == 3 * experts);
    std::lock_guard lock(mutex_);
    std::array<std::span<const std::uint64_t>, 3> revisions;
    std::uint64_t revision = 0;
    for (std::size_t role = 0; role < banks.size(); ++role) {
        assert(banks[role]->cache.get() == this && std::size_t(banks[role]->experts) == experts);
        const auto& bank = sources_.at(banks[role]->source_id - 1);
        assert(bank.changed.size() == experts);
        revisions[role] = bank.changed;
        revision = std::max(revision, bank.revision);
    }

    snapshot.refresh(revision, revisions, [&](std::size_t expert) {
        std::array<const DeviceImage*, 3> images{};
        for (std::size_t role = 0; role < banks.size(); ++role) {
            const auto key = (std::uint64_t(banks[role]->source_id) << 32) | std::uint32_t(expert);
            images[role] = device_.find(key);
        }
        const auto state = snapshot.prepare(expert, images,
            [](const auto* image) { return image->completion && image->completion->pending(true, true); },
            [](const auto* image) { return image->completion->exchange; });
        for (std::size_t role = 0; role < banks.size(); ++role)
            addresses[role * experts + expert] = RoutedResidentSnapshot::usable(state)
                ? reinterpret_cast<std::uintptr_t>(images[role]->tensor.data_ptr()) : 0;
        return state;
    });
}

PreparedExperts GgmlExpertCache::prepare(const GgmlExpertBank& bank, std::span<const std::int64_t> ids,
        const GgmlUpload* graph_upload) {
    return prepare_images(bank, ids, graph_upload);
}

PreparedExperts GgmlExpertCache::prepare_prefill_group(const GgmlExpertBank& bank,
        std::span<const std::int64_t> ids) {
    return prepare_images(bank, ids, nullptr, ImageUse::prefill_group);
}

PreparedExperts GgmlExpertCache::prepare_on_stream(const GgmlExpertBank& bank, std::span<const std::int64_t> ids,
        const DenseTensor& destination, const cuda::StreamHandle& upload,
        PrefillHostPacket* host_packet, std::span<const std::size_t> packed) {
    if (!upload || upload.device_index() != bank.target.index)
        throw std::invalid_argument("invalid GGUF expert upload stream");
    if (destination.defined() && (!destination.is_cuda() || destination.device() != bank.target ||
            destination.dim() != 1 || !destination.is_contiguous() || destination.scalar_type() != kUInt8 ||
            bank.expert_bytes <= 0 || bank.expert_bytes > INT64_MAX - 255 ||
            ids.size() > destination.nbytes() / ggml_upload_stride(bank.expert_bytes) ||
            reinterpret_cast<std::uintptr_t>(destination.data_ptr()) % 16))
        throw std::invalid_argument("invalid GGUF expert upload destination");
    const cuda::DeviceGuard guard(bank.target.index);
    const cuda::StreamGuard transfer(upload);
    return prepare_images(bank, ids, nullptr, ImageUse::demand, destination.defined() ? &destination : nullptr,
        &upload, host_packet, packed);
}

GgmlExpertCache::StagedPrefill GgmlExpertCache::stage_prefill(const GgmlExpertBank& bank,
        std::span<const std::int64_t> ids) {
    if (bank.cache.get() != this || !bank.defined() || bank.image.packed.defined() ||
            bank.expert_bytes <= 0 || bank.expert_bytes > INT64_MAX - 255)
        return {};
    const auto bytes = std::size_t(bank.expert_bytes);
    const auto stride = std::size_t(ggml_upload_stride(bank.expert_bytes));
    std::vector<PrefillHostPacket::Range> ranges;
    std::vector<std::size_t> missing;
    {
        std::lock_guard lock(mutex_);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (ids[i] < 0 || ids[i] >= bank.experts) return {};
            const auto key = (std::uint64_t(bank.source_id) << 32) | std::uint32_t(ids[i]);
            if (device_.find(key)) continue;
            const auto* image = host_.find(key);
            // Leave storage reads and pinned direct sources to normal preparation.
            if (!image || (*image)->mapped || bytes > upload_packet_limit ||
                    ranges.size() > (upload_packet_limit - bytes) / stride) return {};
            ranges.push_back({*image, (*image)->tensor.data_ptr<std::byte>(), ranges.size() * stride, bytes});
            missing.push_back(i);
        }
    }
    if (missing.empty()) return {};
    auto packet = prefill_packets_->acquire();
    if (!packet) return {};
    const auto packet_bytes = ranges.back().offset + bytes;
    const auto available = packet->capacity() >= packet_bytes ? 0 : routed_host_headroom(host_limit_);
    if (!packet->issue(packet_bytes, available - std::min(available, host_reserve), std::move(ranges)))
        return {};
    return {std::move(packet), std::move(missing)};
}

void GgmlExpertCache::exchange_prefill_slots(std::span<const GgmlExpertBank* const> banks,
        std::span<const std::int64_t> ordered_ids, std::span<const std::size_t> route_counts,
        std::size_t prompt_rows) {
    if (!routes_ || !workspace_images_ || fixed_graph_views_.use_count() > 1) return;
    auto& route = *routes_;
    const auto& first = *banks.front();
    const std::array sources{banks[0]->source_id, banks[1]->source_id, banks[2]->source_id};
    const auto bundle = std::ranges::find_if(route.bundles, [&](const auto& group) {
        return group.sources == sources;
    });
    if (bundle == route.bundles.end()) return;
    const auto bundle_id = static_cast<std::size_t>(bundle - route.bundles.begin());
    const auto count = bundle->count;
    std::vector<bool> borrowed(count);
    for (const auto& image : workspace_images_->images)
        if (image.key >> 32 == first.source_id && std::uint32_t(image.key) < count)
            borrowed[std::uint32_t(image.key)] = true;
    auto scope = route.admission.candidates();
    auto& candidates = scope.values;
    candidates.resize(count);
    for (std::size_t expert = 0; expert < count; ++expert) {
        auto& candidate = candidates[expert];
        candidate.bundle = bundle_id;
        candidate.expert = expert;
        if (borrowed[expert]) continue;
        candidate.heat = route.history.heat(bundle_id, static_cast<int>(expert));
        for (const auto* bank : banks) {
            const auto key = (std::uint64_t(bank->source_id) << 32) | expert;
            const auto resident = device_.entries().find(key);
            const auto source = workspace_source(key);
            const auto bytes = static_cast<std::size_t>(bank->expert_bytes);
            RoutedAdmission::Image image;
            image.key = key;
            image.bytes = image.capacity = bytes;
            image.source = source && source->tensor.nbytes() == bytes;
            image.mapped = image.source && source->mapped;
            image.resident = resident != device_.entries().end();
            if (image.resident) {
                const auto& entry = resident->second;
                image.charge = entry.bytes;
                image.capacity = entry.value.tensor.nbytes();
                image.ready = !entry.value.completion || !entry.value.completion->pending(true);
            }
            candidate.images.push_back(image);
        }
    }
    AdmissionChanges placement{*this};
    const auto retain = [&](const RoutedAdmission::Image& image) {
        const auto source = workspace_source(image.key);
        if (!source || !source->mapped) return RoutedAdmission::Source{};
        return RoutedAdmission::Source{source->tensor.data_ptr<std::byte>(), source->mapped, source};
    };
    const auto slot = [&](const RoutedAdmission::Image& image) { return device_.at(image.key).tensor; };
    const auto publish = [&](const auto& changes) { placement.publish(changes); };
    const auto rollback = [&](const auto&) { placement.rollback(); };
    const auto bytes = route.admission.exchange_prefill(candidates, first.target, ordered_ids,
        route_counts, prompt_rows, retain, slot, publish, rollback);
    transferred_ += bytes;
    exchanged_bytes_ += bytes;
}

GgmlExpertCache::ResidentViews GgmlExpertCache::pin_resident_views(
        std::span<const GgmlExpertBank* const> banks) {
    std::lock_guard lock(mutex_);
    if (workspace_budget_ || device_.used() != source_bytes_ || banks.size() < 2 || banks.size() > 3) return {};
    ResidentViews views;
    std::array<std::vector<std::uint64_t>, 3> pointers;
    for (std::size_t i = 0; i < banks.size(); ++i) {
        const auto& bank = *banks[i];
        if (bank.resident_addresses.defined()) continue;
        pointers[i].reserve(bank.experts);
        for (std::int64_t expert = 0; expert < bank.experts; ++expert) {
            const auto key = (std::uint64_t(bank.source_id) << 32) | expert;
            const auto* image = device_.find(key);
            if (!image || (image->completion && image->completion->pending(true))) return {};
            pointers[i].push_back(reinterpret_cast<std::uintptr_t>(image->tensor.data_ptr()));
            views.images.push_back(image->tensor);
        }
    }
    try {
        const cuda::ResidentAllocationScope fixed;
        for (std::size_t i = 0; i < banks.size(); ++i) {
            const auto& bank = *banks[i];
            if (bank.resident_addresses.defined()) {
                views.addresses[i] = bank.resident_addresses;
                continue;
            }
            auto host = cuda::empty({bank.experts}, TensorOptions{}.device(kCPU).dtype(kInt64));
            std::ranges::copy(pointers[i], host.data_ptr<std::uint64_t>());
            views.addresses[i] = host.to(bank.target);
        }
    } catch (const MfqResourceExhausted&) {
        (void)cudaGetLastError();
        return {};
    }
    views.residency = fixed_graph_views_;
    return views;
}

std::size_t GgmlExpertCache::refine_startup_prefill(std::span<const GgmlExpertBank* const> banks,
        std::span<const std::int64_t> ordered_ids, std::span<const std::size_t> route_counts,
        std::size_t prompt_rows) {
    if (banks.size() != 3 || ordered_ids.empty() || !banks.front()) return 0;
    const auto& first = *banks.front();
    if (first.experts <= 0 || std::any_of(banks.begin(), banks.end(), [&](const auto* bank) {
            return !bank || bank->cache.get() != this || !bank->defined() || bank->target != first.target ||
                bank->experts != first.experts || bank->expert_bytes <= 0 || bank->image.packed.defined();
        })) return 0;

    std::unique_lock resident(residency_);
    std::lock_guard lock(mutex_);
    const bool prompt = prefill_ && !prefill_->empty();
    if (workspace_budget_) {
        if (prompt && learning_) try {
            exchange_prefill_slots(banks, ordered_ids, route_counts, prompt_rows);
        } catch (const MfqResourceExhausted&) {
            // The prefill arena can still stage all demanded experts.
        }
        return 0;
    }
    if (!can_refine_startup_prefill(prompt, learning_, false))
        return 0;

    const auto key = [](const GgmlExpertBank* bank, std::int64_t expert) {
        return (std::uint64_t(bank->source_id) << 32) | std::uint32_t(expert);
    };
    const auto plan = plan_startup_prefill(first.experts, ordered_ids, device_.available(),
        [&](std::int64_t expert) {
            return std::ranges::all_of(banks, [&](const auto* bank) { return device_.find(key(bank, expert)); });
        }, [&](std::int64_t expert) {
            std::size_t bytes = 0;
            for (const auto* bank : banks)
                if (!device_.find(key(bank, expert)))
                    bytes = engine::prefill_budget_add(bytes, static_cast<std::size_t>(bank->expert_bytes));
            return bytes;
        }, [&](std::int64_t expert) -> std::size_t {
            std::size_t bytes = 0;
            for (const auto* bank : banks) {
                const auto index = key(bank, expert);
                const auto* image = device_.find(index);
                if (!image || image->tensor.storage().use_count() != 1 || !host_.find(index) ||
                        (routes_ && routes_->retained.contains(index, routes_->experts)) ||
                        (image->completion && image->completion->pending(true))) return 0;
                bytes = engine::prefill_budget_add(bytes, static_cast<std::size_t>(bank->expert_bytes));
            }
            return bytes;
        });
    for (const auto expert : plan.victims)
        for (const auto* bank : banks) evict_device(key(bank, expert));
    return plan.prefix;
}

struct GgmlExpertCache::ImageSources {
    RoutedSourceSnapshot<const HostImage> snapshot;
    std::vector<std::shared_ptr<const RoutedLayerUpload>> dependencies;
    source::Source::TensorReader read;
    source::Source::TensorBatchReader read_batch;
};

void GgmlExpertCache::use_device_image(const GgmlExpertBank& bank, std::int64_t id,
        std::size_t index, const DeviceImage& image, const GgmlUpload* graph_upload,
        PreparedExperts& result, std::optional<bool>& query_events) {
    if (graph_upload) {
        graph_upload->addresses[id] = reinterpret_cast<std::uintptr_t>(image.tensor.data_ptr());
        result.graph_images_.push_back(image.tensor);
    } else {
        result.ggml[index].packed = image.tensor;
    }
    if (image.completion && (image.completion->ready || image.completion->exchange)) {
        if (!query_events) {
            cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
            if (!graph_upload)
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(
                    cuda::current_stream(bank.target.index).stream(), &capture));
            query_events = !cuda::WaitingComputeScope::active() && capture == cudaStreamCaptureStatusNone;
        }
        if (image.completion->pending(*query_events)) {
            if (image.completion->exchange) result.exchanges_.insert(image.completion->exchange);
            else result.ready_.insert(image.completion->ready);
        }
    }
}

std::shared_ptr<const GgmlExpertCache::HostImage> GgmlExpertCache::lookup_host_image(
        std::uint64_t key, bool direct,
        std::vector<std::shared_ptr<const RoutedLayerUpload>>* dependencies) {
    if (auto* image = host_.get(key)) {
        if (direct && pinned_ && !(*image)->mapped) {
            const auto bytes = (*image)->tensor.nbytes();
            if (auto block = pinned_->repin((*image)->tensor.data_ptr(), bytes)) {
                const auto* alias = reinterpret_cast<const std::byte*>(block->mapped_data());
                *image = std::make_shared<HostImage>(
                    mapped_expert_tensor(std::move(block), bytes), host_physical_, alias);
            }
        }
        return *image;
    }
    return routes_ ? std::static_pointer_cast<const HostImage>(
        routes_->admission.backup_source(key, dependencies)) : nullptr;
}

std::array<std::shared_ptr<const std::byte>, 3> GgmlExpertCache::retain_ram_expert(
        const std::array<const GgmlExpertBank*, 3>& banks, std::int64_t expert, std::size_t& pageable_bytes) {
    std::lock_guard lock(mutex_);
    std::array<std::shared_ptr<const std::byte>, 3> result;
    for (std::size_t role = 0; role < banks.size(); ++role) {
        const auto key = (std::uint64_t(banks[role]->source_id) << 32) | std::uint32_t(expert);
        // A partially resident expert would repeat reads already served by VRAM.
        if (device_.find(key)) return {};
        const auto* image = host_.find(key);
        if (!image) return {};
        if (!(*image)->mapped) pageable_bytes += banks[role]->expert_bytes;
        result[role] = std::shared_ptr<const std::byte>(*image, (*image)->tensor.data_ptr<std::byte>());
    }
    return result;
}

GgmlExpertCache::ImageSources GgmlExpertCache::snapshot_sources(const GgmlExpertBank& bank,
        std::span<const std::int64_t> ids, const GgmlUpload* graph_upload, PreparedExperts& result,
        bool preserve_residents, std::optional<bool>& query_events) {
    ImageSources sources;
    const auto key = [&](auto i) { return (std::uint64_t(bank.source_id) << 32) | std::uint32_t(ids[i]); };
    sources.snapshot = snapshot_routed_sources<const HostImage>(ids.size(), [&](auto i) {
        if (const auto* image = preserve_residents ? device_.find(key(i)) : device_.get(key(i))) {
            ++device_hits_;
            use_device_image(bank, ids[i], i, *image, graph_upload, result, query_events);
            return true;
        }
        if (graph_upload && graph_upload->slots) {
            const auto* slot = graph_upload->slots->find(ids[i]);
            if (slot && slot->available) {
                graph_upload->addresses[ids[i]] = reinterpret_cast<std::uintptr_t>(
                    graph_upload->device.data() + (slot->offset - graph_upload->arena_offset));
                if (auto* profile = cuda::routed_replay_profile)
                    profile->reused_payload_bytes += bank.expert_bytes;
                return true;
            }
        }
        return false;
    }, [&](auto i) {
        auto cached = lookup_host_image(key(i), graph_upload && graph_upload->mapped_host, &sources.dependencies);
        if (cached) ++host_hits_;
        return cached;
    });
    if (!sources.snapshot.missing.empty()) {
        const auto& reader = sources_.at(bank.source_id - 1);
        sources.read = reader.read;
        sources.read_batch = reader.read_batch;
    }
    return sources;
}

void GgmlExpertCache::read_missing_images(const GgmlExpertBank& bank, std::span<const std::int64_t> ids,
        ImageSources& sources, bool serving_graph, bool scratch_upload, ImageUse use) {
    auto& [host, missing] = sources.snapshot;
    if (serving_graph && !missing.empty()) {
        // A previously prepared bank may share this source.
        std::lock_guard lock(mutex_);
        std::erase_if(missing, [&](std::size_t i) {
            const auto key = (std::uint64_t(bank.source_id) << 32) | std::uint32_t(ids[i]);
            if (const auto cached = lookup_host_image(key, false, &sources.dependencies)) {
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
    if (missing.empty()) return;
    const auto bytes = static_cast<std::size_t>(bank.expert_bytes);
    if (bytes && missing.size() > SIZE_MAX / bytes)
        throw std::overflow_error("GGUF missing source bytes overflow");
    const auto requested = missing.size() * bytes;
    const bool transient = use_temporary_prefill_source(scratch_upload, requested, host_limit_);
    if (!transient) {
        {
            std::lock_guard lock(mutex_);
            const auto image_key = [](auto key) { return key; };
            reserve_distinct_routed_sources(host_, std::min(requested, *host_.limit()), device_, image_key);
            const auto available = routed_host_headroom(host_limit_);
            if (available < requested) reclaim_host_locked(requested - available, true);
        }
        reclaim_host(requested, host_limit_);
    }
    std::vector<ReadSpan> reads;
    reads.reserve(missing.size());
    // Preserve page-locked capacity for the host tier. The startup mirrors
    // of device-resident weights are recoverable through the upload arena.
    const auto pin = use == ImageUse::prime_device ? HostPin::none :
        serving_graph || transient ? HostPin::reuse : HostPin::grow;
    for (const auto i : missing) {
        auto image = allocate_host_image(bank.target, bytes, pin);
        reads.push_back({static_cast<std::uint64_t>(ids[i] * bank.expert_bytes),
            image->tensor.data_ptr<std::byte>(), bytes});
        host[i] = std::move(image);
    }
    if (sources.read_batch && reads.size() > 1) sources.read_batch(reads);
    else for (const auto& read : reads) sources.read(read.offset, read.destination, read.size);
    if (auto* profile = cuda::routed_replay_profile) profile->source_bytes += requested;

    std::lock_guard lock(mutex_);
    reads_ += reads.size();
    fetched_ += reads.size() * bytes;
    if (transient) {
        if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
            static std::atomic<bool> reported{};
            if (!reported.exchange(true, std::memory_order_relaxed))
                std::fprintf(stderr, "native_prefill_temporary_source bytes=%zu\n", requested);
        }
        return;
    }
    if (bytes <= *host_.limit()) {
        const auto absent = std::count_if(missing.begin(), missing.end(), [&](auto i) {
            return !host_.find((std::uint64_t(bank.source_id) << 32) | std::uint32_t(ids[i]));
        });
        reserve_distinct_routed_sources(host_, std::min(std::size_t(absent) * bytes, *host_.limit()),
            device_, [](auto key) { return key; });
        for (const auto i : missing) {
            const auto key = (std::uint64_t(bank.source_id) << 32) | std::uint32_t(ids[i]);
            if (!host_.find(key)) host_.put(key, host[i], bytes);
        }
    }
}

namespace {
void plan_graph_upload(const GgmlExpertBank& bank, std::span<const std::int64_t> ids,
        const GgmlUpload* upload) {
    if (!upload || !upload->slots) return;
    const auto stride = static_cast<std::size_t>(ggml_upload_stride(bank.expert_bytes));
    std::vector<RoutedUploadSlots::Request> requests;
    requests.reserve(ids.size());
    for (const auto expert : ids) requests.push_back({static_cast<std::uint64_t>(expert), stride});
    upload->slots->plan(std::move(requests), upload->arena_offset,
        std::min(upload->host.size(), upload->device.size()), stride);
}
}

void GgmlExpertCache::prepare_graph_upload(const GgmlExpertBank& bank, std::span<const std::int64_t> ids,
        const GgmlUpload& upload, ImageSources& sources, std::span<std::size_t> uploads,
        PreparedExperts& result) {
    if (uploads.empty()) return;
    auto& host = sources.snapshot.host;
    const auto& [packet, arena, addresses, mapped, packing, slots, arena_offset] = upload;
    const auto bytes = static_cast<std::size_t>(bank.expert_bytes);
    const auto stride = ggml_upload_stride(bank.expert_bytes);
    if (stride <= 0 || uploads.size() > std::min(packet.size(), arena.size()) / stride)
        throw std::logic_error("GGUF graph transfer exceeded its workspace");
    std::size_t slot = 0, direct = 0, packed = 0;
    std::optional<std::size_t> last_packed_offset;
    const auto stage = [&](const auto index, bool registered) {
        if (auto* profile = cuda::routed_replay_profile) profile->record_upload(&bank, ids[index], bytes);
        auto* placement = slots ? slots->find(ids[index]) : nullptr;
        const auto offset = placement ? placement->offset - arena_offset : slot++ * stride;
        const auto& image = host[index];
        const auto* source = image->tensor.data_ptr<std::byte>();
        result.graph_host_images_.push_back(image);
        if (registered) {
            result.graph_copies.push_back({source, image->mapped, arena.data() + offset, bytes});
            direct += bytes;
        } else {
            packing.push_back({packet.data() + offset, source, bytes});
            if (mapped) {
                auto& copies = result.graph_copies;
                if (last_packed_offset && *last_packed_offset + stride == offset)
                    copies.back().bytes += stride;
                else copies.push_back({packet.data() + offset, mapped + offset, arena.data() + offset, bytes});
                last_packed_offset = offset;
            }
            packed += bytes;
        }
        addresses[ids[index]] = reinterpret_cast<std::uintptr_t>(arena.data() + offset);
        if (placement) placement->available = true;
    };
    // Contiguous staged images share one copy descriptor. The address table
    // keeps each expert's original route identity.
    for (const auto index : uploads)
        if (!mapped || !host[index]->mapped) stage(index, false);
    if (mapped)
        for (const auto index : uploads)
            if (host[index]->mapped) stage(index, true);
    if (!mapped) result.upload_bytes = (uploads.size() - 1) * stride + bytes;
    std::lock_guard lock(mutex_);
    transferred_ += uploads.size() * bytes;
    graph_packed_bytes_ += packed;
    graph_direct_bytes_ += direct;
}

void GgmlExpertCache::prepare_graph_layer(std::span<const GgmlExpertBank* const> banks,
        std::span<const std::int64_t> ids, std::span<const std::int64_t> resident_ids,
        std::span<const GgmlUpload* const> uploads,
        std::span<PreparedExperts> prepared, const std::function<void(RoutedPhase)>& publish) {
    std::array<ImageSources, 3> sources;
    if (banks.size() < 2 || banks.size() > sources.size() || banks.size() != uploads.size() ||
        banks.size() != prepared.size())
        throw std::invalid_argument("invalid GGUF graph layer banks");
    const auto record_hits = [&](bool speculative) {
        for (const auto expert : resident_ids) {
            for (const auto* bank : banks) {
                const auto key = (std::uint64_t(bank->source_id) << 32) | std::uint32_t(expert);
                if (speculative ? device_.find(key) : device_.get(key)) ++device_hits_;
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
        if (!resident_ids.empty()) ++resident_graph_batches_;
        return;
    }
    bool resident = !ids.empty();
    {
        std::lock_guard lock(mutex_);
        const bool speculative = routes_ && routes_->history.pending();
        record_hits(speculative);
        std::optional<bool> query_events;
        for (std::size_t role = 0; role < banks.size(); ++role) {
            if (!uploads[role]) {
                resident = false;
                continue;
            }
            if (!banks[role]) throw std::invalid_argument("missing GGUF graph transfer bank");
            const auto& bank = *banks[role];
            if (!bank.defined() || bank.cache.get() != this || bank.image.packed.defined() ||
                bank.expert_bytes <= 0 || uploads[role]->addresses.size() != std::size_t(bank.experts) ||
                std::any_of(ids.begin(), ids.end(), [&](auto id) { return id < 0 || id >= bank.experts; }))
                throw std::invalid_argument("invalid GGUF graph transfer address table or expert IDs");
            auto& result = prepared[role];
            result.device = bank.device();
            plan_graph_upload(bank, ids, uploads[role]);
            sources[role] = snapshot_sources(bank, ids, uploads[role], result, speculative, query_events);
            resident &= result.graph_images_.size() == ids.size() && !result.uploads_pending();
        }
        if (resident || (ids.empty() && !resident_ids.empty())) ++resident_graph_batches_;
    }
    prepare_routed_projections(banks.size(), [&](std::size_t role) {
        if (!uploads[role]) return;
        // Residency is frozen for this replay. Only sources missing from the
        // snapshot need a read. Down can read while Gate/Up copies run.
        auto& source = sources[role];
        read_missing_images(*banks[role], ids, source, true);
        std::vector<std::size_t> copies;
        const auto& host = source.snapshot.host;
        for (std::size_t i = 0; i < host.size(); ++i)
            if (host[i]) copies.push_back(i);
        prepare_graph_upload(*banks[role], ids, *uploads[role], source, copies, prepared[role]);
    }, publish);
}

PreparedExperts GgmlExpertCache::prepare_images(const GgmlExpertBank& bank, std::span<const std::int64_t> ids,
        const GgmlUpload* graph_upload, ImageUse use, const DenseTensor* prefill,
        const cuda::StreamHandle* upload, PrefillHostPacket* host_packet, std::span<const std::size_t> packed,
        std::span<const DenseTensor> slots) {
    if (use == ImageUse::prime_device && slots.size() != ids.size())
        throw std::invalid_argument("resident expert slot count differs from the upload batch");
    if (!bank.defined() || bank.cache.get() != this || bank.expert_bytes <= 0 ||
        std::any_of(ids.begin(), ids.end(), [&](auto id) { return id < 0 || id >= bank.experts; }))
        throw std::out_of_range("GGUF routed expert ID is out of bounds");
    PreparedExperts result;
    result.device = bank.device();
    auto& images = result.ggml;
    const auto initialize_images = [&] {
        images.assign(ids.size(), bank.image);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            auto& image = images[i];
            if (image.correction) {
                image.correction->first = ids[i] * image.out;
                image.correction->rows = image.out;
            }
            if (image.packed.defined())
                image.packed = image.packed.narrow(0, ids[i] * bank.expert_bytes, bank.expert_bytes);
        }
    };
    if (graph_upload) {
        if (bank.image.packed.defined() || graph_upload->addresses.size() != std::size_t(bank.experts))
            throw std::invalid_argument("GGUF graph transfer address table differs from its bank");
    } else if (use != ImageUse::prefill_group || bank.image.packed.defined()) {
        initialize_images();
        if (bank.image.packed.defined()) return result;
    }

    const auto key = [&](std::size_t i) {
        return (std::uint64_t(bank.source_id) << 32) | static_cast<std::uint32_t>(ids[i]);
    };
    const auto bytes = static_cast<std::size_t>(bank.expert_bytes);
    bool preserve_residents = prefill || PrefillExpertResidency::active();
    bool speculative = false;
    std::optional<bool> query_events;
    ImageSources sources;
    {
        std::lock_guard lock(mutex_);
        speculative = routes_ && routes_->history.pending();
        preserve_residents |= speculative;
        if (use == ImageUse::prefill_group) {
            std::size_t missing = 0, capacity = 0;
            for (std::size_t i = 0; i < ids.size(); ++i) {
                if (device_.find(key(i))) continue;
                if (!missing) {
                    const auto available = cuda::default_context(bank.target.index)->available_memory();
                    capacity = routed_prefill_group_capacity(ids.size(), bytes, available);
                }
                if (missing == capacity) {
                    ids = ids.first(i);
                    break;
                }
                ++missing;
            }
            initialize_images();
        }
        plan_graph_upload(bank, ids, graph_upload);
        sources = snapshot_sources(bank, ids, graph_upload, result, preserve_residents, query_events);
    }
    read_missing_images(bank, ids, sources, graph_upload != nullptr, prefill != nullptr, use);
    if (use == ImageUse::prime_host) return result;
    auto& host = sources.snapshot.host;
    std::vector<std::size_t> uploads;
    {
        std::lock_guard lock(mutex_);
        for (std::size_t i = 0; i < ids.size(); ++i) {
            if (graph_upload ? graph_upload->addresses[ids[i]] != 0 : images[i].packed.defined()) continue;
            const auto* image = preserve_residents ? device_.find(key(i)) : device_.get(key(i));
            if (image) use_device_image(bank, ids[i], i, *image, graph_upload, result, query_events);
            else uploads.push_back(i);
        }
    }
    if (uploads.empty()) return result;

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
    if (!prefill && slots.empty() && !graph_warmup && !preserve_residents) {
        const auto context = cuda::default_context(bank.target.index);
        const auto upload_bytes = uploads.size() * bytes;
        if (context->available_routed_weight_memory(0) < upload_bytes)
            reclaim_device(bank.target, upload_bytes, false);
    }
    std::size_t retained = 0;
    if (!prefill && !speculative) {
        std::unique_lock residency(residency_);
        std::lock_guard lock(mutex_);
        const auto limit = *device_.limit();
        retained = std::min(uploads.size(), limit / bytes);
        if (preserve_residents) retained = std::min(retained, device_.available() / bytes);
        else if (!routes_) trim_device(limit - retained * bytes);
        else {
            const auto protect = [&](auto image) { return routes_->retained.contains(image, routes_->experts); };
            std::stable_partition(uploads.begin(), uploads.end(),
                [&](auto i) { return protect(key(i)); });
            while (device_.used() > limit - retained * bytes) {
                const auto* victim = device_.oldest_unless(protect);
                if (!victim) break;
                const auto old_key = *victim;
                evict_device(old_key);
            }
            retained = std::min(retained, (limit - device_.used()) / bytes);
        }
    }
    const auto stride = prefill ? std::size_t(ggml_upload_stride(bank.expert_bytes)) : bytes;
    if (prefill) {
        prefill->record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
        for (std::size_t slot = 0; slot < uploads.size(); ++slot)
            images[uploads[slot]].packed = prefill->narrow(0, static_cast<std::int64_t>(slot * stride), bank.expert_bytes);
    }
    const auto allocate_target = [&](std::size_t index) -> DenseTensor& {
        auto& target = images[uploads[index]].packed;
        if (!prefill) {
            if (!slots.empty()) {
                target = slots[uploads[index]].narrow(0, 0, bank.expert_bytes);
                target.record_stream(reinterpret_cast<std::uintptr_t>(stream.stream()), stream.lifetime());
            } else {
                const cuda::RoutedWeightAllocationScope allocation(graph_warmup || index < retained);
                const auto allocate = [&] {
                    return cuda::empty({bank.expert_bytes}, TensorOptions{}.device(bank.target).dtype(kUInt8));
                };
                try {
                    target = allocate();
                } catch (const MfqResourceExhausted&) {
                    if (graph_warmup) throw;
                    // The logical LRU can drop views while a shared expert
                    // allocation still occupies device memory.
                    reclaim_device(bank.target, (uploads.size() - index) * bytes, false);
                    target = allocate();
                }
            }
        }
        return target;
    };
    const bool direct = std::all_of(uploads.begin(), uploads.end(), [&](auto i) { return host[i]->mapped; });
    std::shared_ptr<cuda::Event> ready;
    std::size_t direct_bytes = 0;
    bool staging_wait = false;
    const auto packet_bytes = (uploads.size() - 1) * stride + bytes;
    if (prefill && host_packet && std::ranges::equal(uploads, packed))
        ready = host_packet->upload(*prefill, packet_bytes, stream);
    if (!ready && (direct || packet_bytes <= upload_packet_limit)) {
        std::lock_guard lock(staging_mutex_);
        auto slot = std::ranges::find_if(staging_, &Upload::idle);
        if (slot == staging_.end() && uploads.size() > 1) {
            slot = direct ? staging_.begin() :
                std::find_if(staging_.begin(), staging_.end(), [packet_bytes](const Upload& upload) {
                    return upload.packet.defined() && upload.packet.nbytes() >= packet_bytes;
                });
            if (slot == staging_.end()) slot = staging_.begin();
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
                    slot->packet = cuda::empty({static_cast<std::int64_t>(packet_bytes)},
                        TensorOptions{}.device(kCPU).dtype(kUInt8).pinned_memory(true));
                } catch (const MfqResourceExhausted&) {}
            }
            if (direct || (slot->packet.defined() && slot->packet.nbytes() >= packet_bytes)) {
                ready = cuda::make_graph_resource<cuda::Event>();
                try {
                    auto* packet = slot->packet.defined() ? slot->packet.data_ptr<std::byte>() : nullptr;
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
                        if (native) aliases.reserve(uploads.size());
                        owners.reserve(uploads.size());
                    }
                    std::vector<HostCopy> packing;
                    if (!direct) packing.reserve(uploads.size());
                    for (std::size_t index = 0; index < uploads.size(); ++index) {
                        auto& target = allocate_target(index);
                        const auto& image = host[uploads[index]];
                        const auto* source = image->tensor.data_ptr<std::byte>();
                        if (direct || (mixed && image->mapped)) {
                            copies.push_back({target.data_ptr(), source, bytes});
                            if (native) aliases.emplace(source, reinterpret_cast<CUdeviceptr>(image->mapped));
                            owners.push_back(image);
                            direct_bytes += bytes;
                        } else {
                            auto* packed = packet + index * stride;
                            packing.push_back({packed, source, bytes});
                            if (!prefill || mixed) copies.push_back({target.data_ptr(), packed, bytes});
                            else if (stride != bytes && index + 1 < uploads.size())
                                std::memset(packed + bytes, 0, stride - bytes);
                        }
                    }
                    if (!packing.empty()) copy_host_ranges(packing);
                    if (!direct && prefill && !mixed)
                        copies.push_back({prefill->data_ptr(), packet, packet_bytes});

                    cudaPointerAttributes attributes{};
                    if (!direct && native && copies.size() > 1)
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaPointerGetAttributes(&attributes, packet));
                    const auto base = reinterpret_cast<CUdeviceptr>(attributes.devicePointer);
                    if (!native || copies.size() == 1 || !cuda::NativeDmaBatch::submit(copies, stream.stream(), mode,
                            [&](const void* source, std::size_t) -> CUdeviceptr {
                                if (const auto alias = aliases.find(source); alias != aliases.end())
                                    return alias->second;
                                return base ? base + (static_cast<const std::byte*>(source) - packet) : 0;
                            })) {
                        for (const auto& copy : copies)
                            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(copy.destination, copy.source,
                                copy.bytes, cudaMemcpyHostToDevice, stream.stream()));
                    }
                    ready->record(stream.stream());
                    if (mixed && cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
                        static std::atomic<bool> reported{};
                        if (!reported.exchange(true, std::memory_order_relaxed))
                            std::fprintf(stderr, "native_prefill_mixed_source direct=%zu staged=%zu\n",
                                owners.size(), packing.size());
                    }
                    slot->sources = std::move(owners);
                    slot->ready = ready;
                    slot->exchange.reset();
                } catch (...) {
                    if (cudaStreamSynchronize(stream.stream()) != cudaSuccess) std::terminate();
                    throw;
                }
            }
        }
    }
    if (ready) result.ready_.insert(ready);
    else {
        for (std::size_t slot = 0; slot < uploads.size(); ++slot) {
            auto& target = allocate_target(slot);
            cuda::copy_into(target, host[uploads[slot]]->tensor, false);
        }
    }
    auto completion = ready ? std::make_shared<UploadCompletion>(UploadCompletion{ready, {}}) : nullptr;
    std::unique_lock residency(residency_);
    std::lock_guard lock(mutex_);
    transferred_ += uploads.size() * bytes;
    staging_waits_ += staging_wait;
    direct_upload_bytes_ += direct_bytes;
    for (std::size_t slot = 0; slot < retained; ++slot) {
        const auto i = uploads[slot];
        if (bytes <= *device_.limit() - device_.used() && !device_.find(key(i))) {
            device_.put(key(i), DeviceImage{images[i].packed, completion}, bytes, preserve_residents);
            record_resident_change(key(i));
        }
    }
    return result;
}

void GgmlExpertCache::record_resident_change(std::uint64_t key) {
    auto& bank = sources_.at((key >> 32) - 1);
    bank.revision = ++resident_revision_;
    bank.changed.at(std::uint32_t(key)) = bank.revision;
    if (routes_) routes_->admission.resident_changed(routes_->retained,
        device_.revision(), key, [&] { return device_.find(key); });
}

void GgmlExpertCache::evict_device(std::uint64_t key, bool remember_displaced, PrefillRouteJournal* prompt) {
    const auto release = [&](auto image) {
        if (!device_.find(image)) return;
        device_.evict(image);
        record_resident_change(image);
    };
    const auto* image = device_.find(key);
    if (!image) return;
    if (remember_displaced) {
        displaced_->displace(image->tensor.device().index, key,
            [&](auto member) { return device_.find(member) != nullptr; }, release, prompt);
    } else release(key);
}

void GgmlExpertCache::trim_device(std::size_t bytes, bool remember_displaced) {
    while (device_.used() > bytes) evict_device(*device_.oldest(), remember_displaced, prefill_);
}

void GgmlExpertCache::set_device_limit(std::size_t bytes, bool remember_displaced) {
    trim_device(bytes, remember_displaced);
    device_.limit(bytes);
}

void GgmlExpertCache::resize(std::size_t bytes, bool remember_displaced) {
    std::unique_lock residency(residency_);
    std::lock_guard lock(mutex_);
    if (workspace_budget_) {
        workspace_budget_ = bytes;
        bytes = std::min(bytes, device_.used());
    }
    set_device_limit(bytes, remember_displaced);
}

std::shared_ptr<const GgmlExpertCache::HostImage> GgmlExpertCache::workspace_source(std::uint64_t key) const {
    const auto found = host_.entries().find(key);
    if (found != host_.entries().end()) return found->second.value;
    return routes_ ? std::static_pointer_cast<const HostImage>(routes_->admission.completed_backup(key)) : nullptr;
}

std::vector<RoutedWorkspaceBacking<std::uint64_t>> GgmlExpertCache::workspace_backing(Device device,
        std::size_t minimum, std::size_t* capacity) const {
    return find_routed_workspace(device_, device, minimum, 1,
        [](const DeviceImage& image) -> const auto& { return image.tensor.storage(); },
        [](const DeviceImage& image) {
            return !image.completion || !image.completion->pending(true);
        },
        [this](auto key) { return routes_ && routes_->retained.contains(key, routes_->experts); },
        [this](auto key) { return bool(workspace_source(key)); }, capacity);
}

std::size_t GgmlExpertCache::lendable_bytes(Device device) const {
    std::lock_guard lock(mutex_);
    if (workspace_budget_) return 0;
    std::size_t capacity = 0;
    workspace_backing(device, 0, &capacity);
    return capacity;
}

std::vector<std::shared_ptr<TensorStorage>> GgmlExpertCache::take_workspace(Device device, std::size_t bytes) {
    if (!bytes) return {};
    std::unique_lock residency(residency_);
    std::lock_guard lock(mutex_);
    if (workspace_budget_) return {};
    const auto backings = workspace_backing(device, bytes);
    if (backings.empty()) return {};
    auto saved = std::make_unique<WorkspaceImages>();
    auto [owners, images] = detach_routed_workspace(backings, device_, [&](auto key) {
        std::array<std::optional<std::uint64_t>, 3> result;
        const auto members = displaced_->members(device.index, key);
        for (std::size_t i = 0; i < members.size(); ++i) if (members[i]) result[i] = members[i];
        return result;
    }, [](const auto& image) { return image.tensor; }, [this](auto key) {
        auto source = workspace_source(key);
        return source ? RoutedWorkspaceSource{source, source->tensor.data_ptr<std::byte>(), source->mapped}
            : RoutedWorkspaceSource{};
    }, [this](auto key) { evict_device(key, true); });
    if (owners.empty()) return {};
    saved->images = std::move(images);
    workspace_images_ = std::move(saved);
    // Borrowed backing still occupies VRAM until the loan finishes.
    workspace_budget_ = *device_.limit();
    set_device_limit(device_.used());
    return owners;
}

void GgmlExpertCache::return_workspace(std::optional<WorkspaceRegions> writes, const PrefillRouteJournal* hint) {
    std::unique_lock residency(residency_);
    std::lock_guard lock(mutex_);
    if (!workspace_budget_) return;
    const auto budget = *std::exchange(workspace_budget_, {});
    auto saved = std::move(workspace_images_);
    std::vector<std::pair<std::uint64_t, std::uint64_t>> replacements;
    if (writes && !writes->empty() && hint && routes_ && learning_ && !saved->images.empty()) try {
        const auto device = saved->images.front().view.get_device();
        const auto layers = routed_workspace_layer_heat(*hint, routes_->history, routes_->bundles,
            routes_->admission.has_decode_history(), [&](const auto& bundle) {
                return bundle.count && routes_->experts[bundle.first].device == device;
            });
        const auto replace = [&](std::uint64_t key, const auto& old)
                -> std::optional<std::pair<DeviceImage, RoutedWorkspaceSource>> {
            const auto source = workspace_source(key);
            if (!source || source->tensor.nbytes() != old.view.nbytes()) return std::nullopt;
            return std::pair{old.image, RoutedWorkspaceSource{source,
                source->tensor.data_ptr<std::byte>(), source->mapped}};
        };
        const auto identity = [](auto key) { return key; };
        replacements = refine_routed_workspace(device_, saved->images, *writes, layers,
            identity, identity, replace);
    } catch (const std::bad_alloc&) {
        // The original images are still available for return.
    }
    return_routed_workspace(device_, budget, std::move(saved->images), writes,
        [this](auto key) { record_resident_change(key); },
        [this](auto bytes) {
            transferred_ += bytes;
            restored_bytes_ += bytes;
        });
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

void GgmlExpertCache::reclaim_device(Device device, std::size_t available, bool remember_displaced) {
    std::unique_lock residency(residency_);
    std::lock_guard lock(mutex_);
    if (!available) return;
    const auto context = cuda::default_context(device.index);
    if (context->available_memory() >= available) return;
    context->reclaim_idle_memory();

    for (auto free = context->available_memory(); free < available; free = context->available_memory()) {
        const auto evicted = reclaim_routed_backing(device_, device, available - free, 1,
            [](const DeviceImage& image) -> const auto& { return image.tensor.storage(); },
            [this](auto key) { return routes_ && routes_->retained.contains(key, routes_->experts); },
            [&](auto key) {
                if (!remember_displaced) return true;
                return std::ranges::all_of(displaced_->members(device.index, key), [&](auto member) {
                    return !member || !device_.find(member) || bool(workspace_source(member));
                });
            },
            [this, remember_displaced](auto key) { evict_device(key, remember_displaced, prefill_); });
        if (!evicted) break;
        if (workspace_budget_) device_.limit(device_.used());
        context->reclaim_idle_memory();
    }
}

void GgmlExpertCache::share_host(std::size_t available) {
    std::lock_guard lock(mutex_);
    const auto limit = shared_host_cache_limit(ordinary_host_budget_, host_.used(),
        routed_host_headroom(host_limit_), available);
    limit_routed_host(host_, limit, device_, [](auto key) { return key; });
}

std::size_t GgmlExpertCache::reclaim(std::size_t bytes) {
    auto staged = prefill_packets_->reclaim(bytes);
    decltype(staging_) retired;
    if (staged < bytes) {
        std::lock_guard lock(staging_mutex_);
        auto registration = cuda::try_host_registration();
        if (registration.owns_lock()) {
            for (std::size_t i = 0; i < staging_.size() && staged < bytes; ++i) {
                auto& upload = staging_[i];
                if (!upload.idle()) continue;
                auto& saved = retired[i];
                saved = std::exchange(upload, {});
                if (saved.packet.defined()) staged += saved.packet.nbytes();
                // Release pinned storage before another graph can enter. The
                // remaining owners may use the graph retirement queue.
                saved.packet = {};
            }
        }
    }
    if (staged >= bytes) return staged;
    std::lock_guard lock(mutex_);
    if (routes_) staged += routes_->admission.reclaim_idle_packets(bytes - staged);
    if (staged >= bytes) return staged;
    return staged + reclaim_host_locked(bytes - staged, false);
}

std::size_t GgmlExpertCache::reclaim_duplicates(std::size_t bytes) {
    std::lock_guard lock(mutex_);
    return reclaim_host_locked(bytes, true);
}

std::size_t GgmlExpertCache::reclaim_host_locked(std::size_t bytes, bool duplicates_only) {
    return reclaim_routed_host(host_, device_, bytes, duplicates_only, [](auto key) { return key; },
        [&] { return host_physical_.load(std::memory_order_relaxed) + (pinned_ ? pinned_->reserved_bytes() : 0); },
        [](const auto& image) { return !image->mapped && image.use_count() == 1 && image->tensor.storage().use_count() == 1; },
        [&](auto remaining) { if (pinned_) pinned_->trim(remaining); },
        [&](auto remaining) {
            if (!pinned_) return;
            pinned_->compact(remaining, host_, [](const auto& image) -> const MoePinnedExpertArena::Block* {
                if (!image->mapped || image.use_count() != 1 || image->tensor.storage().use_count() != 1)
                    return nullptr;
                const auto& owner = image->tensor.storage()->owner;
                return owner.use_count() == 1 ? static_cast<const MoePinnedExpertArena::Block*>(owner.get()) : nullptr;
            }, [&](auto& image, auto block) {
                const auto* alias = reinterpret_cast<const std::byte*>(block->mapped_data());
                image = std::make_shared<HostImage>(
                    mapped_expert_tensor(std::move(block), image->tensor.nbytes()), host_physical_, alias);
            });
        });
}

std::size_t GgmlExpertCache::budget() const {
    std::lock_guard lock(mutex_);
    return workspace_budget_.value_or(*device_.limit());
}

std::size_t GgmlExpertCache::resident_bytes() const {
    std::lock_guard lock(mutex_);
    return device_.used();
}

std::size_t GgmlExpertCache::cache_demand() const {
    std::lock_guard lock(mutex_);
    return source_bytes_;
}

bool GgmlExpertCache::host_routes_required() const {
    std::lock_guard lock(mutex_);
    return host_routes_required_;
}

std::uint64_t GgmlExpertCache::streamed_bytes() const {
    std::lock_guard lock(mutex_);
    return transferred_;
}

std::size_t GgmlExpertCache::uncovered_bytes_locked() const {
    std::size_t coverage = device_.used();
    for (const auto& [key, entry] : host_.entries())
        if (!device_.entries().contains(key)) coverage += entry.bytes;
    return source_bytes_ - std::min(coverage, source_bytes_);
}

std::vector<std::pair<std::string, double>> GgmlExpertCache::metrics() const {
    std::lock_guard lock(mutex_);
    const auto cold = uncovered_bytes_locked();
    return {{"resident_expert_cache_bytes", double(device_.used())},
        {"expert_cache_budget_bytes", double(*device_.limit())},
        {"gguf_predictor_resident_expert_bytes", double(permanent_bytes_)},
        {"ram_expert_enabled", double(host_.used() != 0)},
        {"ram_expert_payload_bytes", double(host_.used())},
        {"ram_expert_physical_bytes", double(host_physical_.load(std::memory_order_relaxed) + (pinned_ ? pinned_->reserved_bytes() : 0))},
        {"ram_expert_pinned_reserved_bytes", double(pinned_ ? pinned_->reserved_bytes() : 0)},
        {"ram_expert_cache_budget_bytes", double(*host_.limit())},
        {"ram_expert_pcie_read_bytes", double(transferred_)},
        {"ram_expert_cache_hits", double(host_hits_)},
        {"ram_expert_cache_misses", double(reads_)},
        {"ram_expert_cache_evictions", double(host_.evictions())},
        {"ssd_expert_enabled", double(cold != 0)},
        {"ssd_expert_payload_bytes", double(cold)},
        {"ssd_expert_bytes_read", double(fetched_)},
        {"ssd_expert_read_count", double(reads_)},
        {"expert_logical_transfer_bytes", double(transferred_)},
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
