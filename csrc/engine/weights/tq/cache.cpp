#include "engine/weights/tq/cache.h"
#include "engine/weights/moe/residency/prefill_routes.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/cache/routed_host.h"
#include "engine/weights/cache/routed_admission.h"
#include "engine/weights/cache/routed_prefill_admission.h"
#include "engine/weights/cache/routed_startup.h"
#include "engine/weights/cache/routed_upload_slots.h"
#include "engine/generation/prefill/budget.h"

#include "engine/weights/tq/image.h"
#include "engine/weights/moe/residency/retention.h"
#include "engine/weights/moe/residency/routes.h"
#include "engine/weights/moe/routed_groups.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/allocation.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/weights/encoding/tq/table.h"
#include "engine/backends/cuda/executor/tq/resources.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/executor/graph/registry.h"
#include "engine/backends/cuda/executor/graph/routed_profile.h"
#include "env.h"
#include "engine/memory/host.h"
#include "components/error.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <climits>
#include <cstdio>
#include <cstring>
#include <exception>
#include <new>
#include <unordered_set>


namespace {
using tyloi::weights::routed_host_headroom;
constexpr auto host_headroom = tyloi::weights::routed_host_reserve;
constexpr std::size_t device_alignment = 64 << 10;
std::size_t device_bytes(std::size_t bytes) {
    if(bytes>SIZE_MAX-(device_alignment-1))throw std::overflow_error("TQ device image size overflows");
    // Reuse size classes instead of fragmenting the CUDA pool with variable-bit images.
    return (bytes+device_alignment-1)&~(device_alignment-1);
}
}

struct TqCache::Upload {
    tyloi::cuda::Event event{cudaEventDisableTiming};
    cudaStream_t producer;
    bool recorded = false, captured = false, complete = false;
    std::shared_ptr<const tyloi::weights::RoutedLayerUpload> exchange;
    explicit Upload(cudaStream_t stream) : producer(stream) {}
    void record() {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(producer, &status));
        recorded = false;
        complete = false;
        // A captured event can be recorded again by a later graph replay.
        // Never cache its completion from one replay as proof for the next.
        captured |= status != cudaStreamCaptureStatusNone;
        event.record(producer);
        recorded = true;
    }
    bool pending(bool query, bool consumer = false) {
        if (complete) return false;
        if (exchange) {
            if (query && ((consumer && exchange->landed()) || exchange->ready())) {
                exchange.reset();
                complete = true;
            }
            return !complete;
        }
        // An unrecorded event also queries ready. It proves no submitted DMA.
        if (!query || !recorded || captured) return true;
        if (event.ready()) complete = true;
        return !complete;
    }
    cudaEvent_t dependency() const {
        return exchange ? exchange->wait_recorded().get() : event.get();
    }
};

struct TqCache::ViewTable {
    int device;
    cudaStream_t stream;
    ::tyloi::DenseTensor views;
    std::vector<std::uintptr_t> images;
    std::vector<std::uint8_t> bytes;
};

struct TqCache::WorkspaceImages {
    std::vector<tyloi::weights::RoutedWorkspaceImage<DeviceKey, DeviceEntry>> images;
};

struct TqCache::Routes {
    struct Bank {
        std::array<std::uint64_t, 3> sources;
        int device;
        std::size_t first, count;
    };
    tyloi::engine::RouteHistory history{
        {}, tyloi::engine::RouteHistory::HeatMode::count, tyloi::engine::expert_usage_retention};
    std::vector<Bank> banks;
    std::vector<tyloi::weights::ExpertRetention> experts;
    tyloi::weights::RoutedAdmission admission;
    std::unordered_map<int, tyloi::weights::ExpertRetentionIndex> retained;
};

struct TqCache::HostAccounting {
    std::atomic<std::size_t> physical{0};
};

struct TqCache::HostImage {
    tyloi::TqLayout layout;
    std::size_t source_bytes;
    std::shared_ptr<MoePinnedExpertArena::Block> pinned;
    std::vector<std::uint8_t> pageable;
    std::shared_ptr<HostAccounting> accounting;
    const std::size_t size;

    HostImage(std::size_t image_bytes, std::size_t wire_bytes,
              std::shared_ptr<MoePinnedExpertArena::Block> block,
              std::shared_ptr<HostAccounting> owner)
        : source_bytes(wire_bytes), pinned(std::move(block)),
          pageable(pinned ? 0 : image_bytes), accounting(std::move(owner)), size(image_bytes) {
        if (!pinned) {
            tyloi::cuda::charge_tensor_host_bytes(pageable.capacity());
            accounting->physical.fetch_add(pageable.capacity(), std::memory_order_relaxed);
        }
    }

    ~HostImage() {
        if (!pinned) {
            const auto bytes = pageable.capacity();
            tyloi::cuda::tensor_host_bytes.fetch_sub(bytes, std::memory_order_relaxed);
            accounting->physical.fetch_sub(bytes, std::memory_order_relaxed);
        }
    }

    std::span<std::uint8_t> payload() {
        return {pinned ? pinned->data() : pageable.data(), size};
    }
    std::span<const std::uint8_t> payload() const {
        return {pinned ? pinned->data() : pageable.data(), size};
    }
};

struct TqCache::AdmissionChanges {
    TqCache& cache;
    int device;
    struct Victim {
        DeviceKey key;
        DeviceEntry value;
        std::size_t charge;
    };
    std::vector<Victim> victims;
    std::vector<DeviceKey> inserted;
    std::size_t batch_groups = 0, admitted_groups = 0, admitted_images = 0;

    AdmissionChanges(TqCache& cache_, int device_) : cache(cache_), device(device_) {}

    tyloi::DenseTensor slot(const tyloi::weights::RoutedAdmission::Image& image) const {
        const auto& weight = cache.device_.at({image.key, device}).weight;
        const auto& owner = weight.storage();
        const auto offset = weight.byte_offset();
        if (!owner || offset > owner->bytes || image.capacity > owner->bytes - offset ||
                image.capacity > INT64_MAX) return {};
        auto view = weight.image().view_descriptor();
        view.sizes[0] = static_cast<std::int64_t>(image.capacity);
        return weight.image().alias(view, offset);
    }

    void publish(std::span<const tyloi::weights::RoutedAdmission::Change> changes) {
        victims.clear();
        inserted.clear();
        batch_groups = 0;
        cache.device_.reserve_entries(cache.device_.entries().size() + changes.size());
        victims.reserve(changes.size());
        inserted.reserve(changes.size());
        for (const auto& change : changes) if (change.outgoing) {
            const DeviceKey key{change.outgoing, device};
            const auto& old = cache.device_.entries().at(key);
            victims.push_back({key, old.value, old.bytes});
            cache.erase_device(key);
        }
        for (const auto& change : changes) {
            const auto source = std::static_pointer_cast<const HostImage>(change.source);
            const auto& bank = cache.sources_.at((change.incoming >> 32) - 1);
            auto weight = tq_view(change.target.narrow(0, 0, source->size), source->layout, bank.table->width());
            auto ready = std::make_shared<Upload>(nullptr);
            ready->exchange = change.ready;
            const DeviceKey key{change.incoming, device};
            cache.device_.put(key, DeviceEntry{std::move(weight), std::move(ready), source->source_bytes, change.capacity},
                change.charge ? change.charge : change.capacity);
            inserted.push_back(key);
            cache.record_resident_change(key);
        }
        std::optional<std::pair<std::size_t, std::size_t>> previous;
        for (const auto& change : changes) {
            const auto key = std::pair{change.bundle, change.expert};
            if (previous != key) { ++batch_groups; previous = key; }
        }
        admitted_groups += batch_groups;
        admitted_images += inserted.size();
    }

    void rollback() {
        if (batch_groups) {
            admitted_groups -= batch_groups;
            admitted_images -= inserted.size();
        }
        for (const auto& key : inserted) cache.erase_device(key);
        for (auto& old : victims) {
            cache.device_.put(old.key, std::move(old.value), old.charge);
            cache.record_resident_change(old.key);
        }
    }
};

std::shared_ptr<TqCache::HostImage> TqCache::allocate_host_image(
        int device, std::size_t bytes, std::size_t wire_bytes, bool allow_pinned, bool allow_growth,
        std::size_t reserve) {
    std::shared_ptr<MoePinnedExpertArena::Block> block;
    if (allow_pinned && pinned_host_) {
        const auto occupied = host_accounting_->physical.load(std::memory_order_relaxed);
        const auto budget = *host_.limit() - std::min(*host_.limit(), occupied);
        block = pinned_host_->allocate(device, bytes, budget, process_host_limit_, allow_growth, reserve);
    }
    return std::make_shared<HostImage>(bytes, wire_bytes, std::move(block), host_accounting_);
}

std::shared_ptr<TqCache::HostImage> TqCache::load_host_image(
        int device, std::span<const std::uint8_t> wire, bool allow_pinned, bool allow_growth,
        std::size_t reserve) {
    const tyloi::TqLayout layout(wire.data(), wire.size());
    auto image = allocate_host_image(device, tq_image_bytes(layout), wire.size(), allow_pinned, allow_growth, reserve);
    image->layout = layout;
    write_tq_image(image->payload(), wire, layout);
    return image;
}

std::size_t TqCache::physical_host_bytes() const noexcept {
    return host_accounting_->physical.load(std::memory_order_relaxed) +
        (pinned_host_ ? pinned_host_->reserved_bytes() : 0);
}

struct TqCache::Stage {
    tyloi::DenseTensor host;
    tyloi::cuda::Event uploaded;
    std::size_t cursor=0;
    bool pending=false;
    cudaStream_t stream=nullptr;
    explicit Stage(std::size_t bytes)
        : host(tyloi::cuda::empty({static_cast<std::int64_t>(bytes)},
              tyloi::TensorOptions{}.device(tyloi::kCPU).dtype(tyloi::kUInt8).pinned_memory(true))),
          uploaded(cudaEventDisableTiming) {}
    ~Stage(){
        if(pending)try{uploaded.synchronize();}catch(...) {}
    }
    std::size_t capacity() const { return host.defined() ? host.nbytes() : 0; }
    void reuse(){if(pending){uploaded.synchronize();pending=false;}cursor=0;}
};

TqCache::HostTransfer::~HostTransfer() noexcept { try { if(ready)ready->event.synchronize(); } catch (...) {} }

std::size_t TqCache::reclaim_host_locked(std::size_t bytes, bool duplicates_only) {
    return tyloi::weights::reclaim_routed_host(host_, device_, bytes, duplicates_only,
        [](const auto& key) { return key.image; },
        [&] { return physical_host_bytes(); },
        [](const auto& image) { return !image->pinned && image.use_count() == 1; },
        [&](auto remaining) { if (pinned_host_) pinned_host_->trim(remaining); },
        [&](auto remaining) {
            if (!pinned_host_) return;
            pinned_host_->compact(remaining, host_, [](const auto& image) -> const MoePinnedExpertArena::Block* {
                return image.use_count() == 1 && image->pinned.use_count() == 1 ? image->pinned.get() : nullptr;
            }, [](auto& image, auto block) {
                image->pinned = std::move(block);
            });
        });
}

std::size_t TqCache::reserve_host_headroom_locked(std::size_t bytes) {
    if (!bytes) return 0;
    std::size_t released = 0;
    for (;;) {
        const auto available = routed_host_headroom(process_host_limit_);
        if (available >= bytes) break;
        const auto reclaimed = reclaim_host_locked(bytes - available);
        released = reclaimed > SIZE_MAX - released ? SIZE_MAX : released + reclaimed;
        // Freed expert images may remain in the host allocator's arenas.
        tyloi::trim_host_cache();
        if (!reclaimed) break;
    }
    return released;
}

std::size_t TqCache::reserve_host_locked(std::size_t bytes) {
    if(!bytes)return 0;
    if(bytes>SIZE_MAX-host_headroom)throw std::overflow_error("TQ host reservation overflows");
    return reserve_host_headroom_locked(bytes + host_headroom);
}

bool TqCache::admit_host_locked(std::size_t reserve) const {
    // Include empty pinned intervals and images still owned by DMA.
    return physical_host_bytes() <= *host_.limit() &&
        routed_host_headroom(process_host_limit_) >= reserve;
}

void TqCache::trim_device(std::size_t bytes, bool protect, bool remember_displaced) {
    const auto target = device_.used() - std::min(bytes, device_.used());
    while (device_.used() > target) {
        const auto* oldest = device_.oldest_unless([this](const auto& key) { return is_retained(key); });
        if (!oldest && !protect) oldest = device_.oldest();
        if (!oldest) break;
        evict_device(*oldest, remember_displaced, prefill_);
    }
}

void TqCache::evict_device(DeviceKey key, bool remember_displaced, tyloi::weights::PrefillRouteJournal* prompt) {
    if (!remember_displaced) {
        evict_device_image(key);
        return;
    }
    displaced_->displace(key.device, key.image,
        [&](auto image) { return device_.find({image, key.device}) != nullptr; },
        [&](auto image) { evict_device_image({image, key.device}); }, prompt);
}

void TqCache::evict_device_image(const DeviceKey& key) {
    const auto& entry = device_.at(key);
    const auto needed = entry.weight.layout().bytes;
    // Preserve an evicted GPU image in RAM before falling back to its file.
    if (!host_.find(key.image) && needed <= *host_.limit()) {
        reserve_host_locked(needed);
        host_.reserve(needed);
        if (admit_host_locked(host_headroom)) {
            const auto started = std::chrono::steady_clock::now();
            const auto& source = entry.weight.image();
            const MfqCudaGuard guard(source.get_device());
            const auto stream = mfq_get_current_cuda_stream(source.get_device()).stream();
            auto image = allocate_host_image(source.get_device(), needed, entry.source_bytes,
                true, true, host_headroom);
            if (entry.uploaded->pending(true))
                TYLOINFER_CUDA_CHECK(cudaStreamWaitEvent(stream, entry.uploaded->dependency(), 0));
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(image->payload().data(), source.data_ptr(), needed,
                cudaMemcpyDeviceToHost, stream));
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
            image->layout = tyloi::TqLayout(image->payload().data(), entry.source_bytes);
            demoted_bytes_ += needed;
            demotion_ms_ += std::chrono::duration<double,std::milli>(
                std::chrono::steady_clock::now() - started).count();
            if (admit_host_locked(host_headroom))
                host_.put(key.image, std::move(image), needed);
        }
    }
    device_.evict(key);
    record_resident_change(key);
}

void TqCache::record_resident_change(const DeviceKey& key) {
    auto& bank = sources_.at((key.image >> 32) - 1);
    bank.revision = ++resident_revision_;
    bank.changes[std::uint32_t(key.image)] = bank.revision;
    if (routes_) if (const auto found = routes_->retained.find(key.device); found != routes_->retained.end())
        routes_->admission.resident_changed(found->second, device_.revision(), key.image,
            [&] { return device_.find(key); });
}

void TqCache::erase_device(const DeviceKey& key) {
    if (device_.erase(key)) record_resident_change(key);
}

bool TqCache::reserve_device(std::size_t bytes, int device) {
    const auto limit = device_.limit();
    if (!limit) return true;
    const auto keep = bytes < *limit ? *limit - bytes : 0;
    if (device_.used() > keep) trim_device(device_.used() - keep, true);
    if (bytes <= *limit - device_.used()) return true;
    // A cold miss can use a leased image without entering the cache. Retire
    // retained backing too if that transient upload would exceed headroom.
    const auto available = tyloi::cuda::default_context(device)->available_memory();
    if (available < bytes) trim_device(bytes - available);
    return false;
}

void TqCache::report()const {
    if(profile_)std::fprintf(stderr,"tq_cache calls=%llu gpu_hits=%llu host_hits=%llu source_bytes=%llu h2d_bytes=%llu fetch_ms=%.3f upload_submit_ms=%.3f gpu_bytes=%zu host_bytes=%zu host_limit=%zu direct_h2d_bytes=%llu pinned_reserved_bytes=%zu\n",
        static_cast<unsigned long long>(calls_),static_cast<unsigned long long>(gpu_hits_),
        static_cast<unsigned long long>(host_hits_),static_cast<unsigned long long>(source_bytes_),
        static_cast<unsigned long long>(transfer_bytes_),fetch_ms_,upload_submit_ms_,device_.used(),host_.used(),*host_.limit(),
        static_cast<unsigned long long>(direct_transfer_bytes_), pinned_host_ ? pinned_host_->reserved_bytes() : 0);
}

void TqCache::upload(const ::tyloi::DenseTensor& destination, std::span<const std::uint8_t> bytes) {
    const auto started=std::chrono::steady_clock::now();
    auto& staging=stages_[destination.get_device()];
    auto* stage=staging.stages[staging.index].get();
    if(!stage || bytes.size()>stage->capacity()-stage->cursor) {
        staging.index^=1;
        auto& selected=staging.stages[staging.index];
        if(selected)selected->reuse();
        // Bound normal staging, while allowing any valid projection larger
        // than the normal chunk. This is a host DMA arena, not a GPU limit.
        const auto capacity=std::max<std::size_t>(std::size_t(32)<<20,bytes.size());
        if(!selected || selected->capacity()<capacity)selected=std::make_unique<Stage>(capacity);
        stage=selected.get();
    }
    auto* source=stage->host.data_ptr<std::uint8_t>()+stage->cursor;
    std::memcpy(source,bytes.data(),bytes.size());
    const auto stream=mfq_current_cuda_stream();
    // A staging arena can serve different request streams. Chain its
    // copies so the final reuse fence covers every outstanding DMA.
    if(stage->pending && stage->stream!=stream)
        TYLOINFER_CUDA_CHECK(cudaStreamWaitEvent(stream,stage->uploaded.get(),0));
    TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(destination.data_ptr(),source,bytes.size(),cudaMemcpyHostToDevice,stream));
    try {
        stage->uploaded.record(stream);
    } catch (...) {
        // The copy was already submitted. Keep its staging bytes intact until it retires.
        (void)cudaStreamSynchronize(stream);
        throw;
    }
    stage->pending=true;stage->stream=stream;
    stage->cursor+=bytes.size();transfer_bytes_+=bytes.size();
    upload_submit_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
}

TqCache::TqCache(std::size_t budget,std::size_t host_budget,std::size_t process_limit,bool retain_all,
              std::shared_ptr<TqExec> tq)
    :tq_(std::move(tq)),
     host_accounting_(std::make_shared<HostAccounting>()),
     pinned_host_(tyloi::cuda::options::moe_direct_ram() ? std::make_unique<tyloi::weights::RoutedPinnedHost>() : nullptr),
     displaced_(std::make_unique<tyloi::weights::RoutedDisplacements>()),
     host_(tyloi::weights::routed_host_cache_budget(host_budget,process_limit)),
     device_(retain_all?std::nullopt:std::optional<std::size_t>(budget)),
     device_budget_(device_.limit()),
     process_host_limit_(process_limit),
     ordinary_host_limit_(*host_.limit()),
     profile_(tyloi::cuda::env_lookup("TYLOINFER_TQ_PROFILE_CACHE")!=nullptr) {
    if(!tq_)throw std::invalid_argument("TQ expert cache requires its execution pool");
}

TqCache::~TqCache(){
    host_transfers_.clear();
    report();
}

std::uint64_t TqCache::add(std::shared_ptr<const tyloi::TqTable> table, std::int64_t rows, bool resident,
        std::string name) {
    if (!table || rows < 1 || table->width() < 1 || table->rows() % rows ||
        table->rows() / rows < 1 || table->rows() / rows > UINT32_MAX)
        throw std::invalid_argument("invalid TQ expert source geometry");
    std::lock_guard<std::mutex> guard(mutex_);
    if (sources_.size() == UINT32_MAX)
        throw std::overflow_error("too many TQ projection sources");
    const auto bytes = table->storage_bytes();
    const auto experts = table->rows() / rows;
    if (resident) {
        const tyloi::cuda::AllocationScope weight_memory;
        const tyloi::cuda::ResidentAllocationScope permanent;
        const auto device = mfq_current_cuda_device();
        const auto stream = mfq_current_cuda_stream();
        const auto options = ::tyloi::TensorOptions().device(::tyloi::Device(::tyloi::kCUDA,device)).dtype(::tyloi::kUInt8);
        Source bank{table,rows,{}, {}};
        std::vector<std::size_t> offsets{0};
        offsets.reserve(experts+1);
        for (std::uint64_t expert=0;expert<experts;++expert) {
            const auto size=table->expert_image_bytes(expert,rows);
            if(size>std::size_t(INT64_MAX)-15 || offsets.back()>std::size_t(INT64_MAX)-((size+15)&~std::size_t(15)))
                throw std::overflow_error("TQ resident expert bank is too large");
            offsets.push_back(offsets.back()+((size+15)&~std::size_t(15)));
        }
        auto packed=::tyloi::cuda::empty({static_cast<std::int64_t>(offsets.back())},options);
        bank.resident.reserve(experts);
        std::vector<TrellisProjectionView> views;
        views.reserve(experts);
        for (std::uint64_t expert=0;expert<experts;++expert) {
            const auto wire=table->slice_rows(expert*rows,(expert+1)*rows);
            const tyloi::TqLayout layout(wire.data(),wire.size());
            const auto image=tq_image(wire,layout);
            if(image.size()>offsets[expert+1]-offsets[expert])
                throw std::logic_error("TQ resident image exceeds its interval");
            auto storage=packed.narrow(0,offsets[expert],image.size());
            upload(storage,image);
            bank.resident.push_back(tq_view(std::move(storage),layout,table->width()));
            views.push_back(tyloi::cuda::tq::view(bank.resident.back()));
        }
        auto descriptors=::tyloi::cuda::from_blob(views.data(),
            {static_cast<std::int64_t>(views.size()*sizeof(TrellisProjectionView))},
            ::tyloi::TensorOptions().dtype(::tyloi::kUInt8));
        bank.resident_views=descriptors.to(packed.device(),false,false);
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
        const auto resident_bytes=packed.nbytes()+bank.resident_views.nbytes();
        if(resident_bytes>SIZE_MAX-predictor_resident_bytes_)
            throw std::overflow_error("TQ resident expert byte count overflows");
        sources_.push_back(std::move(bank));
        predictor_resident_bytes_+=resident_bytes;
        return sources_.size();
    }
    const auto images = table->routed_image_storage_bound(experts);
    if (bytes > SIZE_MAX - payload_bytes_ || images > SIZE_MAX - resident_bound_ ||
        experts > (SIZE_MAX - resident_bound_ - images) / (device_alignment - 1))
        throw std::overflow_error("TQ source payload exceeds size limits");
    std::vector<std::size_t> image_bytes;
    image_bytes.reserve(experts);
    for (std::uint64_t expert = 0; expert < experts; ++expert)
        image_bytes.push_back(table->expert_image_bytes(expert, rows));
    sources_.push_back({std::move(table), rows, {}, {}, std::vector<std::uint64_t>(experts), 0,
        std::move(name), std::move(image_bytes)});
    payload_bytes_ += bytes;
    resident_bound_ += images + experts * (device_alignment - 1);
    return sources_.size();
}

::tyloi::DenseTensor TqCache::resident_views(std::uint64_t source, int device) {
    std::lock_guard lock(mutex_);
    const auto& views=sources_.at(source-1).resident_views;
    return views.defined() && views.get_device()==device ? views : ::tyloi::DenseTensor{};
}

std::shared_lock<std::shared_mutex> TqCache::lock_residency() const {
    return std::shared_lock(residency_);
}

std::shared_ptr<const tyloi::weights::RoutedLayerUpload> TqCache::graph_upload(int device,
        std::span<const std::uint64_t> sources) const {
    std::lock_guard guard(mutex_);
    return routes_ ? routes_->admission.graph_upload(device, sources) : nullptr;
}

void TqCache::refresh_resident(const std::array<std::uint64_t, 3>& banks, int device,
        std::span<TrellisProjectionView> views, tyloi::weights::RoutedResidentSnapshot& snapshot) {
    std::lock_guard guard(mutex_);
    const auto experts = views.size() / banks.size();
    std::array<std::span<const std::uint64_t>, 3> revisions;
    std::uint64_t revision = 0;
    for (std::size_t i = 0; i < banks.size(); ++i) {
        const auto& bank = sources_.at(banks[i] - 1);
        if (bank.changes.size() != experts || views.size() != experts * banks.size())
            throw std::logic_error("TQ streamed residency table geometry changed");
        revisions[i] = bank.changes;
        revision = std::max(revision, bank.revision);
    }
    snapshot.refresh(revision, revisions, [&](std::size_t expert) {
        std::array<DeviceEntry*, 3> entries;
        for (std::size_t i = 0; i < banks.size(); ++i)
            entries[i] = device_.find({(banks[i] << 32) | expert, device});
        const auto state = snapshot.prepare(expert, entries,
            [](auto* entry) { return entry->uploaded->pending(true, true); },
            [](auto* entry) { return entry->uploaded->exchange; });
        for (std::size_t i = 0; i < banks.size(); ++i)
            views[i * experts + expert] = tyloi::weights::RoutedResidentSnapshot::usable(state)
                ? tyloi::cuda::tq::view(entries[i]->weight) : TrellisProjectionView{};
        return state;
    });
}

void TqCache::touch_resident(const std::array<std::uint64_t, 3>& banks, int device,
        std::span<const std::int64_t> experts) {
    std::lock_guard guard(mutex_);
    const bool speculative = routes_ && routes_->history.pending();
    for (const auto expert : experts)
        for (const auto source : banks) {
            ++calls_;
            const DeviceKey key{(source << 32) | std::uint32_t(expert), device};
            if (speculative ? device_.find(key) : device_.get(key)) ++gpu_hits_;
            if ((calls_ & 4095) == 0) report();
        }
}

std::size_t TqCache::budget() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return device_budget_.value_or(std::max(resident_bound_,device_.used()));
}

std::size_t TqCache::resident_bytes() const {
    std::lock_guard lock(mutex_);
    return device_.used();
}

std::size_t TqCache::cache_demand() const {
    std::lock_guard lock(mutex_);
    return resident_bound_;
}

std::size_t TqCache::peak_expert_bytes(const std::array<std::uint64_t,3>& banks,
        std::span<const std::int64_t> experts) {
    std::lock_guard lock(mutex_);
    for (const auto bank : banks)
        if (!bank || bank > sources_.size()) throw std::out_of_range("unknown TQ source");
    std::size_t peak = 0;
    for (const auto expert : experts) {
        if (expert < 0) throw std::out_of_range("TQ routed expert ID is out of bounds");
        std::size_t sum = 0;
        for (const auto bank : banks) {
            const auto& source = sources_[bank - 1];
            const auto bytes = device_bytes(source.table->expert_image_bytes(expert, source.rows));
            if (bytes > SIZE_MAX - sum) throw std::overflow_error("TQ expert image size overflow");
            sum += bytes;
        }
        peak = std::max(peak, sum);
    }
    return peak;
}

std::size_t TqCache::refine_startup_prefill(const std::array<std::uint64_t, 3>& banks,
        std::span<const std::int64_t> ordered_ids, int device,
        std::span<const std::size_t> route_counts, std::size_t prompt_rows) {
    std::unique_lock resident(residency_);
    std::lock_guard lock(mutex_);
    const bool prompt = prefill_ && !prefill_->empty();
    if (!prompt || !learning_) return 0;
    if (ordered_ids.empty() || std::ranges::any_of(banks, [&](auto id) {
            return !id || id > sources_.size() || !sources_[id - 1].resident.empty();
        })) return 0;
    const auto& first = sources_[banks[0] - 1];
    const auto experts = first.table->rows() / first.rows;
    if (experts > UINT32_MAX || std::ranges::any_of(banks, [&](auto id) {
            const auto& bank = sources_[id - 1];
            return bank.table->rows() / bank.rows != experts;
        })) return 0;
    if (workspace_budget_) {
        if (!workspace_images_ || std::ranges::any_of(ordered_ids, [experts](auto id) {
                return id < 0 || static_cast<std::uint64_t>(id) >= experts;
            })) return 0;
        const auto bundle = register_route_group(banks, device);
        if (!bundle) return 0;
        using tyloi::weights::RoutedAdmission;
        auto& route = *routes_;
        auto scope = route.admission.candidates();
        auto& candidates = scope.values;
        candidates.resize(experts);
        std::vector<bool> borrowed(experts);
        for (const auto& image : workspace_images_->images) {
            const auto id = image.key.image >> 32;
            const auto expert = std::uint32_t(image.key.image);
            if (image.key.device == device && expert < experts && std::ranges::find(banks, id) != banks.end())
                borrowed[expert] = true;
        }
        // Startup allocations may hold several experts. Count both references
        // from each cached TQ image before preparation adds transient views.
        std::unordered_map<const tyloi::TensorStorage*, std::size_t> cache_references;
        for (const auto& [key, entry] : device_.entries())
            if (key.device == device) cache_references[entry.value.weight.storage().get()] += 2;
        for (std::size_t expert = 0; expert < experts; ++expert) {
            auto& candidate = candidates[expert];
            candidate.bundle = *bundle;
            candidate.expert = expert;
            if (borrowed[expert]) continue;
            candidate.heat = route.history.heat(*bundle, static_cast<int>(expert));
            for (auto role = banks.begin(); role != banks.end(); ++role) {
                if (std::find(banks.begin(), role, *role) != role) continue;
                const auto& bank = sources_.at(*role - 1);
                RoutedAdmission::Image image;
                image.key = (*role << 32) | expert;
                image.bytes = bank.image_bytes.at(expert);
                image.capacity = device_bytes(image.bytes);
                const auto host = workspace_source(image.key);
                image.source = host && host->size == image.bytes && host->layout.rows == bank.rows;
                image.mapped = image.source && host->pinned && host->pinned->mapped_data();
                if (const auto found = device_.entries().find({image.key, device}); found != device_.entries().end()) {
                    const auto& entry = found->second;
                    const auto& storage = entry.value.weight.storage();
                    image.resident = true;
                    image.capacity = entry.value.slot_bytes;
                    image.charge = entry.bytes;
                    image.ready = storage && static_cast<std::size_t>(storage.use_count()) == cache_references.at(storage.get()) &&
                        entry.value.uploaded && !entry.value.uploaded->pending(true);
                }
                candidate.images.push_back(image);
            }
        }
        AdmissionChanges publication(*this, device);
        const auto retain = [&](const RoutedAdmission::Image& image) {
            const auto host = workspace_source(image.key);
            const auto* mapped = host && host->pinned ? host->pinned->mapped_data() : nullptr;
            if (!mapped) return RoutedAdmission::Source{};
            return RoutedAdmission::Source{reinterpret_cast<const std::byte*>(host->payload().data()),
                reinterpret_cast<const std::byte*>(mapped), host};
        };
        const auto slot = [&](const RoutedAdmission::Image& image) { return publication.slot(image); };
        const auto publish = [&](const auto& changes) { publication.publish(changes); };
        const auto rollback = [&](const auto&) { publication.rollback(); };
        try {
            const auto bytes = route.admission.exchange_prefill(candidates, tyloi::Device(tyloi::kCUDA, device),
                ordered_ids, route_counts, prompt_rows, retain, slot, publish, rollback);
            transfer_bytes_ += bytes;
            route_admit_groups_ += publication.admitted_groups;
            route_admit_images_ += publication.admitted_images;
            route_admit_bytes_ += bytes;
        } catch (const MfqResourceExhausted&) {
            // The regular prefill uploads can still stage demanded experts.
        }
        return 0;
    }
    if (!can_refine_startup_prefill(prompt, learning_, false)) return 0;
    auto distinct = banks;
    std::ranges::sort(distinct);
    const auto distinct_end = std::unique(distinct.begin(), distinct.end());
    const std::span<const std::uint64_t> images{distinct.begin(), distinct_end};
    const auto key = [&](std::uint64_t bank, std::int64_t expert) {
        return DeviceKey{(bank << 32) | std::uint32_t(expert), device};
    };
    std::span<const tyloi::weights::ExpertRetention> protected_experts;
    if (routes_) {
        const auto group = std::ranges::find_if(routes_->banks, [&](const auto& group) {
            return group.device == device && group.sources == banks;
        });
        if (group != routes_->banks.end())
            protected_experts = std::span{routes_->experts}.subspan(group->first, group->count);
    }
    const auto plan = tyloi::weights::plan_startup_prefill(static_cast<std::int64_t>(experts),
        ordered_ids, device_.available(),
        [&](std::int64_t expert) {
            return std::ranges::all_of(images, [&](auto bank) { return device_.find(key(bank, expert)); });
        }, [&](std::int64_t expert) {
            std::size_t bytes = 0;
            for (const auto bank : images) if (!device_.find(key(bank, expert))) {
                const auto& source = sources_[bank - 1];
                bytes = tyloi::engine::prefill_budget_add(bytes,
                    device_bytes(source.table->expert_image_bytes(expert, source.rows)));
            }
            return bytes;
        }, [&](std::int64_t expert) -> std::size_t {
            if (!protected_experts.empty() && protected_experts[expert].retained) return 0;
            std::size_t bytes = 0;
            for (const auto bank : images) {
                const auto index = key(bank, expert);
                const auto* image = device_.find(index);
                // TqTensor holds its dense view and a backing reference.
                if (!image || image->weight.storage().use_count() != 2 || !host_.find(index.image) ||
                        image->uploaded->pending(true)) return 0;
                bytes = tyloi::engine::prefill_budget_add(bytes, image->slot_bytes);
            }
            return bytes;
        });
    for (const auto expert : plan.victims)
        for (const auto bank : images) evict_device(key(bank, expert));
    return plan.prefix;
}

std::shared_ptr<const TqCache::HostImage> TqCache::workspace_source(std::uint64_t key) const {
    const auto found = host_.entries().find(key);
    if (found != host_.entries().end()) return found->second.value;
    return routes_ ? std::static_pointer_cast<const HostImage>(routes_->admission.completed_backup(key)) : nullptr;
}

std::vector<tyloi::weights::RoutedWorkspaceBacking<TqCache::DeviceKey>> TqCache::workspace_backing(
        int device, std::size_t minimum, std::size_t* capacity) const {
    // The encoded tensor and its byte view each own the backing.
    return tyloi::weights::find_routed_workspace(device_, tyloi::Device(tyloi::kCUDA, device), minimum, 2,
        [](const DeviceEntry& entry) -> const auto& { return entry.weight.storage(); },
        [](const DeviceEntry& entry) {
            return !entry.uploaded->pending(true);
        },
        [this](const auto& key) { return is_retained(key); },
        [this](const auto& key) { return bool(workspace_source(key.image)); }, capacity);
}

std::size_t TqCache::lendable_bytes(int device) const {
    const auto* option = tyloi::cuda::env_lookup("TYLOINFER_PREFILL_BORROW");
    if (option && option[0] == '0') return 0;
    std::lock_guard guard(mutex_);
    if (workspace_budget_) return 0;
    std::size_t capacity = 0;
    workspace_backing(device, 0, &capacity);
    return capacity;
}

std::vector<std::shared_ptr<tyloi::TensorStorage>> TqCache::take_workspace(int device, std::size_t bytes) {
    const auto* option = tyloi::cuda::env_lookup("TYLOINFER_PREFILL_BORROW");
    if (!bytes || (option && option[0] == '0')) return {};
    std::unique_lock writer(residency_);
    std::lock_guard guard(mutex_);
    if (workspace_budget_) return {};
    const auto backings = workspace_backing(device, bytes);
    if (backings.empty()) return {};
    auto saved = std::make_unique<WorkspaceImages>();
    const auto keys = [&](const DeviceKey& key) {
        std::array<std::optional<DeviceKey>, 3> result;
        const auto members = displaced_->members(device, key.image);
        for (std::size_t i = 0; i < members.size(); ++i)
            if (members[i]) result[i] = DeviceKey{members[i], device};
        return result;
    };
    auto [owners, images] = tyloi::weights::detach_routed_workspace(backings, device_, keys,
        [](const auto& entry) { return entry.weight.image(); }, [this](const auto& key) {
            auto source = workspace_source(key.image);
            if (!source) return tyloi::weights::RoutedWorkspaceSource{};
            const auto* mapped = source->pinned
                ? reinterpret_cast<const std::byte*>(source->pinned->mapped_data()) : nullptr;
            return tyloi::weights::RoutedWorkspaceSource{source,
                reinterpret_cast<const std::byte*>(source->payload().data()), mapped};
        }, [this, device](const auto& key) {
            displaced_->displace(device, key.image,
                [&](auto member) { return device_.find({member, device}) != nullptr; },
                [&](auto member) { erase_device({member, device}); });
        });
    if (owners.empty()) return {};
    saved->images = std::move(images);
    workspace_images_ = std::move(saved);
    // Keep the admission cap closed until the shared loan releases its backing.
    workspace_budget_ = device_.limit().value_or(SIZE_MAX);
    device_.limit(device_.used());
    return owners;
}

void TqCache::return_workspace(std::optional<tyloi::weights::WorkspaceRegions> writes,
        const tyloi::weights::PrefillRouteJournal* hint) {
    std::unique_lock writer(residency_);
    std::lock_guard guard(mutex_);
    if (!workspace_budget_) return;
    const auto budget = *std::exchange(workspace_budget_, {});
    auto saved = std::move(workspace_images_);
    std::vector<std::pair<DeviceKey, DeviceKey>> replacements;
    if (writes && !writes->empty() && hint && routes_ && !saved->images.empty()) {
        const auto device = saved->images.front().key.device;
        try {
            const auto layers = tyloi::weights::routed_workspace_layer_heat(*hint, routes_->history, routes_->banks,
                routes_->admission.has_decode_history(), [device](const auto& bank) { return bank.device == device; });
            if (!layers.empty()) {
                replacements = tyloi::weights::refine_routed_workspace(device_, saved->images, *writes,
                    layers, [](const auto& key) { return key.image; },
                    [device](auto image) { return DeviceKey{image, device}; },
                    [this](const auto& key, const auto& old)
                        -> std::optional<std::pair<DeviceEntry, tyloi::weights::RoutedWorkspaceSource>> {
                        auto source = workspace_source(key.image);
                        if (!source || source->size != old.view.nbytes()) return std::nullopt;
                        const auto& bank = sources_.at((key.image >> 32) - 1);
                        const auto width = bank.table->width();
                        if (source->layout.rows != old.image.weight.size(0) ||
                                width != old.image.weight.size(1)) return std::nullopt;
                        auto weight = tq_view(old.view, source->layout, width);
                        const auto* mapped = source->pinned
                            ? reinterpret_cast<const std::byte*>(source->pinned->mapped_data()) : nullptr;
                        return std::pair{
                            DeviceEntry{std::move(weight), old.image.uploaded, source->source_bytes, old.image.slot_bytes},
                            tyloi::weights::RoutedWorkspaceSource{source,
                                reinterpret_cast<const std::byte*>(source->payload().data()), mapped}};
                    });
            }
        } catch (const std::bad_alloc&) {
            // Route planning is optional. The original image owners remain available for return.
        }
    }
    tyloi::weights::return_routed_workspace(device_, budget, std::move(saved->images), writes,
        [this](const auto& key) { record_resident_change(key); },
        [this](auto bytes) { transfer_bytes_ += bytes; });
    for (const auto& [outgoing, incoming] : replacements)
        if (device_.find(incoming)) displaced_->consume(outgoing.device, std::span{&outgoing.image, 1});
}

void TqCache::resize(std::size_t bytes, bool remember_displaced) {
    std::unique_lock writer(residency_);
    std::lock_guard<std::mutex> guard(mutex_);
    device_budget_ = bytes;
    if (workspace_budget_) {
        workspace_budget_ = bytes;
        bytes = std::min(bytes, device_.used());
    }
    if (device_.used() > bytes) trim_device(device_.used() - bytes, false, remember_displaced);
    device_.limit(bytes);
}

std::uint64_t TqCache::streamed_bytes() const {
    std::lock_guard<std::mutex> guard(mutex_);
    return transfer_bytes_;
}

bool TqCache::adapt_routes(bool prefill) {
    if (!routes_ || !learning_ || !device_.limit()) return false;
    auto& r = *routes_;
    if (!prefill) { r.admission.sample(); return false; }
    return r.admission.update(r.history, r.experts, *device_.limit(), r.banks);
}

bool TqCache::is_retained(const DeviceKey& key) const {
    if (!routes_) return false;
    const auto found = routes_->retained.find(key.device);
    return found != routes_->retained.end() && found->second.contains(key.image, routes_->experts);
}

std::optional<std::size_t> TqCache::register_route_group(
        const std::array<std::uint64_t, 3>& banks, int device) {
    const auto& first = sources_.at(banks[0] - 1);
    const auto experts = first.table->rows() / first.rows;
    if (experts > INT_MAX) return std::nullopt;
    if (std::ranges::any_of(banks, [&](auto id) {
            return !sources_.at(id - 1).resident.empty();
        })) return std::nullopt;
    if (!routes_) routes_ = std::make_unique<Routes>();
    auto& r = *routes_;
    auto found = std::find_if(r.banks.begin(), r.banks.end(), [&](const auto& group) {
        return group.device == device && group.sources == banks;
    });
    const auto bundle = static_cast<std::size_t>(found - r.banks.begin());
    if (found == r.banks.end()) {
        // Every protected entry belongs to one complete three-bank group.
        for (const auto& group : r.banks)
            if (group.device == device)
                for (const auto source : banks)
                    if (std::find(group.sources.begin(), group.sources.end(), source) != group.sources.end())
                        return std::nullopt;
        std::vector<const Source*> projections;
        projections.reserve(banks.size());
        for (auto it = banks.begin(); it != banks.end(); ++it) {
            const auto& source = sources_.at(*it - 1);
            if (source.table->rows() / source.rows != experts)
                throw std::invalid_argument("TQ expert group geometry differs");
            if (std::find(banks.begin(), it, *it) == it) projections.push_back(&source);
        }
        std::vector<tyloi::weights::ExpertRetention> items;
        items.reserve(experts);
        for (std::uint64_t expert = 0; expert < experts; ++expert) {
            std::size_t bytes = 0;
            for (const auto* source : projections) {
                const auto size = device_bytes(source->table->expert_image_bytes(expert, source->rows));
                if (size > SIZE_MAX - bytes) throw std::overflow_error("TQ expert group size overflows");
                bytes += size;
            }
            items.push_back({(banks[0] << 32) | expert, device, bytes, 0, false});
        }
        r.banks.reserve(r.banks.size() + 1);
        r.experts.reserve(r.experts.size() + items.size());
        auto& retained = r.retained[device];
        retained.reserve(banks);
        r.history.add_bundle({static_cast<int>(experts), true});
        r.banks.push_back({banks, device, r.experts.size(), items.size()});
        r.experts.insert(r.experts.end(), items.begin(), items.end());
        retained.bind(banks, r.banks.back().first, items.size());
        r.admission.invalidate();
    }
    displaced_->register_banks(device, banks);
    return bundle;
}

void TqCache::observe_routes(const std::array<std::uint64_t, 3>& banks,
        std::span<const std::int64_t> ids, int rows, int row_offset, int row_total,
        int device, bool independent, bool prefill) {
    std::lock_guard lock(mutex_);
    if (!device_.limit() || (!learning_ && (!routes_ || !routes_->history.pending()))) return;
    if ((prefill_ && prefill_->empty()) || (prefill && !prefill_)) return;
    if (rows < 1 || ids.empty() || ids.size() % std::size_t(rows) ||
        row_offset < 0 || row_total <= 0 || row_offset > row_total || rows > row_total - row_offset)
        throw std::invalid_argument("invalid TQ route geometry");
    const auto& first = sources_.at(banks[0] - 1);
    if (std::any_of(banks.begin(), banks.end(), [&](auto id) {
            return !sources_.at(id-1).resident.empty();
        })) return;
    const auto experts = first.table->rows() / first.rows;
    if (experts > INT_MAX) return;
    std::vector<std::int32_t> published;
    published.reserve(ids.size());
    for (const auto id : ids) {
        if (id < 0 || std::uint64_t(id) >= experts) throw std::out_of_range("TQ route expert ID");
        published.push_back(static_cast<std::int32_t>(id));
    }
    const auto registered = register_route_group(banks, device);
    if (!registered) return;
    const auto bundle = *registered;
    auto& r = *routes_;
    if (prefill_) {
        prefill_->observe(bundle, experts, published, rows, row_offset, row_total);
        return;
    }
    const bool journal = r.history.pending();
    r.history.observe(bundle, published, rows, independent && !journal,
                      row_offset, row_total, learning_);
    if (!journal) {
        // Count one decode window when the first group has all its rows.
        if (bundle == 0 && rows == row_total - row_offset) adapt_routes(false);
    }
}

void TqCache::attach_prefill(tyloi::weights::PrefillRouteJournal& journal) {
    std::lock_guard lock(mutex_);
    if (prefill_ || (routes_ && routes_->history.pending()))
        throw std::logic_error("invalid TQ prompt route journal");
    prefill_ = &journal;
}

void TqCache::detach_prefill(const tyloi::weights::PrefillRouteJournal& journal) noexcept {
    std::lock_guard lock(mutex_);
    if (prefill_ == &journal) prefill_ = nullptr;
}

void TqCache::finish_prefill(tyloi::weights::PrefillRouteJournal& journal,
        std::span<const std::uint8_t> accepted) {
    std::lock_guard lock(mutex_);
    if (learning_ && routes_ &&
            journal.commit(routes_->history, accepted, !routes_->admission.has_decode_history())) {
        observed_prefill_ = true;
        routes_->admission.prompt();
        displaced_->finish_prefill(journal);
    }
}

void TqCache::begin_routes(int rows) {
    std::lock_guard lock(mutex_);
    if (!routes_) routes_ = std::make_unique<Routes>();
    if (prefill_) throw std::logic_error("TQ prompt routes are pending");
    routes_->history.begin(rows);
}

void TqCache::commit_routes(std::span<const std::uint8_t> keep, bool single_sequence) {
    std::lock_guard lock(mutex_);
    if (!routes_) throw std::logic_error("TQ routes have no active window");
    auto& r = *routes_;
    if (learning_) r.history.publish_recency(keep, single_sequence, [&](auto bundle, auto expert) {
        const auto& bank = r.banks[bundle];
        for (const auto source : bank.sources)
            if (source) device_.get({(source << 32) | std::uint32_t(expert), bank.device});
    });
    if (r.history.commit(keep, single_sequence, learning_).heat_routes) adapt_routes(false);
}

void TqCache::discard_routes() noexcept {
    std::lock_guard lock(mutex_);
    if (routes_) routes_->history.discard();
}

bool TqCache::set_learning(bool enabled) {
    std::lock_guard lock(mutex_);
    return std::exchange(learning_, enabled);
}

void TqCache::restore_decode(tyloi::Device target, std::size_t workspace_reserve, bool restore_displaced) {
    const auto device = target.index;
    const MfqCudaGuard device_guard(device);
    {
        std::unique_lock writer(residency_);
        std::lock_guard<std::mutex> guard(mutex_);
        if (workspace_budget_) return;
        const auto context = tyloi::cuda::default_context(device);
        context->reclaim_idle_memory();
        const auto headroom = context->available_routed_weight_memory(workspace_reserve);
        // Temporary workspace eviction must not permanently lower the configured budget.
        const auto limit = std::min(device_budget_.value_or(SIZE_MAX), device_.used() + headroom);
        if (device_.used() > limit) trim_device(device_.used() - limit);
        device_.limit(limit);
    }
    admit_live_routes(device, workspace_reserve, true, restore_displaced);
}

std::shared_ptr<TqCache::HostImage> TqCache::lookup_host_image(std::uint64_t key) {
    if (const auto* image = host_.get(key)) return *image;
    if (routes_) if (auto pending = routes_->admission.backup(key)) {
        auto image = std::const_pointer_cast<HostImage>(std::static_pointer_cast<const HostImage>(pending));
        image->layout = tyloi::TqLayout(image->payload().data(), image->source_bytes);
        return image;
    }
    return {};
}

void TqCache::admit_live_routes(int device, std::size_t workspace_reserve,
        bool boundary, bool restore_displaced) {
    using tyloi::weights::RoutedAdmission;
    const MfqCudaGuard device_guard(device);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(mfq_current_cuda_stream(), &capture));
    if (capture != cudaStreamCaptureStatusNone) return;
    std::unique_lock writer(residency_, std::try_to_lock);
    if (!writer) return;
    std::lock_guard guard(mutex_);
    if (workspace_budget_ || prefill_ || !routes_ || !learning_ || routes_->history.pending()) return;
    if (!adapt_routes(true) && !boundary) return;
    auto& route = *routes_;
    if (boundary) {
        if (const auto found = stages_.find(device); found != stages_.end()) {
            for (auto& stage : found->second.stages)
                if (stage && (!stage->pending || stage->uploaded.ready()) &&
                        route.admission.reuse_upload_packet(stage->host)) {
                    stage->pending = false;
                    stage->cursor = 0;
                }
        }
    }
    const tyloi::Device target(tyloi::kCUDA, device);
    const auto* displaced = boundary && restore_displaced ? displaced_->pending(device, [&](auto key) {
        const auto* image = device_.find({key, device});
        return image && !image->uploaded->pending(true);
    }) : nullptr;
    const auto* prompt = displaced ? displaced_->prompt_images(device) : nullptr;
    route.admission.collect([&](const RoutedAdmission::Backup& backup) {
        if (host_.find(backup.key)) return true;
        if (backup.target.nbytes() > host_.available()) return false;
        auto image = std::const_pointer_cast<HostImage>(std::static_pointer_cast<const HostImage>(backup.owner));
        image->layout = tyloi::TqLayout(image->payload().data(), image->source_bytes);
        host_.put(backup.key, std::move(image), backup.target.nbytes(), true);
        return true;
    });
    auto candidate_scope = route.admission.candidates();
    auto& candidates = candidate_scope.values;
    const auto retention_index = route.retained.find(device);
    if (!boundary && retention_index == route.retained.end()) return;
    const auto resident = boundary ? std::span<const RoutedAdmission::ResidentRoles>{} :
        route.admission.resident_roles(retention_index->second, device_.revision(), route.experts.size(), device_.entries(),
            [device](const DeviceKey& key) -> std::optional<std::uint64_t> {
                if (key.device == device) return key.image;
                return std::nullopt;
            }, [](const auto& item) -> const auto& { return item.value; });
    const auto inspect = [&](std::uint64_t key, const DeviceEntry* resident) {
        const auto& bank = sources_.at((key >> 32) - 1);
        RoutedAdmission::Image image;
        image.key = key;
        image.bytes = bank.image_bytes.at(std::uint32_t(key));
        image.capacity = device_bytes(image.bytes);
        if (resident) {
            image.bytes = resident->weight.image().nbytes();
            image.capacity = resident->slot_bytes;
            image.resident = true;
            image.ready = image.capacity && !resident->uploaded->pending(true);
        }
        return image;
    };
    const auto inspect_source = [&](RoutedAdmission::Image& image, bool restore) {
        const auto key = image.key;
        const auto* cached = host_.find(key);
        const auto host = cached ? *cached :
            std::static_pointer_cast<const HostImage>(route.admission.completed_backup(key));
        if (host) {
            if (!image.resident) image.bytes = host->size;
            image.source = true;
            image.mapped = bool(host->pinned);
        }
        if (restore && !image.resident && !image.source) {
            image.source = true;
            if (!route.admission.has_backup(key))
                image.recovery_bytes = tyloi::engine::prefill_budget_add(image.bytes, image.bytes);
        }
    };
    candidates.reserve(route.experts.size());
    for (std::size_t bundle = 0; bundle < route.banks.size(); ++bundle) {
        const auto& group = route.banks[bundle];
        if (group.device != device) continue;
        const auto roles = RoutedAdmission::role_count(group.sources);
        const auto margin = prompt && displaced_->prompt_bundle(bundle) ? route.history.refill_margin(bundle) : 0.f;
        const auto challenger = boundary ? 0.f : RoutedAdmission::hottest_missing(
            std::span(route.experts).subspan(group.first, group.count),
            resident.subspan(group.first, group.count), device);
        for (std::size_t expert = 0; expert < group.count; ++expert) {
            const auto& retention = route.experts[group.first + expert];
            const auto* occupied = boundary ? nullptr : &resident[group.first + expert];
            if (occupied && !RoutedAdmission::live_candidate(retention, occupied->count, roles, challenger))
                continue;
            const auto heat = boundary ? route.history.refill_heat(bundle, static_cast<int>(expert)) : retention.heat;
            RoutedAdmission::Candidate candidate{bundle, expert, heat, retention.retained, {}};
            candidate.displaced = tyloi::weights::RoutedDisplacements::contains(displaced, group.sources, expert);
            candidate.refill_margin = margin;
            if (boundary && !candidate.select_for_refill(restore_displaced)) continue;
            for (const auto source : group.sources) {
                const auto key = (source << 32) | expert;
                if (std::ranges::any_of(candidate.images, [&](const auto& image) { return image.key == key; })) continue;
                const auto* image = occupied ? static_cast<const DeviceEntry*>(occupied->slots[candidate.images.size()])
                                             : device_.find({key, device});
                candidate.images.push_back(inspect(key, image));
            }
            if (boundary && !candidate.missing()) continue;
            candidate.refill_slot = margin > 0 && candidate.displaced &&
                std::ranges::all_of(candidate.images, [&](const auto& image) { return prompt->contains(image.key); });
            if (candidate.needs_sources())
                for (auto& image : candidate.images)
                    if (!image.resident) inspect_source(image, candidate.displaced);
            candidates.push_back(std::move(candidate));
        }
        if (boundary) route.history.clear_refill_heat(bundle);
    }
    if (boundary) displaced_->retire_prompt(device);
    const auto context = tyloi::cuda::default_context(device);
    AdmissionChanges publication(*this, device);
    try {
        const auto retain = [&](const RoutedAdmission::Image& source) {
            auto image = lookup_host_image(source.key);
            if (!image) {
                if (!source.recovery_bytes || routed_host_headroom(process_host_limit_) < source.recovery_bytes)
                    throw MfqResourceExhausted("insufficient RAM to recover a displaced expert");
                const auto& bank = sources_.at((source.key >> 32) - 1);
                const auto begin = std::uint64_t(std::uint32_t(source.key)) * bank.rows;
                const auto wire = bank.table->slice_rows(begin, begin + bank.rows);
                image = load_host_image(device, wire, true, false, 0);
                if (image->size != source.bytes) throw std::logic_error("displaced TQ expert size changed");
                ++source_reads_;
                source_bytes_ += wire.size();
            }
            const auto* mapped = image->pinned ? reinterpret_cast<const std::byte*>(image->pinned->mapped_data()) : nullptr;
            return RoutedAdmission::Source{reinterpret_cast<const std::byte*>(image->payload().data()), mapped, image};
        };
        const auto victim_slot = [&](const RoutedAdmission::Image& image) { return publication.slot(image); };
        const auto allocate_backup = [&](const RoutedAdmission::Image& image) {
                const auto& entry = device_.at({image.key, device});
                auto owner = tyloi::weights::routed_host_backup(*host_.limit(), [&] { return physical_host_bytes(); },
                    [&] { return allocate_host_image(device, image.bytes, entry.source_bytes, true, false, 0); });
                if (!owner) return RoutedAdmission::Backup{};
                auto target = tyloi::cuda::from_blob(owner->payload().data(),
                    {static_cast<std::int64_t>(image.bytes)}, tyloi::TensorOptions{}.dtype(tyloi::kUInt8));
                return RoutedAdmission::Backup{image.key, std::move(target), owner, {}, bool(owner->pinned)};
            };
        const auto publish = [&](const auto& changes) { publication.publish(changes); };
        const auto rollback = [&](const auto&) { publication.rollback(); };
        const auto space = [&] {
            const auto pending = route.admission.backup_bytes();
            const auto logical_host = host_.available() - std::min(host_.available(), pending);
            const auto occupied = physical_host_bytes();
            const auto physical_cap = *host_.limit() - std::min(*host_.limit(), occupied);
            const auto reusable = pinned_host_ ? pinned_host_->free_bytes() : 0;
            const auto logical = device_.available();
            const auto new_image_room = RoutedAdmission::device_headroom(candidates, logical, [&] {
                return context->available_routed_weight_memory(workspace_reserve);
            });
            return std::array{logical, new_image_room,
                std::min(logical_host, physical_cap + reusable), routed_host_headroom(process_host_limit_), reusable};
        };
        const auto available = space();
        const auto reserve_backup = [&](std::size_t shortage, const auto& protected_keys) {
            tyloi::weights::reserve_routed_backup_room(host_, host_.available() + std::min(shortage, host_.used()),
                protected_keys, [&](auto key) { return device_.find({key, device}) != nullptr; });
            const auto updated = space();
            return std::array{updated[2], updated[3], updated[4]};
        };
        const auto bytes = boundary ? route.admission.restore(candidates, target,
                space, retain, victim_slot, allocate_backup, publish, rollback,
                [&](auto keys) { displaced_->consume(device, keys); })
            : route.admission.admit(candidates, target,
                available[0], available[1], available[2], available[3], retain, victim_slot, allocate_backup, publish, rollback,
                tyloi::engine::expert_replacements_per_window, true, available[4], *host_.limit(), reserve_backup,
                [&](auto& victim) { inspect_source(victim, false); });
        if (bytes) {
            transfer_bytes_ += bytes;
            route_admit_groups_ += publication.admitted_groups;
            route_admit_images_ += publication.admitted_images;
            route_admit_bytes_ += bytes;
        }
    } catch (const MfqResourceExhausted&) { ++route_admit_failures_; }
}

void TqCache::admit_routes(tyloi::Device device, std::size_t workspace_reserve) {
    if (device.is_cuda()) admit_live_routes(device.index, workspace_reserve);
}

bool TqCache::admission_due() {
    std::lock_guard guard(mutex_);
    return routes_ && learning_ && !prefill_ && !workspace_budget_ && device_.limit() &&
        routes_->admission.due(routes_->history, *device_.limit());
}

void TqCache::reclaim(int device, std::size_t available_bytes, bool remember_displaced) {
    const MfqCudaGuard device_guard(device);
    std::unique_lock writer(residency_);
    std::lock_guard<std::mutex> guard(mutex_);
    const auto context = tyloi::cuda::default_context(device);
    context->reclaim_idle_memory();
    while (!device_.empty()) {
        const auto available = context->available_memory();
        if (available >= available_bytes) break;
        if (!tyloi::weights::reclaim_routed_backing(device_, tyloi::Device(tyloi::kCUDA, device), available_bytes - available, 2,
                [](const DeviceEntry& image) -> const auto& { return image.weight.storage(); },
                [this](const auto& key) { return is_retained(key); },
                [&](const auto& key) {
                    if (!remember_displaced) return true;
                    return std::ranges::all_of(displaced_->members(key.device, key.image), [&](auto member) {
                        return !member || !device_.find({member, key.device}) || bool(workspace_source(member));
                    });
                },
                [this, remember_displaced](const auto& key) { evict_device(key, remember_displaced, prefill_); }))
            break;
        device_.limit(device_.used());
        context->reclaim_idle_memory();
    }
}

std::size_t TqCache::reclaim(std::size_t bytes) {
    std::lock_guard<std::mutex> guard(mutex_);
    const auto packets = routes_ ? routes_->admission.reclaim_idle_packets(bytes) : 0;
    if (packets >= bytes) return packets;
    return packets + reclaim_host_locked(bytes - packets);
}

std::size_t TqCache::reclaim_duplicates(std::size_t bytes) {
    std::lock_guard guard(mutex_);
    return reclaim_host_locked(bytes, true);
}

std::size_t TqCache::share_host(std::size_t free_bytes) {
    std::lock_guard<std::mutex> guard(mutex_);
    const auto image = [](const auto& key) { return key.image; };
    if (!free_bytes) {
        tyloi::weights::limit_routed_host(host_, ordinary_host_limit_, device_, image);
        return 0;
    }
    const auto before = physical_host_bytes();
    reserve_host_locked(free_bytes);
    const auto limit = tyloi::shared_host_cache_limit(ordinary_host_limit_, physical_host_bytes(),
        routed_host_headroom(process_host_limit_), free_bytes);
    tyloi::weights::limit_routed_host(host_, limit, device_, image);
    if (pinned_host_ && physical_host_bytes() > *host_.limit())
        pinned_host_->trim(physical_host_bytes() - *host_.limit());
    return before - std::min(before, physical_host_bytes());
}

void TqCache::prime_sources(tyloi::Device target, std::size_t workspace_reserve,
        const tyloi::weights::ExpertStartupProfile& profile) {
    using namespace tyloi::weights;
    const tyloi::cuda::RoutedWeightAllocationScope resident;
    const int device = target.index;
    const MfqCudaGuard device_guard(device);
    std::unique_lock writer(residency_);
    std::lock_guard guard(mutex_);
    const auto context = tyloi::cuda::default_context(device);
    const auto stream = mfq_current_cuda_stream();
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
    context->reclaim_idle_memory();

    std::vector<RoutedStartupSource> sources;
    for (std::size_t i = 0; i < sources_.size(); ++i) {
        const auto& bank = sources_[i];
        if (!bank.resident.empty()) continue;
        sources.push_back({i + 1, bank.name, {}});
        auto& images = sources.back().images;
        const auto count = bank.table->rows() / bank.rows;
        images.reserve(count);
        for (std::size_t expert = 0; expert < count; ++expert) {
            const auto bytes = bank.table->expert_image_bytes(expert, bank.rows);
            images.push_back({bytes, device_bytes(bytes), false, false});
        }
    }
    const auto refresh = [&] {
        std::size_t uncovered = 0;
        for (auto& source : sources) {
            for (std::size_t expert = 0; expert < source.images.size(); ++expert) {
                const auto key = (source.id << 32) | expert;
                auto& image = source.images[expert];
                image.in_host = host_.find(key) != nullptr;
                image.in_device = device_.find({key, device}) != nullptr;
                if (!image.in_host && !image.in_device)
                    uncovered += std::min(SIZE_MAX - uncovered, image.host_bytes);
            }
        }
        return uncovered;
    };
    refresh();
    RoutedStartup plan(sources, profile);
    const auto materialize = [&](RoutedStartupTier tier, std::uint64_t source,
            std::span<const std::int64_t> experts, std::span<const tyloi::DenseTensor> slots) {
        try {
            const auto& bank = sources_[source - 1];
            const bool gpu = tier == RoutedStartupTier::device;
            for (std::size_t index = 0; index < experts.size(); ++index) {
                const auto expert = experts[index];
                const auto bytes = bank.table->expert_image_bytes(expert, bank.rows);
                const auto capacity = device_bytes(bytes);
                if (gpu) {
                    if (capacity > device_.available()) break;
                } else if (bytes > host_.available() || !admit_host_locked(host_headroom)) {
                    break;
                }
                const auto key = (source << 32) | static_cast<std::uint32_t>(expert);
                auto image = lookup_host_image(key);
                if (!image) {
                    const auto wire = bank.table->slice_rows(expert * bank.rows, (expert + 1) * bank.rows);
                    source_bytes_ += wire.size();
                    ++source_reads_;
                    image = load_host_image(device, wire, !gpu, !gpu, host_headroom);
                }
                if (!gpu) {
                    if (image->size > host_.available() || !admit_host_locked(host_headroom))
                        return;
                    host_.put(key, image, image->size, true);
                    continue;
                }
                if (image->size != bytes) throw std::logic_error("TQ startup image size changed");
                const auto& slot = slots[index];
                auto weight = tq_view(slot.narrow(0, 0, image->size), image->layout, bank.table->width());
                auto ready = tyloi::cuda::make_graph_resource<Upload>(stream);
                upload(slot, image->payload());
                ready->record();
                const DeviceKey device_key{key, device};
                device_.put(device_key,
                    DeviceEntry{std::move(weight), std::move(ready), image->source_bytes, capacity}, capacity, true);
                record_resident_change(device_key);
                if (!host_.find(key) && image->size <= host_.available() && admit_host_locked(host_headroom))
                    host_.put(key, image, image->size, true);
            }
        } catch (const MfqResourceExhausted&) {
            // Keep completed images when another allocator takes the spare bytes.
        }
    };
    const auto host_room = [&] {
        const auto uncovered = refresh();
        if (uncovered) {
            reserve_distinct_routed_sources(host_, uncovered, device_, [](const auto& key) { return key.image; });
            refresh();
        }
        return routed_startup_host_space(host_.available(), process_host_limit_);
    };
    const auto pinned_room = [&] {
        if (!pinned_host_) return std::size_t{0};
        const auto occupied = host_accounting_->physical.load(std::memory_order_relaxed);
        const auto budget = *host_.limit() - std::min(*host_.limit(), occupied);
        return pinned_host_->startup_room(device, budget, process_host_limit_, host_headroom);
    };
    plan.warm(target, device_.available(),
        [&] { return context->available_routed_weight_memory(workspace_reserve); },
        host_room, pinned_room, materialize, workspace_reserve,
        [&](auto bytes) { reclaim_host_locked(bytes, true); });
    plan.register_routes([&](std::span<const std::uint64_t> sources, std::span<const float> heat) {
        const std::array group{sources[0], sources.size() == 3 ? sources[1] : sources[0], sources.back()};
        if (const auto bundle = register_route_group(group, device)) {
            if (!heat.empty()) routes_->history.seed(*bundle, heat);
            routes_->admission.invalidate();
        }
    });
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
}

std::vector<std::pair<std::string,double>> TqCache::metrics() const {
    std::lock_guard<std::mutex> guard(mutex_);
    std::size_t covered=0,staging=0;
    std::unordered_set<std::uint64_t> covered_images;
    covered_images.reserve(device_.entries().size()+host_.entries().size());
    for(const auto& [key,entry]:device_.entries())
        if(covered_images.insert(key.image).second)covered+=entry.value.source_bytes;
    for(const auto& [key,entry]:host_.entries())
        if(covered_images.insert(key).second)covered+=entry.value->source_bytes;
    for(const auto& [_,arenas]:stages_)for(const auto& stage:arenas.stages)
        if(stage)staging+=stage->capacity();
    const auto cold=payload_bytes_>covered?payload_bytes_-covered:0;
    const auto misses=calls_-gpu_hits_;
    const auto physical = physical_host_bytes();
    return {{"resident_expert_cache_bytes",double(device_.used())},
        {"tq_predictor_resident_expert_bytes",double(predictor_resident_bytes_)},
        {"expert_cache_budget_bytes",double(device_.limit().value_or(std::max(resident_bound_,device_.used())))},
        {"ram_expert_enabled",host_.used()?1.0:0.0},
        {"ram_expert_payload_bytes",double(host_.used())},
        {"ram_expert_physical_bytes",double(physical)},
        {"ram_expert_pinned_reserved_bytes",double(pinned_host_ ? pinned_host_->reserved_bytes() : 0)},
        {"ram_expert_cache_budget_bytes",double(*host_.limit())},
        {"ram_expert_pcie_read_bytes",double(transfer_bytes_)},
        {"ram_expert_direct_pcie_read_bytes",double(direct_transfer_bytes_)},
        {"ram_expert_direct_dma_batch_ranges",double(direct_batch_ranges_)},
        {"ram_expert_cache_hits",double(host_hits_)},
        {"ram_expert_cache_misses",double(misses-host_hits_)},
        {"ram_expert_cache_evictions",double(host_.evictions())},
        {"ssd_expert_enabled",cold?1.0:0.0},
        {"ssd_expert_payload_bytes",double(cold)},
        {"ssd_expert_bytes_read",double(source_bytes_)},
        {"ssd_expert_read_count",double(source_reads_)},
        {"expert_source_read_batches",double(source_batches_)},
        {"expert_logical_transfer_bytes",double(transfer_bytes_)},
        {"expert_host_fetch_ms",fetch_ms_},{"expert_host_copy_ms",upload_submit_ms_},
        {"expert_vram_demotion_bytes",double(demoted_bytes_)},{"expert_vram_demotion_ms",demotion_ms_},
        {"expert_decode_transfer_bytes",double(staging)},
        {"expert_cache_hits",double(gpu_hits_)},
        {"expert_cache_misses",double(misses)},
        {"expert_cache_evictions",double(device_.evictions())},
        {"tq_route_admit_groups",double(route_admit_groups_)},
        {"tq_route_admit_images",double(route_admit_images_)},
        {"tq_route_admit_bytes",double(route_admit_bytes_)},
        {"tq_route_admit_skips",double(route_admit_skips_)},
        {"tq_route_admit_failures",double(route_admit_failures_)},
        {"host_tensor_bytes",double(tyloi::cuda::tensor_host_bytes.load())}};
}

::tyloi::DenseTensor TqCache::views(std::uint64_t source,
        const std::int64_t* ids,const std::vector<::tyloi::encoding::TqTensor>& weights,int device) {
    const MfqCudaGuard device_guard(device);
    std::lock_guard<std::mutex> guard(mutex_);
    if (!source || source > sources_.size()) throw std::out_of_range("unknown TQ source");
    const auto& bank = sources_[source - 1];
    if (bank.resident_views.defined() && bank.resident_views.get_device()==device)
        return bank.resident_views;
    const auto experts = static_cast<std::int64_t>(bank.table->rows() / bank.rows);
    for (std::size_t i = 0; i < weights.size(); ++i)
        if (!ids || ids[i] < 0 || ids[i] >= experts)
            throw std::out_of_range("TQ view expert ID is out of bounds");
    const auto stream=mfq_current_cuda_stream();
    auto& tables=view_tables_[source];
    auto found=std::find_if(tables.begin(),tables.end(),[&](const ViewTable& table) {
        return table.device==device && table.stream==stream;
    });
    if(found==tables.end()) {
        const tyloi::cuda::ResidentAllocationScope resident;
        auto views=::tyloi::cuda::empty({experts*static_cast<std::int64_t>(sizeof(TrellisProjectionView))},
            ::tyloi::TensorOptions().device(::tyloi::Device(::tyloi::kCUDA,device)).dtype(::tyloi::kUInt8));
        tables.push_back({device,stream,std::move(views),std::vector<std::uintptr_t>(experts),
            std::vector<std::uint8_t>(experts*sizeof(TrellisProjectionView))});
        found=std::prev(tables.end());
    }
    // Each stream has independent metadata, so a concurrent upload cannot
    // overwrite a view another request is reading. Tables own no expert
    // images; the caller's selected weights retain their normal lifetime.
    bool changed=false;
    for(std::size_t i=0;i<weights.size();++i) {
        const auto image=reinterpret_cast<std::uintptr_t>(weights[i].image().data_ptr());
        if(found->images[ids[i]]==image)continue;
        const auto view=tyloi::cuda::tq::view(weights[i]);
        std::memcpy(found->bytes.data()+ids[i]*sizeof(TrellisProjectionView),&view,sizeof(view));
        found->images[ids[i]]=image;changed=true;
    }
    // One small DMA for changed metadata, no per-expert transfers and no
    // host synchronization. Resident hits submit no metadata work at all.
    if(changed)try {upload(found->views,found->bytes);}
    catch(...) {std::fill(found->images.begin(),found->images.end(),0);throw;}
    return found->views;
}

struct TqCache::ImageSources {
    tyloi::weights::RoutedSourceSnapshot<HostImage> snapshot;
    std::vector<tyloi::encoding::TqTensor> retained;
    std::shared_ptr<const tyloi::TqTable> table;
    std::int64_t rows = 0;
    std::vector<std::size_t> missing_sizes;
    std::unordered_map<std::uint32_t, std::size_t> positions;
    std::vector<std::vector<std::uint8_t>> wires;
    double read_ms = 0;
};

TqCache::ImageSources TqCache::snapshot_sources(std::uint64_t source,
        std::span<const std::int64_t> experts, int device, bool direct,
        std::vector<tyloi::encoding::TqTensor> retained) {
    ImageSources result;
    result.retained = std::move(retained);
    const auto& bank = sources_.at(source - 1);
    result.table = bank.table;
    result.rows = bank.rows;
    const auto key = [&](std::size_t i) { return (source << 32) | std::uint32_t(experts[i]); };
    result.snapshot = tyloi::weights::snapshot_routed_sources<HostImage>(experts.size(), [&](std::size_t i) {
        if (experts[i] < 0 || std::uint64_t(experts[i]) >= bank.table->rows() / bank.rows)
            throw std::out_of_range("TQ routed expert ID is out of bounds");
        return (!result.retained.empty() && result.retained[i].defined()) ||
            !bank.resident.empty() || device_.find({key(i), device}) != nullptr ||
            (routes_ && routes_->admission.has_backup(key(i)));
    }, [&](std::size_t i) -> std::shared_ptr<HostImage> {
        auto* found = host_.find(key(i));
        if (!found) return {};
        if (direct && pinned_host_ && !(*found)->pinned) {
            const auto& image = **found;
            if (auto block = pinned_host_->repin(image.pageable.data(), image.size)) {
                auto pinned = std::make_shared<HostImage>(
                    image.size, image.source_bytes, std::move(block), host_accounting_);
                pinned->layout = image.layout;
                *found = std::move(pinned);
            }
        }
        return *found;
    });
    result.missing_sizes.reserve(result.snapshot.missing.size());
    for (const auto i : result.snapshot.missing) result.missing_sizes.push_back(bank.image_bytes.at(experts[i]));
    return result;
}

void TqCache::read_sources(ImageSources& sources, std::span<const std::int64_t> experts) {
    if (sources.snapshot.missing.empty()) return;
    const auto started = std::chrono::steady_clock::now();
    std::vector<std::int64_t> missing;
    missing.reserve(sources.snapshot.missing.size());
    auto headroom = routed_host_headroom(process_host_limit_);
    std::size_t largest = 0;
    for (std::size_t i = 0; i < sources.snapshot.missing.size(); ++i) {
        const auto expert = experts[sources.snapshot.missing[i]];
        if (!sources.positions.try_emplace(std::uint32_t(expert), missing.size()).second) continue;
        const auto bytes = sources.missing_sizes[i];
        if (bytes > headroom) return;
        headroom -= bytes;
        largest = std::max(largest, bytes);
        missing.push_back(expert);
    }
    if (largest > headroom) return;
    if (missing.size() == 1) {
        const auto begin = std::uint64_t(missing.front()) * sources.rows;
        sources.wires.push_back(sources.table->slice_rows(begin, begin + sources.rows));
    } else {
        sources.wires = sources.table->slice_experts(missing, sources.rows);
    }
    sources.read_ms = std::chrono::duration<double, std::milli>(
        std::chrono::steady_clock::now() - started).count();
}

void TqCache::prepare_graph_layer(const std::array<std::uint64_t, 3>& sources,
        std::span<const std::int64_t> experts, int device, UploadArena* arena, bool replay,
        std::array<std::vector<tyloi::encoding::TqTensor>, 3>& weights,
        const std::function<void(tyloi::weights::RoutedPhase)>& publish) {
    const MfqCudaGuard context(device);
    std::unique_lock writer(residency_, std::defer_lock);
    const bool admit = !arena && !replay;
    if (admit) writer.lock();
    std::array<ImageSources, 3> prepared;
    {
        std::lock_guard lock(mutex_);
        if (arena && arena->slots) {
            std::vector<tyloi::weights::RoutedUploadSlots::Request> requests;
            requests.reserve(experts.size() * sources.size());
            for (std::size_t role = 0; role < sources.size(); ++role) {
                const auto& bank = sources_.at(sources[role] - 1);
                for (const auto expert : experts) {
                    const auto key = (std::uint64_t(role) << 32) | std::uint32_t(expert);
                    requests.push_back({key, device_bytes(bank.image_bytes.at(expert))});
                }
            }
            arena->slots->plan(std::move(requests), 0, arena->image.nbytes(), device_alignment);
        }
        std::unordered_map<std::int64_t, std::size_t> previous;
        if (arena && arena->slots)
            for (std::size_t i = 0; i < arena->previous_experts.size(); ++i)
                previous.emplace(arena->previous_experts[i], i);
        for (std::size_t role = 0; role < sources.size(); ++role) {
            std::vector<tyloi::encoding::TqTensor> retained;
            if (arena && arena->slots && !previous.empty()) {
                retained.resize(experts.size());
                for (std::size_t i = 0; i < experts.size(); ++i) {
                    const auto key = (std::uint64_t(role) << 32) | std::uint32_t(experts[i]);
                    auto* slot = arena->slots->find(key);
                    if (!slot || !slot->available) continue;
                    const auto found = previous.find(experts[i]);
                    if (found != previous.end() && found->second < weights[role].size()) {
                        const auto& weight = weights[role][found->second];
                        if (weight.storage() == arena->image.storage() &&
                                weight.byte_offset() == arena->image.byte_offset() + slot->offset) {
                            retained[i] = weight;
                            continue;
                        }
                    }
                    slot->available = false;
                }
            }
            prepared[role] = snapshot_sources(sources[role], experts, device, arena != nullptr, std::move(retained));
        }
    }
    tyloi::weights::prepare_routed_projections(sources.size(), [&](std::size_t role) {
        auto& source = prepared[role];
        if (std::find(sources.begin(), sources.begin() + role, sources[role]) == sources.begin() + role)
            read_sources(source, experts);
        std::lock_guard lock(mutex_);
        if (arena) arena->role = role;
        weights[role] = get_locked(sources[role], experts.data(), experts.size(), device, true, arena, admit, &source);
    }, publish);
}

std::vector<::tyloi::encoding::TqTensor> TqCache::get(std::uint64_t source,const std::int64_t* ids,
        std::size_t count,int device,UploadArena* arena,bool replay) {
    const tyloi::cuda::RoutedWeightAllocationScope resident;
    const MfqCudaGuard device_guard(device);
    std::unique_lock writer(residency_, std::defer_lock);
    // A segmented layer can be served while another layer in the same
    // window holds the read lease. Its temporary weights cannot be admitted.
    const bool allow_admission = !arena && !replay;
    if (allow_admission) writer.lock();
    std::lock_guard<std::mutex> guard(mutex_);
    return get_locked(source,ids,count,device,true,arena,allow_admission);
}

std::vector<::tyloi::encoding::TqTensor> TqCache::get_locked(std::uint64_t source,const std::int64_t* ids,
        std::size_t count,int device,bool demand,UploadArena* arena,bool allow_admission, ImageSources* prepared) {
    if (!source || source > sources_.size()) throw std::out_of_range("unknown TQ source");
    const auto& bank = sources_[source - 1];
    const auto& table = *bank.table;
    const auto out = bank.rows;
    for (std::size_t i = 0; i < count; ++i)
        if (!ids || ids[i] < 0 || std::uint64_t(ids[i]) >= table.rows() / out)
            throw std::out_of_range("TQ routed expert ID is out of bounds");
    if (bank.resident_views.defined() && bank.resident_views.get_device()==device) {
        std::vector<::tyloi::encoding::TqTensor> result;
        result.reserve(count);
        for(std::size_t i=0;i<count;++i)result.push_back(bank.resident[ids[i]]);
        return result;
    }
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    const auto stream=mfq_get_current_cuda_stream(device);
    TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    const bool query_events = capture == cudaStreamCaptureStatusNone;
    for(auto it=host_transfers_.begin();it!=host_transfers_.end();) {
        if(!it->ready->pending(query_events)) {
            it->ready.reset();
            it=host_transfers_.erase(it);
        }else ++it;
    }
    ImageSources local;
    if (!prepared) {
        local = snapshot_sources(source, {ids, count}, device, arena != nullptr);
        read_sources(local, {ids, count});
        prepared = &local;
    }
    auto& prefetched = prepared->wires;
    fetch_ms_ += prepared->read_ms;
    if (prefetched.size() > 1) ++source_batches_;
    const bool prefill = tyloi::weights::PrefillExpertResidency::active();
    const bool speculative = routes_ && routes_->history.pending();
    const bool preserve_residents = arena || prefill || speculative;
    std::vector<std::shared_ptr<HostImage>> prepared_images(prefetched.size());
    const auto resources=tq_->get(device);
    std::vector<::tyloi::encoding::TqTensor> result;result.reserve(count);
    std::shared_ptr<Upload> uploaded;
    auto transfer=host_transfers_.end();
    std::unordered_set<cudaEvent_t> waited;
    std::vector<DeviceKey> inserted;
    inserted.reserve(count);
    std::exception_ptr failure;
    const auto dma_mode = arena && query_events && count > 1 ? tyloi::weights::routed_dma_mode() : 0;
    std::vector<tyloi::cuda::DmaCopy> direct_copies;
    std::vector<CUdeviceptr> direct_aliases;
    std::size_t direct_ranges = 0;
    if (dma_mode) {
        direct_copies.reserve(count);
        direct_aliases.reserve(count);
    }
    try {
    for(std::size_t index=0;index<count;++index) {
    const auto expert=static_cast<std::uint32_t>(ids[index]);
    const auto key=(source<<32)|expert;
    const DeviceKey device_key{key,device};
    if(demand)++calls_;
    const auto* resident = prefill || speculative ? device_.find(device_key) : device_.get(device_key);
    if(resident) {
        const bool pending = resident->uploaded->pending(query_events);
        if (arena) arena->pending |= pending;
        if(pending && resident->uploaded->producer!=stream.stream()) {
            const auto event=resident->uploaded->dependency();
            if(waited.insert(event).second)TYLOINFER_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(),event,0));
        }
        if(resident->uploaded->producer!=stream.stream()) {
            resources->retain(stream);
            mfq_cuda_record_stream(resident->weight,stream);
        }
        if(demand)++gpu_hits_;
        result.push_back(resident->weight);
        if(demand && (calls_&4095)==0)report();
        continue;
    }
    if (!prepared->retained.empty() && prepared->retained[index].defined()) {
        auto& weight = prepared->retained[index];
        if (auto* profile = tyloi::cuda::routed_replay_profile)
            profile->reused_payload_bytes += weight.image().nbytes();
        result.push_back(std::move(weight));
        if (demand && (calls_&4095)==0) report();
        continue;
    }
    const auto fetch_started=std::chrono::steady_clock::now();
    std::shared_ptr<HostImage> image;
    auto cached = prepared->snapshot.host.empty() ? nullptr : prepared->snapshot.host[index];
    if (cached) host_.get(key);
    else cached = lookup_host_image(key);
    if(cached) {
        image=cached;
        if(demand)++host_hits_;
    } else {
        const auto found = prepared->positions.find(expert);
        const auto batch_index = found == prepared->positions.end() ? prefetched.size() : found->second;
        if (batch_index < prefetched.size() && prepared_images[batch_index]) {
            image = prepared_images[batch_index];
            if(demand)++host_hits_;
        } else {
            // Earlier admissions can evict a hit that was outside the original batch.
            auto wire = batch_index < prefetched.size() ? std::move(prefetched[batch_index]) :
                table.slice_rows(std::uint64_t(expert)*out,std::uint64_t(expert+1)*out);
            const auto image_bytes = tq_image_bytes(tyloi::TqLayout(wire.data(), wire.size()));
            const bool transient = tyloi::weights::use_temporary_prefill_source(arena && prefill,
                image_bytes, process_host_limit_);
            if (!transient) {
                tyloi::weights::reserve_distinct_routed_sources(host_, std::min(image_bytes, *host_.limit()),
                    device_, [](const auto& key) { return key.image; });
                reserve_host_locked(wire.size());
            }
            source_bytes_ += wire.size();
            ++source_reads_;
            image = load_host_image(device, wire, true, !preserve_residents, host_headroom);
            if (auto* profile = tyloi::cuda::routed_replay_profile) profile->source_bytes += wire.size();
            if (!transient) {
                tyloi::weights::reserve_distinct_routed_sources(host_, std::min(image->size, *host_.limit()),
                    device_, [](const auto& key) { return key.image; });
                host_.reserve(image->size);
                reserve_host_headroom_locked(host_headroom);
                if (admit_host_locked(host_headroom)) host_.put(key, image, image->size);
            }
            if (batch_index < prefetched.size()) prepared_images[batch_index] = image;
        }
    }
    fetch_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-fetch_started).count();
    const auto needed=image->size;
    const auto capacity=device_bytes(needed);
    const bool cacheable = allow_admission && !arena && !speculative && (preserve_residents
        ? capacity <= device_.available() : reserve_device(capacity, device));
    // The local image owns the upload source; its RAM slot can hold a GPU victim.
    if(cacheable)host_.erase(key);
    ::tyloi::DenseTensor storage;
    tyloi::weights::RoutedUploadSlots::Slot* placement = nullptr;
    std::size_t offset = 0;
    if (arena) {
        if (arena->slots) {
            placement = arena->slots->find((std::uint64_t(arena->role) << 32) | expert);
            if (!placement || placement->bytes != capacity)
                throw std::logic_error("TQ expert upload size differs from the planned image");
            offset = placement->offset;
        } else {
            offset = arena->used;
            if (offset > arena->image.nbytes() || capacity > arena->image.nbytes() - offset)
                throw std::logic_error("TQ expert images exceed the upload arena");
            arena->used += capacity;
        }
        storage = arena->image.narrow(0, offset, capacity);
    } else {
        const tyloi::cuda::RoutedWeightAllocationScope allocation(cacheable || !preserve_residents);
        storage = ::tyloi::cuda::empty({static_cast<std::int64_t>(capacity)},
            ::tyloi::TensorOptions().device(::tyloi::Device(::tyloi::kCUDA,device)).dtype(::tyloi::kUInt8));
    }
    auto weight=tq_view(storage.narrow(0,0,needed),image->layout,table.width());
    if (auto* profile = tyloi::cuda::routed_replay_profile) profile->record_upload(&bank, expert, needed);
    if (image->pinned && query_events) {
        const auto started=std::chrono::steady_clock::now();
        if (arena && arena->record_copy && image->pinned->mapped_data()) {
            arena->record_copy(image->pinned->mapped_data(), storage.data_ptr(), needed, image);
        } else {
            if (arena) arena->pending = true;
            if (auto* profile = tyloi::cuda::routed_replay_profile) profile->upload_bytes += image->size;
            if (!uploaded) uploaded = tyloi::cuda::make_graph_resource<Upload>(stream.stream());
            if (transfer == host_transfers_.end()) {
                host_transfers_.emplace_back();
                transfer = std::prev(host_transfers_.end());
                transfer->ready = uploaded;
            }
            // The DMA event keeps host images alive if the cache evicts them meanwhile.
            transfer->images.push_back(image);
            if (dma_mode) {
                direct_copies.push_back({storage.data_ptr(), image->payload().data(), image->size});
                direct_aliases.push_back(reinterpret_cast<CUdeviceptr>(image->pinned->mapped_data()));
                ++direct_ranges;
            } else {
                TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(storage.data_ptr(), image->payload().data(), image->size,
                    cudaMemcpyHostToDevice, stream.stream()));
            }
        }
        transfer_bytes_+=image->size;direct_transfer_bytes_+=image->size;
        upload_submit_ms_+=std::chrono::duration<double,std::milli>(std::chrono::steady_clock::now()-started).count();
    } else if (arena && arena->host.defined()) {
        const auto started = std::chrono::steady_clock::now();
        if (offset > arena->host.nbytes() || needed > arena->host.nbytes() - offset)
            throw std::logic_error("TQ expert images exceed the pinned upload packet");
        auto* source = arena->host.data_ptr<std::uint8_t>() + offset;
        std::memcpy(source, image->payload().data(), needed);
        if (arena->record_copy && arena->packet) {
            arena->record_copy(arena->packet->mapped_host() + offset, storage.data_ptr(), needed, {});
        } else if (dma_mode && arena->packet) {
            arena->pending = true;
            if (auto* profile = tyloi::cuda::routed_replay_profile) profile->upload_bytes += needed;
            const auto* alias = arena->packet->mapped_host() + offset;
            direct_copies.push_back({storage.data_ptr(), source, needed});
            direct_aliases.push_back(reinterpret_cast<CUdeviceptr>(alias));
        } else {
            arena->pending = true;
            if (auto* profile = tyloi::cuda::routed_replay_profile) profile->upload_bytes += needed;
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(storage.data_ptr(), source, needed,
                cudaMemcpyHostToDevice, stream.stream()));
        }
        transfer_bytes_ += needed;
        upload_submit_ms_ += std::chrono::duration<double,std::milli>(
            std::chrono::steady_clock::now() - started).count();
    } else {
        if (arena) arena->pending = true;
        upload(storage, image->payload());
        if (auto* profile = tyloi::cuda::routed_replay_profile) profile->upload_bytes += needed;
    }
    if (placement) placement->available = true;
    if(cacheable) {
        if(!uploaded) uploaded = tyloi::cuda::make_graph_resource<Upload>(stream.stream());
        device_.put(device_key,DeviceEntry{weight,uploaded,image->source_bytes,capacity},capacity,preserve_residents);
        record_resident_change(device_key);
        inserted.push_back(device_key);
    }
    result.push_back(std::move(weight));
    if(demand && (calls_&4095)==0)report();
    }
    if (!direct_copies.empty()) {
        const auto started = std::chrono::steady_clock::now();
        std::size_t index = 0;
        if (tyloi::weights::submit_routed_copies(direct_copies, stream.stream(),
                direct_copies.size() > 1 ? dma_mode : 0,
                [&](const void*, std::size_t) { return direct_aliases[index++]; }))
            direct_batch_ranges_ += direct_ranges;
        upload_submit_ms_ += std::chrono::duration<double, std::milli>(
            std::chrono::steady_clock::now() - started).count();
    }
    }catch(...) {
        failure=std::current_exception();
    }
    if(uploaded)try {
        uploaded->record();
    } catch (...) {
        if(!failure)failure=std::current_exception();
        (void)cudaStreamSynchronize(stream.stream());
        if(transfer!=host_transfers_.end())host_transfers_.erase(transfer);
    }
    if(failure) {
        // A partially submitted batch cannot become a later cache hit.
        for(const auto& key:inserted)erase_device(key);
        std::rethrow_exception(failure);
    }
    return result;
}
