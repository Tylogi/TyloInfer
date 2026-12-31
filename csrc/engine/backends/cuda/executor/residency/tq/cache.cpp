#include "engine/backends/cuda/executor/residency/tq/cache.h"
#include "engine/backends/cuda/executor/residency/tq/routed.h"
#include "engine/tensor/encoding/readers/tq_table.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/routed_groups.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/ops/projection/tq/tensor.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/weights/memory.h"
#include "engine/backends/cuda/executor/tq/resources.h"

#include <algorithm>
#include <cstring>
#include <numeric>
#include <type_traits>

using namespace tyloi;
using namespace tyloi::weights;

struct TqReadSource {
    std::shared_ptr<const tyloi::encoding::TqTable> table;
    std::int64_t rows;
    std::string name;
    std::vector<tyloi::encoding::TqLayout> layouts;
    std::vector<std::uint64_t> offsets;
};

struct TqCache::Source : TqReadSource {
    std::vector<encoding::Tq> image_layouts;
    std::unordered_map<int, std::shared_ptr<RoutedExpertBank>> banks;
    std::unordered_map<int, tyloi::tensor::DenseTensor> resident_views;
    bool permanent = false;
    bool host_only = false;
};

struct TqCache::ViewTable {
    int device;
    cudaStream_t stream;
    tyloi::tensor::DenseTensor views;
    std::vector<std::uintptr_t> images;
    std::vector<std::uint8_t> bytes;
};

TqCache::TqCache(std::size_t budget, std::size_t host, std::size_t limit, bool retain_all, std::shared_ptr<TqExec> exec)
    : storage_(std::make_shared<RoutedExpertCache>(budget, host, limit)), tq_(std::move(exec)),
      automatic_budget_(retain_all) {}
TqCache::TqCache(std::shared_ptr<RoutedExpertCache> storage, std::shared_ptr<TqExec> exec)
    : storage_(std::move(storage)), tq_(std::move(exec)) {
    if (!storage_)
        throw std::invalid_argument("missing routed weight storage");
}
TqCache::~TqCache() = default;

std::shared_ptr<TqCache::Source> TqCache::source(std::uint64_t id) const {
    if (!id || id > sources_.size() || !sources_[id - 1])
        throw std::out_of_range("unknown TQ source");
    return sources_[id - 1];
}

encoding::TqTensor TqCache::view_image(std::uint64_t id, std::int64_t expert,
                                       const tyloi::tensor::DenseTensor& image) const {
    const auto src = source(id);
    return encoding::tq_tensor(image, src->rows, src->table->width(), src->image_layouts.at(expert));
}

std::shared_ptr<RoutedExpertBank> TqCache::bank(std::uint64_t id, int device) {
    std::lock_guard lock(mutex_);
    auto src = source(id);
    if (const auto it = src->banks.find(device); it != src->banks.end())
        return it->second;
    auto value = std::make_shared<RoutedExpertBank>();
    value->cache = storage_;
    value->target = tyloi::tensor::Device(tyloi::tensor::kCUDA, device);
    value->name = src->name;
    value->placement = src->host_only ? RoutedSourcePlacement::host_only : RoutedSourcePlacement::automatic;
    value->experts = src->layouts.size();
    value->image_offsets = src->offsets;
    const auto read_batch =
        [src = std::make_shared<const TqReadSource>(*src)](const std::vector<tyloi::encoding::ReadSpan>& ranges) {
            std::vector<std::int64_t> experts;
            experts.reserve(ranges.size());
            for (const auto& range : ranges) {
                const auto it = std::lower_bound(src->offsets.begin(), src->offsets.end(), range.offset);
                if (it == src->offsets.end() || *it != range.offset || std::next(it) == src->offsets.end() ||
                    range.size != *std::next(it) - *it)
                    throw std::invalid_argument("invalid TQ image read extent");
                experts.push_back(it - src->offsets.begin());
            }
            auto wires = src->table->slice_experts(experts, src->rows);
            for (std::size_t i = 0; i < ranges.size(); ++i) {
                const tyloi::encoding::TqLayout layout(wires[i].data(), wires[i].size());
                const auto expected = tq_image_bytes(src->layouts[experts[i]]);
                if (tq_image_bytes(layout) != expected)
                    throw std::invalid_argument("TQ image layout changed after registration");
                auto target = std::span{reinterpret_cast<std::uint8_t*>(ranges[i].destination), ranges[i].size};
                write_tq_image(target, wires[i], layout);
                std::fill(target.begin() + expected, target.end(), std::uint8_t{0});
            }
        };
    const auto read = [read_batch](std::uint64_t offset, std::byte* destination, std::size_t bytes) {
        read_batch({tyloi::encoding::ReadSpan{offset, destination, bytes}});
    };
    const auto bank_slot = src->banks.try_emplace(device).first;
    auto view_slot = src->resident_views.end();
    tyloi::tensor::DenseTensor resident_views;
    try {
        if (src->permanent)
            view_slot = src->resident_views.try_emplace(device).first;
        value->source_id = storage_->register_source(value, read, read_batch, src->permanent, [&] {
            if (!value->resident.defined())
                return;
            const cuda::DeviceGuard guard(device);
            const tyloi::weights::AllocationScope weights;
            const cuda::ResidentAllocationScope resident;
            std::vector<TrellisProjectionView> descriptors;
            descriptors.reserve(value->experts);
            for (std::int64_t expert = 0; expert < value->experts; ++expert) {
                auto selected = value->resident.narrow(0, value->offset(expert), value->bytes(expert));
                descriptors.push_back(cuda::tq::view(tq_view(selected, src->layouts[expert], src->table->width())));
            }
            auto host = cuda::from_blob(
                descriptors.data(), {static_cast<std::int64_t>(descriptors.size() * sizeof(TrellisProjectionView))},
                tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kUInt8));
            resident_views = host.to(value->target);
        });
    } catch (...) {
        if (view_slot != src->resident_views.end())
            src->resident_views.erase(view_slot);
        src->banks.erase(bank_slot);
        throw;
    }
    static_assert(std::is_nothrow_move_assignable_v<tyloi::tensor::DenseTensor>);
    if (view_slot != src->resident_views.end())
        view_slot->second = std::move(resident_views);
    bank_slot->second = std::move(value);
    if (automatic_budget_)
        storage_->resize(storage_->cache_demand());
    return bank_slot->second;
}

std::array<const RoutedExpertBank*, 3> TqCache::banks(const std::array<std::uint64_t, 3>& ids, int device) {
    return {bank(ids[0], device).get(), bank(ids[1], device).get(), bank(ids[2], device).get()};
}

std::uint64_t TqCache::add(std::shared_ptr<const tyloi::encoding::TqTable> table, std::int64_t rows, bool resident,
                           std::string name, bool host_only) {
    if (!table || rows <= 0 || table->rows() % rows || !table->rows() || table->rows() / rows > UINT32_MAX)
        throw std::invalid_argument("invalid TQ expert source geometry");
    auto value = std::make_shared<Source>();
    value->table = std::move(table);
    value->rows = rows;
    value->name = std::move(name);
    value->permanent = resident && !host_only;
    value->host_only = host_only;
    value->offsets.push_back(0);
    for (std::uint64_t expert = 0; expert < value->table->rows() / rows; ++expert) {
        value->layouts.push_back(value->table->expert_layout(expert, rows));
        value->image_layouts.push_back(tq_image_layout(value->layouts.back()));
        const auto payload = value->image_layouts.back().bytes;
        if (payload > std::size_t(INT64_MAX) - 15)
            throw std::overflow_error("TQ source image is too large");
        const auto bytes = (payload + 15) & ~std::size_t(15);
        if (bytes > std::size_t(INT64_MAX) - value->offsets.back())
            throw std::overflow_error("TQ source images are too large");
        value->offsets.push_back(value->offsets.back() + bytes);
    }
    std::uint64_t id;
    {
        std::lock_guard lock(mutex_);
        sources_.push_back(std::move(value));
        id = sources_.size();
    }
    try {
        bank(id, mfq_current_cuda_device());
    } catch (...) {
        std::lock_guard lock(mutex_);
        if (id == sources_.size())
            sources_.pop_back();
        else
            sources_[id - 1].reset();
        throw;
    }
    return id;
}

std::size_t TqCache::source_registration_count() {
    std::lock_guard lock(mutex_);
    return sources_.size();
}

void TqCache::rollback_source_registrations(std::size_t first) noexcept {
    for (auto index = source_registration_count(); index > first;) {
        std::shared_ptr<Source> retired;
        {
            std::lock_guard lock(mutex_);
            retired = std::move(sources_[--index]);
        }
        // The shared routed registry only has weak references to these banks.
        // Destroy descriptor and image owners before its accounting is reset.
    }
}

tyloi::tensor::DenseTensor TqCache::resident_views(std::uint64_t id, int device,
                                                   std::span<const tyloi::tensor::DenseTensor> images) {
    bank(id, device);
    std::shared_ptr<const TqReadSource> src;
    {
        std::lock_guard lock(mutex_);
        const auto registered = source(id);
        const auto found = registered->resident_views.find(device);
        if (found != registered->resident_views.end() && found->second.defined())
            return found->second;
        if (images.empty())
            return {};
        src = registered;
    }
    if (images.size() != src->layouts.size())
        throw std::invalid_argument("incomplete resident expert images for TQ views");
    std::vector<TrellisProjectionView> descriptors;
    descriptors.reserve(images.size());
    for (std::size_t i = 0; i < images.size(); ++i)
        descriptors.push_back(cuda::tq::view(tq_view(images[i], src->layouts[i], src->table->width())));
    const auto host = cuda::from_blob(
        descriptors.data(), {static_cast<std::int64_t>(descriptors.size() * sizeof(TrellisProjectionView))},
        tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kUInt8));
    const cuda::ResidentAllocationScope resident;
    return host.to(tyloi::tensor::Device(tyloi::tensor::kCUDA, device));
}

void TqCache::upload(const tyloi::tensor::DenseTensor& destination, std::span<const std::uint8_t> bytes) {
    auto host =
        cuda::from_blob(const_cast<std::uint8_t*>(bytes.data()), {static_cast<std::int64_t>(bytes.size())},
                        tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kUInt8));
    auto target = destination;
    cuda::copy_into(target, host, false);
}

tyloi::tensor::DenseTensor TqCache::views(std::uint64_t source, const std::int64_t* ids,
                                          const std::vector<::tyloi::encoding::TqTensor>& weights, int device) {
    const MfqCudaGuard device_guard(device);
    std::lock_guard<std::mutex> guard(mutex_);
    if (!source || source > sources_.size() || !sources_[source - 1])
        throw std::out_of_range("unknown TQ source");
    const auto& bank = *sources_[source - 1];
    if (const auto found = bank.resident_views.find(device); found != bank.resident_views.end())
        return found->second;
    const auto experts = static_cast<std::int64_t>(bank.table->rows() / bank.rows);
    for (std::size_t i = 0; i < weights.size(); ++i)
        if (!ids || ids[i] < 0 || ids[i] >= experts)
            throw std::out_of_range("TQ view expert ID is out of bounds");
    const auto stream = mfq_current_cuda_stream();
    auto& tables = view_tables_[source];
    auto found = std::find_if(tables.begin(), tables.end(),
                              [&](const ViewTable& table) { return table.device == device && table.stream == stream; });
    if (found == tables.end()) {
        const tyloi::cuda::ResidentAllocationScope resident;
        auto views = ::tyloi::cuda::empty({experts * static_cast<std::int64_t>(sizeof(TrellisProjectionView))},
                                          tyloi::tensor::TensorOptions()
                                              .device(tyloi::tensor::Device(tyloi::tensor::kCUDA, device))
                                              .dtype(tyloi::tensor::kUInt8));
        tables.push_back({device, stream, std::move(views), std::vector<std::uintptr_t>(experts),
                          std::vector<std::uint8_t>(experts * sizeof(TrellisProjectionView))});
        found = std::prev(tables.end());
    }
    // Each stream has independent metadata, so a concurrent upload cannot
    // overwrite a view another request is reading. Tables own no expert
    // images; the caller's selected weights retain their normal lifetime.
    bool changed = false;
    for (std::size_t i = 0; i < weights.size(); ++i) {
        const auto image = reinterpret_cast<std::uintptr_t>(weights[i].image().data_ptr());
        if (found->images[ids[i]] == image)
            continue;
        const auto view = tyloi::cuda::tq::view(weights[i]);
        std::memcpy(found->bytes.data() + ids[i] * sizeof(TrellisProjectionView), &view, sizeof(view));
        found->images[ids[i]] = image;
        changed = true;
    }
    // One small DMA for changed metadata, no per-expert transfers and no
    // host synchronization. Resident hits submit no metadata work at all.
    if (changed)
        try {
            upload(found->views, found->bytes);
        } catch (...) {
            std::fill(found->images.begin(), found->images.end(), 0);
            throw;
        }
    return found->views;
}

std::vector<encoding::TqTensor> TqCache::get(std::uint64_t id, const std::int64_t* ids, std::size_t count, int device,
                                             UploadArena* arena, bool replay) {
    if (!ids && count)
        throw std::invalid_argument("missing routed expert IDs");
    const auto selected = std::span{ids, count};
    const auto raw = bank(id, device);
    const auto src = source(id);
    const cuda::DeviceGuard guard(device);
    RoutedImages prepared;
    if (arena && arena->image.defined() && !raw->resident.defined()) {
        std::size_t bytes = 0;
        for (const auto expert : selected)
            bytes += routed_upload_stride(raw->bytes(expert));
        if (arena->used > arena->image.nbytes() || bytes > arena->image.nbytes() - arena->used)
            throw std::logic_error("routed expert images exceed the upload arena");
        auto destination = arena->image.narrow(0, arena->used, bytes);
        arena->used += bytes;
        prepared = storage_->prepare_on_stream(*raw, selected, destination, cuda::current_stream(device));
        arena->pending |= prepared.uploads_pending();
    } else
        prepared = storage_->prepare(*raw, selected, nullptr, !replay);
    prepared.wait();
    prepared.retire();
    std::vector<encoding::TqTensor> result;
    result.reserve(count);
    for (std::size_t i = 0; i < count; ++i)
        result.push_back(tq_view(prepared.images[i], src->layouts.at(ids[i]), src->table->width()));
    return result;
}

void TqCache::prepare_graph_layer(const std::array<std::uint64_t, 3>& ids, std::span<const std::int64_t> experts,
                                  int device, UploadArena* arena, bool replay,
                                  std::array<std::vector<encoding::TqTensor>, 3>& weights,
                                  const std::function<void(RoutedPhase)>& publish) {
    const cuda::DeviceGuard guard(device);
    const auto raw = banks(ids, device);
    if (!arena || !arena->host.defined()) {
        prepare_routed_projections(
            3,
            [&](auto role) { weights[role] = get(ids[role], experts.data(), experts.size(), device, arena, replay); },
            publish);
        return;
    }
    std::array<std::vector<std::uint64_t>, 3> addresses;
    std::array<std::vector<memory::HostCopy>, 3> packing;
    std::array<std::optional<RoutedUpload>, 3> uploads;
    std::array<const RoutedUpload*, 3> upload_refs{};
    auto prepared = std::make_shared<std::array<RoutedImages, 3>>();
    std::array<const RoutedExpertBank*, 3> streamed{};
    std::size_t streamed_count = 0;
    for (const auto* bank : raw)
        if (!bank->resident.defined())
            streamed[streamed_count++] = bank;
    const auto partitions = streamed_count
                                ? routed_upload_partitions(std::span{streamed}.first(streamed_count),
                                                           std::min(arena->image.nbytes(), arena->host.nbytes()))
                                : std::array<std::size_t, 3>{};
    std::size_t offset = 0;
    std::size_t streamed_role = 0;
    bool immediate_copy = false;
    const auto* mapped = arena->packet ? arena->packet->mapped_host() : nullptr;
    for (std::size_t role = 0; role < 3; ++role) {
        if (raw[role]->resident.defined()) {
            weights[role] = get(ids[role], experts.data(), experts.size(), device, nullptr, replay);
            continue;
        }
        const auto bytes = partitions[streamed_role++];
        if (offset > arena->image.nbytes() || bytes > arena->image.nbytes() - offset || offset > arena->host.nbytes() ||
            bytes > arena->host.nbytes() - offset)
            throw std::logic_error("routed graph images exceed the upload arena");
        addresses[role].resize(raw[role]->experts);
        uploads[role].emplace(RoutedUpload{{arena->host.data_ptr<std::byte>() + offset, bytes},
                                           {arena->image.data_ptr<std::byte>() + offset, bytes},
                                           addresses[role],
                                           mapped ? mapped + offset : nullptr,
                                           packing[role],
                                           arena->projection_slots[role],
                                           offset,
                                           arena->image.narrow(0, offset, bytes)});
        upload_refs[role] = &*uploads[role];
        offset += bytes;
    }
    arena->used = offset;
    storage_->prepare_graph_layer(raw, experts, {}, upload_refs, *prepared, [&](RoutedPhase phase) {
        const auto first = phase == RoutedPhase::gate_up ? 0u : 2u;
        const auto last = phase == RoutedPhase::gate_up ? 2u : 3u;
        for (auto role = first; role < last; ++role) {
            if (!uploads[role])
                continue;
            auto& ready = (*prepared)[role];
            const auto& upload = *uploads[role];
            if (!packing[role].empty())
                memory::copy_host_ranges(packing[role]);
            arena->pending |= ready.uploads_pending();
            ready.wait();
            if (!ready.graph_copies.empty()) {
                for (const auto& copy : ready.graph_copies) {
                    if (arena->record_copy && copy.mapped)
                        arena->record_copy(copy.mapped, copy.destination, copy.bytes, prepared);
                    else {
                        immediate_copy = true;
                        TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(copy.destination, copy.source, copy.bytes,
                                                             cudaMemcpyHostToDevice, mfq_current_cuda_stream()));
                        arena->pending = true;
                    }
                }
            } else if (ready.upload_bytes) {
                immediate_copy = true;
                TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(upload.device.data(), upload.host.data(), ready.upload_bytes,
                                                     cudaMemcpyHostToDevice, mfq_current_cuda_stream()));
                arena->pending = true;
            }
            const auto src = source(ids[role]);
            auto& result = weights[role];
            result.clear();
            result.reserve(experts.size());
            for (std::size_t i = 0; i < experts.size(); ++i)
                result.push_back(tq_view(ready.images[i], src->layouts.at(experts[i]), src->table->width()));
            ready.retire();
        }
        publish(phase);
    });
    // A recorded copy retains the source through the graph lease. Immediate
    // copies fence their sources before this local lease can be destroyed.
    if (immediate_copy)
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(mfq_current_cuda_stream()));
}

std::shared_lock<std::shared_mutex> TqCache::lock_residency() const { return storage_->lock_residency(); }
std::shared_ptr<const RoutedLayerUpload> TqCache::graph_upload(int device, std::span<const std::uint64_t> ids) const {
    std::array<std::uint64_t, 3> actual{};
    if (ids.size() > actual.size())
        throw std::invalid_argument("too many routed banks");
    for (std::size_t i = 0; i < ids.size(); ++i)
        actual[i] = source(ids[i])->banks.at(device)->source_id;
    return storage_->graph_upload(device, std::span{actual}.first(ids.size()));
}
void TqCache::refresh_resident(const std::array<std::uint64_t, 3>& ids, int device,
                               std::span<TrellisProjectionView> views, RoutedResidentSnapshot& snapshot) {
    const auto raw = banks(ids, device);
    const auto experts = std::size_t(raw[0]->experts);
    if (views.size() != 3 * experts)
        throw std::invalid_argument("invalid TQ resident view table");
    storage_->visit_resident(raw, snapshot, [&](auto role, auto expert, const tyloi::tensor::DenseTensor* image) {
        const auto src = source(ids[role]);
        views[role * experts + expert] =
            image ? cuda::tq::view(tq_view(*image, src->layouts[expert], src->table->width()))
                  : TrellisProjectionView{};
    });
}
void TqCache::touch_resident(const std::array<std::uint64_t, 3>& ids, int device,
                             std::span<const std::int64_t> experts) {
    const auto raw = banks(ids, device);
    std::array<RoutedImages, 3> prepared;
    const std::array<const RoutedUpload*, 3> uploads{};
    storage_->prepare_graph_layer(raw, {}, experts, uploads, prepared, [](RoutedPhase) {});
}
std::size_t TqCache::peak_expert_bytes(const std::array<std::uint64_t, 3>& ids, std::span<const std::int64_t> experts) {
    if (experts.empty())
        return 0;
    return routed_upload_row_bytes(routed_upload_strides(banks(ids, mfq_current_cuda_device()), experts));
}
std::size_t TqCache::refine_startup_prefill(const std::array<std::uint64_t, 3>& ids,
                                            std::span<const std::int64_t> experts, int device,
                                            std::span<const std::size_t> counts, std::size_t rows) {
    return storage_->refine_startup_prefill(banks(ids, device), experts, counts, rows);
}
void TqCache::observe_routes(const std::array<std::uint64_t, 3>& ids, std::span<const std::int64_t> experts, int rows,
                             int offset, int total, int device, bool, bool prefill) {
    if (rows <= 0 || experts.size() % rows)
        throw std::invalid_argument("invalid routed row count");
    std::vector<std::int32_t> narrow;
    narrow.reserve(experts.size());
    for (const auto expert : experts) {
        if (expert < 0 || expert > INT32_MAX)
            throw std::out_of_range("routed expert ID is out of bounds");
        narrow.push_back(static_cast<std::int32_t>(expert));
    }
    auto tensor =
        cuda::from_blob(narrow.data(), {rows, static_cast<std::int64_t>(experts.size() / rows)},
                        tyloi::tensor::TensorOptions{}.device(tyloi::tensor::kCPU).dtype(tyloi::tensor::kInt32));
    storage_->observe_routes(banks(ids, device), tensor, offset, total, prefill, 0, 1);
}

std::size_t TqCache::budget() const { return storage_->budget(); }
std::size_t TqCache::resident_bytes() const { return storage_->resident_bytes(); }
std::size_t TqCache::cache_demand() const { return storage_->cache_demand(); }
std::size_t TqCache::uncovered_bytes(tyloi::tensor::Device device) const { return storage_->uncovered_bytes(device); }
void TqCache::require_resident(tyloi::tensor::Device device) { storage_->require_resident(device); }
std::size_t TqCache::lendable_bytes(int device) const {
    return storage_->lendable_bytes(tyloi::tensor::Device(tyloi::tensor::kCUDA, device));
}
std::vector<std::shared_ptr<tyloi::tensor::TensorStorage>> TqCache::take_workspace(int device, std::size_t bytes) {
    return storage_->take_workspace(tyloi::tensor::Device(tyloi::tensor::kCUDA, device), bytes);
}
void TqCache::return_workspace(std::optional<WorkspaceRegions> writes, const PrefillRouteJournal* hint) {
    storage_->return_workspace(writes, hint);
}
void TqCache::resize(std::size_t bytes, bool displaced) {
    automatic_budget_ = false;
    storage_->resize(bytes, displaced);
}
void TqCache::prime_sources(tyloi::tensor::Device device, std::size_t workspace, const ExpertStartupProfile& profile) {
    for (std::uint64_t id = 1; id <= sources_.size(); ++id)
        if (sources_[id - 1])
            bank(id, device.index);
    storage_->prime_sources(device, workspace, profile);
}
void TqCache::reclaim(int device, std::size_t bytes, bool displaced) {
    storage_->reclaim_device(tyloi::tensor::Device(tyloi::tensor::kCUDA, device), bytes, displaced);
}
std::size_t TqCache::reclaim(std::size_t bytes) { return storage_->reclaim(bytes); }
std::size_t TqCache::reclaim_duplicates(std::size_t bytes) { return storage_->reclaim_duplicates(bytes); }
std::size_t TqCache::share_host(std::size_t bytes) {
    storage_->share_host(bytes);
    return 0;
}
void TqCache::restore_decode(tyloi::tensor::Device device, std::size_t workspace, bool displaced) {
    storage_->restore_decode(device, workspace, displaced);
}
bool TqCache::admission_due() { return storage_->admission_due(); }
void TqCache::admit_routes(tyloi::tensor::Device device, std::size_t workspace) {
    storage_->admit_routes(device, workspace);
}
void TqCache::attach_prefill(PrefillRouteJournal& journal) { storage_->attach_prefill(journal); }
void TqCache::detach_prefill(const PrefillRouteJournal& journal) noexcept { storage_->detach_prefill(journal); }
void TqCache::finish_prefill(PrefillRouteJournal& journal, std::span<const std::uint8_t> keep) {
    storage_->finish_prefill(journal, keep);
}
void TqCache::begin_routes(int rows) { storage_->begin_routes(rows); }
void TqCache::commit_routes(std::span<const std::uint8_t> keep, bool single) { storage_->commit_routes(keep, single); }
void TqCache::discard_routes() noexcept { storage_->discard_routes(); }
bool TqCache::set_learning(bool enabled) { return storage_->set_learning(enabled); }
void TqCache::begin_route_warmup() { storage_->begin_route_warmup(); }
void TqCache::end_route_warmup() noexcept { storage_->end_route_warmup(); }
std::uint64_t TqCache::streamed_bytes() const { return storage_->streamed_bytes(); }
::tyloi::weights::RoutedTimings TqCache::timings() const { return storage_->timings(); }
std::vector<std::pair<std::string, double>> TqCache::metrics() const { return storage_->metrics(); }
