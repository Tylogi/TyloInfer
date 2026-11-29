#include "engine/weights/cache/workspace.h"

#include "engine/ops/ops.h"
#include "engine/weights/moe/residency/expert_cache.h"
#if TYLOINFER_ENABLE_MFQ_COMPAT
#include "engine/weights/moe/residency/expert_cache_internal.h"
#endif
#include "engine/weights/moe/residency/kv_expert_loan.h"
#include "engine/weights/cache/resources.h"
#include "engine/weights/cache/routed_pool.h"
#include "env.h"
#include "resident_allocations.h"
#include "engine/weights/source/source.h"
#include "engine/backends/cuda/executor/graph/registry.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/memory/host.h"
#include "engine/tensor/encoding/encoded.h"
#include "engine/weights/encoding/tq/tensor.h"
#include "engine/weights/fields.h"
#include "engine/weights/memory.h"
#include "components/error.h"

#include <cuda_runtime_api.h>

#include <algorithm>
#include <array>
#include <functional>
#include <cstdint>
#include <exception>
#include <iostream>
#include <limits>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>

namespace tyloi::weights {
using namespace tyloi::cuda;
struct Resident::Impl { tyloi::cuda::ResidentAllocationScope scope; };
Resident::Resident() : impl_(std::make_unique<Impl>()) {}
Resident::~Resident() = default;
namespace {

bool is_memory_pressure(const std::exception& error) {
    const std::string message = error.what();
    return message.find("VRAM limit") != std::string::npos ||
        message.find("out of memory") != std::string::npos;
}

::tyloi::DenseTensor make_storage(std::size_t bytes) {
    return ::tyloi::cuda::empty({static_cast<std::int64_t>(bytes)},
        ::tyloi::TensorOptions().device(::tyloi::kCUDA)
            .dtype(::tyloi::kUInt8));
}

} // namespace

struct PrefillWorkspace {
    struct PrefillRegion {
        ::tyloi::DenseTensor storage;
        std::size_t region = 0;
    };

    int device = 0;
    std::vector<PrefillRegion> prefill_regions;
    std::uint64_t prefill_reclaimed_used_bytes = 0;
};

struct KvLoanState {
    std::shared_ptr<KvExpertLoan> loan = std::make_shared<KvExpertLoan>();
    std::weak_ptr<MoeExpertCache> moe;
};

struct KvRegion::Impl {
    std::weak_ptr<KvLoanState> owner;
    std::size_t region = 0;
};

KvRegion::KvRegion() noexcept = default;
KvRegion::KvRegion(KvRegion&&) noexcept = default;
KvRegion& KvRegion::operator=(KvRegion&& other) {
    if (this != &other) {
        reset();
        impl_ = std::move(other.impl_);
    }
    return *this;
}
KvRegion::~KvRegion() noexcept {
    try {
        reset();
    } catch (const std::exception& error) {
        std::cerr << "kv_region cleanup_error=" << error.what() << '\n';
    } catch (...) {
        std::cerr << "kv_region cleanup_error=unknown\n";
    }
}
void KvRegion::reset() {
    if (!impl_) return;
    if (auto owner = impl_->owner.lock()) {
        finish_moe_expert_exchanges(owner->moe.lock());
        owner->loan->remove(impl_->region);
    }
    impl_.reset();
}
void KvRegion::advance(std::int64_t end) {
    if (impl_) if (auto owner = impl_->owner.lock()) owner->loan->ensure(end);
}
void KvRegion::protect(std::int64_t end) {
    if (impl_) if (auto owner = impl_->owner.lock()) owner->loan->protect(impl_->region, end);
}
std::size_t KvRegion::bytes() const {
    if (impl_) if (auto owner = impl_->owner.lock()) return owner->loan->region_bytes(impl_->region);
    return 0;
}

Cache::Resources::Resources() = default;
Cache::Resources::~Resources() = default;
Cache::Cache() : data_(std::make_unique<Resources>()) {}
Cache::~Cache() { reset(); }

struct DensePinnedWeight {
    std::optional<cuda::HostBuffer> buffer;
    std::size_t bytes = 0;

    void allocate(std::size_t count) {
        buffer.emplace(count, true);
        bytes = count;
        cuda::charge_tensor_host_bytes(bytes);
    }
    ~DensePinnedWeight() { cuda::tensor_host_bytes.fetch_sub(bytes); }
};

namespace {
Tensor& dense_projection(DenseProjections& projections, std::size_t index) {
    return index ? projections.gate_up.at(index - 1) : projections.down;
}

const DenseTensor* lendable_image(const Tensor& weight, Device device) {
    if (weight.device() != device || weight.implementation().use_count() != 1)
        return nullptr;
    const auto* encoded = weight.representation<EncodedTensor>();
    const auto* tq = weight.representation<encoding::TqTensor>();
    if (!encoded && !tq && !weight.representation<DenseTensor>()) return nullptr;
    const auto buffers = weight.buffers();
    if (buffers.size() != 1 || !buffers.front() || !buffers.front()->defined()) return nullptr;
    const auto* image = buffers.front();
    const auto& storage = image->storage();
    // Independent packed buffers keep the kernel layout and exclude shards or
    // subviews sharing backing with another projection.
    if (!image->is_contiguous() || image->byte_offset() || !storage || storage->device != device ||
        !storage->bytes || image->nbytes() != storage->bytes ||
        storage.use_count() != (tq ? 2 : 1))
        return nullptr;
    return image;
}

Tensor rebind_dense_projection(const Tensor& weight, const DenseTensor& image) {
    if (weight.representation<DenseTensor>()) return Tensor(image);
    if (const auto* encoded = weight.representation<EncodedTensor>())
        return Tensor(encoded->with_buffers(std::span(&image, 1)));
    const auto* tq = weight.representation<encoding::TqTensor>();
    if (!tq) throw std::logic_error("dense weight image cannot be rebound");
    return std::make_shared<encoding::TqTensor>(image, tq->size(0), tq->size(1), tq->layout());
}
} // namespace

void Cache::register_dense(const std::shared_ptr<DenseProjections>& projections) {
    if (!projections->down.is_cuda()) return;
    data_->dense_projections.emplace_back(projections);
    observe_dense_projections(projections);
}

bool Cache::has_dense_projections() const noexcept { return !data_->dense_projections.empty(); }
bool Cache::has_borrowed_dense() const noexcept { return !data_->borrowed_dense.empty(); }
std::size_t Cache::borrowed_dense_bytes(Device device) const noexcept {
    std::size_t bytes = 0;
    for (const auto& loan : data_->borrowed_dense) {
        if (loan.device != device || loan.projections.expired()) continue;
        const auto size = loan.host->bytes;
        bytes += std::min(size, std::numeric_limits<std::size_t>::max() - bytes);
    }
    return bytes;
}
std::uint64_t Cache::dense_bytes_borrowed() const noexcept { return data_->dense_bytes_borrowed; }

void Cache::borrow_dense(Device device, std::size_t required, std::size_t reserved_ram,
                        const std::function<void(std::size_t)>& reserve_ram) {
    if (!device.is_cuda() || !required || !has_dense_projections()) return;
    const cuda::DeviceGuard guard(device.index);
    int can_map = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device.index));
    if (!can_map) return;
    const auto context = cuda::default_context(device.index);
    const auto stream = cuda::current_stream(device.index).stream();
    cudaStreamCaptureStatus capture;
    TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone || cuda::GraphAllocationPlan::warming()) return;

    for (auto it = data_->dense_projections.rbegin(); it != data_->dense_projections.rend(); ++it) {
        const auto projections = it->lock();
        if (!projections) continue;
        for (std::size_t index = 0; index <= projections->gate_up.size(); ++index) {
            if (context->available_memory() >= required) return;
            auto& weight = dense_projection(*projections, index);
            const auto* image = lendable_image(weight, device);
            if (!image) continue;
            const auto bytes = image->nbytes();
            if (bytes > std::numeric_limits<std::size_t>::max() - reserved_ram) continue;
            reserve_ram(bytes + reserved_ram);
            if (cuda::routed_host_pinning_room(device.index, sample_host_memory().headroom(data_->host_limit),
                                              reserved_ram) < bytes) continue;
            std::shared_ptr<DensePinnedWeight> host;
            try {
                void* address = nullptr;
                host = cuda::make_graph_resource<DensePinnedWeight>();
                {
                    auto registration = cuda::try_host_registration();
                    if (!registration.owns_lock()) return;
                    host->allocate(bytes);
                    const auto status = cudaHostGetDevicePointer(&address, host->buffer->data(), 0);
                    if (status == cudaErrorInvalidValue || status == cudaErrorNotSupported) {
                        (void)cudaGetLastError();
                        return;
                    }
                    TYLOINFER_CUDA_CHECK(status);
                }
                auto storage = std::make_shared<TensorStorage>();
                storage->base = address;
                storage->owner = host;
                storage->bytes = bytes;
                storage->device = Device(kCPU);
                storage->pinned = true;
                auto mapped = rebind_dense_projection(weight, DenseTensor(storage, image->view_descriptor()));
                TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(host->buffer->data(), image->data_ptr(), bytes,
                                                     cudaMemcpyDeviceToHost, stream));
                TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                data_->borrowed_dense.push_back({projections, index, device, std::move(host)});
                weight = std::move(mapped);
                data_->dense_bytes_borrowed += bytes;
                context->reclaim_idle_memory();
            } catch (const MfqResourceExhausted&) {
                (void)cudaGetLastError();
            }
        }
    }
}

void Cache::restore_dense(Device device, std::size_t reserve) {
    if (!device.is_cuda() || !has_borrowed_dense()) return;
    const cuda::DeviceGuard guard(device.index);
    const auto context = cuda::default_context(device.index);
    context->reclaim_idle_memory();
    const auto stream = cuda::current_stream(device.index).stream();
    auto& loans = data_->borrowed_dense;
    for (auto it = loans.begin(); it != loans.end();) {
        const auto projections = it->projections.lock();
        if (!projections) {
            it = loans.erase(it);
            continue;
        }
        const auto bytes = it->host->bytes;
        const auto available = context->available_memory();
        if (device != it->device || available < reserve || bytes > available - reserve) {
            ++it;
            continue;
        }
        try {
            const cuda::ResidentAllocationScope residency;
            auto image = cuda::empty({static_cast<std::int64_t>(bytes)},
                TensorOptions{}.device(device).dtype(kUInt8));
            auto& weight = dense_projection(*projections, it->index);
            auto restored = rebind_dense_projection(weight, DenseTensor(image.storage(),
                weight.buffers().front()->view_descriptor()));
            if (context->available_memory() < reserve) {
                ++it;
                continue;
            }
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(image.data_ptr(), it->host->buffer->data(), bytes,
                                                 cudaMemcpyHostToDevice, stream));
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
            // Pool growth can exceed the weight size. Validate the charged
            // pages before replacing the usable RAM mapping.
            context->check_memory_limit(reserve);
            weight = std::move(restored);
            data_->dense_bytes_restored += bytes;
            it = loans.erase(it);
        } catch (const MfqResourceExhausted&) {
            (void)cudaGetLastError();
            context->reclaim_idle_memory();
            ++it;
        } catch (const std::runtime_error& error) {
            if (!is_memory_pressure(error)) throw;
            ++it;
        }
    }
}

void Cache::prepare_kv() {
    if (!data_->kv) data_->kv = std::make_shared<KvLoanState>();
    data_->kv->moe = data_->moe;
}

KvRegion Cache::lend_kv(const Tensor& backing, std::int64_t capacity,
        std::size_t row_bytes, bool prefix, std::int64_t ratio) {
    KvRegion result;
    if (!data_->kv) return result;
    auto impl = std::make_unique<KvRegion::Impl>();
    impl->owner = data_->kv;
    impl->region = data_->kv->loan->add(backing.dense(),
        capacity, row_bytes, prefix, ratio);
    result.impl_ = std::move(impl);
    return result;
}

KvRegion Cache::lend_kv(const Tensor& arena) {
    KvRegion result;
    if (!data_->kv) return result;
    auto impl = std::make_unique<KvRegion::Impl>();
    impl->owner = data_->kv;
    const auto& dense = arena.dense();
    impl->region = data_->kv->loan->add(dense, static_cast<std::int64_t>(dense.nbytes()),
        1, false, 1, true);
    result.impl_ = std::move(impl);
    return result;
}

void Cache::commit_kv() {
    if (data_->kv) data_->kv->moe = data_->moe;
    set_moe_kv_expert_loan(data_->moe, data_->kv ? data_->kv->loan : nullptr);
}
void Cache::protect_kv(std::int64_t end) {
    if (data_->kv) data_->kv->loan->ensure(end);
}
Cache::KvMetrics Cache::kv_metrics() const {
    if (!data_->kv) return {};
    const auto& loan = *data_->kv->loan;
    return {loan.bytes() - loan.external_bytes(), loan.hits(), loan.lookup_us()};
}
void Cache::bind(engine::Budget& budget, Device device, bool predictor) {
    if (!data_->moe) return;
    if (!data_->kv && (predictor || moe_expert_cache_ssd_experts(data_->moe))) {
        prepare_kv();
        commit_kv();
    }
    if (data_->kv) {
        clear_workspace();
        data_->workspace = std::make_unique<PrefillWorkspace>();
        data_->workspace->device = device.index;
    }
    bind_moe_budget(data_->moe, &budget);
}
void Cache::unbind() noexcept {
    bind_moe_budget(data_->moe, nullptr);
}
void Cache::retire_decode() {
    release_moe_decode_buffers(data_->moe);
}

void Cache::clear_workspace() noexcept {
    if (!data_->workspace) return;
    try {
        release_workspace();
    } catch (const std::exception& error) {
        std::cerr << "runtime_mtp_workspace_cache cleanup_error="
            << error.what() << '\n';
    } catch (...) {
        std::cerr << "runtime_mtp_workspace_cache cleanup_error=unknown\n";
    }
    data_->workspace.reset();
}

std::size_t Cache::prefill_workspace_capacity() const noexcept {
    std::size_t bytes = 0;
    if (data_->workspace)
        for (const auto& part : data_->workspace->prefill_regions) bytes += part.storage.nbytes();
    return bytes;
}

void Cache::release_workspace(std::size_t required_available, const char* reason) {
    if (!data_->workspace || data_->workspace->prefill_regions.empty()) return;
    auto& w = *data_->workspace;
    auto& loan = *data_->kv->loan;
    if (reason) {
        const auto context = default_context(w.device);
        std::cerr << "runtime_workspace_cache_reclaim reason=" << reason
            << " requested_bytes=" << required_available
            << " available_bytes=" << context->available_memory() << '\n';
    }

    finish_moe_expert_exchanges(data_->moe);
    TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
    const auto context = default_context(w.device);
    const bool all = required_available == std::numeric_limits<std::size_t>::max();
    while (!w.prefill_regions.empty() &&
            (all || context->available_memory() < required_available)) {
        const auto& part = w.prefill_regions.back();
        const auto bytes = part.storage.nbytes();
        const auto used = loan.region_bytes(part.region);
        loan.remove(part.region);
        w.prefill_reclaimed_used_bytes += used;
        w.prefill_regions.pop_back();
        context->reclaim_idle_memory();
        std::cerr << "runtime_prefill_workspace_cache action=reclaim bytes="
            << bytes << " used_bytes=" << used << '\n';
    }
    context->reclaim_idle_memory();
}

void Cache::restore_workspace(std::size_t reserve_bytes, const tyloi::source::Source* source) {
    if (!data_->workspace) return;
    auto& w = *data_->workspace;
    if (!data_->kv) return;

    bool ssd = false;
    std::size_t transfer = 0;
    std::size_t streamed = 0;
    const auto expert_metrics = metrics();
    for (const auto& [name, value] : expert_metrics) {
        if (name == "ssd_expert_enabled") ssd = value != 0;
        if (name == "expert_decode_stage_budget_bytes") transfer = std::size_t(value);
        if (name == "ram_expert_payload_bytes" || name == "ssd_expert_payload_bytes")
            streamed += std::size_t(value);
    }
    if (!ssd) return;

    if (const auto* profile = env_lookup("TYLOINFER_PROFILE_SSD_EXPERTS");
            profile && profile[0] == '1' && source) {
        const auto io = source->file_read_stats();
        std::cerr << "runtime_model_io_stats boundary=prefill_end calls=" << io.calls
            << " logical_bytes=" << io.logical_bytes
            << " physical_bytes=" << io.physical_bytes
            << " read_ms=" << double(io.read_nanoseconds) / 1e6 << '\n';
        std::cerr << "runtime_moe_pipeline_stats boundary=prefill_end";
        for (const auto& [name, value] : expert_metrics)
            if (name == "expert_route_wait_ms" || name == "expert_plan_ms" ||
                    name == "expert_host_fetch_ms" ||
                    name == "expert_logical_transfer_bytes" ||
                    name == "ssd_expert_read_wait_ms")
                std::cerr << ' ' << name << '=' << value;
        std::cerr << '\n';
    }

    const auto existing = prefill_workspace_capacity();
    const auto decode = (std::size_t(1280) << 20) + transfer;
    const auto target = std::max(streamed,
        reserve_bytes > decode ? reserve_bytes - decode : std::size_t(0));
    if (existing >= target) return;

    const auto context = default_context(w.device);
    const auto available = context->available_memory();
    constexpr auto headroom = std::size_t(256) << 20;
    auto bytes = std::min(target - existing,
        available > headroom ? available - headroom : std::size_t(0));
    bytes = bytes / KvExpertLoan::page * KvExpertLoan::page;
    if (!bytes) return;

    ResidentAllocationScope resident;
    while (bytes) {
        const auto chunk = std::min(bytes, std::size_t(256) << 20);
        ::tyloi::DenseTensor storage;
        try {
            storage = make_storage(chunk);
        } catch (const std::exception& error) {
            if (!is_memory_pressure(error)) throw;
            break;
        }
        w.prefill_regions.reserve(w.prefill_regions.size() + 1);
        const auto region = data_->kv->loan->add(storage, static_cast<std::int64_t>(chunk),
            1, true, 1, true, true);
        w.prefill_regions.push_back({std::move(storage), region});
        bytes -= chunk;
    }
    const auto capacity = prefill_workspace_capacity();
    std::cerr << "runtime_prefill_workspace_cache action=lend bytes="
        << capacity - existing
        << " capacity_bytes=" << capacity
        << " reserve_bytes=" << reserve_bytes << '\n';
}

void Cache::append_workspace_metrics(
        std::vector<std::pair<std::string, double>>& metrics) const {
    std::size_t prefill_used = 0;
    std::uint64_t prefill_reclaimed_used = 0;
    if (data_->workspace) {
        const auto& w = *data_->workspace;
        for (const auto& part : w.prefill_regions)
            if (data_->kv) prefill_used += data_->kv->loan->region_bytes(part.region);
        prefill_reclaimed_used = w.prefill_reclaimed_used_bytes;
    }
    metrics.insert(metrics.end(), {
        {"prefill_workspace_expert_capacity_bytes", double(prefill_workspace_capacity())},
        {"prefill_workspace_expert_used_bytes", double(prefill_used)},
        {"prefill_workspace_expert_reclaimed_used_bytes", double(prefill_reclaimed_used)}});
    if (has_dense_projections()) {
        std::size_t borrowed = 0;
        for (const auto& loan : data_->borrowed_dense) borrowed += loan.host->bytes;
        metrics.emplace_back("dense_ram_weight_bytes", double(borrowed));
        metrics.emplace_back("dense_prefill_borrowed_bytes", double(data_->dense_bytes_borrowed));
        metrics.emplace_back("dense_decode_restored_bytes", double(data_->dense_bytes_restored));
    }
}

struct Loan::Impl {
    struct Backing {
        std::vector<std::shared_ptr<TensorStorage>> storage;
        std::optional<std::vector<std::pair<void*, std::size_t>>> writes{std::in_place};
        std::shared_ptr<RoutedWeightPool> pool;
        std::shared_ptr<const PrefillRouteJournal> route_hint;
        cuda::StreamHandle compute;
        ~Backing() {
            // Context can retain this owner after a failed live-tensor check.
            // Reopen admission only after its final consumer retires the loan.
            if (pool && !storage.empty()) try {
                const cuda::DeviceGuard device(compute.device_index());
                const cuda::StreamGuard stream(compute);
                const auto trace = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
                const auto started = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                pool->return_workspace(writes ? std::optional<WorkspaceRegions>{*writes} : std::nullopt,
                    writes ? route_hint.get() : nullptr);
                if (trace)
                    std::cerr << "runtime_prefill_loan_return regions=" << storage.size()
                              << " touched=" << (writes ? writes->size() : storage.size())
                              << " elapsed_ms=" << std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - started).count() << '\n';
            }
            catch (const std::exception& error) {
                std::cerr << "runtime_prefill_loan cleanup_error=" << error.what() << '\n';
            }
        }
    };
    Cache& weights;
    std::shared_ptr<MoeExpertCache> moe;
    std::shared_ptr<cuda::Context> context;
    cuda::StreamHandle compute;
    std::weak_ptr<Backing> backing;
};

Loan::Loan(Cache& cache) { cache.lend(*this); }

void Cache::lend(Loan& loan) {
    loan.impl_ = std::make_unique<Loan::Impl>(*this,
        moe_expert_cache_has_sources(data_->moe) ? data_->moe : nullptr);
}

Loan::Loan(Cache& cache, std::size_t bytes) : Loan(cache) { begin(bytes); }

Loan::~Loan() {
    if (!active_) return;
    try {
        finish();
    } catch (const std::exception& error) {
        if (impl_->context) impl_->context->retire_workspace_loan();
        std::cerr << "runtime_prefill_loan cleanup_error=" << error.what() << '\n';
    }
}

std::size_t Loan::begin(std::size_t bytes) {
    if (active_) throw std::logic_error("prefill workspace loan is already active");
    const auto& pools = impl_->weights.data_->routed_pools;
    const auto* option = cuda::env_lookup("TYLOINFER_PREFILL_BORROW");
    const bool force = option && std::string_view(option) == "force";
    if (bytes && (!pools.empty() || impl_->moe) && (!option || option[0] != '0')) {
        const auto device = mfq_current_cuda_device();
        const Device target(kCUDA, device);
        const auto context = cuda::default_context(device);
        const auto compute = cuda::current_stream(device);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(compute.stream(), &capture));
        if (capture != cudaStreamCaptureStatusNone || cuda::GraphAllocationPlan::warming()) return 0;
        if (!context->workspace_loan_active()) {
            if (!force && context->available_memory() >= bytes) return 0;
            context->reclaim_idle_memory();
            const auto available = context->available_memory();
            if (!force && available >= bytes) return 0;
            const auto required = bytes > available ? bytes - available : 1;
            const auto contiguous_demand = std::min(required, impl_->weights.prefill_budget(false).reserve_bytes);
            const auto lease = [&](const std::shared_ptr<RoutedWeightPool>& pool) {
                const auto trace = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
                const auto started = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                auto backing = std::make_shared<Impl::Backing>();
                backing->pool = pool;
                backing->compute = compute;
                backing->storage = pool->take_workspace(target, required);
                if (backing->storage.empty()) return std::size_t{0};
                const auto selected = trace ? std::chrono::steady_clock::now() : started;
                // Drain readers of the former cache image before making it writable.
                TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
                const auto drained = trace ? std::chrono::steady_clock::now() : started;
                std::vector<std::pair<void*, std::size_t>> regions;
                regions.reserve(backing->storage.size());
                for (const auto& storage : backing->storage) {
                    storage->record_stream(reinterpret_cast<std::uintptr_t>(compute.stream()), compute.lifetime());
                    regions.emplace_back(storage->base, storage->bytes);
                }
                context->begin_workspace_loan(regions, compute.stream(), backing);
                const auto contiguous = context->workspace_largest_available(compute.stream());
                if (contiguous < contiguous_demand) {
                    // A sum of small blocks cannot supply the projected
                    // staging arena. Return the untouched loan and reclaim
                    // ordinary workspace through the caller's admission.
                    context->end_workspace_loan();
                    if (trace)
                        std::cerr << "runtime_prefill_loan fragmented_bytes=" << contiguous
                                  << " required_bytes=" << contiguous_demand << '\n';
                    return std::size_t{0};
                }
                backing->writes.reset();
                impl_->context = context;
                impl_->compute = compute;
                impl_->backing = backing;
                if (trace)
                    std::cerr << "runtime_prefill_loan regions=" << regions.size()
                              << " bytes=" << context->workspace_available()
                              << " contiguous_bytes=" << contiguous
                              << " select_ms=" << std::chrono::duration<double, std::milli>(selected - started).count()
                              << " drain_ms=" << std::chrono::duration<double, std::milli>(drained - selected).count()
                              << " elapsed_ms=" << std::chrono::duration<double, std::milli>(
                                    std::chrono::steady_clock::now() - started).count() << '\n';
                return context->workspace_available();
            };
            if (!impl_->moe && pools.size() == 1) {
                const auto borrowed = lease(pools.front());
                if (borrowed) {
                    active_ = true;
                    return borrowed;
                }
                impl_->weights.workspace(bytes);
                return 0;
            }
            struct Lender {
                std::size_t capacity;
                std::shared_ptr<RoutedWeightPool> pool;
            };
            const auto packed = moe_prefill_workspace_budget(impl_->moe, true);
            std::vector<Lender> lenders;
            lenders.reserve(pools.size() + 1);
            for (const auto& pool : pools) lenders.push_back({pool->lendable_bytes(target), pool});
            lenders.push_back({packed.lendable_bytes, {}});
            std::sort(lenders.begin(), lenders.end(),
                [](const auto& left, const auto& right) { return left.capacity > right.capacity; });
            for (const auto& lender : lenders) {
                if (!lender.capacity) break;
                std::size_t borrowed = 0;
                if (const auto& pool = lender.pool) borrowed = lease(pool);
#if TYLOINFER_ENABLE_MFQ_COMPAT
                else borrowed = impl_->moe->begin_prefill_loan(bytes);
#endif
                if (borrowed) {
                    active_ = true;
                    return borrowed;
                }
            }
        }
    }
    impl_->weights.workspace(bytes);
    return 0;
}

std::size_t Loan::predictor(std::size_t bytes) {
    prepare_moe_decode_residency(impl_->moe);
    return begin(bytes + moe_prefill_transfer_bytes(impl_->moe, true));
}

std::size_t Loan::transfer_bytes() const {
    return moe_prefill_transfer_bytes(impl_->moe, false);
}

void Loan::suspend() {
    if (!active_) return;
    if (impl_->context) impl_->context->suspend_workspace_loan();
#if TYLOINFER_ENABLE_MFQ_COMPAT
    else impl_->moe->suspend_prefill_loan();
#endif
}
bool Loan::resume() {
    return active_ && impl_->context && impl_->context->resume_workspace_loan(
        cuda::current_stream(impl_->compute.device_index()).stream());
}

void Loan::set_route_hint(const std::shared_ptr<RoutedWeightPool>& pool,
        std::shared_ptr<const PrefillRouteJournal> hint) {
    if (const auto backing = impl_->backing.lock(); backing && backing->pool == pool)
        backing->route_hint = std::move(hint);
}

void Loan::finish() {
    if (!active_) return;
    if (impl_->context) {
        const MfqCudaGuard guard(impl_->compute.device_index());
        suspend();
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(impl_->compute.stream()));
        if (const auto backing = impl_->backing.lock())
            backing->writes = impl_->context->workspace_touched_regions();
        try {
            impl_->context->end_workspace_loan();
        } catch (...) {
            if (const auto backing = impl_->backing.lock()) backing->route_hint.reset();
            throw;
        }
        impl_->context.reset();
        impl_->compute = {};
        impl_->backing.reset();
    }
#if TYLOINFER_ENABLE_MFQ_COMPAT
    else impl_->moe->end_prefill_loan();
#endif
    active_ = false;
}

void Loan::finish(Tensor& output) {
    Tensor* slot = &output;
    finish(std::span<Tensor* const>(&slot, 1));
}

void Loan::finish(std::span<Tensor* const> outputs) {
    detach(outputs);
    finish();
}

void Loan::detach(std::span<Tensor* const> outputs) {
    for (std::size_t i = 0; i < outputs.size(); ++i) {
        if (!outputs[i]) throw std::invalid_argument("loan output slot is null");
        for (std::size_t j = 0; j < i; ++j)
            if (outputs[i] == outputs[j]) throw std::invalid_argument("duplicate loan output slot");
    }
    if (active_) {
        suspend();
        for (auto* output : outputs) {
            const auto* dense = output->representation<DenseTensor>();
            if (impl_->context && dense && dense->storage() &&
                    !impl_->context->owns_workspace_allocation(dense->storage()->base)) continue;
            *output = ops::clone(*output);
        }
    }
}

} // namespace tyloi::weights
