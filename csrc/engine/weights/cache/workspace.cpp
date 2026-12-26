#include "engine/weights/cache/workspace.h"

#include "engine/ops/ops.h"
#include "engine/weights/moe/residency/kv_expert_loan.h"
#include "engine/weights/cache/resources.h"
#include "engine/weights/cache/routed_pool.h"
#include "env.h"
#include "resident_allocations.h"
#include "engine/weights/source/source.h"
#include "engine/weights/source/owned.h"
#include "engine/backends/cuda/executor/graph/registry.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/native/tensor/tensor.h"
#include "engine/memory/host.h"
#include "engine/tensor/encoding/encoded.h"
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
#include <optional>
#include <stdexcept>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

namespace tyloi::weights {
using namespace tyloi::cuda;
struct Resident::Impl {
    explicit Impl(Kind kind) {
        if (kind == Kind::dense_weight)
            dense.emplace();
        else
            state.emplace();
    }
    std::optional<tyloi::cuda::ResidentAllocationScope> state;
    std::optional<tyloi::cuda::DenseWeightAllocationScope> dense;
};
Resident::Resident(Kind kind) : impl_(std::make_unique<Impl>(kind)) {}
Resident::~Resident() = default;
namespace {

bool is_memory_pressure(const std::exception& error) {
    const std::string message = error.what();
    return message.find("VRAM limit") != std::string::npos || message.find("out of memory") != std::string::npos;
}

::tyloi::DenseTensor make_storage(std::size_t bytes) {
    return ::tyloi::cuda::empty({static_cast<std::int64_t>(bytes)},
                                ::tyloi::TensorOptions().device(::tyloi::kCUDA).dtype(::tyloi::kUInt8));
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
    if (!impl_)
        return;
    if (auto owner = impl_->owner.lock()) {
        owner->loan->remove(impl_->region);
    }
    impl_.reset();
}
void KvRegion::advance(std::int64_t end) {
    if (impl_)
        if (auto owner = impl_->owner.lock())
            owner->loan->ensure(end);
}
void KvRegion::protect(std::int64_t end) {
    if (impl_)
        if (auto owner = impl_->owner.lock())
            owner->loan->protect(impl_->region, end);
}
std::size_t KvRegion::bytes() const {
    if (impl_)
        if (auto owner = impl_->owner.lock())
            return owner->loan->region_bytes(impl_->region);
    return 0;
}

Cache::Resources::Resources() = default;
Cache::Resources::~Resources() = default;
Cache::Cache() : data_(std::make_unique<Resources>()) {}
Cache::~Cache() { reset(); }

struct DenseWeightBackup {
    std::optional<cuda::HostBuffer> buffer;
    std::unique_ptr<source::OwnedRanges> file;
    std::size_t bytes = 0;
    std::size_t charged = 0;

    void allocate(std::size_t count) {
        buffer.emplace(count, true);
        bytes = count;
        cuda::charge_tensor_host_bytes(bytes);
        charged = bytes;
    }
    void save_file(const void* input, std::size_t count, cudaStream_t stream, const std::filesystem::path& directory) {
        auto backing = std::make_unique<source::OwnedRanges>(directory);
        cuda::HostBuffer staging(std::min(count, std::size_t(8) << 20), true);
        for (std::size_t offset = 0; offset < count;) {
            const auto size = std::min(count - offset, std::size_t(8) << 20);
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(staging.data(), static_cast<const std::byte*>(input) + offset, size,
                                                 cudaMemcpyDeviceToHost, stream));
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
            backing->append(static_cast<const std::byte*>(staging.data()), size);
            offset += size;
        }
        backing->seal();
        file = std::move(backing);
        bytes = count;
    }
    void restore(void* destination, cudaStream_t stream) const {
        if (buffer) {
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(destination, buffer->data(), bytes, cudaMemcpyHostToDevice, stream));
            return;
        }
        const auto read = file->reader();
        cuda::HostBuffer staging(std::min(bytes, std::size_t(8) << 20), true);
        for (std::size_t offset = 0; offset < bytes;) {
            const auto size = std::min(bytes - offset, std::size_t(8) << 20);
            read(offset, static_cast<std::byte*>(staging.data()), size);
            TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(static_cast<std::byte*>(destination) + offset, staging.data(), size,
                                                 cudaMemcpyHostToDevice, stream));
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
            offset += size;
        }
    }
    ~DenseWeightBackup() { cuda::tensor_host_bytes.fetch_sub(charged); }
};

namespace {
Tensor& dense_projection(DenseProjections& projections, std::size_t index) {
    return index ? projections.gate_up.at(index - 1) : projections.down;
}

const DenseTensor* lendable_image(const Tensor& weight, Device device, std::size_t buffer_index) {
    if (weight.device() != device || weight.implementation().use_count() != 1)
        return nullptr;
    if (!weight.representation<EncodedTensor>() && !weight.representation<DenseTensor>())
        return nullptr;
    const auto buffers = weight.buffers();
    if (buffer_index >= buffers.size() || !buffers[buffer_index] || !buffers[buffer_index]->defined())
        return nullptr;
    const auto* image = buffers[buffer_index];
    const auto& storage = image->storage();
    // Independent packed buffers keep the kernel layout and exclude shards or
    // subviews sharing backing with another projection.
    if (!image->is_contiguous() || image->byte_offset() || !storage || storage->device != device || !storage->bytes ||
        image->nbytes() != storage->bytes || storage.use_count() != 1)
        return nullptr;
    return image;
}

Tensor rebind_dense_projection(const Tensor& weight, std::size_t buffer_index, const DenseTensor& image) {
    if (weight.representation<DenseTensor>()) {
        if (buffer_index)
            throw std::out_of_range("dense weight buffer index");
        return Tensor(image);
    }
    if (const auto* encoded = weight.representation<EncodedTensor>()) {
        std::vector<DenseTensor> replacements;
        for (const auto* buffer : weight.buffers())
            replacements.push_back(*buffer);
        replacements.at(buffer_index) = image;
        return Tensor(encoded->with_buffers(replacements));
    }
    throw std::logic_error("dense weight image cannot be rebound");
}
} // namespace

void Cache::register_dense(const std::shared_ptr<DenseProjections>& projections) {
    if (!projections->down.is_cuda())
        return;
    data_->dense_projections.emplace_back(projections);
    observe_dense_projections(projections);
}

bool Cache::has_dense_projections() const noexcept { return !data_->dense_projections.empty(); }
bool Cache::has_borrowed_dense() const noexcept { return !data_->borrowed_dense.empty(); }
std::size_t Cache::borrowed_dense_bytes(Device device, std::uint64_t borrowed_after) const noexcept {
    std::size_t bytes = 0;
    for (const auto& loan : data_->borrowed_dense) {
        if (loan.borrowed_at <= borrowed_after || loan.device != device || loan.projections.expired())
            continue;
        const auto size = loan.host->bytes;
        bytes += std::min(size, std::numeric_limits<std::size_t>::max() - bytes);
    }
    return bytes;
}
std::uint64_t Cache::dense_bytes_borrowed() const noexcept { return data_->dense_bytes_borrowed; }

void Cache::borrow_dense(Device device, std::size_t required, std::size_t reserved_ram,
                         const std::function<void(std::size_t)>& reserve_ram,
                         const std::filesystem::path& paused_spill_directory) {
    if (!device.is_cuda() || !required || !has_dense_projections())
        return;
    const cuda::DeviceGuard guard(device.index);
    int can_map = 0;
    TYLOINFER_CUDA_CHECK(cudaDeviceGetAttribute(&can_map, cudaDevAttrCanMapHostMemory, device.index));
    if (!can_map)
        return;
    const auto context = cuda::default_context(device.index);
    const auto stream = cuda::current_stream(device.index).stream();
    cudaStreamCaptureStatus capture;
    TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
    if (capture != cudaStreamCaptureStatusNone || cuda::GraphAllocationPlan::warming())
        return;

    for (auto it = data_->dense_projections.rbegin(); it != data_->dense_projections.rend(); ++it) {
        const auto projections = it->lock();
        if (!projections)
            continue;
        for (std::size_t index = 0; index <= projections->gate_up.size(); ++index) {
            if (context->available_memory() >= required)
                return;
            auto& weight = dense_projection(*projections, index);
            const auto buffer_count = weight.buffers().size();
            for (std::size_t buffer_index = 0; buffer_index < buffer_count; ++buffer_index) {
                if (context->available_memory() >= required)
                    return;
                const auto* image = lendable_image(weight, device, buffer_index);
                if (!image)
                    continue;
                const auto bytes = image->nbytes();
                if (bytes > std::numeric_limits<std::size_t>::max() - reserved_ram)
                    continue;
                const auto room = [&] {
                    return cuda::routed_host_pinning_room(
                        device.index, sample_host_memory().headroom(data_->host_limit), reserved_ram);
                };
                if (paused_spill_directory.empty() || room() >= bytes)
                    reserve_ram(bytes + reserved_ram);
                const bool spill = room() < bytes;
                if (spill && paused_spill_directory.empty())
                    continue;
                std::shared_ptr<DenseWeightBackup> host;
                try {
                    void* address = nullptr;
                    host = cuda::make_graph_resource<DenseWeightBackup>();
                    if (spill) {
                        host->save_file(image->data_ptr(), bytes, stream, paused_spill_directory);
                    } else {
                        auto registration = cuda::try_host_registration();
                        if (!registration.owns_lock())
                            return;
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
                    // Paused owners cannot execute the unbacked file views.
                    storage->bytes = spill ? 0 : bytes;
                    storage->device = Device(kCPU);
                    storage->pinned = !spill;
                    auto mapped =
                        rebind_dense_projection(weight, buffer_index, DenseTensor(storage, image->view_descriptor()));
                    if (!spill) {
                        TYLOINFER_CUDA_CHECK(cudaMemcpyAsync(host->buffer->data(), image->data_ptr(), bytes,
                                                             cudaMemcpyDeviceToHost, stream));
                        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
                    }
                    const auto borrowed_at = data_->dense_bytes_borrowed + bytes;
                    data_->borrowed_dense.push_back(
                        {projections, index, buffer_index, device, std::move(host), borrowed_at});
                    weight = std::move(mapped);
                    data_->dense_bytes_borrowed = borrowed_at;
                    context->reclaim_idle_memory();
                } catch (const ResourceExhausted&) {
                    (void)cudaGetLastError();
                }
            }
        }
    }
}

void Cache::restore_dense(Device device, std::size_t reserve, std::uint64_t borrowed_after) {
    if (!device.is_cuda() || !has_borrowed_dense())
        return;
    const cuda::DeviceGuard guard(device.index);
    const auto context = cuda::default_context(device.index);
    context->reclaim_idle_memory();
    const bool trace_return = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_MEMORY", false);
    const auto report_return = [&](const char* phase) {
        if (!trace_return)
            return;
        const auto [pool_used, pool_reserved] = context->pool_memory_stats();
        std::fprintf(stderr,
                     "dense_return phase=%s available=%zu local=%zu owned=%zu pool_used=%llu pool_reserved=%llu "
                     "ordinary_idle=%zu borrowed=%zu reserve=%zu\n",
                     phase, context->available_memory(), context->local_memory_usage(),
                     context->memory_stats().allocated, static_cast<unsigned long long>(pool_used),
                     static_cast<unsigned long long>(pool_reserved), context->reusable_workspace_bytes(),
                     borrowed_dense_bytes(device, borrowed_after), reserve);
    };
    report_return("begin");
    const auto stream = cuda::current_stream(device.index).stream();
    auto& loans = data_->borrowed_dense;
    std::erase_if(loans, [](const auto& loan) { return loan.projections.expired(); });
    struct Return {
        std::size_t loan_index;
        std::shared_ptr<DenseProjections> projections;
        DenseTensor image;
        Tensor weight;
    };
    std::vector<Return> ready;
    ready.reserve(loans.size());
    for (std::size_t i = 0; i < loans.size(); ++i) {
        const auto& loan = loans[i];
        auto projections = loan.projections.lock();
        if (!projections || device != loan.device || loan.borrowed_at <= borrowed_after)
            continue;
        const auto bytes = loan.host->bytes;
        const auto available = context->available_memory();
        const auto free = available - std::min(available, reserve);
        // Charged scratch pages can accept a returned weight without growing
        // the pool. The allocation still has to leave the requested reserve.
        const bool reuse_dense = bytes > free && bytes - free <= cuda::reusable_dense_weight_bytes(device.index);
        const bool reuse_workspace =
            bytes > free && !reuse_dense && bytes - free <= context->reusable_workspace_bytes();
        if (available < reserve || (bytes > free && !reuse_dense && !reuse_workspace))
            continue;
        try {
            const cuda::DenseWeightAllocationScope residency(!reuse_workspace);
            auto image = cuda::empty({static_cast<std::int64_t>(bytes)}, TensorOptions{}.device(device).dtype(kUInt8));
            if (context->available_memory() < reserve) {
                image = {};
                context->reclaim_idle_memory();
                continue;
            }
            const auto* weight = &dense_projection(*projections, loan.index);
            // Compose multiple returned buffers of one projection before publishing.
            for (auto previous = ready.rbegin(); previous != ready.rend(); ++previous)
                if (previous->projections == projections && loans[previous->loan_index].index == loan.index) {
                    weight = &previous->weight;
                    break;
                }
            auto restored = rebind_dense_projection(
                *weight, loan.buffer_index,
                DenseTensor(image.storage(), weight->buffers().at(loan.buffer_index)->view_descriptor()));
            ready.push_back({i, std::move(projections), std::move(image), std::move(restored)});
        } catch (const ResourceExhausted&) {
            (void)cudaGetLastError();
            context->reclaim_idle_memory();
        } catch (const std::runtime_error& error) {
            if (!is_memory_pressure(error))
                throw;
        }
    }
    if (!ready.empty()) {
        try {
            for (const auto& entry : ready) {
                const auto& host = *loans[entry.loan_index].host;
                host.restore(entry.image.data_ptr(), stream);
            }
            TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(stream));
            context->check_memory_limit(reserve);
        } catch (const ResourceExhausted&) {
            (void)cudaGetLastError();
            ready.clear();
            context->reclaim_idle_memory();
        } catch (...) {
            (void)cudaStreamSynchronize(stream);
            throw;
        }
        // Publish only after the complete batch is ready. The original RAM
        // images remain readable until this synchronization point.
        for (auto& entry : ready) {
            const auto& loan = loans[entry.loan_index];
            dense_projection(*entry.projections, loan.index) = std::move(entry.weight);
            data_->dense_bytes_restored += loan.host->bytes;
        }
        for (auto it = ready.rbegin(); it != ready.rend(); ++it) {
            loans.erase(loans.begin() + it->loan_index);
        }
    }
    report_return("end");
}

void Cache::prepare_kv() {
    if (!data_->kv)
        data_->kv = std::make_shared<KvLoanState>();
}

KvRegion Cache::lend_kv(const Tensor& backing, std::int64_t capacity, std::size_t row_bytes, bool prefix,
                        std::int64_t ratio) {
    KvRegion result;
    if (!data_->kv)
        return result;
    auto impl = std::make_unique<KvRegion::Impl>();
    impl->owner = data_->kv;
    impl->region = data_->kv->loan->add(backing.dense(), capacity, row_bytes, prefix, ratio);
    result.impl_ = std::move(impl);
    return result;
}

KvRegion Cache::lend_kv(const Tensor& arena) {
    KvRegion result;
    if (!data_->kv)
        return result;
    auto impl = std::make_unique<KvRegion::Impl>();
    impl->owner = data_->kv;
    const auto& dense = arena.dense();
    impl->region = data_->kv->loan->add(dense, static_cast<std::int64_t>(dense.nbytes()), 1, false, 1, true);
    result.impl_ = std::move(impl);
    return result;
}

void Cache::commit_kv() {
    // KV arenas retain their own views; shared expert pools lend storage
    // through Loan rather than retaining mutable KV pages.
}
void Cache::protect_kv(std::int64_t end) {
    if (data_->kv)
        data_->kv->loan->ensure(end);
}
Cache::KvMetrics Cache::kv_metrics() const {
    if (!data_->kv)
        return {};
    const auto& loan = *data_->kv->loan;
    return {loan.bytes() - loan.external_bytes(), loan.hits(), loan.lookup_us()};
}
void Cache::bind(engine::Budget& budget, Device device, bool predictor) {
    // Budget already owns the shared cache and admits each concrete loan.
}
void Cache::unbind() noexcept {}
void Cache::retire_decode() { finish_exchange(); }

void Cache::clear_workspace() noexcept {
    if (!data_->workspace)
        return;
    try {
        release_workspace();
    } catch (const std::exception& error) {
        std::cerr << "runtime_mtp_workspace_cache cleanup_error=" << error.what() << '\n';
    } catch (...) {
        std::cerr << "runtime_mtp_workspace_cache cleanup_error=unknown\n";
    }
    data_->workspace.reset();
}

std::size_t Cache::prefill_workspace_capacity() const noexcept {
    std::size_t bytes = 0;
    if (data_->workspace)
        for (const auto& part : data_->workspace->prefill_regions)
            bytes += part.storage.nbytes();
    return bytes;
}

void Cache::release_workspace(std::size_t required_available, const char* reason) {
    if (!data_->workspace || data_->workspace->prefill_regions.empty())
        return;
    auto& w = *data_->workspace;
    auto& loan = *data_->kv->loan;
    if (reason) {
        const auto context = default_context(w.device);
        std::cerr << "runtime_workspace_cache_reclaim reason=" << reason << " requested_bytes=" << required_available
                  << " available_bytes=" << context->available_memory() << '\n';
    }

    finish_exchange();
    TYLOINFER_CUDA_CHECK(cudaDeviceSynchronize());
    const auto context = default_context(w.device);
    const bool all = required_available == std::numeric_limits<std::size_t>::max();
    while (!w.prefill_regions.empty() && (all || context->available_memory() < required_available)) {
        const auto& part = w.prefill_regions.back();
        const auto bytes = part.storage.nbytes();
        const auto used = loan.region_bytes(part.region);
        loan.remove(part.region);
        w.prefill_reclaimed_used_bytes += used;
        w.prefill_regions.pop_back();
        context->reclaim_idle_memory();
        std::cerr << "runtime_prefill_workspace_cache action=reclaim bytes=" << bytes << " used_bytes=" << used << '\n';
    }
    context->reclaim_idle_memory();
}

void Cache::restore_workspace(std::size_t reserve_bytes, const tyloi::source::Source* source) {
    if (!data_->workspace)
        return;
    auto& w = *data_->workspace;
    if (!data_->kv)
        return;

    bool ssd = false;
    std::size_t transfer = 0;
    std::size_t streamed = 0;
    const auto expert_metrics = metrics();
    for (const auto& [name, value] : expert_metrics) {
        if (name == "ssd_expert_enabled")
            ssd = value != 0;
        if (name == "expert_decode_stage_budget_bytes")
            transfer = std::size_t(value);
        if (name == "ram_expert_payload_bytes" || name == "ssd_expert_payload_bytes")
            streamed += std::size_t(value);
    }
    if (!ssd)
        return;

    if (const auto* profile = env_lookup("TYLOINFER_PROFILE_SSD_EXPERTS"); profile && profile[0] == '1' && source) {
        const auto io = source->file_read_stats();
        std::cerr << "runtime_model_io_stats boundary=prefill_end calls=" << io.calls
                  << " logical_bytes=" << io.logical_bytes << " physical_bytes=" << io.physical_bytes
                  << " read_ms=" << double(io.read_nanoseconds) / 1e6 << '\n';
        std::cerr << "runtime_moe_pipeline_stats boundary=prefill_end";
        for (const auto& [name, value] : expert_metrics)
            if (name == "expert_route_wait_ms" || name == "expert_plan_ms" || name == "expert_host_fetch_ms" ||
                name == "expert_logical_transfer_bytes" || name == "ssd_expert_read_wait_ms")
                std::cerr << ' ' << name << '=' << value;
        std::cerr << '\n';
    }

    const auto existing = prefill_workspace_capacity();
    const auto decode = (std::size_t(1280) << 20) + transfer;
    const auto target = std::max(streamed, reserve_bytes > decode ? reserve_bytes - decode : std::size_t(0));
    if (existing >= target)
        return;

    const auto context = default_context(w.device);
    const auto available = context->available_memory();
    constexpr auto headroom = std::size_t(256) << 20;
    auto bytes = std::min(target - existing, available > headroom ? available - headroom : std::size_t(0));
    bytes = bytes / KvExpertLoan::page * KvExpertLoan::page;
    if (!bytes)
        return;

    ResidentAllocationScope resident;
    while (bytes) {
        const auto chunk = std::min(bytes, std::size_t(256) << 20);
        ::tyloi::DenseTensor storage;
        try {
            storage = make_storage(chunk);
        } catch (const std::exception& error) {
            if (!is_memory_pressure(error))
                throw;
            break;
        }
        w.prefill_regions.reserve(w.prefill_regions.size() + 1);
        const auto region = data_->kv->loan->add(storage, static_cast<std::int64_t>(chunk), 1, true, 1, true, true);
        w.prefill_regions.push_back({std::move(storage), region});
        bytes -= chunk;
    }
    const auto capacity = prefill_workspace_capacity();
    std::cerr << "runtime_prefill_workspace_cache action=lend bytes=" << capacity - existing
              << " capacity_bytes=" << capacity << " reserve_bytes=" << reserve_bytes << '\n';
}

void Cache::append_workspace_metrics(std::vector<std::pair<std::string, double>>& metrics) const {
    std::size_t prefill_used = 0;
    std::uint64_t prefill_reclaimed_used = 0;
    if (data_->workspace) {
        const auto& w = *data_->workspace;
        for (const auto& part : w.prefill_regions)
            if (data_->kv)
                prefill_used += data_->kv->loan->region_bytes(part.region);
        prefill_reclaimed_used = w.prefill_reclaimed_used_bytes;
    }
    metrics.insert(metrics.end(), {{"prefill_workspace_expert_capacity_bytes", double(prefill_workspace_capacity())},
                                   {"prefill_workspace_expert_used_bytes", double(prefill_used)},
                                   {"prefill_workspace_expert_reclaimed_used_bytes", double(prefill_reclaimed_used)}});
    if (has_dense_projections()) {
        std::size_t borrowed = 0, spilled = 0;
        for (const auto& loan : data_->borrowed_dense) {
            if (loan.host->file)
                spilled += loan.host->bytes;
            else
                borrowed += loan.host->bytes;
        }
        metrics.emplace_back("dense_ram_weight_bytes", double(borrowed));
        metrics.emplace_back("dense_spilled_weight_bytes", double(spilled));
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
            if (pool && !storage.empty())
                try {
                    const cuda::DeviceGuard device(compute.device_index());
                    const cuda::StreamGuard stream(compute);
                    const auto trace = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
                    const auto started =
                        trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                    pool->return_workspace(writes ? std::optional<WorkspaceRegions>{*writes} : std::nullopt,
                                           writes ? route_hint.get() : nullptr);
                    if (trace)
                        std::cerr << "runtime_prefill_loan_return regions=" << storage.size()
                                  << " touched=" << (writes ? writes->size() : storage.size()) << " elapsed_ms="
                                  << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() -
                                                                               started)
                                         .count()
                                  << '\n';
                } catch (const std::exception& error) {
                    std::cerr << "runtime_prefill_loan cleanup_error=" << error.what() << '\n';
                }
        }
    };
    Cache& weights;
    std::shared_ptr<cuda::Context> context;
    cuda::StreamHandle compute;
    std::weak_ptr<Backing> backing;
};

Loan::Loan(Cache& cache) { cache.lend(*this); }

void Cache::lend(Loan& loan) { loan.impl_ = std::make_unique<Loan::Impl>(*this); }

Loan::Loan(Cache& cache, std::size_t bytes) : Loan(cache) { begin(bytes); }

Loan::~Loan() {
    if (!active_)
        return;
    try {
        finish();
    } catch (const std::exception& error) {
        if (impl_->context)
            impl_->context->retire_workspace_loan();
        std::cerr << "runtime_prefill_loan cleanup_error=" << error.what() << '\n';
    }
}

std::size_t Loan::begin(std::size_t bytes, bool preserve_residency, std::size_t contiguous_bytes) {
    if (active_)
        throw std::logic_error("prefill workspace loan is already active");
    const auto& pools = impl_->weights.data_->routed_pools;
    const auto* option = preserve_residency ? nullptr : cuda::env_lookup("TYLOINFER_PREFILL_BORROW");
    const bool force = option && std::string_view(option) == "force";
    if (bytes && !pools.empty() && (!option || option[0] != '0')) {
        const auto device = mfq_current_cuda_device();
        const Device target(kCUDA, device);
        const auto context = cuda::default_context(device);
        const auto compute = cuda::current_stream(device);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_CUDA_CHECK(cudaStreamIsCapturing(compute.stream(), &capture));
        if (capture != cudaStreamCaptureStatusNone || cuda::GraphAllocationPlan::warming())
            return 0;
        if (!context->workspace_loan_active()) {
            if (!force && context->available_memory() >= bytes)
                return 0;
            context->reclaim_idle_memory();
            const auto available = context->available_memory();
            if (!force && available >= bytes)
                return 0;
            const auto required = bytes > available ? bytes - available : 1;
            const auto contiguous_demand = contiguous_bytes ? std::min(required, contiguous_bytes)
                                           : preserve_residency
                                               ? required
                                               : std::min(required, impl_->weights.prefill_budget(false).reserve_bytes);
            const auto lease = [&](const std::shared_ptr<RoutedWeightPool>& pool) {
                const auto trace = cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false);
                const auto started = trace ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                auto backing = std::make_shared<Impl::Backing>();
                backing->pool = pool;
                backing->compute = compute;
                backing->storage = pool->take_workspace(target, required);
                if (backing->storage.empty())
                    return std::size_t{0};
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
                    std::cerr
                        << "runtime_prefill_loan regions=" << regions.size()
                        << " bytes=" << context->workspace_available() << " contiguous_bytes=" << contiguous
                        << " select_ms=" << std::chrono::duration<double, std::milli>(selected - started).count()
                        << " drain_ms=" << std::chrono::duration<double, std::milli>(drained - selected).count()
                        << " elapsed_ms="
                        << std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count()
                        << '\n';
                return context->workspace_available();
            };
            if (pools.size() == 1) {
                const auto borrowed = lease(pools.front());
                if (borrowed) {
                    active_ = true;
                    return borrowed;
                }
                if (!preserve_residency)
                    impl_->weights.workspace(bytes);
                return 0;
            }
            struct Lender {
                std::size_t capacity;
                std::shared_ptr<RoutedWeightPool> pool;
            };
            std::vector<Lender> lenders;
            lenders.reserve(pools.size());
            for (const auto& pool : pools)
                lenders.push_back({pool->lendable_bytes(target), pool});
            std::sort(lenders.begin(), lenders.end(),
                      [](const auto& left, const auto& right) { return left.capacity > right.capacity; });
            for (const auto& lender : lenders) {
                if (!lender.capacity)
                    break;
                const auto borrowed = lease(lender.pool);
                if (borrowed) {
                    active_ = true;
                    return borrowed;
                }
            }
        }
    }
    if (!preserve_residency)
        impl_->weights.workspace(bytes);
    return 0;
}

std::size_t Loan::predictor(std::size_t bytes) { return begin(bytes); }

std::size_t Loan::transfer_bytes() const { return 0; }

void Loan::suspend() {
    if (!active_)
        return;
    if (impl_->context)
        impl_->context->suspend_workspace_loan();
}
bool Loan::resume() {
    return active_ && impl_->context &&
           impl_->context->resume_workspace_loan(cuda::current_stream(impl_->compute.device_index()).stream());
}

void Loan::transfer_to_current(bool transient_resident) {
    if (!active_ || !impl_->context)
        return;
    const auto device = impl_->compute.device_index();
    const auto target = cuda::default_context(device);
    const auto stream = cuda::current_stream(device);
    if (target == impl_->context)
        return;
    TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(impl_->compute.stream()));
    impl_->context->transfer_workspace_loan(*target, stream.stream(), transient_resident);
    impl_->context = target;
    impl_->compute = stream;
}

void Loan::set_route_hint(const std::shared_ptr<RoutedWeightPool>& pool,
                          std::shared_ptr<const PrefillRouteJournal> hint) {
    if (const auto backing = impl_->backing.lock(); backing && backing->pool == pool)
        backing->route_hint = std::move(hint);
}

void Loan::finish() {
    if (!active_)
        return;
    if (impl_->context) {
        const MfqCudaGuard guard(impl_->compute.device_index());
        suspend();
        TYLOINFER_CUDA_CHECK(cudaStreamSynchronize(impl_->compute.stream()));
        if (const auto backing = impl_->backing.lock())
            backing->writes = impl_->context->workspace_touched_regions();
        try {
            impl_->context->end_workspace_loan();
        } catch (...) {
            if (const auto backing = impl_->backing.lock())
                backing->route_hint.reset();
            throw;
        }
        impl_->context.reset();
        impl_->compute = {};
        impl_->backing.reset();
    }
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
        if (!outputs[i])
            throw std::invalid_argument("loan output slot is null");
        for (std::size_t j = 0; j < i; ++j)
            if (outputs[i] == outputs[j])
                throw std::invalid_argument("duplicate loan output slot");
    }
    if (active_) {
        suspend();
        for (auto* output : outputs) {
            const auto* dense = output->representation<DenseTensor>();
            if (impl_->context && dense && dense->storage() &&
                !impl_->context->owns_workspace_allocation(dense->storage()->base))
                continue;
            *output = ops::clone(*output);
        }
    }
}

} // namespace tyloi::weights
