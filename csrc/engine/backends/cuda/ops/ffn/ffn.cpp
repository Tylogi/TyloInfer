#include "engine/ops/ffn.h"

#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/graph/routed_resident.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/dma_batch.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/ops/ffn/options.h"
#include "engine/backends/cuda/kernels/projection/gguf/routes/expert_copy.h"
#include "engine/backends/cuda/ops/ffn/experts/launch.h"
#include "engine/backends/cuda/ops/ffn/experts/moe.h"
#include "engine/backends/cuda/ops/ffn/graph.h"
#include "engine/backends/cuda/ops/gguf/projection.h"
#include "engine/backends/cuda/kernels/projection/gguf/input.h"
#include "engine/backends/cuda/kernels/projection/gguf/linear.h"
#include "engine/backends/cuda/ops/projection/projection.h"
#include "engine/backends/cuda/ops/tensor.h"
#include "engine/weights/cache/ggml.h"
#include "engine/weights/cache/routed_storage.h"
#include "engine/weights/moe/batch_internal.h"
#include "engine/weights/moe/ggml_bank.h"
#include "engine/weights/moe/routed_groups.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <cassert>
#include <climits>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <limits>
#include <map>
#include <optional>
#include <span>
#include <stdexcept>
#include <utility>
#include <vector>

namespace tyloi::cuda {

void RoutedGraphRequirements::add(Device device, std::size_t bytes, std::size_t count) {
    constexpr auto maximum = std::numeric_limits<std::size_t>::max();
    if (count && bytes > maximum / count) throw std::overflow_error("routed graph storage overflows");
    bytes *= count;
    if (!bytes) return;
    const auto entry = std::ranges::find_if(tables, [device](const auto& item) { return item.first == device; });
    if (entry == tables.end()) tables.emplace_back(device, bytes);
    else {
        if (bytes > maximum - entry->second) throw std::overflow_error("routed graph storage overflows");
        entry->second += bytes;
    }
        }
bool routed_graph_requirements(std::span<const Tensor> gate_up, const Tensor& down,
        Device device, std::int64_t rows, std::int64_t routes, std::size_t tiles,
        RoutedGraphRequirements* result) {
    if (!down || !device.is_cuda() || gate_up.empty() || gate_up.size() > 2 ||
            rows <= 0 || routes <= 0 || rows > INT_MAX / routes || !tiles) return false;
    if (gate_up.size() == 2) {
        const auto packed = ::tq_banks(gate_up[0], gate_up[1], down);
        if (packed.down) {
            if (!packed.gate || !packed.up || !packed.slices.empty() || !tq_graph_supports_tokens(rows))
                return false;
            if (result) packed.graph_requirements(device, rows, routes, tiles, *result);
            return true;
        }
    }
    if (!down.representation<GgmlExpertBank>()) {
        const auto resident = [device](const Tensor& value) {
            const auto* weight = value.representation<DenseTensor>();
            return weight && weight->defined() && weight->device() == device;
        };
        return resident(down) && std::ranges::all_of(gate_up, resident);
    }
    if (routes > 16 || rows > 32) return false;
    const auto count = gate_up.size() + 1;
    const std::array<const Tensor*, 3> projection_weights{
        &gate_up.front(), gate_up.size() == 2 ? &gate_up.back() : &down, &down};
    std::array<const GgmlExpertBank*, 3> banks{};
    for (std::size_t role = 0; role < count; ++role) {
        banks[role] = projection_weights[role]->representation<GgmlExpertBank>();
        if (!banks[role] || banks[role]->device() != device || !gguf::supports_indexed_routed(banks[role]->image))
            return false;
    }
    if (!result) return true;

    const auto slots = rows * routes;
    RoutedGraphRequirements layer;
    for (const auto* bank : std::span{banks}.first(count)) {
        if (bank->resident_addresses.defined()) continue;
        layer.add(device, weights::ggml_upload_stride(bank->expert_bytes),
            static_cast<std::size_t>(std::min<std::int64_t>(bank->experts, slots)));
        const auto bytes = std::size_t(bank->experts) * sizeof(std::uint64_t);
        result->add(device, bytes, tiles);
        result->add(Device(kCPU), bytes, tiles);
    }
    if (layer.tables.empty()) return true;
    result->peak_images = std::max(result->peak_images, layer.tables.front().second);
    const auto host = Device(kCPU);
    result->add(host, std::size_t(slots) * sizeof(std::int32_t), tiles);
    const auto packet_bytes = gguf::expert_copy_bytes(
        gguf::expert_copy_descriptors(options::moe_direct_ram(), std::size_t(slots), gate_up.size()));
    result->add(host, 2 * packet_bytes, tiles);
    result->add(device, packet_bytes, tiles);
    if (gguf::indexed_resident_overlap(std::span{banks}.first(count), rows, routes)) {
        const auto experts = std::size_t(banks[0]->experts);
        const auto bytes = count * experts * sizeof(std::uint64_t);
        const auto readiness = (bytes + experts + 7) & ~std::size_t{7};
        result->add(host, readiness + (rows == 1 ? experts * sizeof(std::uint64_t) : 0), tiles);
        result->add(device, bytes, tiles);
        if (rows == 1) result->add(device,
            2 * (std::size_t(routes) + 1) * sizeof(gguf::RouteGroup) + 2 * sizeof(std::uint32_t), tiles);
    }
    for (const auto& [target, bytes] : DecodeWindow::fixed_growth(device, false, false, 2))
        result->add(target, bytes, tiles);
    return true;
}

} // namespace tyloi::cuda

namespace tyloi::ops {
namespace {

using DenseTensor = ::tyloi::DenseTensor;

struct ExpertCopyPhase {
    std::size_t capacity;
    DenseTensor packet;
    const std::uint64_t* mapped = nullptr;
    cuda::Event done;
    std::vector<cuda::DmaCopy> copies;
    std::vector<HostCopy> packing;

    ExpertCopyPhase(const TensorOptions& host_options, std::size_t descriptors)
        : capacity(descriptors),
          packet(cuda::empty({static_cast<std::int64_t>(cuda::gguf::expert_copy_bytes(capacity)
                / sizeof(std::uint64_t))}, host_options.dtype(kInt64))) {
        void* device_pointer = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&device_pointer, packet.data_ptr(), 0));
        mapped = static_cast<const std::uint64_t*>(device_pointer);
        copies.reserve(capacity);
    }

    void reset() {
        std::fill_n(packet.data_ptr<std::uint64_t>(), 4, 0);
        copies.clear();
        packing.clear();
    }

    void cancel() {
        auto* flag = static_cast<std::uint32_t*>(packet.data_ptr()) + 4;
        std::atomic_ref<std::uint32_t>(*flag).store(1, std::memory_order_release);
    }

    void append(const void* mapped_source, void* destination, std::size_t bytes, const void* host_source) {
        if (!bytes) return;
        auto* plan = packet.data_ptr<std::uint64_t>();
        if (plan[0] >= capacity) throw std::logic_error("GGUF graph copy plan exceeded its capacity");
        auto* entry = plan + 4 + 4 * plan[0]++;
        entry[0] = reinterpret_cast<std::uintptr_t>(destination);
        entry[1] = reinterpret_cast<std::uintptr_t>(mapped_source);
        entry[2] = plan[1];
        entry[3] = bytes;
        plan[1] += (bytes + 15) & ~std::uint64_t(15);
        copies.push_back({destination, host_source, bytes});
    }

    void submit(cuda::DecodeWindow& window, cuda::DecodeWindow::Signal& ready,
                int device, int native_mode, bool transfer_signal,
                std::span<const weights::PreparedExperts> projections) {
        const bool dependencies = std::any_of(projections.begin(), projections.end(),
            [](const auto& projection) { return projection.uploads_pending(); });
        if (copies.empty() && !dependencies) {
            ready.publish(true);
            return;
        }
        const auto scope = window.transfer_scope();
        const auto* packet_data = packet.data_ptr<std::uint64_t>();
        const auto stream = cuda::current_stream(device).stream();
        std::size_t descriptor = 0;
        const auto submitted = weights::submit_routed_copies(copies, stream, native_mode,
            [&](const void*, std::size_t) {
                // DMA validates aliases in submission order.
                return static_cast<CUdeviceptr>(packet_data[4 + 4 * descriptor++ + 1]);
            });
        if (!copies.empty() && cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
            static std::atomic<unsigned> reported{0};
            const unsigned mode = submitted ? 2 : 1;
            if (!(reported.fetch_or(mode, std::memory_order_relaxed) & mode))
                std::fprintf(stderr, "native_routed_upload actual_match=1 driver_batch=%d copy_ranges=%zu\n",
                    int(submitted), copies.size());
        }
        // Cold copies use independent slots and can start while a resident
        // admission is still uploading. The graph needs both before it reads.
        for (const auto& projection : projections) projection.wait();
        // The graph consumes a packet after its transfer stream publishes completion.
        ready.publish(false, transfer_signal);
    }

    void record(const cuda::DecodeWindow::Signal& ready, const DenseTensor& plan,
                const DenseTensor& routed_ids, std::int64_t experts, const std::uint8_t* resident,
                const std::uint64_t* mapped_addresses, std::uint64_t* addresses, int tables,
                int blocks, int threads, cudaStream_t stream) {
        cuda::gguf::StreamPlanSnapshot snapshot;
        snapshot.ready = ready.admission_flag();
        snapshot.mapped = mapped;
        snapshot.cancelled = reinterpret_cast<const std::uint32_t*>(mapped + 2);
        snapshot.snapshot = plan.data_ptr();
        snapshot.capacity = static_cast<decltype(snapshot.capacity)>(capacity);
        snapshot.ids32 = routed_ids.data_ptr<std::int32_t>();
        snapshot.selected_slots = routed_ids.numel();
        snapshot.experts = experts;
        snapshot.mapped_addresses = mapped_addresses;
        snapshot.addresses = addresses;
        snapshot.address_tables = tables;
        if (resident) {
            cuda::gguf::ResidentStreamPlan bypass;
            bypass.expert_ready = resident;
            cuda::gguf::snapshot_stream_plan(snapshot, bypass, stream);
        } else {
            cuda::gguf::snapshot_stream_plan(snapshot, stream);
        }
        cuda::moe_copy_mapped(plan.data_ptr(), static_cast<const std::uint32_t*>(plan.data_ptr()) + 4,
            blocks, threads, stream);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
        done.record(stream);
    }

};

struct ExpertCopyStream {
    cuda::StreamHandle owner;
    std::shared_ptr<void> pool;
    DenseTensor plan;
    int blocks = 0, threads = 0;
    int native_mode = 0;
    bool use_dma = false;
    bool transfer_signal = false;
    const bool direct_sources = cuda::options::moe_direct_ram();

    ExpertCopyStream(const DenseTensor& ids, const cuda::DecodeWindow::Signal& signal) {
        const auto* requested = cuda::env_lookup("TYLOINFER_GGUF_DECODE_DMA");
        const auto* write = cuda::env_lookup("TYLOINFER_GGUF_DECODE_DMA_SIGNAL");
        // The replay can already be waiting for this layer when the host
        // publishes the transfer. Captured copies avoid a competing driver
        // submission from that host callback.
        if (requested && requested[0] == '1') {
            native_mode = weights::routed_dma_mode();
            transfer_signal = (!write || write[0] != '0') && signal.probe_transfer_signal();
            use_dma = true;
        }
        if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false))
            std::fprintf(stderr, "native_routed_transfer actual_match=1 rows=%lld dma=%d stream_signal=%d registered_sources=%d\n",
                static_cast<long long>(ids.size(0)), int(use_dma), int(transfer_signal), int(direct_sources));
        if (use_dma) return;
        const auto device = ids.get_device();
        auto stream = std::make_shared<cuda::Stream>(device);
        owner = cuda::StreamHandle(device, stream->get(), stream);
        TYLOINFER_NATIVE_CUDA_CHECK(cuda::moe_mapped_copy_launch_geometry(&blocks, &threads));
        int multiprocessors = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(
            &multiprocessors, cudaDevAttrMultiProcessorCount, device));
        // Reserve execution capacity for the concurrent expert projections.
        blocks = std::min(blocks, multiprocessors);
        threads = std::min(threads, 128);
    }

    void reserve_plan(const DenseTensor& ids, std::size_t descriptors) {
        const auto words = static_cast<std::int64_t>(cuda::gguf::expert_copy_bytes(descriptors)
            / sizeof(std::uint64_t));
        if (!use_dma && (!plan.defined() || plan.numel() < words))
            plan = cuda::empty({words}, ids.options().dtype(kInt64));
    }
};

struct ExpertWorkspace {
    std::array<weights::PreparedExperts, 3> images;
    std::optional<ExpertCopyStream> copy;

    void clear_images() noexcept {
        for (auto& image : images) image.clear();
    }
};

struct IndexedExperts {
    std::array<const GgmlExpertBank*, 3> banks{};
    std::array<DenseTensor, 3> addresses, host_addresses;
    DenseTensor host_ids;
    std::int32_t* mapped_ids = nullptr;
    std::array<std::uint64_t*, 3> mapped_addresses{};
    bool capturing = false, paired_address_table = false, shared_graph_cache = false;
    std::unique_ptr<cuda::DecodeWindow::Signal> gate_up_ready, down_ready;
    std::optional<ExpertCopyPhase> gate_up_copy, down_copy;
    std::optional<cuda::Event> copy_start;
    std::array<DenseTensor, 3> resident_addresses;
    std::array<DenseTensor, 2> split_groups;
    DenseTensor split_masks;
    std::optional<cuda::RoutedGraphResident> resident_table;
    std::shared_ptr<ExpertWorkspace> workspace;
    cuda::RoutedGraphWorkspace* replay = nullptr;
    std::array<std::int64_t, 4> offsets{};
    std::vector<std::int64_t> route_ids, selected, resident_routes;
    std::size_t count = 0;
    int row_offset = 0, row_total = 0;

    bool uses_staging() const { return bool(gate_up_ready); }

    std::shared_ptr<void> retain_residency() {
        auto* cache = banks[0]->cache.get();
        auto lease = replay->retain(*cache);
        if (resident_table) {
            cache->refresh_resident(banks, resident_table->views<std::uint64_t>(), resident_table->snapshot);
            resident_table->publish_uploads();
        }
        return lease;
    }

    void select_routes(bool replay) {
        // The next route publication follows the previous layer's last expert read.
        workspace->clear_images();
        const auto* ids = host_ids.data_ptr<std::int32_t>();
        route_ids.assign(ids, ids + host_ids.numel());
        weights::group_routed_experts(route_ids, banks[0]->experts, selected);
        resident_routes.clear();
        if (replay && resident_table) {
            weights::partition_resident_experts(selected, resident_routes,
                [&](std::int64_t expert) { return resident_table->snapshot.ready(expert); });
        }
    }

    bool load_gate_up(bool replay = false) {
        select_routes(replay);
        if (replay && !resident_table) {
            std::array<std::span<std::uint64_t>, 3> tables;
            for (std::size_t i = 0; i < count; ++i)
                if (host_addresses[i].defined())
                    tables[i] = {host_addresses[i].data_ptr<std::uint64_t>(),
                        static_cast<std::size_t>(banks[i]->experts)};
            // Captured address snapshots read only this replay's selected experts.
            if (banks[0]->cache->prepare_resident_batch(std::span{banks}.first(count), selected,
                std::span{tables}.first(count), std::span{workspace->images}.first(count)))
                return true;
        }
        for (std::size_t i = 0; i + 1 < count; ++i) load(i, replay);
        return false;
    }

    void upload_gate_up(const DenseTensor& ids) {
        const auto stream = cuda::current_stream(ids.get_device());
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(host_ids.data_ptr(), ids.data_ptr(),
            ids.nbytes(), cudaMemcpyDeviceToHost, stream.stream()));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        load_gate_up();
    }

    void serve(cuda::DecodeWindow& window) {
        const auto ready = [&](ExpertCopyPhase& phase, cuda::DecodeWindow::Signal& signal,
                               std::span<const weights::PreparedExperts> projections) {
            if (!phase.packing.empty()) {
                const auto start = std::chrono::steady_clock::now();
                copy_host_ranges(phase.packing);
                banks[0]->cache->record_graph_packing(std::chrono::duration_cast<std::chrono::nanoseconds>(
                    std::chrono::steady_clock::now() - start).count());
            }
            const auto& copy = *workspace->copy;
            if (copy.use_dma) {
                phase.submit(window, signal, addresses[0].get_device(), copy.native_mode,
                    copy.transfer_signal, projections);
            } else {
                signal.publish(true);
            }
        };
        const auto images = std::span{workspace->images}.first(count);
        const auto publish_gate_up = [&] {
            ready(*gate_up_copy, *gate_up_ready, images.first(count - 1));
            down_ready->begin_upload_timing();
        };
        if (shared_graph_cache) {
            select_routes(true);
            std::array<std::optional<weights::GgmlUpload>, 3> slices;
            std::array<const weights::GgmlUpload*, 3> uploads{};
            for (std::size_t role = 0; role < count; ++role) {
                if (!host_addresses[role].defined()) continue;
                auto* table = host_addresses[role].data_ptr<std::uint64_t>();
                // Captured snapshots only read the IDs selected by this replay.
                for (const auto expert : selected) table[expert] = 0;
                for (const auto expert : resident_routes) table[expert] = 0;
                if (selected.empty()) continue;
                slices[role].emplace(graph_upload(role));
                uploads[role] = &*slices[role];
            }
            banks[0]->cache->prepare_graph_layer(std::span{banks}.first(count), selected, resident_routes,
                std::span{uploads}.first(count), images, [&](weights::RoutedPhase phase) {
                    if (phase == weights::RoutedPhase::gate_up) {
                        for (std::size_t i = 0; i + 1 < count; ++i)
                            if (uploads[i]) append_graph_upload(i);
                        publish_gate_up();
                    } else {
                        if (uploads[count - 1]) append_graph_upload(count - 1);
                        ready(*down_copy, *down_ready, images.last(1));
                    }
                });
        } else {
            const bool resident = load_gate_up(true);
            publish_gate_up();
            if (!resident) load(count - 1, true);
            ready(*down_copy, *down_ready, images.last(1));
        }
    }

    void record_copies(const DenseTensor& ids, cudaStream_t compute) {
        auto& copy = *workspace->copy;
        copy_start->record(compute);
        const auto stream = copy.owner.stream();
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream, copy_start->get(), 0));
        const auto* resident = split_masks.defined() ? resident_table->mapped_ready() : nullptr;
        const auto down = count - 1;
        gate_up_copy->record(*gate_up_ready, copy.plan, ids, banks[0]->experts, resident,
            paired_address_table ? mapped_addresses[0] : nullptr,
            paired_address_table ? addresses[0].data_ptr<std::uint64_t>() : nullptr, 2,
            copy.blocks, copy.threads, stream);
        down_copy->record(*down_ready, copy.plan, ids, banks[0]->experts, resident,
            mapped_addresses[down], mapped_addresses[down] ? addresses[down].data_ptr<std::uint64_t>() : nullptr, 1,
            copy.blocks, copy.threads, stream);
    }

    void join_copy(const std::optional<ExpertCopyPhase>& phase, const DenseTensor& ids) const {
        if (!capturing || !phase || workspace->copy->use_dma) return;
        const auto stream = cuda::current_stream(ids.get_device());
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), phase->done.get(), 0));
    }

    void snapshot(std::size_t bank, const DenseTensor& ids, int tables = 1) const {
        if (capturing && mapped_addresses[bank]) {
            if (!workspace->copy->use_dma && (bank + 1 == count || paired_address_table)) return;
            const auto stream = cuda::current_stream(ids.get_device());
            const auto& ready = bank + 1 == count ? down_ready : gate_up_ready;
            const auto* streamed_slots = split_masks.defined()
                ? static_cast<const std::uint32_t*>(split_masks.data_ptr()) + 1 : nullptr;
            cuda::gguf::snapshot_routed_addresses(mapped_addresses[bank],
                addresses[bank].data_ptr<std::uint64_t>(), ids.data_ptr<std::int64_t>(), ids.numel(),
                banks[bank]->experts, stream.stream(), ready->admission_flag(), tables, streamed_slots);
        }
    }

    void split_resident(const DenseTensor& ids, const DenseTensor& wide_ids) const {
        const auto stream = cuda::current_stream(ids.get_device()).stream();
        cuda::gguf::split_resident_routes_m1(resident_table->mapped_views<std::uint64_t>(),
            resident_table->mapped_ready(),
            resident_addresses[0].data_ptr<std::uint64_t>(), ids.data_ptr<std::int32_t>(),
            wide_ids.data_ptr<std::int64_t>(),
            static_cast<int>(ids.numel()), banks[0]->experts,
            split_groups[0].data_ptr<cuda::gguf::RouteGroup>(),
            split_groups[1].data_ptr<cuda::gguf::RouteGroup>(),
            static_cast<std::uint32_t*>(split_masks.data_ptr()), stream,
            resident_table->mapped_upload_ready());
    }

    void snapshot_gate_up(const DenseTensor& ids) const {
        if (paired_address_table) snapshot(0, ids, 2);
        else {
            snapshot(0, ids);
            snapshot(1, ids);
        }
    }

    weights::GgmlUpload graph_upload(std::size_t i) {
        const auto offset = offsets[i];
        const auto length = static_cast<std::size_t>(offsets[i + 1] - offset);
        auto& upload = replay->upload;
        auto* destination = upload.device.data_ptr<std::byte>() + offset;
        auto* source = upload.host.data_ptr<std::byte>() + offset;
        auto& phase = i + 1 == count ? *down_copy : *gate_up_copy;
        return {{source, length}, {destination, length},
            {host_addresses[i].data_ptr<std::uint64_t>(), static_cast<std::size_t>(banks[i]->experts)},
            workspace->copy->direct_sources ? upload.mapped_host() + offset : nullptr, phase.packing};
    }

    void append_graph_upload(std::size_t i) {
        const auto offset = offsets[i];
        auto& projection = workspace->images[i];
        if (!workspace->copy->use_dma) projection.wait_for_uploads();
        auto& phase = i + 1 == count ? *down_copy : *gate_up_copy;
        auto& upload = replay->upload;
        phase.append(upload.mapped_host() + offset, upload.device.data_ptr<std::byte>() + offset,
            projection.upload_bytes, upload.host.data_ptr<std::byte>() + offset);
        for (const auto& copy : projection.graph_copies)
            phase.append(copy.mapped, copy.destination, copy.bytes, copy.source);
    }

    void load(std::size_t i, bool replay = false) {
        if (!host_addresses[i].defined()) return;
        const auto stream = cuda::current_stream(addresses[0].get_device());
        auto* table = host_addresses[i].data_ptr<std::uint64_t>();
        std::fill_n(table, banks[i]->experts, 0);
        if (selected.empty()) return;
        auto& projection = workspace->images[i];
        if (replay) {
            const auto upload = graph_upload(i);
            projection = weights::prepare_indexed_projection(*banks[i], selected, &upload);
            append_graph_upload(i);
        } else {
            projection = weights::prepare_indexed_projection(*banks[i], selected);
            assert(projection.ggml.size() == selected.size());
            for (std::size_t j = 0; j < selected.size(); ++j)
                table[selected[j]] = reinterpret_cast<std::uintptr_t>(projection.ggml[j].packed.data_ptr());
            projection.wait();
            projection.retire();
            TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(addresses[i].data_ptr(), table,
                addresses[i].nbytes(), cudaMemcpyHostToDevice, stream.stream()));
        }
    }
};

struct StreamedExpertStages {
    std::shared_ptr<ExpertWorkspace> experts = std::make_shared<ExpertWorkspace>();
    std::map<const GgmlExpertBank*, std::map<int, std::shared_ptr<IndexedExperts>>> layers;
};

std::shared_ptr<IndexedExperts> stage_experts(cuda::DecodeWindow& window,
        std::span<const Tensor> gate_up, const Tensor& down, const DenseTensor& ids,
        int row_offset, int row_total) {
    std::array<const GgmlExpertBank*, 3> banks{
        gate_up[0].representation<GgmlExpertBank>(),
        (gate_up.size() == 2 ? gate_up[1] : down).representation<GgmlExpertBank>(),
        down.representation<GgmlExpertBank>()};
    const auto selected_banks = std::span{banks}.first(gate_up.size() + 1);
    if (std::all_of(selected_banks.begin(), selected_banks.end(),
            [](const auto* bank) { return bank->resident_addresses.defined(); })) {
        auto resident = std::make_shared<IndexedExperts>();
        resident->banks = banks;
        resident->count = selected_banks.size();
        for (std::size_t i = 0; i < resident->count; ++i)
            resident->addresses[i] = banks[i]->resident_addresses;
        return resident;
    }

    static const char window_stages{};
    auto workspace = window.workspace<StreamedExpertStages>(&window_stages, [] {
        return std::make_shared<StreamedExpertStages>();
    });
    auto& stage = workspace->layers[banks[0]][cuda::Executor::current_ffn().tile];
    if (!stage) {
        const cuda::ResidentAllocationScope fixed;
        stage = std::make_shared<IndexedExperts>();
        stage->banks = banks;
        stage->count = selected_banks.size();
        stage->shared_graph_cache = banks[0]->cache && std::ranges::all_of(selected_banks,
            [&](const auto* bank) { return bank->cache == banks[0]->cache; });
        stage->workspace = workspace->experts;
        stage->replay = &cuda::RoutedGraphWorkspace::of(window);
        stage->gate_up_ready = window.signal();
        stage->down_ready = window.signal();
        stage->row_offset = row_offset;
        stage->row_total = row_total;
        const auto host_options = TensorOptions{}.device(kCPU).pinned_memory(true);
        const auto host_table_options = host_options.dtype(kInt64);
        const auto device_table_options = ids.options().dtype(kInt64);
        if (!stage->workspace->copy) stage->workspace->copy.emplace(ids, *stage->gate_up_ready);
        auto& copy = *stage->workspace->copy;
        const auto descriptors = cuda::gguf::expert_copy_descriptors(
            copy.direct_sources, static_cast<std::size_t>(ids.numel()), gate_up.size());
        stage->gate_up_copy.emplace(host_options, descriptors);
        stage->down_copy.emplace(host_options, descriptors);
        copy.reserve_plan(ids, descriptors);
        if (!stage->workspace->copy->use_dma) stage->copy_start.emplace();
        if (cuda::gguf::indexed_resident_overlap(selected_banks, ids.size(0), ids.size(1))) {
            const auto tables = cuda::zeros({3, banks[0]->experts}, device_table_options);
            stage->resident_table.emplace(banks[0]->experts, 3 * sizeof(std::uint64_t), ids.size(0) == 1);
            for (std::size_t i = 0; i < banks.size(); ++i)
                stage->resident_addresses[i] = tables.select(0, i);
            if (ids.size(0) == 1) {
                const auto bytes = (ids.numel() + 1) * static_cast<std::int64_t>(sizeof(cuda::gguf::RouteGroup));
                for (auto& groups : stage->split_groups)
                    groups = cuda::empty({bytes}, ids.options().dtype(kUInt8));
                stage->split_masks = cuda::empty({2}, ids.options().dtype(kInt32));
            }
        }
        stage->paired_address_table = gate_up.size() == 2 && banks[0]->experts == banks[1]->experts &&
            !banks[0]->resident_addresses.defined() && !banks[1]->resident_addresses.defined();
        DenseTensor gate_up_addresses, gate_up_host_addresses;
        std::uint64_t* gate_up_mapped = nullptr;
        if (stage->paired_address_table) {
            gate_up_addresses = cuda::empty({2, banks[0]->experts}, device_table_options);
            gate_up_host_addresses = cuda::empty({2, banks[0]->experts}, host_table_options);
            TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(
                reinterpret_cast<void**>(&gate_up_mapped), gate_up_host_addresses.data_ptr(), 0));
        }
        stage->host_ids = cuda::empty(ids.sizes(), host_options.dtype(kInt32));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&stage->mapped_ids),
            stage->host_ids.data_ptr(), 0));
        for (std::size_t i = 0; i < stage->count; ++i) {
            const auto& bank = *banks[i];
            stage->offsets[i + 1] = stage->offsets[i];
            stage->addresses[i] = bank.resident_addresses;
            if (stage->addresses[i].defined()) continue;
            if (stage->paired_address_table && i < 2) {
                stage->addresses[i] = gate_up_addresses.select(0, i);
                stage->host_addresses[i] = gate_up_host_addresses.select(0, i);
                stage->mapped_addresses[i] = gate_up_mapped + i * bank.experts;
            } else {
                stage->addresses[i] = cuda::empty({bank.experts}, device_table_options);
                stage->host_addresses[i] = cuda::empty({bank.experts}, host_table_options);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(
                    reinterpret_cast<void**>(&stage->mapped_addresses[i]), stage->host_addresses[i].data_ptr(), 0));
            }
            stage->offsets[i + 1] += std::min(ids.numel(), bank.experts) *
                weights::ggml_upload_stride(bank.expert_bytes);
        }
        auto& upload = stage->replay->upload;
        upload.reserve(static_cast<std::size_t>(stage->offsets[stage->count]), ids.options());
        (void)upload.mapped_host();
    }
    if (stage->host_ids.sizes() != ids.sizes() || stage->row_offset != row_offset ||
            stage->row_total != row_total)
        throw std::logic_error("streamed expert graph geometry changed");
    const auto stream = cuda::current_stream(ids.get_device());
    auto& copy = *stage->workspace->copy;
    if (!copy.use_dma) window.prepare_branch_stream(copy.owner, copy.pool);
    cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
    stage->capturing = capture != cudaStreamCaptureStatusNone;
    if (copy.use_dma) window.mark_current("expert_dma_route");
    if (stage->capturing) {
        stage->gate_up_ready->publish_routes(ids.data_ptr<std::int32_t>(), stage->mapped_ids,
            static_cast<int>(ids.numel()));
        if (!copy.use_dma) stage->record_copies(ids, stream.stream());
    }
    return stage;
}

void prepare_expert_graph(cuda::DecodeWindow& window, const std::shared_ptr<IndexedExperts>& stage,
                          const DenseTensor& ids) {
    if (!stage->uses_staging()) return;
    auto task = cuda::routed_graph_task(stage.get(),
        {stage->gate_up_ready.get(), stage->down_ready.get()},
        [stage] { stage->gate_up_copy->reset(); stage->down_copy->reset(); },
        [stage] { stage->gate_up_copy->cancel(); stage->down_copy->cancel(); },
        [workspace = stage->workspace] { workspace->clear_images(); },
        [stage] {
            weights::observe_ggml_routes(std::span{stage->banks}.first(stage->count),
                stage->host_ids, stage->row_offset, stage->row_total, false);
        }, (stage->shared_graph_cache || stage->resident_table)
            ? std::function<std::shared_ptr<void>()>([stage] { return stage->retain_residency(); })
            : std::function<std::shared_ptr<void>()>{});
    cuda::prepare_routed_graph(window, stage->capturing, true, true, std::move(task),
        [stage] { stage->gate_up_ready->wait_route(); }, [&] { stage->upload_gate_up(ids); },
        [stage, &window] { stage->serve(window); });
}

DenseTensor project_rows(const DenseTensor& input, const Tensor& weight,
                         std::int64_t rows) {
    if (rows <= 0 || input.size(0) <= rows)
        return ::tyloi::ops::project(input, weight).dense();
    std::vector<DenseTensor> parts;
    parts.reserve(static_cast<std::size_t>((input.size(0) + rows - 1) / rows));
    for (std::int64_t start = 0; start < input.size(0); start += rows) {
        const auto count = std::min(rows, input.size(0) - start);
        parts.push_back(::tyloi::ops::project(input.narrow(0, start, count), weight).dense());
    }
    return ::tyloi::cuda::cat(parts, 0);
}

template<class Work>
DenseTensor tiled_rows(const DenseTensor& source, Work work) {
    auto& executor = cuda::Executor::current();
    const auto option = cuda::options::continuous_ffn_tile();
    const auto rows = option ? *option : 8;
    if (!(rows == 8 || rows == 16))
        throw std::runtime_error("continuous FFN tile must be 8 or 16 rows");
    auto* window = cuda::DecodeWindow::recording();
    const int previous_profile_tile = window ? window->set_profile_tile(-1) : -1;
    auto& mode = executor.mode().ffn;
    struct TileScope {
        cuda::FfnMode& mode;
        int tile, tiles;
        cuda::DecodeWindow* window;
        int profile_tile;
        ~TileScope() {
            mode.tile = tile;
            mode.tiles = tiles;
            if (window) window->set_profile_tile(profile_tile);
        }
    } scope{mode, mode.tile, mode.tiles, window, previous_profile_tile};
    mode.tiles = static_cast<int>((source.size(0) + rows - 1) / rows);
    std::vector<DenseTensor> output;
    output.reserve(static_cast<std::size_t>(mode.tiles));
    for (std::int64_t start = 0; start < source.size(0); start += rows) {
        mode.tile = static_cast<int>(start / rows);
        if (window) window->set_profile_tile(mode.tile);
        auto tile_mode = cuda::Executor::current_ffn();
        tile_mode.tile = mode.tile;
        tile_mode.tiles = mode.tiles;
        auto tile_scope = executor.enter(tile_mode);
        const auto count = std::min(rows, source.size(0) - start);
        output.push_back(work(source.narrow(0, start, count).contiguous()));
    }
    return ::tyloi::cuda::cat(output, 0);
}

} // namespace

ScalarType Ffn::input_type(const Tensor& bank, ScalarType input) {
    (void)input;
    if (!bank) throw std::invalid_argument("CUDA FFN input type requires an expert bank");
    // CUDA expert kernels consume their selected input in F16.  The model
    // performs this conversion before constructing ExpertBatch.
    return kFloat16;
}

Tensor Ffn::project(const Tensor& input_tensor, const Tensor& weight,
                    std::int64_t projection_rows) {
    const auto& input = input_tensor.dense();
    if (!input.defined() || !weight || input.dim() < 2 || input.size(0) <= 0 || input.size(-1) <= 0)
        throw std::invalid_argument("CUDA FFN projection requires a nonempty input with a feature axis");
    std::optional<MfqCudaGuard> device_guard;
    device_guard.emplace(input.device());
    auto project = [&](const DenseTensor& rows) {
        return project_rows(rows, weight, projection_rows);
    };
    const auto& mode = cuda::Executor::current_ffn();
    DenseTensor result = mode.batch_serial && input.size(0) > 1
        ? tiled_rows(input, project) : project(input);
    return std::make_shared<DenseTensor>(std::move(result));
}

SelectedExperts hash_route(const Tensor& logits_tensor, const Tensor& table_tensor,
                           const Tensor& token_ids_tensor, double scale) {
    const auto& logits = logits_tensor.dense();
    const auto& table = table_tensor.dense();
    const auto& token_ids = token_ids_tensor.dense();
    if (!logits.defined() || !table.defined() || !token_ids.defined() || !logits.is_cuda() ||
        (token_ids.scalar_type() != kInt32 && token_ids.scalar_type() != kInt64) ||
        token_ids.numel() <= 0 || table.device() != logits.device() ||
        token_ids.device() != logits.device())
        throw std::invalid_argument("hash routing requires CUDA logits and token ids");
    std::optional<MfqCudaGuard> device_guard;
    device_guard.emplace(logits.device());
    auto ids = table.index_select(0, token_ids.reshape({-1}).to(logits.device(), kInt64))
                   .to(kInt32).contiguous();
    auto weights = moe_sqrtsoftplus_weights_cuda(logits.contiguous(), ids,
                                                  1e-20, scale);
    return {std::make_shared<DenseTensor>(std::move(ids)),
            std::make_shared<DenseTensor>(std::move(weights))};
}

Tensor Ffn::routed_shared(const Tensor& input_tensor, const Tensor& route_weights_tensor,
                          weights::ExpertBatch& batch,
                          std::span<const Tensor> shared_gate_up,
                          const Tensor& shared_down, const Tensor& gate_input_tensor,
                          const Tensor& gate_weight, const ExpertSpec& spec,
                          std::int64_t projection_rows) {
    if (!batch.impl_) throw std::invalid_argument("expert batch has been moved");
    if (spec.activation != MlpActivation::silu_gated || spec.swiglu_limit != 0)
        throw std::invalid_argument("CUDA routed shared fusion supports only SwiGLU");
    if (shared_gate_up.size() != 2 || !shared_gate_up[0] || !shared_gate_up[1] ||
        !shared_down || !gate_weight)
        throw std::invalid_argument("incomplete routed shared projections");
    const auto& input = input_tensor.dense();
    const auto& route_weights = route_weights_tensor.dense();
    const auto& gate_input = gate_input_tensor.dense();
    auto& b = *batch.impl_;
    const auto& ids = b.ids.dense();
    if (!input.is_cuda() || input.dim() != 2 || input.scalar_type() != kFloat16 ||
        !input.is_contiguous() || !gate_input.is_cuda() || gate_input.dim() != 2 ||
        gate_input.scalar_type() != kFloat16 || !input_tensor.same_view(gate_input_tensor) ||
        gate_input.size(0) != input.size(0) || gate_input.size(1) != input.size(1) ||
        route_weights.dim() != 2 || route_weights.scalar_type() != kFloat32 ||
        route_weights.sizes() != ids.sizes() || ids.dim() != 2 ||
        ids.scalar_type() != kInt32 || ids.size(0) != input.size(0) ||
        shared_down.dim() != 2 || shared_gate_up[0].dim() != 2 ||
        shared_gate_up[1].dim() != 2 || gate_weight.dim() != 2 ||
        gate_weight.size(0) != 1 || gate_weight.size(1) != gate_input.size(1))
        throw std::invalid_argument("routed shared geometry mismatch");
    // This fusion uses the same F16 source for shared projections and the scalar gate.
    if (b.gate_up_weights.empty() || b.gate_up_weights.size() > 2 || !b.down_weight)
        throw std::invalid_argument("routed shared fusion requires Gate/Up and Down banks");
    std::optional<MfqCudaGuard> device_guard;
    device_guard.emplace(input.device());

    auto& executor = cuda::Executor::current();
    auto run = [&](weights::ExpertBatch::Impl& selected, const DenseTensor& source,
                   const DenseTensor& weights, const DenseTensor& shared_source,
                   const DenseTensor& selected_ids) {
        std::shared_ptr<IndexedExperts> streamed;
        auto* window = cuda::DecodeWindow::recording();
        if (window && selected.ggml && !selected.route.prefill)
            streamed = stage_experts(*window, selected.gate_up_weights, selected.down_weight, selected_ids,
                static_cast<int>(selected.route.row_offset), static_cast<int>(selected.route.row_total));

        const auto shared_expert = cuda::MoeSharedExpert(shared_gate_up[0], shared_gate_up[1],
                                                        shared_down, gate_weight);
        DenseTensor shared;
        std::optional<cuda::SideBranch::Scope> shared_branch;
        // Warmup and capture use the same fork. Capture's serial flag applies
        // to projections that do not register their stream with the window.
        if (window && !selected.route.prefill && !window->layer_profiling() &&
                executor.options().projection.parallel && !cuda::Executor::current_ffn().batch_serial &&
                shared_down.device() == source.device() && gate_weight.device() == source.device() &&
                std::all_of(shared_gate_up.begin(), shared_gate_up.end(), [&](const Tensor& weight) {
                    return weight.device() == source.device();
                })) {
            auto& branch = executor.branches().side(source.get_device());
            auto pool = branch.pool();
            window->prepare_branch_stream(branch.stream(), pool);
            branch.retain_pool(pool);
            shared_branch.emplace(branch, cuda::current_stream(source.get_device()));
            shared = shared_branch->submit([&](const cuda::StreamHandle& stream) {
                const auto address = reinterpret_cast<std::uintptr_t>(stream.stream());
                const auto owner = stream.lifetime();
                shared_source.record_stream(address, owner);
                for (const auto& weight : shared_gate_up) weight.record_stream(address, owner);
                shared_down.record_stream(address, owner);
                gate_weight.record_stream(address, owner);
                return shared_expert.forward(shared_source, projection_rows);
            });
        } else {
            shared = shared_expert.forward(shared_source, projection_rows);
        }
        std::optional<weights::ExpertRows> indexed_rows;
        if (streamed) {
            prepare_expert_graph(*window, streamed, selected_ids);
            const auto experts = streamed->banks[0]->experts;
            if (streamed->capturing && streamed->split_masks.defined()) {
                auto& rows = indexed_rows.emplace();
                rows.tokens = selected_ids.size(0);
                rows.routes = selected_ids.size(1);
                rows.experts = experts;
                rows.device_ids = cuda::empty({rows.tokens, rows.routes}, selected_ids.options().dtype(kInt64));
            } else {
                std::optional<weights::ExpertAddressSnapshot> snapshot;
                if (streamed->capturing && streamed->resident_table) {
                    snapshot.emplace(weights::ExpertAddressSnapshot{streamed->resident_table->mapped_views<std::uint64_t>(),
                        streamed->resident_addresses[0].data_ptr<std::uint64_t>()});
                }
                indexed_rows = weights::group_expert_rows(selected_ids, experts, true, nullptr,
                    snapshot ? &*snapshot : nullptr);
            }
        } else {
            selected.ready();
        }
        auto project = executor.projector(cuda::Executor::current_ffn());
        DenseTensor routed;
        if (selected.tq.gate) {
            routed = executor.profiler().measure("tq.moe", [&] {
                return project.run(selected.tq, source, selected_ids, weights, 0,
                    selected.route.row_offset, selected.route.row_total,
                    cuda::Executor::current_ffn().batch_serial, selected.route.prefill);
            });
        } else {
            const auto expert = [&](const Tensor& bank, DenseTensor value, std::size_t index) {
                if (streamed) {
                    streamed->snapshot(index, indexed_rows->device_ids);
                    return cuda::gguf::project_indexed(streamed->banks[index]->image,
                        streamed->addresses[index], *indexed_rows, value);
                }
                if (selected.ggml_rows) return project.run(bank, std::move(value), *selected.ggml_rows);
                if (selected.down) return project.run(bank, std::move(value), selected.route);
                return project.run(bank, std::move(value), selected_ids);
            };
            const auto width = selected.down_weight.size(2);
            if (streamed) {
                const auto down = streamed->count - 1;
                const auto& down_bank = streamed->banks[down]->image;
                const bool overlap = streamed->resident_addresses[0].defined();
                const bool split = streamed->capturing && streamed->split_masks.defined();
                const auto shape = {indexed_rows->tokens, indexed_rows->routes, down_bank.out};
                const auto options = source.options().dtype(kFloat32);
                auto values = cuda::empty(shape, options);
                DenseTensor activation;
                auto cold = *indexed_rows;
                const auto* masks = split ? static_cast<const std::uint32_t*>(streamed->split_masks.data_ptr()) : nullptr;
                if (split) cold.device_groups = streamed->split_groups[1];
                const bool paired = selected.gate_up_weights.size() == 2;
                const auto& gate_bank = streamed->banks[0]->image;
                const auto& up_bank = streamed->banks[1]->image;
                const auto gate_input = paired ? cuda::gguf::prepare_indexed_input(gate_bank, source) : DenseTensor{};
                const auto up_input = paired && !cuda::gguf::same_input_basis(gate_bank, up_bank)
                    ? cuda::gguf::prepare_indexed_input(up_bank, source) : gate_input;
                const auto gate_up = [&](const auto& tables, const weights::ExpertRows& rows,
                                         const std::uint32_t* mask) {
                    return cuda::gguf::project_indexed_gate_up_q8(gate_bank, up_bank, down_bank,
                        tables[0], tables[1], rows, gate_input, up_input, mask);
                };
                routed = cuda::execute_routed_moe([&] {
                    if (!overlap) return;
                    if (split) streamed->split_resident(selected_ids, indexed_rows->device_ids);
                    window->mark_current("hot_begin");
                    auto resident = *indexed_rows;
                    if (split) resident.device_groups = streamed->split_groups[0];
                    const auto hidden = gate_up(streamed->resident_addresses, resident, masks);
                    window->mark_current("resident_gate_up_end");
                    // The resident snapshot clears missing addresses. Visit all
                    // slots in Down so the streamed pass can overwrite them.
                    if (split) resident.device_groups = {};
                    cuda::gguf::project_indexed_down(down_bank, streamed->resident_addresses[down],
                        resident, hidden, values, false);
                    window->mark_current("resident_down_end");
                }, [&](weights::RoutedPhase phase) {
                    if (phase == weights::RoutedPhase::gate_up) {
                        streamed->join_copy(streamed->gate_up_copy, indexed_rows->device_ids);
                        if (paired) {
                            streamed->snapshot_gate_up(indexed_rows->device_ids);
                            window->mark_current("stream_gate_up_join");
                        }
                    } else {
                        if (streamed->uses_staging() && !streamed->capturing) streamed->load(down);
                        streamed->join_copy(streamed->down_copy, indexed_rows->device_ids);
                        streamed->snapshot(down, indexed_rows->device_ids);
                        window->mark_current("stream_down_join");
                    }
                }, [&] {
                    if (paired) {
                        activation = gate_up(streamed->addresses, cold, masks ? masks + 1 : nullptr);
                        return;
                    }
                    const auto gu = expert(selected.gate_up_weights[0], source, 0);
                    const auto rows = gu.size(0) * gu.size(1);
                    if (down_bank.rotation) {
                        const auto gate = gu.narrow(-1, 0, width);
                        const auto up = gu.narrow(-1, width, width);
                        auto hidden = ((gate * cuda::sigmoid(gate)) * up).contiguous().reshape({rows, width});
                        activation = cuda::gguf::prepare_indexed_input(down_bank, hidden);
                    } else {
                        activation = cuda::empty({static_cast<std::int64_t>(rows * cuda::gguf::q8_row_bytes(width))},
                            gu.options().dtype(kUInt8));
                        cuda::gguf::gate_up_swiglu_q8_f16(gu.data_ptr(), rows, width,
                            activation.data_ptr(), false, mfq_current_cuda_stream());
                    }
                }, [&] {
                    cuda::gguf::project_indexed_down(down_bank, streamed->addresses[down],
                        cold, activation, values, overlap);
                }, [&] {
                    const auto route_weights = weights.contiguous();
                    auto result = cuda::empty({indexed_rows->tokens, down_bank.out}, source.options());
                    cuda::gguf::reduce_moe_output(values.data_ptr<float>(), route_weights.data_ptr<float>(),
                        indexed_rows->tokens, indexed_rows->routes, down_bank.out, true, result.data_ptr(),
                        nullptr, nullptr, nullptr, mfq_current_cuda_stream());
                    return result;
                });
            } else {
                DenseTensor pairs;
                if (selected.ggml_rows && selected.gate_up_weights.size() == 2)
                    pairs = cuda::gguf::project_prefill_moe(
                        *selected.gate_up_weights[0].representation<GgmlExpertBank>(),
                        *selected.gate_up_weights[1].representation<GgmlExpertBank>(),
                        *selected.down_weight.representation<GgmlExpertBank>(), *selected.ggml_rows, source);
                if (!pairs.defined()) {
                    auto gu = expert(selected.gate_up_weights[0], source, 0);
                    if (selected.gate_up_weights.size() == 2)
                        gu = cuda::cat({gu, expert(selected.gate_up_weights[1], source, 1)}, -1);
                    auto gate = gu.narrow(-1, 0, width), up = gu.narrow(-1, width, width);
                    auto activation = (gate * cuda::sigmoid(gate)) * up;
                    pairs = expert(selected.down_weight, std::move(activation), selected.gate_up_weights.size());
                }
                routed = moe_weighted_reduce_cuda(std::move(pairs), weights);
            }
        }
        if (shared_branch) {
            shared_branch->join(shared);
            if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
                cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(
                    cuda::current_stream(source.get_device()).stream(), &capture));
                static std::atomic<bool> reported[2]{};
                if (capture != cudaStreamCaptureStatusNone && !reported[source.size(0) > 1].exchange(true))
                    std::fprintf(stderr, "native_shared_stream actual_match=1 rows=%lld fork_join=1 captured=1\n",
                        static_cast<long long>(source.size(0)));
            }
        }
        selected.retire();
        return (routed + shared).contiguous();
    };

    const auto& mode = cuda::Executor::current_ffn();
    if (!mode.batch_serial || input.size(0) <= 1) {
        return std::make_shared<DenseTensor>(run(b, input, route_weights, gate_input, ids));
    }
    const auto option = cuda::options::continuous_ffn_tile();
    const auto rows = option ? *option : 8;
    if (!(rows == 8 || rows == 16))
        throw std::runtime_error("continuous FFN tile must be 8 or 16 rows");
    auto* window = cuda::DecodeWindow::recording();
    const int previous_profile_tile = window ? window->set_profile_tile(-1) : -1;
    auto& ffn_mode = executor.mode().ffn;
    struct TileScope {
        cuda::FfnMode& mode;
        int tile, tiles;
        cuda::DecodeWindow* window;
        int profile_tile;
        ~TileScope() {
            mode.tile = tile;
            mode.tiles = tiles;
            if (window) window->set_profile_tile(profile_tile);
        }
    } scope{ffn_mode, ffn_mode.tile, ffn_mode.tiles, window, previous_profile_tile};
    ffn_mode.tiles = static_cast<int>((input.size(0) + rows - 1) / rows);
    std::vector<DenseTensor> outputs;
    outputs.reserve(static_cast<std::size_t>(ffn_mode.tiles));
    for (std::int64_t start = 0; start < input.size(0); start += rows) {
        ffn_mode.tile = static_cast<int>(start / rows);
        if (window) window->set_profile_tile(ffn_mode.tile);
        auto tile_mode = cuda::Executor::current_ffn();
        tile_mode.tile = ffn_mode.tile;
        tile_mode.tiles = ffn_mode.tiles;
        auto tile_scope = executor.enter(tile_mode);
        const auto count = std::min(rows, input.size(0) - start);
        auto tile_ids = ids.narrow(0, start, count).contiguous();
        std::optional<weights::ExpertBatch> tile;
        if (b.down || b.tq.gate || b.ggml)
            tile.emplace(b.gate_up_weights, b.down_weight, Tensor{tile_ids},
                         b.route.row_offset + start, b.route.row_total, b.activation, b.route.prefill);
        outputs.push_back(run(tile ? *tile->impl_ : b, input.narrow(0, start, count).contiguous(),
                              route_weights.narrow(0, start, count).contiguous(),
                              gate_input.narrow(0, start, count).contiguous(),
                              tile_ids));
    }
    return std::make_shared<DenseTensor>(::tyloi::cuda::cat(outputs, 0));
}

} // namespace tyloi::ops
