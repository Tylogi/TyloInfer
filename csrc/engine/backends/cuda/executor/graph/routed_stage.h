#pragma once
#include "engine/backends/cuda/executor/graph/routed.h"
#include "engine/backends/cuda/executor/graph/routed_copy.h"
#include "engine/backends/cuda/executor/graph/routed_resident.h"
#include "engine/backends/cuda/executor/graph/routed_requirements.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/kernels/moe/routed_snapshot.h"
#include "engine/backends/cuda/executor/residency/cache.h"
#include "engine/backends/cuda/executor/residency/images.h"
#include "engine/backends/cuda/executor/residency/image_provider.h"
#include "engine/weights/moe/cost.h"
#include <atomic>
#include <cassert>
#include <climits>
#include <cmath>
namespace tyloi::cuda {

struct RoutedTransferPhase : cuda::RoutedCopyPacket {
    std::vector<HostCopy> packing;
    std::vector<weights::RoutedGraphCopy> staged_copies;

    RoutedTransferPhase(const TensorOptions& options, std::size_t descriptors)
        : RoutedCopyPacket(options, descriptors) {
        staged_copies.reserve(descriptors);
    }

    void append_staged(const void* mapped_source, void* destination, std::size_t bytes) {
        if (!bytes)
            return;
        if (packet.data_ptr<std::uint64_t>()[0] + staged_copies.size() >= capacity)
            throw std::logic_error("routed graph copy plan exceeded its capacity");
        staged_copies.push_back(
            {nullptr, static_cast<const std::byte*>(mapped_source), static_cast<std::byte*>(destination), bytes, true});
    }

    std::uint64_t finish_packet() {
        const auto direct_bytes = packet.data_ptr<std::uint64_t>()[1];
        for (const auto& copy : staged_copies)
            append(copy.mapped, copy.destination, copy.bytes, nullptr);
        staged_copies.clear();
        packet.data_ptr<std::uint64_t>()[3] = direct_bytes;
        return direct_bytes;
    }

    void reset() {
        RoutedCopyPacket::reset();
        packing.clear();
        staged_copies.clear();
    }

    void submit(cuda::DecodeWindow& window, cuda::DecodeWindow::Signal& ready, int device, int native_mode,
                bool transfer_signal, std::span<const weights::RoutedImages> projections) {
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
        const auto submitted =
            weights::submit_routed_copies(copies, stream, native_mode, [&](const void*, std::size_t) {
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
        for (const auto& projection : projections)
            projection.wait();
        // The graph consumes a packet after its transfer stream publishes completion.
        ready.publish(false, transfer_signal);
    }

    void record(const cuda::DecodeWindow::Signal& ready, const DenseTensor& plan, const DenseTensor& routed_ids,
                std::int64_t experts, const std::uint64_t* mapped_addresses, std::uint64_t* addresses, int tables,
                int blocks, int threads, cudaStream_t stream, PublishedWords words = {}, PublishedPayload payload = {},
                const std::uint8_t* resident_ready = nullptr, std::span<const DenseTensor> resident_addresses = {}) {
        cuda::StreamPlanSnapshot snapshot;
        snapshot.ready = ready.admission_flag();
        snapshot.mapped = mapped;
        snapshot.cancelled = reinterpret_cast<const std::uint32_t*>(mapped + 2);
        device_plan = plan;
        snapshot.snapshot = device_plan.data_ptr();
        snapshot.capacity = static_cast<decltype(snapshot.capacity)>(capacity);
        if (routed_ids.scalar_type() == kInt32)
            snapshot.ids32 = routed_ids.data_ptr<std::int32_t>();
        else
            snapshot.ids = routed_ids.data_ptr<std::int64_t>();
        snapshot.selected_slots = routed_ids.numel();
        snapshot.experts = experts;
        snapshot.mapped_addresses = mapped_addresses;
        snapshot.addresses = addresses;
        snapshot.address_tables = tables;
        snapshot.cpu_slots = reinterpret_cast<const std::int32_t*>(words.mapped);
        snapshot.device_slots = reinterpret_cast<std::int32_t*>(words.device);
        snapshot.slots = words.count;
        snapshot.operator_payload = payload;
        for (std::size_t role = 0; role < resident_addresses.size(); ++role)
            snapshot.resident_addresses[role] = resident_addresses[role].data_ptr<std::uint64_t>();
        // The immutable packet permits direct H2D while the host packs the
        // suffix. One elected CTA publishes pending consumers after final
        // readiness; all consumers remain behind this grid's done event.
        cuda::snapshot_staged_copy_plan(snapshot, ready.packet_flag(), resident_ready, stream);
        cuda::moe_copy_mapped_staged(snapshot, blocks, threads, stream);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
        done.record(stream);
    }
};

struct RoutedTransferStream : cuda::RoutedCopyStream {
    int native_mode = 0;
    bool use_dma = false;
    bool transfer_signal = false;
    const bool direct_sources = cuda::options::moe_direct_ram();

    RoutedTransferStream(const DenseTensor& ids, const cuda::DecodeWindow::Signal& signal) {
        const auto* requested = cuda::env_lookup("TYLOINFER_ROUTED_GRAPH_DMA");
        if (!requested)
            requested = cuda::env_lookup("TYLOINFER_GGUF_DECODE_DMA");
        const auto* write = cuda::env_lookup("TYLOINFER_ROUTED_GRAPH_DMA_SIGNAL");
        if (!write)
            write = cuda::env_lookup("TYLOINFER_GGUF_DECODE_DMA_SIGNAL");
        // The replay can already be waiting for this layer when the host
        // publishes the transfer. Captured copies avoid a competing driver
        // submission from that host callback.
        if (requested && requested[0] == '1') {
            native_mode = weights::routed_dma_mode();
            transfer_signal = (!write || write[0] != '0') && signal.probe_transfer_signal();
            use_dma = true;
        }
        if (cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false))
            std::fprintf(
                stderr,
                "native_routed_transfer actual_match=1 rows=%lld dma=%d stream_signal=%d registered_sources=%d\n",
                static_cast<long long>(ids.size(0)), int(use_dma), int(transfer_signal), int(direct_sources));
        if (!use_dma)
            initialize(ids.get_device());
    }
};

struct RoutedImageWorkspace {
    std::array<weights::RoutedImages, 3> images;
    std::optional<RoutedTransferStream> copy;

    void clear_images() noexcept {
        for (auto& image : images)
            image.clear();
    }
};

struct RoutedGraphStage {
    struct CacheSources {
        weights::RoutedExpertCache* cache = nullptr;
        std::array<std::uint64_t, 3> sources{};
        std::size_t count = 0;
        cuda::RoutedGraphWait wait;
    };
    std::array<const weights::RoutedExpertBank*, 3> banks{};
    std::array<Tensor, 3> projections;
    std::array<DenseTensor, 3> addresses, host_addresses;
    DenseTensor host_ids;
    std::int32_t* mapped_ids = nullptr;
    std::array<std::uint64_t*, 3> mapped_addresses{};
    bool capturing = false, paired_address_table = false, shared_graph_cache = false;
    std::unique_ptr<cuda::DecodeWindow::Signal> gate_up_ready, down_ready;
    std::unique_ptr<cuda::DecodeWindow::Signal> cpu_ready;
    std::unique_ptr<RoutedHostWork> cpu_experts;
    std::optional<double> pcie_fraction;
    MoeCpuSplit automatic_cpu_split;
    struct CpuObservation {
        std::size_t missing = 0, target = 0, assigned = 0;
        double cpu_ns = 0;
        bool learn = false, gpu_waiting = false;
        MoeCpuWorkload workload;
    } cpu_observation;
    bool cpu_timing_reported = false;
    std::optional<RoutedTransferPhase> gate_up_copy, down_copy;
    std::optional<cuda::Event> copy_start;
    std::array<DenseTensor, 3> resident_addresses;
    DenseTensor resident_generations;
    weights::RoutedExpertCache::ResidentViews fixed_views;
    std::optional<cuda::RoutedGraphResident> resident_table;
    std::shared_ptr<RoutedImageWorkspace> workspace;
    cuda::RoutedGraphWorkspace* replay = nullptr;
    std::array<std::int64_t, 4> offsets{};
    std::array<CacheSources, 3> dependencies;
    std::size_t dependency_count = 0;
    std::vector<std::int64_t> route_ids, selected, resident_routes;
    std::vector<std::vector<std::int64_t>> route_slots;
    bool retain_images = false, observe_routes = true, route_prefill = false;
    std::size_t count = 0;
    int row_offset = 0, row_total = 0;
    int tile = 0, tiles = 1;
    std::int64_t visit = 0, visits = 1;
    cuda::RoutedGraphWorkspace::UploadSlots* upload_slots = nullptr;

    virtual ~RoutedGraphStage() = default;
    std::uint64_t* cpu_clock() const noexcept {
        return cpu_ready && !pcie_fraction ? cpu_ready->mapped_timestamps() : nullptr;
    }
    PublishedWords host_placement() const noexcept {
        return cpu_experts ? cpu_experts->buffers.placement() : PublishedWords{};
    }
    void join_host(cudaStream_t stream) const {
        if (!cpu_ready)
            return;
        auto* clock = cpu_clock();
        wait_mapped_flag(cpu_ready->admission_flag(), stream, clock ? clock + 2 : nullptr, clock ? clock + 1 : nullptr,
                         host_placement());
    }
    void finish_cpu_observation() {
        const auto observation = std::exchange(cpu_observation, {});
        if (!observation.learn)
            return;
        // finish runs after the Graph completes, before signal slots reset.
        // Unlike arithmetic buffers, these three words belong to this stage.
        const auto times = cpu_ready->timestamps();
        if (!times[0] || times[1] <= times[0] || (times[2] && times[2] < times[1]) ||
            !std::isfinite(observation.cpu_ns) || observation.cpu_ns < 0 ||
            (observation.assigned && observation.cpu_ns == 0)) {
            banks[0]->cache->record_cpu_observation(false);
            if (!std::exchange(cpu_timing_reported, true))
                std::fprintf(stderr,
                             "runtime_routed_cpu_timing stage=%p sample=skipped reason=incomplete_lane_times "
                             "start=%llu entered=%llu completed=%llu cpu_ns=%.3f missing=%zu assigned=%zu\n",
                             static_cast<void*>(this), static_cast<unsigned long long>(times[0]),
                             static_cast<unsigned long long>(times[1]), static_cast<unsigned long long>(times[2]),
                             observation.cpu_ns, observation.missing, observation.assigned);
            return;
        }
        automatic_cpu_split.observe(observation.missing, observation.target, observation.assigned,
                                    observation.gpu_waiting, observation.cpu_ns, double(times[1] - times[0]),
                                    times[2] ? double(times[2] - times[1]) : 0., observation.workload);
        static const bool trace_split = [] {
            const auto* value = cuda::env_lookup("TYLOINFER_TRACE_MOE_SERVE");
            return value && value[0] == '3';
        }();
        if (trace_split)
            std::fprintf(stderr,
                         "runtime_routed_cpu_split source=%llu missing=%zu target=%zu assigned=%zu "
                         "waiting=%d cpu_ns=%.0f gpu_ns=%llu extra_ns=%llu\n",
                         static_cast<unsigned long long>(banks[0]->source_id), observation.missing, observation.target,
                         observation.assigned, int(observation.gpu_waiting), observation.cpu_ns,
                         static_cast<unsigned long long>(times[1] - times[0]),
                         static_cast<unsigned long long>(times[2] ? times[2] - times[1] : 0));
        banks[0]->cache->record_cpu_observation(true, times[2] ? times[2] - times[1] : 0, observation.gpu_waiting);
        if (observation.assigned)
            if (auto* profile = routed_replay_profile)
                ++profile->cpu_split_samples;
    }
    virtual void images_prepared(weights::RoutedPhase, bool) {}
    virtual void publish_resident(std::size_t role, std::size_t expert, const DenseTensor* image) {
        auto views = resident_table->views<std::uint64_t>();
        const auto address = image ? reinterpret_cast<std::uintptr_t>(image->data_ptr()) : 0;
        views[role * banks[0]->experts + expert] = address;
        // The common raw snapshot consumes three contiguous tables. Joined
        // Gate/Up layers use {GateUp, Down, Down}; readiness still covers two banks.
        if (count == 2 && role == 1)
            views[2 * banks[0]->experts + expert] = address;
    }

    bool uses_staging() const { return bool(gate_up_ready); }

    void phase_prepared(weights::RoutedPhase phase, bool replaying) {
        const RoutedProfileScope profile(&RoutedReplayProfile::operator_plan);
        if (retain_images) {
            const auto first = phase == weights::RoutedPhase::gate_up ? 0 : count - 1;
            const auto last = phase == weights::RoutedPhase::gate_up ? count - 1 : count;
            for (auto role = first; role < last; ++role)
                if (banks[role]->resident.defined())
                    load(role, replaying);
        }
        images_prepared(phase, replaying);
    }

    // Eager and captured calls can use the same indexed projections when all
    // images are resident. Hold the cache lease through the last projection.
    bool bind_resident_views(bool allow_fixed = true) {
        const auto selected = std::span{banks}.first(count);
        shared_graph_cache = banks[0]->cache && std::ranges::all_of(selected, [&](const auto* bank) {
                                 return bank->cache == banks[0]->cache;
                             });
        if (!allow_fixed)
            return false;
        if (std::ranges::all_of(selected, [](const auto* bank) { return bank->resident_addresses.defined(); })) {
            for (std::size_t role = 0; role < count; ++role)
                addresses[role] = banks[role]->resident_addresses;
            return true;
        }
        if (!shared_graph_cache)
            return false;
        auto views = banks[0]->cache->pin_resident_views(selected);
        if (!views.residency)
            return false;
        addresses = views.addresses;
        fixed_views = std::move(views);
        return true;
    }

    void initialize(DecodeWindow& window, std::array<Tensor, 3> weight_handles, std::size_t projections_count,
                    const DenseTensor& ids, int offset, int total, int tile_index, int tile_count,
                    std::int64_t visit_index, std::int64_t visit_count, std::shared_ptr<RoutedImageWorkspace> images,
                    bool allow_fixed, std::size_t resident_view_bytes = 0, bool raw_resident_views = false,
                    bool consumes_stream_addresses = true) {
        if (projections_count < 2 || projections_count > banks.size())
            throw std::invalid_argument("invalid routed graph projection count");
        if (!options::routed_resident_overlap()) {
            resident_view_bytes = 0;
            raw_resident_views = false;
        }
        projections = std::move(weight_handles);
        count = projections_count;
        row_offset = offset;
        row_total = total;
        tile = tile_index;
        tiles = tile_count;
        visit = visit_index;
        visits = visit_count;
        workspace = std::move(images);
        replay = &RoutedGraphWorkspace::of(window);
        if (ids.scalar_type() != kInt32 && ids.scalar_type() != kInt64)
            throw std::invalid_argument("routed graph requires integer expert IDs");
        for (std::size_t role = 0; role < count; ++role) {
            banks[role] = weights::expert_images(projections[role], ids.device());
            if (!banks[role])
                throw std::invalid_argument("routed graph requires expert images");
            if (banks[role]->target != ids.device() || banks[role]->experts != banks[0]->experts)
                throw std::invalid_argument("routed graph expert identity or device differs between projections");
        }
        if (count == 2)
            banks[2] = banks[1];
        const auto selected_banks = std::span{banks}.first(count);
        offsets = routed_graph_upload_offsets(selected_banks, ids.numel());
        if (bind_resident_views(allow_fixed))
            return;
        for (const auto* bank : selected_banks)
            if (bank->cache && bank->source_id) {
                const auto used = std::span(dependencies).first(dependency_count);
                const auto found = std::ranges::find(used, bank->cache.get(), &CacheSources::cache);
                auto& dependency = found == used.end() ? dependencies[dependency_count++] : *found;
                dependency.cache = bank->cache.get();
                dependency.sources[dependency.count++] = bank->source_id;
            }
        gate_up_ready = window.signal();
        down_ready = window.signal();
        const auto host_options = TensorOptions{}.device(kCPU).pinned_memory(true);
        const auto host_table_options = host_options.dtype(kInt64);
        const auto device_table_options = ids.options().dtype(kInt64);
        if (!workspace->copy)
            workspace->copy.emplace(ids, *gate_up_ready);
        auto& copy = *workspace->copy;
        const auto descriptors = routed_copy_descriptors(copy.direct_sources, ids.numel(), count - 1);
        gate_up_copy.emplace(host_options, descriptors);
        down_copy.emplace(host_options, descriptors);
        copy.reserve_plan(ids, descriptors);
        if (!copy.use_dma)
            copy_start.emplace();
        if (resident_view_bytes && shared_graph_cache) {
            resident_table.emplace(banks[0]->experts, resident_view_bytes, true, raw_resident_views);
            if (raw_resident_views) {
                auto tables = cuda::zeros({3, banks[0]->experts}, device_table_options);
                resident_generations = cuda::zeros({banks[0]->experts}, device_table_options);
                for (std::size_t role = 0; role < count; ++role)
                    resident_addresses[role] = tables.select(0, role);
            }
        }
        const bool masked_fixed = raw_resident_views && resident_table.has_value();
        paired_address_table = consumes_stream_addresses && count == 3 && banks[0]->experts == banks[1]->experts &&
                               (!banks[0]->resident_addresses.defined() || masked_fixed) &&
                               (!banks[1]->resident_addresses.defined() || masked_fixed);
        DenseTensor gu_addresses, gu_host;
        std::uint64_t* gu_mapped = nullptr;
        if (paired_address_table) {
            gu_addresses = cuda::empty({2, banks[0]->experts}, device_table_options);
            gu_host = cuda::empty({2, banks[0]->experts}, host_table_options);
            TYLOINFER_NATIVE_CUDA_CHECK(
                cudaHostGetDevicePointer(reinterpret_cast<void**>(&gu_mapped), gu_host.data_ptr(), 0));
        }
        host_ids = cuda::empty(ids.sizes(), host_options.dtype(ids.scalar_type()));
        TYLOINFER_NATIVE_CUDA_CHECK(
            cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped_ids), host_ids.data_ptr(), 0));
        for (std::size_t role = 0; role < count; ++role) {
            const auto& bank = *banks[role];
            addresses[role] = bank.resident_addresses;
            if (addresses[role].defined() && !masked_fixed)
                continue;
            if (paired_address_table && role < 2) {
                addresses[role] = gu_addresses.select(0, role);
                host_addresses[role] = gu_host.select(0, role);
                mapped_addresses[role] = gu_mapped + role * bank.experts;
            } else if (consumes_stream_addresses) {
                addresses[role] = cuda::empty({bank.experts}, device_table_options);
                host_addresses[role] = cuda::empty({bank.experts}, host_table_options);
                TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped_addresses[role]),
                                                                     host_addresses[role].data_ptr(), 0));
            } else {
                host_addresses[role] = cuda::empty({bank.experts}, host_table_options.pinned_memory(false));
            }
        }
        if (offsets[count]) {
            auto& upload = *replay->upload;
            if (upload.reserve(static_cast<std::size_t>(offsets[count]), ids.options()) &&
                cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false))
                std::fprintf(stderr, "native_routed_upload_arena rows=%lld bytes=%zu\n",
                             static_cast<long long>(ids.size(0)), upload.host.nbytes());
            (void)upload.mapped_host();
        }
    }

    void begin(DecodeWindow& window, const DenseTensor& ids) {
        if (!uses_staging())
            return;
        // Every tile uses the same projection intervals in the window's
        // shared upload arena. Shrinking a tail tile must not move Up/Down
        // over images retained from the preceding tile.
        std::array<const weights::RoutedExpertBank*, 3> streamed{};
        std::size_t streamed_count = 0;
        for (std::size_t role = 0; role < count; ++role)
            if (!banks[role]->resident_addresses.defined())
                streamed[streamed_count++] = banks[role];
        if (streamed_count) {
            const auto partitions = weights::routed_upload_partitions(
                std::span{streamed}.first(streamed_count),
                std::min(replay->upload->device.nbytes(), replay->upload->host.nbytes()));
            std::size_t streamed_role = 0;
            offsets[0] = 0;
            for (std::size_t role = 0; role < count; ++role) {
                offsets[role + 1] = offsets[role];
                if (!banks[role]->resident_addresses.defined())
                    offsets[role + 1] += partitions[streamed_role++];
            }
        }
        const auto stream = current_stream(ids.get_device());
        auto& copy = *workspace->copy;
        if (!copy.use_dma)
            window.prepare_branch_stream(copy.owner, copy.pool);
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &capture));
        capturing = capture != cudaStreamCaptureStatusNone;
        for (auto& dependency : std::span(dependencies).first(dependency_count))
            dependency.wait.record(window, *replay, capturing);
        if (copy.use_dma)
            window.mark_current("expert_dma_route");
        if (!capturing)
            gate_up_ready->reset();
    }

    void publish_routes(const DenseTensor& ids, const void* input = nullptr, float* host_input = nullptr,
                        int elements = 0) {
        if (!uses_staging())
            return;
        const auto words = ids.numel() * (ids.scalar_type() == kInt64 ? 2 : 1);
        if (!ids.is_contiguous() || words > INT_MAX)
            throw std::invalid_argument("routed mailbox geometry is invalid");
        gate_up_ready->publish_routes(reinterpret_cast<const std::int32_t*>(ids.data_ptr()), mapped_ids,
                                      static_cast<int>(words), input, host_input, elements, cpu_clock());
    }

    std::shared_ptr<void> retain_residency(cuda::DecodeWindow& window) {
        std::array<std::shared_ptr<void>, 3> leases;
        for (std::size_t i = 0; i < dependency_count; ++i) {
            auto& dependency = dependencies[i];
            leases[i] = replay->retain(*dependency.cache);
            dependency.wait.bind(window, *replay,
                                 dependency.cache->graph_upload(banks[0]->target.index,
                                                                std::span(dependency.sources).first(dependency.count)));
        }
        if (resident_table) {
            banks[0]->cache->visit_resident(
                std::span{banks}.first(count), resident_table->snapshot,
                [this](auto role, auto expert, const DenseTensor* image) { publish_resident(role, expert, image); });
            resident_table->publish_generation();
        }
        if (dependency_count == 1)
            return std::move(leases[0]);
        return std::make_shared<decltype(leases)>(std::move(leases));
    }

    void select_routes(bool replay) {
        // The next route publication follows the previous layer's last expert read.
        workspace->clear_images();
        if (host_ids.scalar_type() == kInt32) {
            const auto* ids = host_ids.data_ptr<std::int32_t>();
            route_ids.assign(ids, ids + host_ids.numel());
        } else {
            const auto* ids = host_ids.data_ptr<std::int64_t>();
            route_ids.assign(ids, ids + host_ids.numel());
        }
        cuda::select_routed_graph_experts(route_ids, banks[0], banks[0]->experts, selected, resident_routes,
                                          replay && resident_table ? &resident_table->snapshot : nullptr, &route_slots);
        if (auto* profile = routed_replay_profile; profile && replay && resident_table) {
            profile->resident_kernel_experts += resident_routes.size();
            for (const auto expert : resident_routes) {
                for (std::size_t role = 0; role + 1 < count; ++role)
                    profile->resident_gate_up_bytes += banks[role]->bytes(expert);
                profile->resident_down_bytes += banks[count - 1]->bytes(expert);
            }
            for (const auto expert : route_ids)
                profile->resident_kernel_route_slots += resident_table->snapshot.ready(expert);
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
                                                        std::span{tables}.first(count),
                                                        std::span{workspace->images}.first(count)))
                return true;
        }
        for (std::size_t i = 0; i + 1 < count; ++i)
            load(i, replay);
        return false;
    }

    void serve(cuda::DecodeWindow& window) {
        upload_slots = replay->begin_upload_tile({banks[0], banks[1], banks[2]}, visit, tile, tiles, row_offset,
                                                 static_cast<int>(host_ids.size(0)));
        const auto ready = [&](RoutedTransferPhase& phase, cuda::DecodeWindow::Signal& signal,
                               std::span<const weights::RoutedImages> projections) {
            const auto& copy = *workspace->copy;
            const auto direct_bytes = copy.use_dma ? 0 : phase.finish_packet();
            const bool early = !copy.use_dma && direct_bytes && !phase.packing.empty();
            if (early)
                signal.publish_packet();
            if (!phase.packing.empty()) {
                const RoutedProfileScope profile(&RoutedReplayProfile::source_packing);
                const auto start = std::chrono::steady_clock::now();
                routed_copy_host_ranges(phase.packing, &RoutedReplayProfile::packing_copies);
                banks[0]->cache->record_graph_packing(
                    std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - start)
                        .count());
            }
            if (copy.use_dma) {
                phase.submit(window, signal, banks[0]->target.index, copy.native_mode, copy.transfer_signal,
                             projections);
            } else {
                signal.publish(true);
                if (!early)
                    signal.publish_packet();
            }
        };
        const auto images = std::span{workspace->images}.first(count);
        const auto publish_gate_up = [&] {
            phase_prepared(weights::RoutedPhase::gate_up, true);
            ready(*gate_up_copy, *gate_up_ready, images.first(count - 1));
            down_ready->begin_upload_timing();
        };
        if (shared_graph_cache) {
            select_routes(true);
            auto* host = cpu_experts ? &cpu_experts->buffers : nullptr;
            const auto misses = selected.size();
            const bool learn_cpu_split =
                host && misses && !pcie_fraction && banks[0]->cache->cpu_cost_learning_enabled();
            MoeCpuWorkload cpu_workload;
            if (host && !pcie_fraction) {
                cpu_workload.bytes = banks[0]->cache->graph_transfer_bytes(
                    std::span{banks}.first(count), selected,
                    upload_slots ? std::span{*upload_slots}.first(count) : std::span<weights::RoutedUploadSlots>{});
                for (std::size_t i = 0; i < selected.size(); ++i) {
                    cpu_workload.rows += route_slots[i].size();
                }
            }
            std::size_t cpu_quota = 0, cpu_count = 0;
            if (host) {
                cpu_quota = pcie_fraction ? static_cast<std::size_t>(std::lround(misses * (1.0 - *pcie_fraction)))
                                          : automatic_cpu_split.quota(misses, learn_cpu_split, cpu_workload);
                cpu_count = cpu_experts->select(route_ids, selected, cpu_quota, &route_slots);
                // Reserve only an assigned lane, before either transfer phase
                // is published. The GPU cannot enter the CPU join during this
                // one-time preparation; its wait measures the actual run.
                if (cpu_count)
                    cpu_experts->prepare_workspace();
                host->mark_host_routes(cpu_count != 0);
            }
            cpu_observation = {misses, cpu_quota, cpu_count, 0., learn_cpu_split};
            cpu_observation.workload = cpu_workload;
            if (cpu_count && cuda::env_flag("TYLOINFER_TRACE_KERNEL_DISPATCH", false)) {
                static std::atomic_flag reported{};
                if (!reported.test_and_set(std::memory_order_relaxed))
                    std::fprintf(stderr, "native_routed_host_math actual_match=1 cpu_experts=%zu automatic=%d\n",
                                 cpu_count, int(!pcie_fraction));
            }
            std::array<std::optional<weights::RoutedUpload>, 3> slices;
            std::array<const weights::RoutedUpload*, 3> uploads{};
            for (std::size_t role = 0; role < count; ++role) {
                if (!host_addresses[role].defined())
                    continue;
                auto* table = host_addresses[role].data_ptr<std::uint64_t>();
                // Captured snapshots only read the IDs selected by this replay.
                for (const auto expert : route_ids)
                    table[expert] = 0;
                if (selected.empty())
                    continue;
                if (banks[role]->resident.defined()) {
                    fill_fixed_addresses(role);
                    continue;
                }
                slices[role].emplace(graph_upload(role));
                uploads[role] = &*slices[role];
            }
            banks[0]->cache->prepare_graph_layer(std::span{banks}.first(count), selected, resident_routes,
                                                 std::span{uploads}.first(count), images,
                                                 [&](weights::RoutedPhase phase) {
                                                     if (phase == weights::RoutedPhase::gate_up) {
                                                         for (std::size_t i = 0; i + 1 < count; ++i)
                                                             if (uploads[i])
                                                                 append_graph_upload(i);
                                                         publish_gate_up();
                                                     } else {
                                                         if (uploads[count - 1])
                                                             append_graph_upload(count - 1);
                                                         phase_prepared(weights::RoutedPhase::down, true);
                                                         ready(*down_copy, *down_ready, images.last(1));
                                                     }
                                                 });
            if (cpu_count) {
                auto* profile = cuda::routed_replay_profile;
                const auto start = std::chrono::steady_clock::now();
                cpu_experts->run();
                // Preserve the original share feedback point. The GPU can
                // enter its wait after CPU math completes but before ready
                // is visible; that final wait is only a probe cost sample.
                if (learn_cpu_split)
                    cpu_observation.gpu_waiting = cpu_ready->timestamps()[2] != 0;
                const auto elapsed = std::chrono::steady_clock::now() - start;
                if (learn_cpu_split)
                    cpu_observation.cpu_ns = std::chrono::duration<double, std::nano>(elapsed).count();
                banks[0]->cache->record_cpu_execution(
                    cpu_count, std::chrono::duration_cast<std::chrono::nanoseconds>(elapsed).count());
                if (profile) {
                    profile->host_expert_math += elapsed;
                    profile->cpu_experts += cpu_count;
                }
                cpu_ready->publish(true);
            }
        } else {
            const bool resident = load_gate_up(true);
            publish_gate_up();
            if (!resident)
                load(count - 1, true);
            phase_prepared(weights::RoutedPhase::down, true);
            ready(*down_copy, *down_ready, images.last(1));
        }
    }

    void record_copies(const DenseTensor& ids, cudaStream_t compute, PublishedPayload gate_up = {},
                       PublishedPayload down_payload = {}, std::span<const DenseTensor> resident_views = {}) {
        auto& copy = *workspace->copy;
        if (!capturing || copy.use_dma)
            return;
        copy_start->record(compute);
        const auto stream = copy.owner.stream();
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream, copy_start->get(), 0));
        const auto down = count - 1;
        const auto* resident_ready = resident_table ? resident_table->mapped_ready() : nullptr;
        gate_up_copy->record(*gate_up_ready, copy.plan, ids, banks[0]->experts,
                             paired_address_table ? mapped_addresses[0] : nullptr,
                             paired_address_table ? addresses[0].data_ptr<std::uint64_t>() : nullptr, 2, copy.blocks,
                             copy.threads, stream, {}, gate_up, resident_ready, resident_views);
        down_copy->record(*down_ready, copy.plan, ids, banks[0]->experts, mapped_addresses[down],
                          mapped_addresses[down] ? addresses[down].data_ptr<std::uint64_t>() : nullptr, 1, copy.blocks,
                          copy.threads, stream, host_placement(), down_payload, resident_ready, resident_views);
    }

    void join_copy(const std::optional<RoutedTransferPhase>& phase, const DenseTensor& ids) const {
        if (!capturing || !phase || workspace->copy->use_dma)
            return;
        const auto stream = cuda::current_stream(ids.get_device());
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), phase->done.get(), 0));
    }

    void join_phase(weights::RoutedPhase phase, const DenseTensor& ids) {
        if (phase == weights::RoutedPhase::down && uses_staging() && !capturing) {
            // Warmup runs the same phases without the graph's replay server.
            // Bind Down only after Gate/Up has been submitted.
            load(count - 1);
            phase_prepared(phase, false);
        }
        join_copy(phase == weights::RoutedPhase::gate_up ? gate_up_copy : down_copy, ids);
    }

    void snapshot(std::size_t bank, const DenseTensor& ids, int tables = 1) const {
        if (capturing && mapped_addresses[bank]) {
            if (!workspace->copy->use_dma && (bank + 1 == count || paired_address_table))
                return;
            const auto stream = cuda::current_stream(ids.get_device());
            const bool down = bank + 1 == count;
            const auto& ready = down ? down_ready : gate_up_ready;
            const auto words = down ? host_placement() : PublishedWords{};
            const auto snapshot_ids = [&](const auto* route_ids) {
                cuda::snapshot_routed_addresses(mapped_addresses[bank], addresses[bank].data_ptr<std::uint64_t>(),
                                                route_ids, ids.numel(), banks[bank]->experts, stream.stream(),
                                                ready->admission_flag(), tables, nullptr, nullptr, words);
            };
            if (ids.scalar_type() == kInt32)
                snapshot_ids(ids.data_ptr<std::int32_t>());
            else if (ids.scalar_type() == kInt64)
                snapshot_ids(ids.data_ptr<std::int64_t>());
            else
                throw std::invalid_argument("routed graph snapshot requires integer expert IDs");
        }
    }

    void snapshot_plan(weights::RoutedPhase phase, PublishedPayload payload) const {
        if (!workspace->copy->use_dma)
            return;
        const bool down = phase == weights::RoutedPhase::down;
        const auto& ready = down ? down_ready : gate_up_ready;
        ready->snapshot(payload.mapped, payload.device, payload.bytes, down ? host_placement() : PublishedWords{});
    }

    void snapshot_gate_up(const DenseTensor& ids) const {
        if (paired_address_table)
            snapshot(0, ids, 2);
        else {
            snapshot(0, ids);
            snapshot(1, ids);
        }
    }

    weights::RoutedUpload graph_upload(std::size_t i) {
        const auto offset = offsets[i];
        const auto length = static_cast<std::size_t>(offsets[i + 1] - offset);
        auto& upload = *replay->upload;
        auto* destination = upload.device.data_ptr<std::byte>() + offset;
        auto* source = upload.host.data_ptr<std::byte>() + offset;
        auto& phase = i + 1 == count ? *down_copy : *gate_up_copy;
        return {{source, length},
                {destination, length},
                {host_addresses[i].data_ptr<std::uint64_t>(), static_cast<std::size_t>(banks[i]->experts)},
                workspace->copy->direct_sources ? upload.mapped_host() + offset : nullptr,
                phase.packing,
                workspace->copy->direct_sources && upload_slots ? &(*upload_slots)[i] : nullptr,
                static_cast<std::size_t>(offset),
                retain_images ? upload.device.narrow(0, offset, length) : DenseTensor{}};
    }

    void append_graph_upload(std::size_t i) {
        const auto offset = offsets[i];
        auto& projection = workspace->images[i];
        if (!workspace->copy->use_dma)
            projection.wait_for_uploads();
        auto& phase = i + 1 == count ? *down_copy : *gate_up_copy;
        auto& upload = *replay->upload;
        if (workspace->copy->use_dma) {
            // Native DMA retains its exact descriptor/alias submission order.
            phase.append(upload.mapped_host() + offset, upload.device.data_ptr<std::byte>() + offset,
                         projection.upload_bytes, upload.host.data_ptr<std::byte>() + offset);
            for (const auto& copy : projection.graph_copies)
                phase.append(copy.mapped, copy.destination, copy.bytes, copy.source);
        } else {
            phase.append_staged(upload.mapped_host() + offset, upload.device.data_ptr<std::byte>() + offset,
                                projection.upload_bytes);
            for (const auto& copy : projection.graph_copies) {
                if (copy.staged)
                    phase.append_staged(copy.mapped, copy.destination, copy.bytes);
                else
                    phase.append(copy.mapped, copy.destination, copy.bytes, nullptr);
            }
        }
    }

    void fill_fixed_addresses(std::size_t role) {
        auto* table = host_addresses[role].data_ptr<std::uint64_t>();
        const auto& bank = *banks[role];
        const auto base = reinterpret_cast<std::uintptr_t>(bank.resident.data_ptr());
        // selected excludes complete resident experts and CPU-assigned experts.
        for (const auto expert : selected)
            table[expert] = base + bank.offset(expert);
    }

    void load(std::size_t i, bool replaying = false) {
        if (!host_addresses[i].defined()) {
            if (retain_images)
                workspace->images[i] = banks[i]->cache->prepare(*banks[i], selected, nullptr, false);
            return;
        }
        const auto stream = cuda::current_stream(banks[0]->target.index);
        auto* table = host_addresses[i].data_ptr<std::uint64_t>();
        std::fill_n(table, banks[i]->experts, 0);
        if (banks[i]->resident.defined()) {
            fill_fixed_addresses(i);
            if (retain_images)
                workspace->images[i] = banks[i]->cache->prepare(*banks[i], selected, nullptr, false);
            if (!replaying && mapped_addresses[i])
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(addresses[i].data_ptr(), table, addresses[i].nbytes(),
                                                            cudaMemcpyHostToDevice, stream.stream()));
            return;
        }
        if (selected.empty())
            return;
        auto& projection = workspace->images[i];
        if (replaying) {
            const auto upload = graph_upload(i);
            projection = banks[i]->cache->prepare(*banks[i], selected, &upload);
            append_graph_upload(i);
        } else {
            // Warm the computation using the same bounded upload workspace
            // as replay, without admitting temporary expert allocations.
            const auto offset = offsets[i];
            const auto arena = replay->upload->device.narrow(0, offset, offsets[i + 1] - offset);
            projection = banks[i]->cache->prepare_on_stream(*banks[i], selected, arena, stream);
            assert(projection.images.size() == selected.size());
            for (std::size_t j = 0; j < selected.size(); ++j)
                table[selected[j]] = reinterpret_cast<std::uintptr_t>(projection.images[j].data_ptr());
            projection.wait();
            projection.retire();
            if (mapped_addresses[i])
                TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(addresses[i].data_ptr(), table, addresses[i].nbytes(),
                                                            cudaMemcpyHostToDevice, stream.stream()));
        }
    }
};

struct RoutedGraphRegistry {
    std::shared_ptr<RoutedImageWorkspace> images = std::make_shared<RoutedImageWorkspace>();
    using Key = std::tuple<std::array<const weights::RoutedExpertBank*, 3>, int, std::int64_t>;
    std::map<Key, std::shared_ptr<RoutedGraphStage>> layers;
    template <class Stage, class Create>
    std::shared_ptr<Stage> acquire(const std::array<const weights::RoutedExpertBank*, 3>& banks, int tile,
                                   std::int64_t visit, Create create) {
        auto& slot = layers[{banks, tile, visit}];
        if (!slot)
            slot = create(images);
        auto result = std::dynamic_pointer_cast<Stage>(slot);
        if (!result)
            throw std::logic_error("routed graph operator contract changed");
        return result;
    }
    static RoutedGraphRegistry& of(DecodeWindow& window) {
        static const char identity{};
        return *window.workspace<RoutedGraphRegistry>(&identity,
                                                      [] { return std::make_shared<RoutedGraphRegistry>(); });
    }
};

inline void prepare_routed_stage(DecodeWindow& window, const std::shared_ptr<RoutedGraphStage>& stage) {
    if (!stage->uses_staging())
        return;
    auto task = routed_graph_task(
        stage.get(), {stage->gate_up_ready.get(), stage->down_ready.get(), stage->cpu_ready.get()},
        [stage] {
            stage->replay->reset_upload_tiles();
            stage->cpu_observation = {};
            stage->gate_up_copy->reset();
            stage->down_copy->reset();
        },
        [workspace = stage->workspace]() noexcept { workspace->clear_images(); },
        [stage] {
            stage->finish_cpu_observation();
            if (!stage->observe_routes)
                return;
            stage->banks[0]->cache->observe_routes(std::span{stage->banks}.first(stage->count), stage->host_ids,
                                                   stage->row_offset, stage->row_total, stage->route_prefill,
                                                   stage->visit, stage->visits);
        },
        stage->dependency_count
            ? std::function<std::shared_ptr<void>()>([stage, &window] { return stage->retain_residency(window); })
            : std::function<std::shared_ptr<void>()>{});
    prepare_routed_graph(
        window, true, true, std::move(task), [stage] { stage->gate_up_ready->wait_route(); },
        [stage, &window] {
            for (const auto& dependency : std::span(stage->dependencies).first(stage->dependency_count))
                dependency.wait.routes_published();
            stage->serve(window);
        });
}

inline void warmup_routed_stage(RoutedGraphStage& stage) {
    if (!stage.uses_staging() || stage.capturing)
        return;
    stage.gate_up_ready->wait_route();
    stage.load_gate_up();
    stage.phase_prepared(weights::RoutedPhase::gate_up, false);
}
} // namespace tyloi::cuda
