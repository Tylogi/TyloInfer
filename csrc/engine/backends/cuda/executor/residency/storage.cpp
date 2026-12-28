#include "engine/backends/cuda/executor/residency/storage.h"

namespace tyloi::weights {
int routed_dma_mode() {
    const auto* option = cuda::env_lookup("TYLOINFER_MOE_NATIVE_DMA_BATCH");
    const auto mode = option ? std::clamp(std::atoi(option), 0, 2) : 2;
    return mode && cuda::NativeDmaBatch::available() ? mode : 0;
}

void submit_routed_backup_host_copy(const std::shared_ptr<RoutedBackupHostCopy>& copy) {
    if (!copy || !copy->mark_queued())
        return;
    try {
        submit_weight_prefetch(std::packaged_task<void()>([copy] {
            copy->try_run();
            copy->retire_task();
        }));
    } catch (...) {
        copy->retire_task();
        // Submission failure cannot undo weights already overwritten by DMA.
        // Complete the existing CPU tail cooperatively using its retained data.
        copy->finish();
    }
}

void wait_routed_sources(std::span<const std::shared_ptr<const RoutedLayerUpload>> dependencies) {
    for (const auto& upload : dependencies)
        if (!upload->landed())
            upload->wait();
}

std::size_t pack_routed_resident_copies(std::span<const RoutedResidentCopy> copies, const DenseTensor& packet) {
    std::vector<HostCopy> packing;
    std::size_t bytes = 0;
    for (const auto& copy : copies) {
        if (copy.mapped_source)
            continue;
        const auto size = copy.target.nbytes();
        if (!packet.defined() || size > packet.nbytes() - bytes)
            throw std::logic_error("resident upload exceeds its host packet");
        packing.push_back({packet.data_ptr<std::byte>() + bytes, copy.source, size});
        bytes += size;
    }
    if (!packing.empty())
        copy_host_ranges(packing);
    return bytes;
}

void queue_routed_resident_copies(std::span<const RoutedResidentCopy> copies, std::span<const std::size_t> group_ends,
                                  const DenseTensor& packet, const cuda::StreamHandle& transfer,
                                  RoutedResidentUpload& progress, std::span<const RoutedResidentBackupCopy> backups,
                                  std::span<const std::size_t> backup_ends, int mode,
                                  RoutedResidentSubmitProfile* profile) {
    const bool batch = mode && copies.size() > 1;
    std::vector<cuda::DmaCopy> transfers;
    std::vector<CUdeviceptr> aliases;
    transfers.reserve(copies.size());
    if (batch)
        aliases.reserve(copies.size());
    std::size_t offset = 0;
    std::size_t coalesced = 0;
    std::optional<CUdeviceptr> packet_alias;
    {
        std::size_t group = 0;
        std::size_t begin = 0;
        std::size_t backup_begin = 0;
        for (const auto end : group_ends) {
            if (!backup_ends.empty()) {
                const auto backup_end = backup_ends[group];
                const auto before_d2h =
                    profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                for (const auto& backup : backups.subspan(backup_begin, backup_end - backup_begin)) {
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(backup.target.data_ptr(), backup.source.data_ptr(),
                                                                backup.source.nbytes(), cudaMemcpyDeviceToHost,
                                                                transfer.stream()));
                    if (profile) {
                        ++profile->d2h_calls;
                        profile->d2h_bytes += backup.source.nbytes();
                    }
                }
                if (profile)
                    profile->d2h_ms +=
                        std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before_d2h)
                            .count();
                backup_begin = backup_end;
            }
            transfers.clear();
            aliases.clear();
            const TensorStorage* previous_packed_backing = nullptr;
            for (const auto& copy : copies.subspan(begin, end - begin)) {
                auto* source = copy.source;
                auto alias = reinterpret_cast<CUdeviceptr>(copy.mapped_source);
                const auto bytes = copy.target.nbytes();
                const bool packed = !alias;
                if (packed) {
                    auto* destination = packet.data_ptr<std::byte>() + offset;
                    if (batch && !packet_alias) {
                        cudaPointerAttributes attributes{};
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaPointerGetAttributes(&attributes, packet.data_ptr()));
                        packet_alias = reinterpret_cast<CUdeviceptr>(attributes.devicePointer);
                    }
                    if (packet_alias.value_or(0))
                        alias = *packet_alias + offset;
                    source = destination;
                    offset += bytes;
                }
                const auto before_record_stream =
                    profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
                copy.target.record_stream(reinterpret_cast<std::uintptr_t>(transfer.stream()), transfer.lifetime());
                if (profile) {
                    ++profile->record_stream_calls;
                    profile->record_stream_ms += std::chrono::duration<double, std::milli>(
                                                     std::chrono::steady_clock::now() - before_record_stream)
                                                     .count();
                }
                // The packet owns one contiguous pinned range. Combine copies
                // only when the device views also belong to the same backing.
                const auto* backing = packed ? copy.target.storage().get() : nullptr;
                if (backing && backing == previous_packed_backing) {
                    auto& previous = transfers.back();
                    if (static_cast<const std::byte*>(previous.source) + previous.bytes == source &&
                        static_cast<std::byte*>(previous.destination) + previous.bytes == copy.target.data_ptr()) {
                        previous.bytes += bytes;
                        ++coalesced;
                        continue;
                    }
                }
                previous_packed_backing = backing;
                transfers.push_back({copy.target.data_ptr(), source, bytes});
                if (batch)
                    aliases.push_back(alias);
            }
            std::size_t index = 0;
            const auto before_h2d =
                profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
            submit_routed_copies(transfers, transfer.stream(), batch ? mode : 0,
                                 [&](const void*, std::size_t) { return aliases[index++]; });
            if (profile) {
                profile->h2d_ms +=
                    std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before_h2d).count();
                ++profile->h2d_batches;
                profile->h2d_ranges += transfers.size();
                for (const auto& copy : transfers)
                    profile->h2d_bytes += copy.bytes;
            }
            progress.record(group++, transfer.stream(), profile);
            begin = end;
        }
    }
    if (coalesced && cuda::env_flag("TYLOINFER_TRACE_RESIDENCY_POOLS", false)) {
        static std::atomic_flag reported;
        if (!reported.test_and_set(std::memory_order_relaxed))
            std::fprintf(stderr, "runtime_routed_dma_coalesced ranges_removed=%zu\n", coalesced);
    }
}

void submit_routed_resident_upload(std::shared_ptr<RoutedResidentUpload> progress,
                                   std::vector<RoutedResidentCopy> copies, std::vector<std::size_t> group_ends,
                                   DenseTensor packet, const cuda::StreamHandle& producer,
                                   std::shared_ptr<cuda::Stream> transfer) {
    auto readers_done = cuda::make_graph_resource<cuda::Event>();
    readers_done->record(producer.stream());
    submit_weight_prefetch(std::packaged_task<void()>(
        [progress = std::move(progress), copies = std::move(copies), group_ends = std::move(group_ends),
         packet = std::move(packet), readers_done = std::move(readers_done), transfer = std::move(transfer)]() mutable {
            try {
                const cuda::DeviceGuard guard(transfer->device());
                transfer->wait(*readers_done);
                // Retire the producer event before publishing completion so it cannot race pinned RAM reclamation.
                readers_done.reset();
                const cuda::WaitingComputeScope waiting;
                pack_routed_resident_copies(copies, packet);
                queue_routed_resident_copies(copies, group_ends, packet,
                                             cuda::StreamHandle(transfer->device(), transfer->get(), transfer),
                                             *progress);
            } catch (...) {
                const auto error = std::current_exception();
                try {
                    transfer->synchronize();
                } catch (...) {
                    std::terminate();
                }
                progress->fail(error);
            }
        }));
}

bool RoutedUploadPacket::reserve(std::size_t bytes, const TensorOptions& options) {
    const cuda::PinnedReclaimPause optional_packet;
    if (!bytes || (device.defined() && device.nbytes() >= bytes))
        return false;
    if (bytes > std::size_t(INT64_MAX))
        throw std::overflow_error("routed upload packet is too large");
    const auto size = static_cast<std::int64_t>(bytes);
    auto target = cuda::empty({size}, options.dtype(kUInt8));
    auto source = cuda::allocate_pinned_upload(bytes);
    device = std::move(target);
    host = std::move(source);
    mapped_ = nullptr;
    return true;
}

const std::byte* RoutedUploadPacket::mapped_host() {
    if (!mapped_) {
        void* pointer = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&pointer, host.data_ptr(), 0));
        mapped_ = static_cast<const std::byte*>(pointer);
    }
    return mapped_;
}

std::int64_t RoutedResidentSignals::storage_words(std::size_t groups) {
    constexpr auto limit = std::size_t(std::numeric_limits<std::int64_t>::max()) / sizeof(std::uint32_t);
    if (groups >= limit)
        throw std::overflow_error("resident signal storage is too large");
    return static_cast<std::int64_t>(std::min(std::bit_ceil(groups + 1), limit));
}

RoutedResidentSignals::RoutedResidentSignals(Device device, std::size_t groups)
    : words_(signal_storage(groups)), one_(cuda::empty({1}, TensorOptions{}.device(device).dtype(kInt32))) {
    void* mapped = nullptr;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, words_.data_ptr(), 0));
    mapped_ = static_cast<const std::uint32_t*>(mapped);
    words_.data_ptr<std::uint32_t>()[words_.numel() - 1] = 1;
}

bool RoutedResidentSignals::landed(std::size_t group) const {
    const volatile auto* words = words_.data_ptr<std::uint32_t>();
    if (!words[group])
        return false;
    std::atomic_thread_fence(std::memory_order_acquire);
    return true;
}

void RoutedResidentSignals::record(std::size_t group, cudaStream_t stream, RoutedResidentSubmitProfile* profile) {
    const auto started = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    if (!initialized_) {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(one_.data_ptr(),
                                                    words_.data_ptr<std::uint32_t>() + words_.numel() - 1,
                                                    sizeof(std::uint32_t), cudaMemcpyHostToDevice, stream));
        initialized_ = true;
        if (profile)
            ++profile->landing_calls;
    }
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(words_.data_ptr<std::uint32_t>() + group, one_.data_ptr(),
                                                sizeof(std::uint32_t), cudaMemcpyDeviceToHost, stream));
    if (profile) {
        ++profile->landing_calls;
        profile->landing_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - started).count();
    }
}

bool RoutedResidentUpload::ready(std::size_t group) const {
    const auto count = recorded_.load(std::memory_order_acquire);
    if (count == failed || count <= group)
        return false;
    if (completed_.load(std::memory_order_acquire) > group)
        return true;
    if (!events_[group].ready())
        return false;
    note_complete(group);
    return true;
}

const cuda::Event& RoutedResidentUpload::wait_recorded(std::size_t group) const {
    // CUDA treats a wait on an event that was never recorded as complete.
    auto count = recorded_.load(std::memory_order_acquire);
    while (count <= group) {
        recorded_.wait(count, std::memory_order_acquire);
        count = recorded_.load(std::memory_order_acquire);
    }
    if (count == failed)
        std::rethrow_exception(error_);
    return events_[group];
}

void RoutedResidentUpload::record(std::size_t group, cudaStream_t stream, RoutedResidentSubmitProfile* profile) {
    if (signals_)
        signals_->record(group, stream, profile);
    const auto before_event = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
    events_[group].record(stream);
    if (profile) {
        ++profile->event_calls;
        profile->event_ms +=
            std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before_event).count();
    }
    if (signals_) {
        const auto before_query = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        const auto status = cudaStreamQuery(stream);
        if (status != cudaErrorNotReady)
            TYLOINFER_NATIVE_CUDA_CHECK(status);
        if (profile) {
            ++profile->stream_query_calls;
            profile->stream_query_ms +=
                std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - before_query).count();
        }
    }
    recorded_.store(group + 1, std::memory_order_release);
    recorded_.notify_all();
}

void RoutedResidentUpload::note_complete(std::size_t group) const {
    // The same transfer stream completed this group and its predecessors.
    auto completed = completed_.load(std::memory_order_relaxed);
    while (completed <= group && !completed_.compare_exchange_weak(completed, group + 1, std::memory_order_release,
                                                                   std::memory_order_relaxed)) {
    }
}

RoutedBackupHostCopy::RoutedBackupHostCopy(std::shared_ptr<const RoutedLayerUpload> fence, std::vector<Copy> copies,
                                           bool profile)
    : fence_(std::move(fence)), copies_(std::move(copies)), profile_(profile) {
    ranges_.reserve(copies_.size());
    for (const auto& copy : copies_) {
        if (!copy.source.defined() || !copy.target.defined() || !copy.source.device().is_cpu() ||
            !copy.target.device().is_cpu() || !copy.source.is_contiguous() || !copy.target.is_contiguous() ||
            copy.source.nbytes() != copy.target.nbytes())
            throw std::invalid_argument("invalid staged backup host copy");
        ranges_.push_back({copy.target.data_ptr(), copy.source.data_ptr(), copy.target.nbytes()});
        if (copy.target.nbytes() > SIZE_MAX - bytes_)
            throw std::overflow_error("backup copy size overflows");
        bytes_ += copy.target.nbytes();
    }
    images_ = copies_.size();
}

bool RoutedBackupHostCopy::ready() const {
    const auto state = state_.load(std::memory_order_acquire);
    if (state == failed)
        std::rethrow_exception(error_);
    return state == completed;
}

void RoutedBackupHostCopy::fail(std::exception_ptr error) noexcept {
    unsigned expected = pending;
    if (!state_.compare_exchange_strong(expected, running, std::memory_order_acq_rel))
        return;
    error_ = std::move(error);
    state_.store(failed, std::memory_order_release);
    state_.notify_all();
}

void RoutedBackupHostCopy::try_run(Copier copier) noexcept {
    unsigned expected = pending;
    if (!state_.compare_exchange_strong(expected, running, std::memory_order_acq_rel))
        return;
    using Clock = std::chrono::steady_clock;
    const auto start = profile_ ? Clock::now() : Clock::time_point{};
    bool gpu_complete = !fence_;
    try {
        if (fence_ && !fence_->landed())
            fence_->wait();
        gpu_complete = true;
        const auto gpu_at = profile_ ? Clock::now() : Clock::time_point{};
        copier(ranges_);
        const auto copied_at = profile_ ? Clock::now() : Clock::time_point{};
        // Drop packet/target leases before exposing CPU completion.
        copies_.clear();
        ranges_.clear();
        fence_.reset();
        state_.store(completed, std::memory_order_release);
        state_.notify_all();
        if (profile_)
            std::fprintf(stderr, "runtime_routed_backup_host_copy bytes=%zu images=%zu gpu_wait_ms=%.3f copy_ms=%.3f\n",
                         bytes_, images_, std::chrono::duration<double, std::milli>(gpu_at - start).count(),
                         std::chrono::duration<double, std::milli>(copied_at - gpu_at).count());
    } catch (...) {
        error_ = std::current_exception();
        // If a device failure prevented a fence, keep its owners until
        // the enclosing admission teardown retires that GPU batch.
        if (gpu_complete) {
            copies_.clear();
            ranges_.clear();
            fence_.reset();
        }
        state_.store(failed, std::memory_order_release);
        state_.notify_all();
    }
}

void RoutedBackupHostCopy::finish() {
    try_run();
    auto state = state_.load(std::memory_order_acquire);
    while (state == pending || state == running) {
        state_.wait(state, std::memory_order_acquire);
        state = state_.load(std::memory_order_acquire);
    }
    if (state == failed)
        std::rethrow_exception(error_);
}

DenseTensor RoutedAllocationBatch::allocate(Device device, std::size_t bytes, std::size_t capacity) {
    if (!bytes || bytes > std::numeric_limits<std::size_t>::max() - (alignment - 1))
        throw std::invalid_argument("invalid routed image size");
    const auto stride = (bytes + alignment - 1) & ~(alignment - 1);
    if (stride > remaining() || backing_.device() != device) {
        backing_ = cuda::allocate_routed_segment(device, std::max(stride, capacity));
        used_ = 0;
    }
    auto view = backing_.narrow(0, static_cast<std::int64_t>(used_), static_cast<std::int64_t>(bytes));
    used_ += stride;
    return view;
}

} // namespace tyloi::weights
