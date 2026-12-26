#pragma once
#include "engine/backends/cuda/native/memory.h"

#include "engine/backends/cpu/native/host_copy.h"
#include "engine/backends/cuda/executor/graph/registry.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/dma_batch.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/weights/cache/lru.h"
#include "engine/weights/cache/routed_placement.h"
#include "engine/weights/cache/routed_pool.h"
#include "engine/weights/cache/routed_sources.h"
#include "engine/weights/prefetch.h"
#include "engine/tensor/tensor.h"

#include <algorithm>
#include <array>
#include <atomic>
#include <bit>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <exception>
#include <limits>
#include <memory>
#include <new>
#include <optional>
#include <span>
#include <tuple>
#include <type_traits>
#include <unordered_map>
#include <unordered_set>
#include <vector>

namespace tyloi::weights {

namespace detail {
// The driver's available-memory sample can fall after the initial boundary
// reclaim. A final shortage must still be offered to the revocable cache,
// rather than only trimming idle allocator pages and rejecting the request.
// Retry once: live aliases or a changing driver budget cannot cause unbounded
// eviction or an admission loop.
template <class Available, class Trim, class Reclaim>
std::size_t finish_routed_graph_reservation(std::size_t required, Available available, Trim trim, Reclaim reclaim) {
    auto bytes = available();
    if (bytes >= required)
        return bytes;
    trim();
    bytes = available();
    if (bytes >= required)
        return bytes;
    reclaim();
    bytes = available();
    if (bytes < required) {
        trim();
        bytes = available();
    }
    return bytes;
}
} // namespace detail

// Host-served variants on one serial stream reuse the packet across layers.
// Their recorded programs take upload addresses from replay descriptors.
struct RoutedUploadPacket {
    DenseTensor host, device;

    bool reserve(std::size_t bytes, const TensorOptions& options) {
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

    const std::byte* mapped_host() {
        if (!mapped_) {
            void* pointer = nullptr;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&pointer, host.data_ptr(), 0));
            mapped_ = static_cast<const std::byte*>(pointer);
        }
        return mapped_;
    }

  private:
    const std::byte* mapped_ = nullptr;
};

inline int routed_dma_mode() {
    const auto* option = cuda::env_lookup("TYLOINFER_MOE_NATIVE_DMA_BATCH");
    const auto mode = option ? std::clamp(std::atoi(option), 0, 2) : 2;
    return mode && cuda::NativeDmaBatch::available() ? mode : 0;
}

template <class Alias>
bool submit_routed_copies(std::span<const cuda::DmaCopy> copies, cudaStream_t stream, int mode, Alias alias) {
    if (cuda::NativeDmaBatch::submit(copies, stream, mode, alias))
        return true;
    for (const auto& copy : copies)
        TYLOINFER_NATIVE_CUDA_CHECK(
            cudaMemcpyAsync(copy.destination, copy.source, copy.bytes, cudaMemcpyHostToDevice, stream));
    return false;
}

struct RoutedResidentCopy {
    DenseTensor target;
    const std::byte* source;
    const std::byte* mapped_source;
};

struct RoutedResidentBackupCopy {
    DenseTensor source, target;
};

inline constexpr std::size_t routed_upload_slots = 3;

// Optional host submission timings; all fields are subsets of submit_ms.
struct RoutedResidentSubmitProfile {
    double d2h_ms = 0, h2d_ms = 0, record_stream_ms = 0;
    double landing_ms = 0, event_ms = 0, stream_query_ms = 0;
    std::size_t d2h_calls = 0, d2h_bytes = 0;
    std::size_t h2d_batches = 0, h2d_ranges = 0, h2d_bytes = 0;
    std::size_t record_stream_calls = 0, landing_calls = 0, event_calls = 0, stream_query_calls = 0;
};

class RoutedResidentSignals {
    static std::int64_t storage_words(std::size_t groups) {
        constexpr auto limit = std::size_t(std::numeric_limits<std::int64_t>::max()) / sizeof(std::uint32_t);
        if (groups >= limit)
            throw std::overflow_error("resident signal storage is too large");
        return static_cast<std::int64_t>(std::min(std::bit_ceil(groups + 1), limit));
    }

  public:
    static DenseTensor signal_storage(std::size_t groups) {
        const cuda::PinnedReclaimPause optional_signals;
        return cuda::empty({storage_words(groups)}, TensorOptions{}.device(kCPU).dtype(kInt32).pinned_memory(true));
    }
    RoutedResidentSignals(Device device, std::size_t groups)
        : words_(signal_storage(groups)), one_(cuda::empty({1}, TensorOptions{}.device(device).dtype(kInt32))) {
        void* mapped = nullptr;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&mapped, words_.data_ptr(), 0));
        mapped_ = static_cast<const std::uint32_t*>(mapped);
        words_.data_ptr<std::uint32_t>()[words_.numel() - 1] = 1;
    }

    bool fits(Device device, std::size_t groups) const {
        return one_.device() == device && std::size_t(words_.numel()) > groups;
    }
    void reset(std::size_t groups) { std::fill_n(words_.data_ptr<std::uint32_t>(), groups, 0); }
    const std::uint32_t* mapped(std::size_t group) const { return mapped_ + group; }
    bool landed(std::size_t group) const {
        const volatile auto* words = words_.data_ptr<std::uint32_t>();
        if (!words[group])
            return false;
        std::atomic_thread_fence(std::memory_order_acquire);
        return true;
    }
    void record(std::size_t group, cudaStream_t stream, RoutedResidentSubmitProfile* profile = nullptr) {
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

  private:
    DenseTensor words_, one_;
    const std::uint32_t* mapped_ = nullptr;
    bool initialized_ = false;
};

class RoutedResidentUpload {
  public:
    explicit RoutedResidentUpload(std::size_t groups, std::shared_ptr<RoutedResidentSignals> signals = {})
        : events_(groups), signals_(std::move(signals)) {}

    bool ready(std::size_t group) const {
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

    // A landing word proves that consumers can use the copied bytes.
    // Reusing upload slots and retiring their events still requires ready().
    bool landed(std::size_t group) const {
        const auto count = recorded_.load(std::memory_order_acquire);
        return count != failed && count > group &&
               (completed_.load(std::memory_order_acquire) > group || (signals_ && signals_->landed(group)));
    }

    const cuda::Event& wait_recorded(std::size_t group) const {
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

    void wait(std::size_t group) const {
        wait_recorded(group).synchronize();
        note_complete(group);
    }

    void consumer_completed_wait(std::size_t group) const noexcept { note_complete(group); }

    void record(std::size_t group, cudaStream_t stream, RoutedResidentSubmitProfile* profile = nullptr) {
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
            const auto before_query =
                profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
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

    void fail(std::exception_ptr error) noexcept {
        error_ = std::move(error);
        recorded_.store(failed, std::memory_order_release);
        recorded_.notify_all();
    }

    const std::uint32_t* mapped_flag(std::size_t group) const { return signals_ ? signals_->mapped(group) : nullptr; }

  private:
    void note_complete(std::size_t group) const {
        // The same transfer stream completed this group and its predecessors.
        auto completed = completed_.load(std::memory_order_relaxed);
        while (completed <= group && !completed_.compare_exchange_weak(completed, group + 1, std::memory_order_release,
                                                                       std::memory_order_relaxed)) {
        }
    }

    static constexpr auto failed = std::numeric_limits<std::size_t>::max();
    std::vector<cuda::Event> events_;
    std::shared_ptr<RoutedResidentSignals> signals_;
    std::atomic_size_t recorded_{0};
    mutable std::atomic_size_t completed_{0};
    std::exception_ptr error_;
};

struct RoutedLayerUpload {
    std::shared_ptr<RoutedResidentUpload> batch;
    std::size_t group;

    bool ready() const { return batch->ready(group); }
    bool landed() const { return batch->landed(group); }
    void wait() const { batch->wait(group); }
    const cuda::Event& wait_recorded() const { return batch->wait_recorded(group); }
    void consumer_completed_wait() const noexcept { batch->consumer_completed_wait(group); }
    const std::uint32_t* mapped_flag() const { return batch->mapped_flag(group); }
};

// A bounded admission slot owns one CPU tail of an already recorded D2H batch.
// Readers can claim queued work themselves, so shared prefetch workers never
// need a free worker merely to satisfy their own backup read.
class RoutedBackupHostCopy {
  public:
    struct Copy {
        DenseTensor source, target;
        std::shared_ptr<const void> owner;
    };
    using Copier = void (*)(const std::vector<HostCopy>&);
    RoutedBackupHostCopy(std::shared_ptr<const RoutedLayerUpload> fence, std::vector<Copy> copies, bool profile = false)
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
    bool ready() const {
        const auto state = state_.load(std::memory_order_acquire);
        if (state == failed)
            std::rethrow_exception(error_);
        return state == completed;
    }
    bool reusable() const { return ready() && !queued_.load(std::memory_order_acquire); }
    bool mark_queued() noexcept {
        bool expected = false;
        return queued_.compare_exchange_strong(expected, true, std::memory_order_acq_rel);
    }
    void retire_task() noexcept { queued_.store(false, std::memory_order_release); }
    // Submission failures occur before this work can be claimed by a worker.
    // Retain its leases until the enclosing GPU failure teardown has finished.
    void fail(std::exception_ptr error) noexcept {
        unsigned expected = pending;
        if (!state_.compare_exchange_strong(expected, running, std::memory_order_acq_rel))
            return;
        error_ = std::move(error);
        state_.store(failed, std::memory_order_release);
        state_.notify_all();
    }
    void try_run(Copier copier = &copy_host_ranges) noexcept {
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
                std::fprintf(stderr,
                             "runtime_routed_backup_host_copy bytes=%zu images=%zu gpu_wait_ms=%.3f copy_ms=%.3f\n",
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
    void finish() {
        try_run();
        auto state = state_.load(std::memory_order_acquire);
        while (state == pending || state == running) {
            state_.wait(state, std::memory_order_acquire);
            state = state_.load(std::memory_order_acquire);
        }
        if (state == failed)
            std::rethrow_exception(error_);
    }

  private:
    static constexpr unsigned pending = 0, running = 1, completed = 2, failed = 3;
    std::atomic<unsigned> state_{pending};
    std::atomic<bool> queued_{false};
    std::exception_ptr error_;
    std::shared_ptr<const RoutedLayerUpload> fence_;
    std::vector<Copy> copies_;
    std::vector<HostCopy> ranges_;
    std::size_t bytes_ = 0, images_ = 0;
    bool profile_;
};

inline void submit_routed_backup_host_copy(const std::shared_ptr<RoutedBackupHostCopy>& copy) {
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

inline void wait_routed_sources(std::span<const std::shared_ptr<const RoutedLayerUpload>> dependencies) {
    for (const auto& upload : dependencies)
        if (!upload->landed())
            upload->wait();
}

// Sources and the idle packet are retained by the caller until the queued
// transfers retire. Packing itself needs no CUDA calls or device ownership.
inline std::size_t pack_routed_resident_copies(std::span<const RoutedResidentCopy> copies, const DenseTensor& packet) {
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

inline void queue_routed_resident_copies(std::span<const RoutedResidentCopy> copies,
                                         std::span<const std::size_t> group_ends, const DenseTensor& packet,
                                         const cuda::StreamHandle& transfer, RoutedResidentUpload& progress,
                                         std::span<const RoutedResidentBackupCopy> backups = {},
                                         std::span<const std::size_t> backup_ends = {}, int mode = routed_dma_mode(),
                                         RoutedResidentSubmitProfile* profile = nullptr) {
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

inline void submit_routed_resident_upload(std::shared_ptr<RoutedResidentUpload> progress,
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

// A replay updates only addresses whose resident images changed or are still uploading.
class RoutedResidentSnapshot {
  public:
    enum class State : std::uint8_t { absent, pending, scheduled, ready };

    void bind_ready_map(std::span<std::uint8_t> map) { ready_map_ = map; }
    void bind_upload_map(std::span<std::uint64_t> map) { upload_map_ = map; }

    template <class Images, class Pending, class Upload>
    State prepare(std::size_t expert, const Images& images, Pending pending, Upload upload) {
        if (std::ranges::any_of(images, [](const auto* image) { return !image; }))
            return State::absent;
        std::shared_ptr<const RoutedLayerUpload> dependency;
        for (auto* image : images) {
            if (!pending(image))
                continue;
            if (upload_map_.empty())
                return State::pending;
            auto ticket = upload(image);
            if (!ticket || !ticket->mapped_flag() || (dependency && ticket != dependency))
                return State::pending;
            dependency = std::move(ticket);
        }
        if (!dependency)
            return State::ready;
        upload_map_[expert] = reinterpret_cast<std::uintptr_t>(dependency->mapped_flag());
        if (std::ranges::find(uploads_, dependency) == uploads_.end())
            uploads_.push_back(std::move(dependency));
        return State::scheduled;
    }

    template <class Publish>
    void refresh(std::uint64_t revision, std::span<const std::span<const std::uint64_t>> images, Publish publish) {
        uploads_.clear();
        if (initialized_ && revision == revision_ && !pending_)
            return;
        ++generation_;
        const auto count = images.front().size();
        if (!initialized_)
            state_.assign(count, State::absent);
        for (std::size_t image = 0; image < count; ++image) {
            if (initialized_ && !pending(state_[image]) &&
                std::ranges::none_of(images, [&](const auto& bank) { return bank[image] > revision_; }))
                continue;
            if (!upload_map_.empty())
                upload_map_[image] = 0;
            const auto state = publish(image);
            pending_ += pending(state);
            pending_ -= pending(state_[image]);
            state_[image] = state;
            if (!ready_map_.empty())
                ready_map_[image] = usable(state);
        }
        revision_ = revision;
        initialized_ = true;
    }

    static bool usable(State state) { return state == State::ready || state == State::scheduled; }
    bool ready(std::size_t expert) const { return usable(state_.at(expert)); }
    std::uint64_t generation() const noexcept { return generation_; }

  private:
    static bool pending(State state) { return state == State::pending || state == State::scheduled; }
    std::uint64_t revision_ = 0;
    std::uint64_t generation_ = 0;
    std::size_t pending_ = 0;
    bool initialized_ = false;
    std::vector<State> state_;
    std::span<std::uint8_t> ready_map_;
    std::span<std::uint64_t> upload_map_;
    std::vector<std::shared_ptr<const RoutedLayerUpload>> uploads_;
};

// Cached images from one upload can share a physically releasable backing.
class RoutedAllocationBatch {
  public:
    static constexpr std::size_t segment_bytes = std::size_t{64} << 20;
    static constexpr std::size_t alignment = 256;

    std::size_t remaining() const { return backing_.defined() ? backing_.nbytes() - used_ : 0; }

    DenseTensor allocate(Device device, std::size_t bytes, std::size_t capacity) {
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

  private:
    DenseTensor backing_;
    std::size_t used_ = 0;
};

template <class Key> struct RoutedWorkspaceBacking {
    const std::shared_ptr<TensorStorage>* storage = nullptr;
    std::vector<Key> images;
    std::size_t bytes = 0;
    bool retained = false;
};

// All byte counts refer to unique physical backings, not logical images.
struct RoutedWorkspaceProbe {
    std::size_t total_bytes = 0, eligible_bytes = 0, pending_bytes = 0;
    std::size_t aliased_bytes = 0, pending_aliased_bytes = 0;
    std::size_t backings = 0, pending_backings = 0, aliased_backings = 0;
};

// Only the cache's own references may point into a writable loan. A retained
// graph view, pending upload, or external image lease disqualifies its backing.
template <class Key, class Value, class Hash, class Storage, class Ready, class Retained, class Backed>
std::vector<RoutedWorkspaceBacking<Key>>
find_routed_workspace(const Lru<Key, Value, Hash>& cache, Device device, std::size_t minimum, long references_per_image,
                      Storage storage, Ready ready, Retained retained, Backed backed, std::size_t* capacity = nullptr,
                      RoutedWorkspaceProbe* probe = nullptr, bool allow_backup = false) {
    struct Candidate {
        RoutedWorkspaceBacking<Key> backing;
        bool ready = true, recoverable = true, joinable = false;
        std::size_t count = 0, last_use = 0;
    };
    std::unordered_map<const TensorStorage*, std::size_t> indexes;
    std::vector<Candidate> candidates;
    std::size_t order = 0;
    for (auto it = cache.keys().rbegin(); it != cache.keys().rend(); ++it) {
        const auto& image = cache.entries().at(*it).value;
        const auto& owner = storage(image);
        if (!owner || owner->device != device || reinterpret_cast<std::uintptr_t>(owner->base) % 256)
            continue;
        const auto bytes = owner->bytes & ~std::size_t(255);
        if (!bytes)
            continue;
        const auto [index, inserted] = indexes.try_emplace(owner.get(), candidates.size());
        if (inserted)
            candidates.push_back({{&owner, {}, bytes}});
        auto& candidate = candidates[index->second];
        ++candidate.count;
        candidate.ready = candidate.ready && ready(image);
        if (!capacity) {
            candidate.backing.images.push_back(*it);
            candidate.backing.retained |= retained(*it);
            candidate.last_use = order++;
        }
    }
    std::erase_if(candidates, [&](const auto& candidate) {
        if (!probe)
            return !candidate.ready ||
                   candidate.backing.storage->use_count() != static_cast<long>(candidate.count) * references_per_image;
        const bool pending = !candidate.ready;
        const bool aliased =
            candidate.backing.storage->use_count() != static_cast<long>(candidate.count) * references_per_image;
        const auto bytes = candidate.backing.bytes;
        ++probe->backings;
        probe->total_bytes += bytes;
        if (pending) {
            probe->pending_bytes += bytes;
            ++probe->pending_backings;
        }
        if (aliased) {
            probe->aliased_bytes += bytes;
            ++probe->aliased_backings;
        }
        if (pending && aliased)
            probe->pending_aliased_bytes += bytes;
        if (!pending && !aliased)
            probe->eligible_bytes += bytes;
        return pending || aliased;
    });
    if (capacity) {
        *capacity = 0;
        for (const auto& candidate : candidates)
            *capacity += candidate.backing.bytes;
        return {};
    }
    if (minimum) {
        const auto context = cuda::default_context(device.index);
        std::unordered_map<std::size_t, std::size_t> joined_sizes;
        for (auto& candidate : candidates) {
            candidate.recoverable = std::ranges::all_of(candidate.backing.images, backed);
            if ((candidate.recoverable || allow_backup) &&
                context->routed_segment_bytes((*candidate.backing.storage)->base) == candidate.backing.bytes) {
                candidate.joinable = true;
                joined_sizes[candidate.backing.bytes] += candidate.backing.bytes;
            }
        }
        std::size_t preferred = 0, largest = 0;
        for (const auto& [size, total] : joined_sizes)
            if (total > largest || (total == largest && size > preferred)) {
                preferred = size;
                largest = total;
            }
        // Only trade a backup copy for mappings that can cover the loan.
        const bool join = allow_backup && minimum > preferred && largest >= minimum;
        std::sort(candidates.begin(), candidates.end(), [preferred, join](const auto& a, const auto& b) {
            const bool a_contiguous = a.joinable && a.backing.bytes == preferred;
            const bool b_contiguous = b.joinable && b.backing.bytes == preferred;
            if (join && a_contiguous != b_contiguous)
                return a_contiguous;
            if (a.recoverable != b.recoverable)
                return a.recoverable;
            if (a_contiguous != b_contiguous)
                return a_contiguous;
            if (a.backing.retained != b.backing.retained)
                return !a.backing.retained;
            return a.last_use < b.last_use;
        });
    }
    std::vector<RoutedWorkspaceBacking<Key>> result;
    std::size_t bytes = 0;
    for (auto& candidate : candidates) {
        bytes += candidate.backing.bytes;
        result.push_back(std::move(candidate.backing));
        if (minimum && bytes >= minimum)
            break;
    }
    if (bytes < minimum)
        result.clear();
    return result;
}

struct RoutedWorkspaceSource {
    std::shared_ptr<const void> owner;
    const std::byte* payload = nullptr;
    const std::byte* mapped = nullptr;
};

template <class Key, class Value> struct RoutedWorkspaceImage {
    Key key;
    Value image;
    DenseTensor view;
    std::size_t bytes;
    std::size_t group;
    bool writable;
    RoutedWorkspaceSource source;
};

template <class Value> struct RoutedWorkspaceReplacement {
    Value image;
    DenseTensor view;
    RoutedWorkspaceSource source;
};

struct RoutedWorkspaceLayerHeat {
    std::array<std::uint64_t, 3> sources;
    std::vector<float> scores;
    float margin;
};

template <class Bundles, class Include>
std::vector<RoutedWorkspaceLayerHeat> routed_workspace_layer_heat(const PrefillRouteJournal& prompt,
                                                                  const engine::RouteHistory& history,
                                                                  const Bundles& bundles, bool warm, Include include) {
    std::vector<RoutedWorkspaceLayerHeat> layers;
    layers.reserve(bundles.size());
    for (std::size_t index = 0; index < bundles.size(); ++index) {
        const auto& bundle = bundles[index];
        if (!include(bundle))
            continue;
        auto heat = prompt.refill_heat(index);
        if (heat.scores.size() != bundle.count || heat.margin <= 0.f)
            continue;
        if (warm) {
            for (std::size_t expert = 0; expert < bundle.count; ++expert)
                heat.scores[expert] += history.total_heat(index, static_cast<int>(expert));
        }
        layers.push_back(
            {{bundle.sources[0], bundle.sources[1], bundle.sources[2]}, std::move(heat.scores), heat.margin});
    }
    return layers;
}

// A replacement may reuse a slot only if every projection would have been
// completely rewritten anyway. Its source and destination geometry must match.
template <class Key, class Value, class Hash, class ImageId, class MakeKey, class Replace>
std::vector<std::pair<Key, Key>>
refine_routed_workspace(const Lru<Key, Value, Hash>& cache, std::vector<RoutedWorkspaceImage<Key, Value>>& images,
                        WorkspaceRegions writes, std::span<const RoutedWorkspaceLayerHeat> layers, ImageId image_id,
                        MakeKey make_key, Replace replace) {
    if (writes.empty() || layers.empty())
        return {};
    struct Slot {
        std::size_t begin, end;
        std::uint32_t expert;
    };
    std::unordered_map<std::uint64_t, std::size_t> layer_by_source;
    std::vector<std::vector<Slot>> slots(layers.size());
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        if (layers[layer].scores.empty() || layers[layer].margin <= 0.f)
            continue;
        for (const auto source : layers[layer].sources)
            if (source)
                layer_by_source.try_emplace(source, layer);
    }
    std::unordered_set<std::uint64_t> returning;
    returning.reserve(images.size());
    for (const auto& image : images)
        returning.insert(image_id(image.key));
    const auto overwritten = [&](const auto& image) {
        if (!image.writable || !image.source.owner || cache.entries().contains(image.key))
            return false;
        const auto first = reinterpret_cast<std::uintptr_t>(image.view.data_ptr());
        const auto it = std::upper_bound(writes.begin(), writes.end(), first, [](auto address, const auto& range) {
            return address < reinterpret_cast<std::uintptr_t>(range.first) + range.second;
        });
        if (it == writes.end())
            return false;
        const auto begin = reinterpret_cast<std::uintptr_t>(it->first);
        return first >= begin && image.view.nbytes() <= it->second - (first - begin);
    };
    for (std::size_t begin = 0; begin < images.size();) {
        auto end = begin + 1;
        while (end < images.size() && images[end].group == begin)
            ++end;
        const auto id = image_id(images[begin].key);
        const auto layer = layer_by_source.find(id >> 32);
        if (layer != layer_by_source.end()) {
            const auto& heat = layers[layer->second];
            const auto expert = std::uint32_t(id);
            const auto group = std::span{images}.subspan(begin, end - begin);
            std::size_t roles = 0;
            bool complete = expert < heat.scores.size();
            for (auto it = heat.sources.begin(); it != heat.sources.end(); ++it) {
                if (!*it || std::find(heat.sources.begin(), it, *it) != it)
                    continue;
                ++roles;
                const auto key = (*it << 32) | expert;
                complete &= std::ranges::any_of(
                    group, [&](const auto& image) { return image_id(image.key) == key && overwritten(image); });
            }
            if (complete && roles == group.size())
                slots[layer->second].push_back({begin, end, expert});
        }
        begin = end;
    }

    struct Change {
        std::size_t index;
        Key incoming;
        RoutedWorkspaceReplacement<Value> replacement;
    };
    std::vector<Change> changes;
    changes.reserve(images.size());
    std::vector<std::uint32_t> candidates;
    for (std::size_t layer = 0; layer < layers.size(); ++layer) {
        auto& victims = slots[layer];
        if (victims.empty())
            continue;
        const auto& heat = layers[layer];
        candidates.clear();
        for (std::uint32_t expert = 0; expert < heat.scores.size(); ++expert) {
            if (heat.scores[expert] <= 0.f)
                continue;
            if (std::ranges::none_of(heat.sources, [&](auto source) {
                    const auto key = (source << 32) | expert;
                    return source && (returning.contains(key) || cache.entries().contains(make_key(key)));
                }))
                candidates.push_back(expert);
        }
        std::stable_sort(candidates.begin(), candidates.end(),
                         [&](auto a, auto b) { return heat.scores[a] > heat.scores[b]; });
        std::stable_sort(victims.begin(), victims.end(),
                         [&](const auto& a, const auto& b) { return heat.scores[a.expert] < heat.scores[b.expert]; });
        for (const auto& victim : victims) {
            const auto group = std::span{images}.subspan(victim.begin, victim.end - victim.begin);
            for (auto incoming = candidates.begin(); incoming != candidates.end(); ++incoming) {
                if (heat.scores[*incoming] <= heat.scores[victim.expert] + heat.margin)
                    break;
                std::array<std::optional<RoutedWorkspaceReplacement<Value>>, 3> prepared;
                const auto next_key = [&](std::size_t role) {
                    return make_key((image_id(group[role].key) & 0xffffffff00000000ull) | *incoming);
                };
                bool fits = true;
                for (std::size_t role = 0; role < group.size(); ++role) {
                    const auto& old = group[role];
                    auto& replacement = prepared[role];
                    replacement = replace(next_key(role), old);
                    if (!replacement || !replacement->source.owner || !replacement->source.payload ||
                        !replacement->view.defined() || !replacement->view.nbytes() ||
                        replacement->view.nbytes() > old.view.nbytes() ||
                        replacement->view.storage() != old.view.storage() ||
                        replacement->view.byte_offset() != old.view.byte_offset() ||
                        (old.source.mapped && !replacement->source.mapped)) {
                        fits = false;
                        break;
                    }
                }
                if (!fits)
                    continue;
                for (std::size_t role = 0; role < group.size(); ++role) {
                    changes.push_back({victim.begin + role, next_key(role), std::move(*prepared[role])});
                }
                candidates.erase(incoming);
                break;
            }
        }
    }
    std::vector<std::pair<Key, Key>> replacements;
    replacements.reserve(changes.size());
    for (auto& change : changes) {
        auto& image = images[change.index];
        replacements.emplace_back(image.key, change.incoming);
        image.key = change.incoming;
        image.image = std::move(change.replacement.image);
        image.view = std::move(change.replacement.view);
        image.source = std::move(change.replacement.source);
    }
    return replacements;
}

template <class Key, class Value, class Hash, class Keys, class View, class Source, class Displace>
auto detach_routed_workspace(const std::vector<RoutedWorkspaceBacking<Key>>& backings, Lru<Key, Value, Hash>& cache,
                             Keys members, View view, Source source, Displace displace) {
    using Images = std::vector<RoutedWorkspaceImage<Key, Value>>;
    std::vector<std::shared_ptr<TensorStorage>> owners;
    Images images;
    std::unordered_set<Key, Hash> writable, saved;
    for (const auto& backing : backings) {
        owners.push_back(*backing.storage);
        writable.insert(backing.images.begin(), backing.images.end());
    }
    for (const auto& backing : backings)
        for (const auto& key : backing.images) {
            const auto group = images.size();
            for (const auto& entry : members(key)) {
                if (!entry || !cache.find(*entry) || !saved.insert(*entry).second)
                    continue;
                const auto& old = cache.entries().at(*entry);
                const bool borrowed = writable.contains(*entry);
                auto backup = source(*entry);
                images.push_back({*entry, old.value, view(old.value), old.bytes, group, borrowed, std::move(backup)});
            }
        }
    for (const auto& backing : backings)
        for (const auto& key : backing.images)
            displace(key);
    return std::pair{std::move(owners), std::move(images)};
}

template <class Key, class Value, class Hash, class Publish, class Transferred>
void return_routed_workspace(Lru<Key, Value, Hash>& cache, std::size_t budget,
                             std::vector<RoutedWorkspaceImage<Key, Value>> images,
                             std::optional<WorkspaceRegions> writes, Publish publish, Transferred transferred) {
    cache.limit(budget);
    std::vector<std::size_t> group_bytes(images.size());
    std::vector<bool> valid(images.size(), true);
    const auto visit_writes = [&](const auto& image, auto visit) {
        if (!image.writable)
            return false;
        const auto size = image.view.nbytes();
        if (!writes)
            return visit(std::size_t{0}, size);
        const auto first = reinterpret_cast<std::uintptr_t>(image.view.data_ptr());
        const auto last = first + size;
        auto it = std::upper_bound(writes->begin(), writes->end(), first, [](auto address, const auto& range) {
            return address < reinterpret_cast<std::uintptr_t>(range.first) + range.second;
        });
        for (; it != writes->end(); ++it) {
            const auto begin = reinterpret_cast<std::uintptr_t>(it->first);
            if (begin >= last)
                break;
            const auto from = std::max(first, begin);
            const auto to = std::min(last, begin + it->second);
            if (to > from && visit(from - first, to - from))
                return true;
        }
        return false;
    };
    for (const auto& image : images) {
        group_bytes[image.group] += image.bytes;
        if (cache.find(image.key))
            valid[image.group] = false;
        if (valid[image.group] && !image.source.owner && visit_writes(image, [](auto, auto) { return true; }))
            valid[image.group] = false;
    }
    auto available = cache.available();
    for (std::size_t group = group_bytes.size(); group-- > 0;) {
        if (group_bytes[group] > available)
            valid[group] = false;
        if (valid[group])
            available -= group_bytes[group];
    }
    std::vector<cuda::DmaCopy> mapped, pageable;
    std::vector<CUdeviceptr> aliases;
    std::size_t copied_bytes = 0;
    for (const auto& image : images) {
        if (!valid[image.group] || !image.source.owner)
            continue;
        visit_writes(image, [&](auto offset, auto bytes) {
            cuda::DmaCopy copy{image.view.template data_ptr<std::byte>() + offset, image.source.payload + offset,
                               bytes};
            if (image.source.mapped) {
                mapped.push_back(copy);
                aliases.push_back(reinterpret_cast<CUdeviceptr>(image.source.mapped + offset));
            } else
                pageable.push_back(copy);
            copied_bytes += bytes;
            return false;
        });
    }
    if (!mapped.empty() || !pageable.empty()) {
        const cuda::DeviceGuard device(images.front().view.get_device());
        const auto stream = cuda::current_stream(images.front().view.get_device()).stream();
        cudaStreamCaptureStatus capture = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone)
            throw std::logic_error("routed workspace return requires an uncaptured stream");
        try {
            std::size_t index = 0;
            // Pageable sources must not force the independent pinned writes
            // off the batched copy engine.
            submit_routed_copies(mapped, stream, routed_dma_mode(),
                                 [&](const void*, std::size_t) { return aliases[index++]; });
            submit_routed_copies(pageable, stream, 0, [](const void*, std::size_t) { return CUdeviceptr{0}; });
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream));
        } catch (...) {
            // The old views may have been overwritten. Keep every image
            // unpublished unless the restore copies finished successfully.
            if (cudaStreamSynchronize(stream) != cudaSuccess)
                std::terminate();
            throw;
        }
    }
    transferred(copied_bytes);
    cache.reserve_entries(cache.entries().size() + images.size());
    for (std::size_t begin = 0; begin < images.size();) {
        auto end = begin + 1;
        while (end < images.size() && images[end].group == begin)
            ++end;
        if (valid[begin]) {
            auto inserted = begin;
            try {
                for (; inserted < end; ++inserted) {
                    auto& image = images[inserted];
                    cache.put(image.key, std::move(image.image), image.bytes);
                }
            } catch (...) {
                for (auto i = begin; i < inserted; ++i)
                    cache.erase(images[i].key);
                throw;
            }
            for (auto i = begin; i < end; ++i)
                publish(images[i].key);
        }
        begin = end;
    }
}

// Use the youngest image in each backing to order whole allocations. Evicting
// only a view cannot give that backing's physical bytes to compute.
template <class Key, class Value, class Hash, class Storage, class Retained, class Backed, class Evict,
          class Remaining = std::nullptr_t>
bool reclaim_routed_backing(Lru<Key, Value, Hash>& cache, Device device, std::size_t bytes, long references_per_image,
                            Storage storage, Retained retained, Backed backed, Evict evict,
                            bool protect_retained = false, Remaining remaining = nullptr) {
    if (!bytes)
        return false;
    struct Backing {
        std::size_t bytes;
        std::size_t recency;
        const std::shared_ptr<TensorStorage>* owner;
        bool retained, recoverable;
        std::vector<Key> keys;
        std::size_t physical_bytes = 0;
        const TensorStorage* identity = nullptr;
    };
    std::unordered_map<const TensorStorage*, std::size_t> indexes;
    std::vector<Backing> backings;
    std::size_t recency = 0;
    for (auto it = cache.keys().rbegin(); it != cache.keys().rend(); ++it) {
        const auto& owner = storage(cache.entries().at(*it).value);
        if (!owner || owner->device != device)
            continue;
        const auto [index, inserted] = indexes.try_emplace(owner.get(), backings.size());
        if (inserted)
            backings.push_back({owner->bytes, 0, &owner, false, true, {}});
        auto& backing = backings[index->second];
        backing.recency = recency++;
        backing.retained |= retained(*it);
        backing.recoverable = backing.recoverable && backed(*it);
        backing.keys.push_back(*it);
    }
    const auto context = cuda::default_context(device.index);
    std::erase_if(backings, [&](const auto& backing) {
        return backing.owner->use_count() != static_cast<long>(backing.keys.size()) * references_per_image;
    });
    for (auto& backing : backings) {
        backing.identity = backing.owner->get();
        if (backing.recoverable &&
            backing.owner->use_count() == static_cast<long>(backing.keys.size()) * references_per_image)
            backing.physical_bytes = context->routed_segment_bytes((*backing.owner)->base);
    }
    const auto older = [](const Backing& left, const Backing& right) {
        if (left.recoverable != right.recoverable)
            return left.recoverable;
        // Releasing a complete mapping returns device memory even if the
        // routed async pool has fragmented pages that cannot be trimmed.
        if (bool(left.physical_bytes) != bool(right.physical_bytes))
            return left.physical_bytes > 0;
        if (left.retained != right.retained)
            return !left.retained;
        return left.recency < right.recency;
    };
    std::stable_sort(backings.begin(), backings.end(), older);
    bool reclaimed = false;
    bool pending = false;
    for (const auto& backing : backings) {
        if (protect_retained && backing.retained)
            continue;
        // A preceding whole-expert eviction may have removed some of this
        // allocation's views. Recheck surviving owners without rebuilding
        // the candidate table, and never count an external lease as free.
        std::size_t live = 0;
        const std::shared_ptr<TensorStorage>* owner = nullptr;
        for (const auto& key : backing.keys) {
            const auto entry = cache.entries().find(key);
            if (entry == cache.entries().end())
                continue;
            const auto& current = storage(entry->second.value);
            if (current.get() != backing.identity)
                continue;
            owner = &current;
            ++live;
        }
        if (!owner || owner->use_count() != static_cast<long>(live) * references_per_image)
            continue;
        for (const auto& key : backing.keys)
            if (cache.find(key))
                evict(key);
        reclaimed = pending = true;
        bytes -= std::min(bytes, backing.physical_bytes ? backing.physical_bytes : backing.bytes);
        if (!bytes) {
            if constexpr (std::is_same_v<Remaining, std::nullptr_t>)
                break;
            else {
                // Fence a whole batch rather than every allocation. Physical
                // release can lag removal; continue this same bounded plan
                // using the caller's measured deficit, without rescanning.
                bytes = remaining();
                pending = false;
                if (!bytes)
                    break;
            }
        }
    }
    if constexpr (!std::is_same_v<Remaining, std::nullptr_t>) {
        if (pending)
            (void)remaining();
    }
    return reclaimed;
}

} // namespace tyloi::weights
