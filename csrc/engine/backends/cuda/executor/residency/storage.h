#pragma once
#include "engine/backends/cuda/native/memory.h"

#include "engine/memory/parallel.h"
#include "engine/backends/cuda/executor/graph/registry.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/dma_batch.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/weights/layout/prefetch.h"
#include "engine/backends/cuda/executor/residency/pool.h"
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
    tensor::DenseTensor host, device;

    bool reserve(std::size_t bytes, const tensor::TensorOptions& options);

    const std::byte* mapped_host();

  private:
    const std::byte* mapped_ = nullptr;
};

int routed_dma_mode();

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
    tensor::DenseTensor target;
    const std::byte* source;
    const std::byte* mapped_source;
};

struct RoutedResidentBackupCopy {
    tensor::DenseTensor source, target;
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
    static std::int64_t storage_words(std::size_t groups);

  public:
    static tensor::DenseTensor signal_storage(std::size_t groups) {
        const cuda::PinnedReclaimPause optional_signals;
        return cuda::empty({storage_words(groups)},
                           tensor::TensorOptions{}.device(tensor::kCPU).dtype(tensor::kInt32).pinned_memory(true));
    }
    RoutedResidentSignals(tensor::Device device, std::size_t groups);

    bool fits(tensor::Device device, std::size_t groups) const {
        return one_.device() == device && std::size_t(words_.numel()) > groups;
    }
    void reset(std::size_t groups) { std::fill_n(words_.data_ptr<std::uint32_t>(), groups, 0); }
    const std::uint32_t* mapped(std::size_t group) const { return mapped_ + group; }
    bool landed(std::size_t group) const;
    void record(std::size_t group, cudaStream_t stream, RoutedResidentSubmitProfile* profile = nullptr);

  private:
    tensor::DenseTensor words_, one_;
    const std::uint32_t* mapped_ = nullptr;
    bool initialized_ = false;
};

class RoutedResidentUpload {
  public:
    explicit RoutedResidentUpload(std::size_t groups, std::shared_ptr<RoutedResidentSignals> signals = {})
        : events_(groups), signals_(std::move(signals)) {}

    bool ready(std::size_t group) const;

    // A landing word proves that consumers can use the copied bytes.
    // Reusing upload slots and retiring their events still requires ready().
    bool landed(std::size_t group) const {
        const auto count = recorded_.load(std::memory_order_acquire);
        return count != failed && count > group &&
               (completed_.load(std::memory_order_acquire) > group || (signals_ && signals_->landed(group)));
    }

    const cuda::Event& wait_recorded(std::size_t group) const;

    void wait(std::size_t group) const {
        wait_recorded(group).synchronize();
        note_complete(group);
    }

    void consumer_completed_wait(std::size_t group) const noexcept { note_complete(group); }

    void record(std::size_t group, cudaStream_t stream, RoutedResidentSubmitProfile* profile = nullptr);

    void fail(std::exception_ptr error) noexcept {
        error_ = std::move(error);
        recorded_.store(failed, std::memory_order_release);
        recorded_.notify_all();
    }

    const std::uint32_t* mapped_flag(std::size_t group) const { return signals_ ? signals_->mapped(group) : nullptr; }

  private:
    void note_complete(std::size_t group) const;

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
        tensor::DenseTensor source, target;
        std::shared_ptr<const void> owner;
    };
    using Copier = void (*)(const std::vector<memory::HostCopy>&);
    RoutedBackupHostCopy(std::shared_ptr<const RoutedLayerUpload> fence, std::vector<Copy> copies,
                         bool profile = false);
    bool ready() const;
    bool reusable() const { return ready() && !queued_.load(std::memory_order_acquire); }
    bool mark_queued() noexcept {
        bool expected = false;
        return queued_.compare_exchange_strong(expected, true, std::memory_order_acq_rel);
    }
    void retire_task() noexcept { queued_.store(false, std::memory_order_release); }
    // Submission failures occur before this work can be claimed by a worker.
    // Retain its leases until the enclosing GPU failure teardown has finished.
    void fail(std::exception_ptr error) noexcept;
    void try_run(Copier copier = &memory::copy_host_ranges) noexcept;
    void finish();

  private:
    static constexpr unsigned pending = 0, running = 1, completed = 2, failed = 3;
    std::atomic<unsigned> state_{pending};
    std::atomic<bool> queued_{false};
    std::exception_ptr error_;
    std::shared_ptr<const RoutedLayerUpload> fence_;
    std::vector<Copy> copies_;
    std::vector<memory::HostCopy> ranges_;
    std::size_t bytes_ = 0, images_ = 0;
    bool profile_;
};

void submit_routed_backup_host_copy(const std::shared_ptr<RoutedBackupHostCopy>& copy);

void wait_routed_sources(std::span<const std::shared_ptr<const RoutedLayerUpload>> dependencies);

// Sources and the idle packet are retained by the caller until the queued
// transfers retire. Packing itself needs no CUDA calls or device ownership.
std::size_t pack_routed_resident_copies(std::span<const RoutedResidentCopy> copies, const tensor::DenseTensor& packet);

void queue_routed_resident_copies(std::span<const RoutedResidentCopy> copies, std::span<const std::size_t> group_ends,
                                  const tensor::DenseTensor& packet, const cuda::StreamHandle& transfer,
                                  RoutedResidentUpload& progress,
                                  std::span<const RoutedResidentBackupCopy> backups = {},
                                  std::span<const std::size_t> backup_ends = {}, int mode = routed_dma_mode(),
                                  RoutedResidentSubmitProfile* profile = nullptr);

void submit_routed_resident_upload(std::shared_ptr<RoutedResidentUpload> progress,
                                   std::vector<RoutedResidentCopy> copies, std::vector<std::size_t> group_ends,
                                   tensor::DenseTensor packet, const cuda::StreamHandle& producer,
                                   std::shared_ptr<cuda::Stream> transfer);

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

    tensor::DenseTensor allocate(tensor::Device device, std::size_t bytes, std::size_t capacity);

  private:
    tensor::DenseTensor backing_;
    std::size_t used_ = 0;
};

struct RoutedWorkspaceProbe {
    std::size_t total_bytes = 0, eligible_bytes = 0, pending_bytes = 0;
    std::size_t aliased_bytes = 0, pending_aliased_bytes = 0;
    std::size_t backings = 0, pending_backings = 0, aliased_backings = 0;
};
struct RoutedWorkspaceSource {
    std::shared_ptr<const void> owner;
    const std::byte* payload = nullptr;
    const std::byte* mapped = nullptr;
};
struct RoutedWorkspaceLayerHeat {
    std::array<std::uint64_t, 3> sources;
    std::vector<float> scores;
    float margin;
};

} // namespace tyloi::weights
