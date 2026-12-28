#pragma once

#include "engine/ops/host_experts.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/routed_profile.h"
#include "engine/backends/cuda/native/env.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include "engine/backends/cuda/executor/residency/upload_slots.h"
#include "engine/backends/cuda/executor/residency/routed_groups.h"

#include <array>
#include <cstdio>
#include <map>
#include <optional>
#include <shared_mutex>
#include <tuple>
#include <utility>

namespace tyloi::cuda {

inline void select_routed_graph_experts(std::span<const std::int64_t> ids, const void* layer, std::int64_t experts,
                                        std::vector<std::int64_t>& missing, std::vector<std::int64_t>& hits,
                                        const weights::RoutedResidentSnapshot* snapshot,
                                        std::vector<std::vector<std::int64_t>>* slots = nullptr) {
    weights::group_routed_experts(ids, experts, missing, slots);
    if (auto* profile = routed_replay_profile)
        profile->record_routes(layer, ids.size(), missing);
    if (snapshot)
        weights::partition_resident_experts(
            missing, hits, [&](std::int64_t expert) { return snapshot->ready(expert); }, slots);
    else
        hits.clear();
}

struct RoutedHostBuffers {
    DenseTensor input, values, masks;
    float* mapped_input = nullptr;
    float* mapped_values = nullptr;
    std::uint32_t* mapped_masks = nullptr;
    int routes;

    RoutedHostBuffers(int rows, int routes, int columns, int output, std::optional<Device> placement_device = {})
        : routes(routes) {
        // Start the persistent CPU workers before the first replay can wait
        // on their expert outputs.
        (void)cpu::expert_pool();
        const auto host = TensorOptions{}.device(kCPU).pinned_memory(true);
        input = cuda::empty({rows, columns}, host.dtype(kFloat32));
        values = cuda::empty({std::int64_t(rows) * routes, output}, host.dtype(kFloat32));
        const auto words = (std::int64_t(routes) + 31) / 32;
        placement_ = cuda::empty({1 + rows * words}, host.dtype(kInt32));
        masks = placement_.narrow(0, 1, rows * words).reshape({rows, words});
        const auto alias = [](const DenseTensor& tensor) {
            void* pointer = nullptr;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&pointer, tensor.data_ptr(), 0));
            return pointer;
        };
        mapped_input = static_cast<float*>(alias(input));
        mapped_values = static_cast<float*>(alias(values));
        mapped_placement_ = static_cast<std::uint32_t*>(alias(placement_));
        mapped_masks = mapped_placement_ + 1;
        if (placement_device)
            device_placement_ =
                cuda::empty({placement_.numel()}, TensorOptions{}.device(*placement_device).dtype(kInt32));
    }

    PublishedWords placement() const noexcept {
        return device_placement_.defined()
                   ? PublishedWords{mapped_placement_, device_placement_.data_ptr<std::uint32_t>(), placement_.numel()}
                   : PublishedWords{};
    }

    void mark_host_routes(bool selected) { placement_.data_ptr<std::uint32_t>()[0] = selected; }

    const std::uint32_t* joined_masks() const {
        return device_placement_.defined() ? device_placement_.data_ptr<std::uint32_t>() + 1 : mapped_masks;
    }

    // A later layer publishes its routes only after this layer reduces its results.
    template <class Job, class Retain>
    void partition(std::vector<std::int64_t>& missing, std::size_t quota, std::vector<Job>& jobs, Retain retain,
                   std::vector<std::vector<std::int64_t>>* slots = nullptr) {
        if (slots && slots->size() != missing.size())
            throw std::invalid_argument("host expert route groups differ from selected images");
        auto* placement = reinterpret_cast<std::uint32_t*>(masks.data_ptr<std::int32_t>());
        const auto words = masks.size(1);
        std::fill_n(placement, masks.numel(), 0u);
        jobs.clear();
        if (!quota)
            return;
        for (const auto expert : missing)
            if (auto job = retain(expert))
                jobs.push_back(std::move(*job));
        if (jobs.size() > quota) {
            // Prefer eliminating the extra host copy and leave shared
            // multiple-row work on the GPU when the copy costs tie.
            std::partial_sort(jobs.begin(), jobs.begin() + quota, jobs.end(), [](const auto& a, const auto& b) {
                if (a.pageable_bytes != b.pageable_bytes)
                    return a.pageable_bytes > b.pageable_bytes;
                if (a.count != b.count)
                    return a.count < b.count;
                return a.pairs[0] < b.pairs[0];
            });
            jobs.resize(quota);
        }
        for (const auto& job : jobs)
            for (int i = 0; i < job.count; ++i) {
                const auto pair = job.pairs[i];
                const auto route = pair % routes;
                placement[(pair / routes) * words + route / 32] |= std::uint32_t{1} << (route % 32);
            }
        std::size_t kept = 0;
        for (std::size_t i = 0; i < missing.size(); ++i) {
            if (std::ranges::any_of(jobs, [&](const auto& job) { return job.expert == missing[i]; }))
                continue;
            missing[kept] = missing[i];
            if (slots && kept != i)
                (*slots)[kept] = std::move((*slots)[i]);
            ++kept;
        }
        missing.resize(kept);
        if (slots)
            slots->resize(kept);
    }

  private:
    DenseTensor placement_, device_placement_;
    std::uint32_t* mapped_placement_ = nullptr;
};

// The graph owns the selected host lane and its completion. Arithmetic is
// supplied by the projection capability, without a format-specific scheduler.
class RoutedHostWork {
  public:
    explicit RoutedHostWork(RoutedHostBuffers& buffers) : buffers(buffers) {}
    virtual ~RoutedHostWork() = default;
    virtual std::size_t select(std::span<const std::int64_t> ids, std::vector<std::int64_t>& missing, std::size_t quota,
                               std::vector<std::vector<std::int64_t>>* slots = nullptr) = 0;
    // Reserve/touch owned scratch only, before publishing the transfer phases
    // that precede the CPU join. This must not consume unpublished inputs.
    virtual void prepare_workspace() {}
    virtual void run() = 0;
    virtual DenseTensor prepare_input_export(const DenseTensor&) const = 0;
    virtual void merge_pairs(DenseTensor&) const = 0;
    RoutedHostBuffers& buffers;
};

class RoutedGraphWorkspace {
  public:
    explicit RoutedGraphWorkspace(DecodeWindow& window) : upload(window.routed_upload()) {}

    template <class Cache> std::shared_ptr<void> retain(const Cache& cache) {
        auto& saved = readers_[&cache];
        auto reader = saved.lock();
        if (!reader) {
            reader = std::make_shared<std::shared_lock<std::shared_mutex>>(cache.lock_residency());
            saved = reader;
        }
        return reader;
    }

    std::shared_ptr<weights::RoutedUploadPacket> upload;

    RoutedHostBuffers& host_buffers(Device device, int rows, int routes, int columns, int output) {
        return host_buffers_
            .try_emplace({device.index, rows, routes, columns, output}, rows, routes, columns, output, device)
            .first->second;
    }

    void reset_upload_tiles() noexcept { previous_tile_ = -1; }

    using UploadSlots = std::array<weights::RoutedUploadSlots, 3>;
    UploadSlots* begin_upload_tile(std::array<const void*, 3> layer, std::int64_t visit, int tile, int tiles, int row,
                                   int rows) {
        if (tiles < 2) {
            reset_upload_tiles();
            return nullptr;
        }
        if (tile != previous_tile_ + 1 || !tile || layer != previous_layer_ || visit != previous_visit_ ||
            row != previous_end_) {
            for (auto& slots : upload_slots_)
                slots.clear();
        } else
            for (auto& slots : upload_slots_)
                slots.advance();
        previous_tile_ = tile;
        previous_layer_ = layer;
        previous_visit_ = visit;
        previous_end_ = std::int64_t(row) + rows;
        return &upload_slots_;
    }

    const Event& ready_event() {
        if (!ready_) {
            ready_.emplace();
            ready_->record(current_stream().stream());
        }
        return *ready_;
    }

    static RoutedGraphWorkspace& of(DecodeWindow& window) {
        static const char identity{};
        return *window.workspace<RoutedGraphWorkspace>(&identity,
                                                       [&] { return std::make_shared<RoutedGraphWorkspace>(window); });
    }

  private:
    std::map<const void*, std::weak_ptr<void>> readers_;
    std::map<std::tuple<int, int, int, int, int>, RoutedHostBuffers> host_buffers_;
    std::optional<Event> ready_;
    UploadSlots upload_slots_;
    std::array<const void*, 3> previous_layer_{};
    std::int64_t previous_visit_ = 0, previous_end_ = 0;
    int previous_tile_ = -1;
};

class RoutedGraphWait {
  public:
    void record(DecodeWindow& window, RoutedGraphWorkspace& workspace, bool recording) {
        const auto& ready = workspace.ready_event();
        if (recording)
            wait_ = window.capture_wait_event(ready);
    }

    void bind(DecodeWindow& window, RoutedGraphWorkspace& workspace,
              std::shared_ptr<const weights::RoutedLayerUpload> upload) {
        if (wait_ && upload != bound_) {
            window.set_wait_event(*wait_, upload ? upload->wait_recorded() : workspace.ready_event());
            bound_ = std::move(upload);
        }
    }

    // Called after the route publication following this graph wait. The host
    // can now use the same upload without another CUDA synchronization.
    void routes_published() const noexcept {
        if (bound_)
            bound_->consumer_completed_wait();
    }

  private:
    std::optional<DecodeWindow::EventWait> wait_;
    std::shared_ptr<const weights::RoutedLayerUpload> bound_;
};

inline DecodeWindow::Task routed_graph_task(const void* identity, std::array<DecodeWindow::Signal*, 3> uploads,
                                            std::function<void()> reset_payload, std::function<void()> release_images,
                                            std::function<void()> commit_routes,
                                            std::function<std::shared_ptr<void>()> retain) {
    return {identity,
            [uploads, reset_payload = std::move(reset_payload)] {
                if (reset_payload)
                    reset_payload();
                for (auto* signal : uploads)
                    if (signal)
                        signal->reset();
            },
            {},
            [release_images, commit_routes = std::move(commit_routes)] {
                release_images();
                if (commit_routes)
                    commit_routes();
            },
            [uploads] {
                for (auto* signal : uploads)
                    if (signal)
                        signal->cancel();
            },
            release_images,
            release_images,
            std::move(retain)};
}

// A mapped mailbox is serviced within its graph submission. A non-mapped
// mailbox can be read only after the producing graph segment finishes.
template <class Wait, class Serve>
void prepare_routed_graph(DecodeWindow& window, bool mapped, bool direct, DecodeWindow::Task task, Wait wait,
                          Serve serve) {
    const auto* trace = env_lookup("TYLOINFER_TRACE_MOE_SERVE");
    const bool verbose = trace && trace[0] == '3';
    const auto prepare = [serve, verbose] {
        if (verbose)
            std::fputs("decode_window route=serve\n", stderr);
        auto* profile = routed_replay_profile;
        const auto started = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        serve();
        if (profile)
            profile->host_prepare += std::chrono::steady_clock::now() - started;
        if (verbose)
            std::fputs("decode_window route=published\n", stderr);
    };
    task.serve = [mapped, wait, prepare, verbose] {
        if (!mapped)
            return;
        if (verbose)
            std::fputs("decode_window route=wait\n", stderr);
        auto* profile = routed_replay_profile;
        const auto started = profile ? std::chrono::steady_clock::now() : std::chrono::steady_clock::time_point{};
        wait();
        if (profile)
            profile->route_wait += std::chrono::steady_clock::now() - started;
        prepare();
    };
    window.enroll(std::move(task));
    if (!direct)
        window.host_barrier([mapped, prepare] {
            if (!mapped)
                prepare();
        });
}

// The resident and streamed paths write disjoint slots, preserving the
// original router order for the final reduction.
template <class Resident, class Join, class GateUp, class Down, class Reduce>
auto execute_routed_moe(Resident resident, Join join, GateUp gate_up, Down down, Reduce reduce) {
    resident();
    join(weights::RoutedPhase::gate_up);
    gate_up();
    join(weights::RoutedPhase::down);
    down();
    return reduce();
}

} // namespace tyloi::cuda
