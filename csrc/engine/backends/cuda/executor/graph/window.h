#pragma once
#include "engine/backends/cuda/executor/graph/registry.h"
#include "engine/backends/cuda/kernels/moe/published_words.h"
#include "engine/tensor/tensor.h"
#include "engine/executor.h"
#include <span>
#include <algorithm>
#include <array>
#include <cuda_runtime_api.h>
#include <functional>
#include <exception>
#include <limits>
#include <memory>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace tyloi {
enum class GraphPhase;
}
namespace tyloi::weights {
struct RoutedUploadPacket;
}

namespace tyloi::cuda {
inline void add_graph_growth(std::vector<std::pair<tensor::Device, std::size_t>>& growth, tensor::Device device,
                             std::size_t bytes, std::size_t count = 1) {
    if (count && bytes > std::numeric_limits<std::size_t>::max() / count)
        throw std::overflow_error("Graph storage growth overflows");
    bytes *= count;
    if (!bytes)
        return;
    const auto found = std::ranges::find(growth, device, &std::pair<tensor::Device, std::size_t>::first);
    if (found == growth.end())
        growth.emplace_back(device, bytes);
    else {
        if (bytes > std::numeric_limits<std::size_t>::max() - found->second)
            throw std::overflow_error("Graph storage growth overflows");
        found->second += bytes;
    }
}

// Pinned growth is a subset of CPU storage, keyed by its CUDA mapping device.
inline void add_graph_pinned_growth(std::vector<std::pair<tensor::Device, std::size_t>>* growth, tensor::Device device,
                                    std::size_t bytes, std::size_t count = 1) {
    if (!growth)
        return;
    if (!device.is_cuda())
        throw std::invalid_argument("Pinned Graph storage requires a CUDA device");
    add_graph_growth(*growth, device, bytes, count);
}

class StreamHandle;
class Context;
class Graph;
class GraphAllocationPlan;
void wait_route_publication(const uint32_t* flag, cudaStream_t stream, int timeout_ms = 60000);
void publish_mapped_flag(uint32_t* flag) noexcept;
void check_stream_progress(cudaStream_t stream);
void check_route_submission(cudaStream_t stream);

// Ordered GPU request and host response within one graph submission.
// The remaining words may carry task-specific sizes and error status.
class MappedHostExchange {
  public:
    static constexpr std::size_t request_word = 0, ready_word = 1;
    explicit MappedHostExchange(const tensor::TensorOptions& options);
    static bool supported(int device);
    void reset() noexcept;
    void request(cudaStream_t stream) const;
    void wait_request(cudaStream_t stream) const;
    void publish() const noexcept;
    void cancel() const noexcept;
    std::uint32_t* host() const { return flags_.data_ptr<std::uint32_t>(); }
    std::uint32_t* mapped() const noexcept { return mapped_; }
    const std::uint32_t* ready() const noexcept { return mapped_ + ready_word; }
    std::size_t bytes() const { return flags_.nbytes(); }

  private:
    tensor::DenseTensor flags_;
    std::uint32_t* mapped_;
};

// A graph stream follows the current work stream on entry and keeps its event private.
class DecodeStream {
  public:
    DecodeStream();
    explicit DecodeStream(StreamHandle stream);
    ~DecodeStream();
    void require_current() const;
    std::unique_ptr<tyloi::Executor::Scope> enter();
    void publish_to(const StreamHandle& consumer);

  private:
    friend class DecodeWindow;
    struct Impl;
    std::unique_ptr<Impl> impl_;
};

// Publish every submitted stream before its outputs or request state are released.
class DecodeStreamGroup {
  public:
    explicit DecodeStreamGroup(const StreamHandle& consumer);
    ~DecodeStreamGroup();
    std::unique_ptr<tyloi::Executor::Scope> enter(DecodeStream& stream);
    void join();

  private:
    struct Impl;
    std::unique_ptr<Impl> impl_;
};
class DecodeWindow;

// One pinned upload contains token IDs, model positions, and KV positions or lengths.
class BatchDecodeInputs {
  public:
    void allocate(DecodeWindow& window, tensor::Device device, std::int64_t rows, bool position_history = false);
    void set(std::int64_t row, std::int64_t token, std::int64_t position, std::int64_t cache_position_or_length);
    bool writes_position_history() const noexcept;
    tensor::DenseTensor append_positions(std::int64_t row, const tensor::DenseTensor& previous,
                                         const tensor::DenseTensor& positions, tensor::DenseTensor& storage,
                                         std::int64_t maximum);
    void upload();
    const tensor::Tensor& tensor() const noexcept { return device_; }

  private:
    tensor::Tensor host_, device_;
    DecodeWindow* window_ = nullptr;
};

std::int64_t position_history_growth(const tensor::DenseTensor& previous, const tensor::DenseTensor& positions,
                                     const tensor::DenseTensor& storage, std::int64_t maximum);
tensor::DenseTensor reserve_position_history(const tensor::DenseTensor& previous, const tensor::DenseTensor& positions,
                                             tensor::DenseTensor& storage, std::int64_t maximum);

tensor::Tensor batch_graph_readout(tensor::Tensor logits, bool greedy);

// Resident and codec-free streamed KV share a model graph with host I/O tasks.
// Reads requiring a foreground device codec retain explicit host boundaries;
// expert operators keep their GPU body and host tasks within each submission.
class DecodeWindow {
  public:
    struct Task {
        const void* identity;
        std::function<void()> reset, serve, finish, cancel;
        // Runs once after the last consumer fence, possibly after the window
        // is gone. It must own everything it needs and must not throw.
        std::function<void()> cleanup;
        std::function<void()> release_warm_output;
        // Pins pointers used by the GPU until the final segment has completed.
        std::function<std::shared_ptr<void>()> retain_replay;
    };
    struct GpuPhase {
        int from_layer, layer;
        std::string from, to;
        uint64_t samples;
        int64_t total_ns, min_ns, max_ns;
        int from_tile = -1, tile = -1;
    };
    explicit DecodeWindow(cudaStream_t stream, bool layer_profile = false, bool independent_sequences = false);
    explicit DecodeWindow(bool layer_profile, bool independent_sequences = false);
    bool independent_sequences() const noexcept { return independent_sequences_; }
    bool allows_mapped_qsa_indexer() const noexcept { return mapped_qsa_indexer_ && !independent_sequences_; }
    void allow_mapped_qsa_indexer() noexcept { mapped_qsa_indexer_ = true; }
    bool layer_profiling() const noexcept { return layer_profile_; }
    ~DecodeWindow();
    DecodeWindow(const DecodeWindow&) = delete;
    DecodeWindow& operator=(const DecodeWindow&) = delete;
    // Each pass is synchronous: submit the model body, finish it, restore
    // recurrent state, then release warm outputs before the next pass.
    class Capture {
      public:
        ~Capture();
        bool next();
        bool finish();
        bool retry(std::exception_ptr failure);
        bool needs_admission() const noexcept;
        void pause();
        GraphPhase admission_phase() const noexcept;
        // Pin the transition to final recording only when its scratch is complete.
        bool prepare_recording();
        std::vector<std::pair<tensor::Device, std::size_t>> growth() const;
        void resume(bool admitted = true);
        void release_warm_outputs();
        void complete();

      private:
        friend class DecodeWindow;
        explicit Capture(DecodeWindow& window);
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
    std::unique_ptr<Capture> begin_capture(DecodeStream* owner = nullptr, std::span<const std::int64_t> layout = {});
    static std::vector<std::pair<tensor::Device, std::size_t>>
    fixed_growth(tensor::Device device, bool layer_profile, bool compact_sampling, std::size_t signals,
                 std::vector<std::pair<tensor::Device, std::size_t>>* pinned_growth = nullptr);
    void prepare_pool();
    void share_pool(DecodeWindow& other);
    void reserve_routed_upload(std::size_t bytes, tensor::Device device);
    std::size_t routed_upload_growth(std::size_t bytes) const;
    std::shared_ptr<weights::RoutedUploadPacket> routed_upload();
    tensor::Tensor buffer(const std::vector<int64_t>& shape, const tensor::TensorOptions& options, bool zero = false);
    void retain(std::span<const tensor::Tensor> owners);
    void retain(std::span<const tensor::DenseTensor* const> dense, std::span<const tensor::Tensor> owners);
    void retain_result(tensor::Tensor value);
    std::uint64_t binding_generation() const noexcept;
    bool matches(std::span<const tensor::Tensor> owners) const;
    bool matches(std::span<const tensor::DenseTensor* const> dense, std::span<const tensor::Tensor> owners) const;
    void set_compact_sampling(bool enabled, const char* role, int rows);
    void prepare_verification_readout(std::int64_t rows);
    static tensor::Tensor copy_completed_readout(const tensor::Tensor& host);
    void record_verification_readout(const tensor::Tensor& logits);
    // The host packet is readable after run(); its owner must outlive replay.
    void publish_readout(const tensor::Tensor& packets, const tensor::Tensor& host);
    void publish_readout(const tensor::Tensor& packets, const tensor::Tensor& host, const tensor::Tensor& second,
                         const tensor::Tensor& second_host);
    tensor::Tensor sample(const tensor::Tensor& logits, const tensor::Tensor& greedy_host,
                          const tensor::Tensor& compact_host, int rows);
    class Signal {
      public:
        ~Signal();
        void reset();
        void wait_route();
        void wait_device();
        void publish_routes(const std::int32_t* ids, std::int32_t* mapped, int count, const void* half_input = nullptr,
                            float* mapped_input = nullptr, int input_count = 0, std::uint64_t* start_clock = nullptr);
        // Three GPU-domain timestamps in this signal's existing padded slot.
        // Host consumption requires the submission/segment to have completed.
        std::uint64_t* mapped_timestamps() const noexcept;
        std::array<std::uint64_t, 3> timestamps() const noexcept;
        void set_mapped_rows(bool mapped) noexcept;
        const std::uint32_t* admission_flag() const noexcept;
        // Immutable copy descriptors may precede packed data. Final response
        // publication still owns all operator addresses and control words.
        const std::uint32_t* packet_flag() const noexcept;
        void publish_packet() noexcept;
        std::uint32_t* route_flag() const noexcept;
        void snapshot(const void* mapped_source, void* destination, std::size_t bytes, PublishedWords words = {}) const;
        bool probe_transfer_signal() const;
        void publish(bool mapped, bool transfer_signal = false);
        void cancel() noexcept;

      private:
        friend class DecodeWindow;
        Signal(DecodeWindow& window, int device);
        struct Impl;
        std::unique_ptr<Impl> impl_;
    };
    std::unique_ptr<Signal> signal();
    std::unique_ptr<tyloi::Executor::Scope> transfer_scope();
    void enroll(Task task);
    // A registered branch uses the caller's policy even while legacy
    // unregistered stream forks are serialized by capture.
    bool allows_managed_branches(bool parallel) const;
    // The executor retains this stream's pool across windows; each captured
    // window also owns it until its final GPU submission has completed.
    void prepare_branch_stream(const StreamHandle& stream, std::shared_ptr<void>& owner);
    // Finish the current GPU segment before running host I/O. During graph
    // preparation only the supplied placeholder buffers are consumed.
    void host_barrier(std::function<void()> serve);
    // Update the next segment at a completed host barrier, before its launch.
    // Zero disables a kernel while preserving the captured dependency edges.
    void set_kernel_rows(std::size_t segment, cudaGraphNode_t node, unsigned rows);
    struct EventWait {
        std::size_t segment;
        cudaGraphNode_t node;
    };
    EventWait capture_wait_event(const Event& event);
    void set_wait_event(EventWait wait, const Event& event);
    template <class T, class Factory> std::shared_ptr<T> workspace(const void* identity, Factory create) {
        auto& owner = workspaces_[identity];
        if (!owner)
            owner = create();
        return std::static_pointer_cast<T>(owner);
    }
    void run();
    void replay_to(DecodeStream& producer, const StreamHandle& consumer);
    // Enqueue pure-device graphs without a host wait. Host tasks, I/O
    // boundaries or window timing require run() and return false here.
    bool enqueue_if_device_only();
    bool can_enqueue_device_only() const {
        return valid() && !failed_ && tasks_.empty() && barriers_.empty() && !layer_profile_;
    }
    void mark(int layer, const char* phase);
    void mark_current(const char* phase) { mark(profile_layer_, phase); }
    int set_profile_tile(int tile) noexcept {
        const int previous = profile_tile_;
        profile_tile_ = tile;
        return previous;
    }
    void set_profile_geometry(const char* role, int rows) {
        profile_role_ = role;
        profile_rows_ = rows;
    }
    void set_profile_layer_kind(int layer, const char* kind) {
        if (layer_profile_)
            profile_kinds_[layer] = kind;
    }
    std::vector<GpuPhase> gpu_phases() const;
    // Read existing cumulative wall counters without enabling trace I/O or GPU nodes.
    std::array<std::int64_t, 7> replay_wall_ns() const noexcept {
        return {reset_ns_, launch_ns_, serve_ns_, wait_ns_, finish_ns_, profile_ns_, replay_ns_};
    }
    double capture_ms() const { return capture_ns_ / 1e6; }
    std::size_t nodes() const;
    std::size_t segments() const { return barriers_.size() + 1; }
    bool valid() const {
        const auto* graph = graphs_.find(0, 1);
        return graph && graph->valid() && !recording_segments_;
    }
    static DecodeWindow* recording() noexcept;

  private:
    friend class BatchDecodeInputs;
    cudaStream_t stream_;
    Capture* capture_ = nullptr;
    void prepare_recording_branch(const std::shared_ptr<Context>& context, const StreamHandle& stream);
    struct StreamPool;
    std::vector<std::shared_ptr<StreamPool>> branch_pools_;
    GraphRegistry graphs_;
    std::unique_ptr<GraphAllocationPlan> allocation_plan_;
    std::shared_ptr<StreamPool> pool_;
    std::shared_ptr<weights::RoutedUploadPacket> routed_upload_;
    struct Ownership;
    std::unique_ptr<Ownership> ownership_;
    void retire(bool discard_graphs, std::exception_ptr failure = {},
                std::vector<std::shared_ptr<void>> leases = {}) noexcept;
    std::vector<tensor::Tensor> buffers_;
    std::shared_ptr<Stream> transfer_;
    struct SignalPage;
    std::map<int, std::shared_ptr<SignalPage>> signal_pages_;
    struct Sampling;
    std::unique_ptr<Sampling> sampling_;
    tensor::Tensor verification_control_, verification_host_;
    std::int64_t verification_rows_ = 0;
    bool verification_enabled_ = false;
    struct LayerPoint;
    struct ProfileClock;
    std::unique_ptr<ProfileClock> profile_clock_;
    std::vector<std::unique_ptr<LayerPoint>> layer_points_;
    std::map<std::tuple<int, int, std::string>, LayerPoint*> layer_point_index_;
    int profile_tile_ = -1;
    int profile_layer_ = -1;
    bool layer_profile_;
    bool independent_sequences_;
    bool mapped_qsa_indexer_ = false;
    std::string profile_role_ = "unknown";
    int profile_rows_ = 1;
    std::map<int, std::string> profile_kinds_;
    void observe_layers();
    void report_layer_profile() const;
    std::vector<Task> tasks_;
    std::map<const void*, std::shared_ptr<void>> workspaces_;
    struct Barrier {
        std::size_t task_end;
        std::function<void()> serve;
    };
    std::vector<Barrier> barriers_;
    bool recording_segments_ = false;
    bool failed_ = false;
    tensor::Tensor batch_input_host_, batch_input_device_;
    const std::int64_t* mapped_batch_input_ = nullptr;
    void upload_batch_input();
    bool batch_input_captured_ = false;
    int64_t capture_ns_ = 0, replay_ns_ = 0, reset_ns_ = 0, launch_ns_ = 0, serve_ns_ = 0, wait_ns_ = 0, finish_ns_ = 0,
            profile_ns_ = 0;
    uint64_t replays_ = 0, async_replays_ = 0;
    uint64_t dropped_profiles_ = 0;
};
} // namespace tyloi::cuda
