#include "engine/weights/encoding/cpu_wait.h"
#include "engine/backends/cuda/executor/graph/registry.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/stream.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/native/device.h"
#include <chrono>
#include <thread>
#include <unordered_map>
#include <condition_variable>
#include <iostream>

namespace tyloi::cuda {
namespace {
struct HostRegistrationSchedule;
thread_local HostRegistrationSchedule* draining_schedule = nullptr;

struct HostRegistrationSchedule {
    std::mutex mutex;
    std::condition_variable changed;
    unsigned active = 0;
    GraphRetirement* retired = nullptr;
    void enqueue(GraphRetirement* item) noexcept {
        item->next = retired;
        retired = item;
    }
    void drain() noexcept {
        auto* previous = std::exchange(draining_schedule, this);
        while (retired) {
            auto* item = retired;
            retired = item->next;
            item->dispose(item->owner);
        }
        draining_schedule = previous;
    }
};
HostRegistrationSchedule& host_registration_schedule() {
    static HostRegistrationSchedule state;
    return state;
}
struct HostRegistrationState {
    HostRegistrationState() {
        auto& state = host_registration_schedule();
        std::unique_lock lock(state.mutex);
        // A pending release gets a finite gap between overlapping windows;
        // continuously arriving requests cannot retain evicted pinned RAM.
        state.changed.wait(lock, [&] { return !state.retired || !state.active; });
        if (!state.active)
            state.drain();
        ++state.active;
    }
    ~HostRegistrationState() noexcept {
        auto& state = host_registration_schedule();
        std::lock_guard lock(state.mutex);
        if (!--state.active) {
            state.drain();
            state.changed.notify_all();
        }
    }
};
} // namespace
HostRegistrationBlock::HostRegistrationBlock() {
    // Nested capture segments share a token. The shared owner also permits
    // cleanup on a different CPU thread after an aborted capture.
    static thread_local std::weak_ptr<void> current;
    state_ = current.lock();
    if (!state_) {
        state_ = std::make_shared<HostRegistrationState>();
        current = state_;
    }
}
std::unique_lock<std::mutex> try_host_registration() {
    auto& state = host_registration_schedule();
    std::unique_lock lock(state.mutex, std::try_to_lock);
    if (!lock.owns_lock() || state.active)
        return {};
    state.drain();
    return lock;
}
void retire_graph_resource(GraphRetirement* item) noexcept {
    auto& state = host_registration_schedule();
    // Resource owners may themselves own deferred resources. The current
    // drain holds the lock and will dispose these after their parent returns.
    if (draining_schedule == &state) {
        state.enqueue(item);
        return;
    }
    std::lock_guard lock(state.mutex);
    state.enqueue(item);
    if (!state.active)
        state.drain();
}
struct CapturedGraph::Impl {
    std::unique_ptr<HostRegistrationBlock> registration;
    cudaEvent_t completion = nullptr;
    Graph graph;
    std::size_t node_count = 0;
    StreamHandle stream;
    struct KernelLaunch {
        cudaKernelNodeParams params{};
        bool enabled = true;
    };
    std::unordered_map<cudaGraphNode_t, KernelLaunch> kernels;
    explicit Impl(void* native, const std::vector<StreamHandle>& participants)
        : registration(std::make_unique<HostRegistrationBlock>()) {
        int device = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetDevice(&device));
        stream = StreamHandle(device, static_cast<cudaStream_t>(native));
        StreamGuard selected(stream);
        graph.capture_begin_shared(participants);
    }
};
CapturedGraph::CapturedGraph(void* stream, const std::vector<StreamHandle>& participants)
    : impl_(std::make_unique<Impl>(stream, participants)) {}
void CapturedGraph::finish() { finish(false); }
void CapturedGraph::finish(bool allow_empty) {
    StreamGuard selected(impl_->stream);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
    // An external record remains queryable after capture. Its lifetime must
    // outlive the executable, including an unfinished graph's retirement.
    impl_->completion = impl_->graph.record_completion_event();
    impl_->graph.capture_end();
    impl_->registration.reset();
    impl_->node_count = impl_->graph.nodes() - 1;
    if (!allow_empty && !impl_->node_count)
        throw Error("CUDA graph body produced no work");
}
CapturedGraph::~CapturedGraph() = default;
CapturedGraph::CapturedGraph(CapturedGraph&&) noexcept = default;
CapturedGraph& CapturedGraph::operator=(CapturedGraph&&) noexcept = default;
bool CapturedGraph::valid() const { return impl_ && impl_->graph.valid(); }
void CapturedGraph::set_wait_event(cudaGraphNode_t node, const Event& event) const {
    StreamGuard selected(impl_->stream);
    TYLOINFER_NATIVE_CUDA_CHECK(
        cudaGraphExecEventWaitNodeSetEvent(impl_->graph.native_executable(), node, event.get()));
}
void CapturedGraph::set_kernel_rows(cudaGraphNode_t node, unsigned rows) const {
#if CUDART_VERSION >= 11060
    if (!valid() || !node || rows > 65535)
        throw std::invalid_argument("invalid graph kernel grid.y update");
    StreamGuard selected(impl_->stream);
    auto [entry, inserted] = impl_->kernels.try_emplace(node);
    auto& state = entry->second;
    if (inserted)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &state.params));
    const auto executable = impl_->graph.native_executable();
    if (!rows) {
        if (state.enabled)
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphNodeSetEnabled(executable, node, 0));
        state.enabled = false;
        return;
    }
    if (state.params.gridDim.y != rows) {
        auto params = state.params;
        params.gridDim.y = rows;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphExecKernelNodeSetParams(executable, node, &params));
        state.params = params;
    }
    if (!state.enabled)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphNodeSetEnabled(executable, node, 1));
    state.enabled = true;
#else
    (void)node;
    (void)rows;
    throw Error("graph kernel enable/disable requires CUDA11.6 or newer");
#endif
}
std::size_t CapturedGraph::nodes() const { return impl_ ? impl_->node_count : 0; }
bool CapturedGraph::launch(void* stream, std::string& error) const {
    try {
        if (!valid() || impl_->stream.stream() != static_cast<cudaStream_t>(stream))
            throw Error("CUDA graph replay has no matching capture stream");
        StreamGuard selected(impl_->stream);
        // Even an empty body retains its captured completion record, fencing
        // asynchronous work from the preceding host callback.
        impl_->graph.replay();
        return true;
    } catch (const std::exception& failure) {
        error = failure.what();
        return false;
    }
}
bool CapturedGraph::wait_ms(int timeout_ms) const {
    if (!valid() || !impl_->completion || timeout_ms < 0)
        return false;
    DeviceGuard selected(impl_->stream.device_index());
    const auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(timeout_ms);
    for (;;) {
        if (event_ready(impl_->completion))
            return true;
        if (std::chrono::steady_clock::now() >= deadline)
            return false;
        // Keep short graph waits on the serving thread without an OS reschedule.
        // The deadline remains wall-clock based even when a device stops progressing.
        for (int pause = 0; pause < 64; ++pause)
            cpu::spin_pause();
    }
}
void GraphRegistry::begin(std::uint64_t identity, int tokens) {
    if (find(identity, tokens))
        throw Error("CUDA graph segment already exists");
    graphs_.emplace(std::make_pair(identity, tokens), CapturedGraph(stream_, participants_));
}
void GraphRegistry::abort_captures() {
    // Finish aborting the active segment before any completed segment's
    // retirement synchronizes their shared origin/participant streams.
    try {
        for (auto& [key, graph] : graphs_)
            graph.impl_->graph.abort_capture();
    } catch (const std::exception& error) {
        std::cerr << "runtime_graph_capture_abort cleanup_complete=0 error=" << error.what() << std::endl;
        throw;
    }
}
void GraphRegistry::clear() {
    abort_captures();
    discard();
}
void GraphRegistry::end(std::uint64_t identity, int tokens) {
    graphs_.at({identity, tokens}).finish();
    ++captures_;
}
void GraphRegistry::end_segment(std::uint64_t identity, int tokens) {
    graphs_.at({identity, tokens}).finish(true);
    ++captures_;
}
const CapturedGraph* GraphRegistry::find(std::uint64_t identity, int tokens) const {
    const auto found = graphs_.find({identity, tokens});
    return found == graphs_.end() ? nullptr : &found->second;
}
bool GraphRegistry::launch(std::uint64_t identity, int tokens, int timeout_ms, std::string& error) const {
    const HostRegistrationBlock registration;
    const auto* graph = find(identity, tokens);
    if (!graph) {
        error = "CUDA graph was not recorded for this operator and shape";
        return false;
    }
    if (!graph->launch(stream_, error))
        return false;
    if (!graph->wait_ms(timeout_ms)) {
        error = "CUDA graph completion exceeded its deadline";
        return false;
    }
    return true;
}
} // namespace tyloi::cuda
