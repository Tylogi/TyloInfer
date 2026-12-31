#include "engine/backends/cuda/executor/graph/bindings.h"
#include "engine/backends/cuda/executor/graph/window.h"
#include "engine/backends/cuda/executor/graph/verification_readout.h"
#include "engine/generation/sequence.h"
#include "engine/backends/cuda/executor/graph/decode.h"
#include "engine/backends/cuda/executor/graph/routed_profile.h"
#include "engine/backends/cuda/executor/graph_pool_lease.h"
#include "engine/backends/cuda/executor/executor.h"
#include "engine/backends/cuda/native/tensor/backend.h"
#include "engine/backends/cuda/native/memory.h"
#include "engine/backends/cuda/ops/sampling/launch.h"
#include "engine/backends/cuda/kernels/moe/pipeline.h"
#include "engine/backends/cuda/executor/options.h"
#include "engine/backends/cuda/native/context.h"
#include "engine/backends/cuda/native/resident_allocations.h"
#include "engine/backends/cuda/native/graph.h"
#include "engine/backends/cuda/native/stream_signal.h"
#include "engine/backends/cuda/native/device.h"
#include "engine/backends/cuda/native/dma_batch.h"
#include "engine/backends/cuda/native/branches.h"
#include "engine/error.h"
#include "engine/ops/host_experts.h"
#include "engine/backends/cuda/executor/residency/storage.h"
#include <algorithm>
#include <atomic>
#include <chrono>
#include <stdexcept>
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <exception>
#include <iostream>
#include <sstream>
#include <list>
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
#include <immintrin.h>
#endif

namespace tyloi::cuda {
void upload_decode_positions_cuda(std::int64_t* device, const std::int64_t* packet, std::int64_t rows,
                                  cudaStream_t stream);

namespace {
thread_local cudaStream_t flushed_window_stream = nullptr;
thread_local bool has_flushed_window = false;
struct WindowSubmission {
    cudaStream_t previous = flushed_window_stream;
    bool previously_flushed = has_flushed_window;
    RoutedReplayProfile* previous_profile;
    explicit WindowSubmission(RoutedReplayProfile* profile)
        : previous_profile(std::exchange(routed_replay_profile, profile)) {}
    ~WindowSubmission() {
        flushed_window_stream = previous;
        has_flushed_window = previously_flushed;
        routed_replay_profile = previous_profile;
    }
};
void report_window_error(const char* operation, const char* phase) noexcept {
    try {
        std::rethrow_exception(std::current_exception());
    } catch (const std::exception& error) {
        std::fprintf(stderr, "decode_window_error operation=%s phase=%s error=%s\n", operation, phase, error.what());
    } catch (...) {
        std::fprintf(stderr, "decode_window_error operation=%s phase=%s error=unknown\n", operation, phase);
    }
    std::fflush(stderr);
}
} // namespace
void check_stream_progress(cudaStream_t stream) {
    const auto status = cudaStreamQuery(stream);
    if (status != cudaSuccess && status != cudaErrorNotReady)
        TYLOINFER_NATIVE_CUDA_CHECK(status);
}
// Adapted from Strata's session_run_token (src/core/session.cpp).
// Copyright (c) 2026 Niko1221 and the Strata contributors.
// MIT license: NOTICE
// One WDDM flush submits the complete token graph. Standalone publications
// still flush immediately.
void check_route_submission(cudaStream_t stream) {
    if (!has_flushed_window || stream != flushed_window_stream)
        check_stream_progress(stream);
}
void publish_mapped_flag(uint32_t* flag) noexcept {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *static_cast<volatile uint32_t*>(flag) = 1;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
namespace {
void wait_route_publication_impl(const uint32_t* flag, cudaStream_t stream, int timeout_ms) {
    using Clock = std::chrono::steady_clock;
    const auto start = Clock::now();
    auto flush = start;
    const auto poll_interval = std::chrono::microseconds(2000);
    const bool submitted = has_flushed_window && stream == flushed_window_stream;
    uint32_t spins = 0;
    if (*static_cast<const volatile uint32_t*>(flag) < 1) {
        check_route_submission(stream);
    }
    while (*static_cast<const volatile uint32_t*>(flag) < 1) {
        // Strata checks its mapped doorbell after pause and consults the
        // clock every 1024 spins (src/core/session.cpp, MIT license above).
#if defined(__x86_64__) || defined(_M_X64) || defined(__i386__) || defined(_M_IX86)
        _mm_pause();
#else
        std::atomic_signal_fence(std::memory_order_seq_cst);
#endif
        if ((++spins & 1023u) != 0)
            continue;
        const auto now = Clock::now();
        // A host-served graph cannot make progress if its route waiter enters
        // the driver and blocks before publishing the next phase.
        if (!submitted && now - flush >= poll_interval) {
            flush = now;
            const auto q = cudaStreamQuery(stream);
            if (q != cudaSuccess && q != cudaErrorNotReady)
                TYLOINFER_NATIVE_CUDA_CHECK(q);
            if (q == cudaSuccess && *static_cast<const volatile uint32_t*>(flag) < 1)
                throw std::runtime_error("MFQ graph finished before publishing its next layer");
        }
        if (now - start > std::chrono::milliseconds(timeout_ms))
            throw std::runtime_error("MFQ graph route publication stalled");
    }
    std::atomic_thread_fence(std::memory_order_acquire);
}
} // namespace
void wait_route_publication(const uint32_t* flag, cudaStream_t stream, int timeout_ms) {
    wait_route_publication_impl(flag, stream, timeout_ms);
}

MappedHostExchange::MappedHostExchange(const tensor::TensorOptions& options)
    : flags_(cuda::zeros({16}, options.device(tensor::kCPU).dtype(tensor::kInt32).pinned_memory(true))) {
    void* pointer = nullptr;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(&pointer, flags_.data_ptr(), 0));
    mapped_ = static_cast<std::uint32_t*>(pointer);
}
bool MappedHostExchange::supported(int device) {
    int mapped = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaDeviceGetAttribute(&mapped, cudaDevAttrCanMapHostMemory, device));
    return mapped != 0;
}
void MappedHostExchange::reset() noexcept {
    std::memset(host(), 0, bytes());
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
void MappedHostExchange::request(cudaStream_t stream) const {
    signal_mapped_flag(mapped_ + request_word, stream);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetLastError());
}
void MappedHostExchange::wait_request(cudaStream_t stream) const {
    wait_route_publication(host() + request_word, stream);
}
void MappedHostExchange::publish() const noexcept { publish_mapped_flag(host() + ready_word); }
void MappedHostExchange::cancel() const noexcept {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    *reinterpret_cast<volatile std::uint32_t*>(host() + ready_word) = 2;
    std::atomic_thread_fence(std::memory_order_seq_cst);
}
namespace {
thread_local DecodeWindow* active = nullptr;
}
struct DecodeWindow::LayerPoint {
    int layer;
    int tile;
    std::string phase;
    cudaEvent_t event = nullptr;
    uint64_t samples = 0;
    int64_t total_ns = 0, min_ns = 0, max_ns = 0;
    LayerPoint(int l, int t, const char* p, bool clock) : layer(l), tile(t), phase(p) {
        if (!clock)
            TYLOINFER_NATIVE_CUDA_CHECK(cudaEventCreate(&event));
    }
    ~LayerPoint() {
        if (event)
            cudaEventDestroy(event);
    }
};
DecodeWindow* DecodeWindow::recording() noexcept { return active; }
struct DecodeWindow::ProfileClock {
    static constexpr std::size_t capacity = 32768;
    uint64_t* device = nullptr;
    std::vector<uint64_t> host = std::vector<uint64_t>(capacity);
    ProfileClock() {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMalloc(reinterpret_cast<void**>(&device), capacity * sizeof(uint64_t)));
    }
    ~ProfileClock() {
        if (device)
            (void)cudaFree(device);
    }
};
struct DecodeStream::Impl {
    struct BranchPlan {
        std::weak_ptr<Stream> stream;
        GraphAllocationPlan::Sizes sizes;
    };
    struct AllocationPlan {
        GraphAllocationPlan::Sizes primary;
        std::vector<BranchPlan> branches;
    };
    StreamHandle stream = current_stream();
    std::unique_ptr<Event> ready, completed;
    using Layout = std::vector<std::int64_t>;
    std::list<std::pair<Layout, AllocationPlan>> plans;

    auto find_plan(std::span<const std::int64_t> layout) {
        return std::ranges::find_if(plans, [&](const auto& entry) { return std::ranges::equal(entry.first, layout); });
    }
};
DecodeStream::DecodeStream() : impl_(std::make_unique<Impl>()) {}
DecodeStream::DecodeStream(StreamHandle stream) : DecodeStream() { impl_->stream = std::move(stream); }
DecodeStream::~DecodeStream() = default;
void DecodeStream::require_current() const {
    const auto current = current_stream();
    if (current.device_index() != impl_->stream.device_index() || current.stream() != impl_->stream.stream())
        throw std::runtime_error("MFQ model window changed execution stream");
}
std::unique_ptr<tyloi::Executor::Scope> DecodeStream::enter() {
    const auto caller = current_stream();
    if (caller.device_index() == impl_->stream.device_index() && caller.stream() == impl_->stream.stream())
        return {};
    if (!impl_->ready)
        impl_->ready = std::make_unique<Event>();
    impl_->ready->record(caller.stream());
    struct Scope final : tyloi::Executor::Scope {
        StreamGuard guard;
        Scope(const StreamHandle& stream, const Event& ready) : guard(stream) {
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream.stream(), ready.get(), 0));
        }
    };
    return std::make_unique<Scope>(impl_->stream, *impl_->ready);
}
void DecodeStream::publish_to(const StreamHandle& consumer) {
    require_current();
    if (consumer.stream() == impl_->stream.stream() && consumer.device_index() == impl_->stream.device_index())
        return;
    if (!impl_->completed)
        impl_->completed = std::make_unique<Event>();
    impl_->completed->record(impl_->stream.stream());
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(consumer.stream(), impl_->completed->get(), 0));
}
struct DecodeStreamGroup::Impl {
    StreamHandle consumer;
    std::vector<DecodeStream*> pending;
    explicit Impl(const StreamHandle& stream) : consumer(stream) {}
};
DecodeStreamGroup::DecodeStreamGroup(const StreamHandle& consumer) : impl_(std::make_unique<Impl>(consumer)) {}
DecodeStreamGroup::~DecodeStreamGroup() {
    try {
        join();
    } catch (...) {
    }
}
std::unique_ptr<tyloi::Executor::Scope> DecodeStreamGroup::enter(DecodeStream& stream) {
    if (std::ranges::find(impl_->pending, &stream) == impl_->pending.end())
        impl_->pending.push_back(&stream);
    return stream.enter();
}
void DecodeStreamGroup::join() {
    std::exception_ptr failure;
    for (auto* stream : impl_->pending) {
        try {
            auto scope = stream->enter();
            stream->publish_to(impl_->consumer);
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    }
    impl_->pending.clear();
    if (failure)
        std::rethrow_exception(failure);
}
void DecodeWindow::mark(int layer, const char* phase) {
    profile_layer_ = layer;
    if (!layer_profile_)
        return;
    if (active != this)
        throw std::logic_error("MFQ layer timing outside window recording");
    const auto key = std::make_tuple(layer, profile_tile_, std::string(phase));
    auto found = layer_point_index_.find(key);
    if (found == layer_point_index_.end()) {
        if (profile_clock_ && layer_points_.size() >= ProfileClock::capacity)
            throw std::runtime_error("GPU stage profile exceeds timestamp capacity");
        auto point = std::make_unique<LayerPoint>(layer, profile_tile_, phase, bool(profile_clock_));
        found = layer_point_index_.emplace(key, point.get()).first;
        layer_points_.push_back(std::move(point));
    }
    if (profile_clock_) {
        const auto index = std::find_if(layer_points_.begin(), layer_points_.end(),
                                        [&](const auto& point) { return point.get() == found->second; }) -
                           layer_points_.begin();
        record_gpu_timestamp(profile_clock_->device, index, stream_);
        return;
    }
    cudaStreamCaptureStatus capture;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream_, &capture));
    TYLOINFER_NATIVE_CUDA_CHECK(cudaEventRecordWithFlags(
        found->second->event, stream_,
        capture == cudaStreamCaptureStatusActive ? cudaEventRecordExternal : cudaEventRecordDefault));
}
void DecodeWindow::observe_layers() {
    if (profile_clock_ && !layer_points_.empty()) {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(profile_clock_->host.data(), profile_clock_->device,
                                                    layer_points_.size() * sizeof(uint64_t), cudaMemcpyDeviceToHost,
                                                    stream_));
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream_));
        // A bad diagnostic sample must not cancel an otherwise completed
        // decode, or partly increment the phase totals for this replay.
        for (std::size_t i = 1; i < layer_points_.size(); ++i) {
            const auto before = profile_clock_->host[i - 1], after = profile_clock_->host[i];
            if (!before || after < before) {
                ++dropped_profiles_;
                std::cerr << "native_layer_gpu_invalid role=" << profile_role_ << " rows=" << profile_rows_
                          << " index=" << i << " from_layer=" << layer_points_[i - 1]->layer
                          << " layer=" << layer_points_[i]->layer << " from=" << layer_points_[i - 1]->phase
                          << " to=" << layer_points_[i]->phase << " before=" << before << " after=" << after
                          << std::endl;
                return;
            }
        }
    }
    for (std::size_t i = 1; i < layer_points_.size(); ++i) {
        auto& current = *layer_points_[i];
        float ms = 0;
        int64_t ns;
        if (profile_clock_) {
            const auto before = profile_clock_->host[i - 1], after = profile_clock_->host[i];
            ns = static_cast<int64_t>(after - before);
        } else {
            TYLOINFER_NATIVE_CUDA_CHECK(cudaEventElapsedTime(&ms, layer_points_[i - 1]->event, current.event));
            ns = static_cast<int64_t>(ms * 1e6);
        }
        current.total_ns += ns;
        current.min_ns = current.samples ? std::min(current.min_ns, ns) : ns;
        current.max_ns = std::max(current.max_ns, ns);
        ++current.samples;
    }
}
std::vector<DecodeWindow::GpuPhase> DecodeWindow::gpu_phases() const {
    std::vector<GpuPhase> phases;
    for (std::size_t i = 1; i < layer_points_.size(); ++i) {
        const auto& previous = *layer_points_[i - 1];
        const auto& current = *layer_points_[i];
        phases.push_back({previous.layer, current.layer, previous.phase, current.phase, current.samples,
                          current.total_ns, current.min_ns, current.max_ns, previous.tile, current.tile});
    }
    return phases;
}
struct DecodeWindow::StreamPool {
    StreamHandle stream;
    std::shared_ptr<Context> context;
    std::shared_ptr<GraphPoolLease> lease;
    StreamPool(StreamHandle value, GraphAllocationPlan* plan)
        : stream(std::move(value)), context(default_context(stream.device_index())),
          lease(GraphPoolLease::acquire(context, stream.stream(), plan)) {}
};
void DecodeWindow::prepare_branch_stream(const StreamHandle& stream, std::shared_ptr<void>& owner) {
    if (active != this)
        throw std::logic_error("parallel stream outside window recording");
    if (!stream || stream.stream() == stream_)
        throw std::invalid_argument("parallel stream must differ from its parent");
    auto pool = std::static_pointer_cast<StreamPool>(owner);
    if (pool && (pool->stream.stream() != stream.stream() || pool->stream.device_index() != stream.device_index()))
        throw std::logic_error("parallel stream pool owner changed");
    if (pool && std::find(branch_pools_.begin(), branch_pools_.end(), pool) != branch_pools_.end())
        return;
    if (recording_segments_)
        throw std::logic_error("parallel stream was not prepared before graph capture");
    if (!pool) {
        pool = std::make_shared<StreamPool>(stream, allocation_plan_.get());
        owner = pool;
    }
    branch_pools_.push_back(std::move(pool));
    prepare_recording_branch(branch_pools_.back()->context, branch_pools_.back()->stream);
}
struct DecodeWindow::SignalPage {
    static constexpr std::size_t signal_bytes = 128;
    static constexpr std::size_t page_bytes = 4096;
    static constexpr std::size_t capacity = page_bytes / signal_bytes;
    HostBuffer flags{page_bytes, true};
    std::uint32_t* mapped = nullptr;
    std::size_t used = 0;

    SignalPage() {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaHostGetDevicePointer(reinterpret_cast<void**>(&mapped), flags.data(), 0));
        memory::charge_tensor_host_bytes(page_bytes);
    }
    ~SignalPage() { memory::tensor_host_bytes.fetch_sub(page_bytes); }
};
struct DecodeWindow::Signal::Impl {
    DecodeWindow& window;
    std::shared_ptr<SignalPage> page;
    std::uint32_t* host_flags = nullptr;
    std::uint32_t* device = nullptr;
    bool native_publish_queued = false;
    Impl(DecodeWindow& value, int index) : window(value) {
        auto& current = window.signal_pages_[index];
        if (!current || current->used == SignalPage::capacity)
            current = std::make_shared<SignalPage>();
        page = current;
        const auto first = page->used++ * SignalPage::signal_bytes / sizeof(std::uint32_t);
        host_flags = static_cast<std::uint32_t*>(page->flags.data()) + first;
        device = page->mapped + first;
        std::memset(host_flags, 0, SignalPage::signal_bytes);
        publish_mapped_flag(host() + 16);
    }
    uint32_t* host() { return host_flags; }
};
DecodeWindow::Signal::Signal(DecodeWindow& window, int device) : impl_(std::make_unique<Impl>(window, device)) {}
DecodeWindow::Signal::~Signal() = default;
void DecodeWindow::Signal::reset() {
    std::memset(impl_->host(), 0, SignalPage::signal_bytes);
    impl_->native_publish_queued = false;
}
void DecodeWindow::Signal::wait_route() {
    auto& window = impl_->window;
    wait_route_publication_impl(impl_->host(), window.stream_, 60000);
}
void DecodeWindow::Signal::wait_device() {
    signal_mapped_flag(impl_->device, impl_->window.stream_);
    wait_mapped_flag(impl_->device + 16, impl_->window.stream_);
}
void DecodeWindow::Signal::publish_routes(const std::int32_t* ids, std::int32_t* mapped, int count,
                                          const void* half_input, float* mapped_input, int input_count,
                                          std::uint64_t* start_clock) {
    moe_publish_routes(half_input, ids, mapped_input, mapped, impl_->device, input_count, count, impl_->window.stream_,
                       start_clock);
    TYLOINFER_CUDA_KERNEL_LAUNCH_CHECK();
}
std::uint64_t* DecodeWindow::Signal::mapped_timestamps() const noexcept {
    // Word 0 publishes the request; word 16 publishes the response. Words
    // 2..7 are aligned and private to this signal, including repeated layers.
    return reinterpret_cast<std::uint64_t*>(impl_->device + 2);
}
std::array<std::uint64_t, 3> DecodeWindow::Signal::timestamps() const noexcept {
    const auto* clocks = reinterpret_cast<const volatile std::uint64_t*>(impl_->host_flags + 2);
    return {clocks[0], clocks[1], clocks[2]};
}
void DecodeWindow::Signal::set_mapped_rows(bool) noexcept {}
const std::uint32_t* DecodeWindow::Signal::admission_flag() const noexcept { return impl_->device + 16; }
const std::uint32_t* DecodeWindow::Signal::packet_flag() const noexcept { return impl_->device + 10; }
void DecodeWindow::Signal::publish_packet() noexcept {
    // Word 10 shares the existing signal owner and reset/drain lifetime.
    std::uint32_t pending = 0;
    std::atomic_ref<std::uint32_t>(impl_->host()[10]).compare_exchange_strong(pending, 1, std::memory_order_seq_cst);
}
std::uint32_t* DecodeWindow::Signal::route_flag() const noexcept { return impl_->device; }
void DecodeWindow::Signal::snapshot(const void* mapped_source, void* destination, std::size_t bytes,
                                    PublishedWords words) const {
    snapshot_mapped_payload(admission_flag(), mapped_source, destination, bytes, impl_->window.stream_, words);
}
void DecodeWindow::Signal::cancel() noexcept {
    std::uint32_t packet_pending = 0;
    std::atomic_ref<std::uint32_t>(impl_->host()[10])
        .compare_exchange_strong(packet_pending, 2, std::memory_order_seq_cst);
    // All consumers of a published phase must see the same result.
    if (impl_->native_publish_queued)
        return;
    std::uint32_t pending = 0;
    std::atomic_ref<std::uint32_t>(impl_->host()[16]).compare_exchange_strong(pending, 2, std::memory_order_seq_cst);
}
bool DecodeWindow::Signal::probe_transfer_signal() const {
    const auto& transfer = impl_->window.transfer_;
    if (!NativeStreamSignal::submit(impl_->device + 16, transfer->get(), true))
        return false;
    transfer->synchronize();
    return true;
}
void DecodeWindow::Signal::publish(bool mapped, bool transfer_signal) {
    const auto ready = [](void* pointer) {
        auto& value = *static_cast<std::uint32_t*>(pointer);
        std::uint32_t pending = 0;
        std::atomic_ref<std::uint32_t>(value).compare_exchange_strong(pending, 1, std::memory_order_seq_cst);
    };
    if (mapped)
        ready(impl_->host() + 16);
    else {
        const auto stream = impl_->window.transfer_->get();
        impl_->native_publish_queued = transfer_signal && NativeStreamSignal::submit(impl_->device + 16, stream);
        if (!impl_->native_publish_queued)
            TYLOINFER_NATIVE_CUDA_CHECK(cudaLaunchHostFunc(stream, ready, impl_->host() + 16));
        check_stream_progress(stream);
    }
}
std::unique_ptr<DecodeWindow::Signal> DecodeWindow::signal() {
    int device = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGetDevice(&device));
    if (!transfer_)
        transfer_ = std::make_shared<Stream>(device);
    return std::unique_ptr<Signal>(new Signal(*this, device));
}
std::unique_ptr<tyloi::Executor::Scope> DecodeWindow::transfer_scope() {
    if (!transfer_)
        throw std::logic_error("graph transfer stream is unavailable");
    struct Scope final : tyloi::Executor::Scope {
        StreamGuard guard;
        explicit Scope(const std::shared_ptr<Stream>& stream)
            : guard(StreamHandle(stream->device(), stream->get(), stream)) {}
    };
    return std::make_unique<Scope>(transfer_);
}
struct DecodeWindow::Sampling {
    tensor::Tensor control;
    int previous = -1;
    explicit Sampling(tensor::Device device) {
        const ResidentAllocationScope resident;
        control = cuda::empty({1}, tensor::TensorOptions().device(device).dtype(tensor::kInt32));
    }
};
struct DecodeWindow::Ownership final : FailedContextOwner {
    static std::uint64_t next_generation() {
        static std::atomic<std::uint64_t> next{1};
        return next.fetch_add(1, std::memory_order_relaxed);
    }
    const std::uint64_t generation = next_generation();
    explicit Ownership(cudaStream_t native) {
        const auto current = current_stream();
        stream = current.stream() == native ? current : StreamHandle(current.device_index(), native);
        context = default_context(stream.device_index());
    }

    static void cleanup(std::span<Task> tasks) noexcept {
        for (const auto& task : tasks)
            if (task.cleanup)
                task.cleanup();
    }

    ~Ownership() noexcept override { cleanup(tasks); }

    static void synchronize(const StreamHandle& stream) {
        const DeviceGuard guard(stream.device_index());
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &status));
        // Synchronizing a stream in a foreign capture would invalidate it.
        if (status != cudaStreamCaptureStatusNone)
            throw Error("CUDA decode window consumer stream is still capturing");
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
    }

    void fence(const std::vector<std::shared_ptr<StreamPool>>& branches, const std::shared_ptr<Stream>& transfer_stream,
               const GraphAllocationPlan* plan) const {
        synchronize(stream);
        if (transfer_stream)
            synchronize(StreamHandle(transfer_stream->device(), transfer_stream->get()));
        for (const auto& branch : branches)
            synchronize(branch->stream);
        if (plan)
            for (const auto& [participant, used] : plan->participants()) {
                const auto same_stream = [&](const StreamHandle& other) {
                    return used.device_index() == other.device_index() && used.stream() == other.stream();
                };
                if (!same_stream(stream) &&
                    std::ranges::none_of(branches, [&](const auto& branch) { return same_stream(branch->stream); }))
                    synchronize(used);
            }
    }

    void fence() override { fence(branch_pools, transfer, allocation_plan.get()); }

    StreamHandle stream;
    std::shared_ptr<Context> context;
    std::vector<tensor::Tensor> owners;
    std::vector<decode_graph_detail::Layout> layouts;
    std::optional<DenseGraphBindings> dense_bindings;
    bool has_snapshot = false;
    std::shared_ptr<StreamPool> pool;
    std::vector<std::shared_ptr<StreamPool>> branch_pools;
    std::unique_ptr<GraphAllocationPlan> allocation_plan;
    std::shared_ptr<Stream> transfer;
    std::shared_ptr<weights::RoutedUploadPacket> upload;
    std::map<int, std::shared_ptr<SignalPage>> signal_pages;
    std::unique_ptr<ProfileClock> profile_clock;
    std::vector<std::unique_ptr<LayerPoint>> layer_points;
    std::unique_ptr<Sampling> sampling;
    std::vector<tensor::Tensor> buffers;
    tensor::Tensor batch_input_host, batch_input_device;
    std::map<const void*, std::shared_ptr<void>> workspaces;
    std::vector<Barrier> barriers;
    std::vector<Task> tasks;
    std::vector<std::shared_ptr<void>> leases;
};

DecodeWindow::DecodeWindow(bool layer_profile, bool independent_sequences)
    : DecodeWindow(current_stream().stream(), layer_profile, independent_sequences) {}
DecodeWindow::DecodeWindow(cudaStream_t stream, bool layer_profile, bool independent_sequences)
    : stream_(stream), graphs_(stream), ownership_(std::make_unique<Ownership>(stream)), layer_profile_(layer_profile),
      independent_sequences_(independent_sequences) {
    // External CUDA timing events split Windows graph submissions.
    if (layer_profile_)
        profile_clock_ = std::make_unique<ProfileClock>();
}

void DecodeWindow::retire(bool discard_graphs, std::exception_ptr failure,
                          std::vector<std::shared_ptr<void>> leases) noexcept {
    if (!ownership_)
        return;
    std::exception_ptr cleanup_failure;
    for (auto& task : tasks_) {
        try {
            if (task.cancel)
                task.cancel();
        } catch (...) {
            if (!cleanup_failure)
                cleanup_failure = std::current_exception();
        }
    }
    try {
        graphs_.abort_captures();
        if (!cleanup_failure)
            ownership_->fence(branch_pools_, transfer_, allocation_plan_.get());
    } catch (...) {
        if (!cleanup_failure)
            cleanup_failure = std::current_exception();
    }
    if (!cleanup_failure) {
        if (discard_graphs)
            graphs_.discard();
        return;
    }
    failed_ = true;
    auto owner = std::move(ownership_);
    const auto cause = failure ? failure : cleanup_failure;
    owner->context->retain_failed_owner({}, cause);
    for (const auto& branch : branch_pools_)
        branch->context->retain_failed_owner({}, cause);
    owner->pool = std::move(pool_);
    owner->branch_pools = std::move(branch_pools_);
    owner->allocation_plan = std::move(allocation_plan_);
    owner->transfer = std::move(transfer_);
    owner->upload = std::move(routed_upload_);
    owner->signal_pages = std::move(signal_pages_);
    owner->profile_clock = std::move(profile_clock_);
    owner->layer_points = std::move(layer_points_);
    owner->sampling = std::move(sampling_);
    owner->buffers = std::move(buffers_);
    owner->batch_input_host = std::move(batch_input_host_);
    owner->batch_input_device = std::move(batch_input_device_);
    owner->workspaces = std::move(workspaces_);
    owner->barriers = std::move(barriers_);
    owner->tasks.swap(tasks_);
    owner->leases = std::move(leases);
    // The native graphs enter their Context retirement queue before the host
    // resources referenced by those graphs can be drained.
    graphs_.discard();
    auto context = owner->context;
    context->retain_failed_owner(std::move(owner), cause);
}

DecodeWindow::~DecodeWindow() {
    // Mapped flags and task owners must survive the last consumer, including
    // a graph released by a failed CPU or I/O phase.
    retire(true, std::current_exception());
    Ownership::cleanup(tasks_);
    report_layer_profile();
}

void DecodeWindow::report_layer_profile() const {
    if (layer_points_.size() < 2)
        return;
    std::ostringstream buffer;
    for (const auto& phase : gpu_phases())
        if (phase.samples)
            buffer << "native_layer_gpu from_layer=" << phase.from_layer << " layer=" << phase.layer
                   << " from=" << phase.from << " to=" << phase.to << " samples=" << phase.samples
                   << " total_ns=" << phase.total_ns << " min_ns=" << phase.min_ns << " max_ns=" << phase.max_ns
                   << " from_tile=" << phase.from_tile << " tile=" << phase.tile
                   << " kind=" << (profile_kinds_.count(phase.layer) ? profile_kinds_.at(phase.layer) : "unknown")
                   << '\n';
    const auto text = std::move(buffer).str();
    if (!text.empty())
        std::cerr.write(text.data(), static_cast<std::streamsize>(text.size()));
}
void DecodeWindow::enroll(Task task) {
    if (active != this)
        throw std::logic_error("MFQ task outside window capture");
    if (std::any_of(tasks_.begin(), tasks_.end(), [&](const auto& t) { return t.identity == task.identity; }))
        throw std::logic_error("one MFQ operator cell was recorded twice in a window");
    tasks_.push_back(std::move(task));
}
std::size_t DecodeWindow::nodes() const {
    std::size_t result = 0;
    for (std::size_t i = 0; i < segments(); ++i)
        if (const auto* graph = graphs_.find(i, 1))
            result += graph->nodes();
    return result;
}
void DecodeWindow::set_kernel_rows(std::size_t segment, cudaGraphNode_t node, unsigned rows) {
    if (!valid())
        throw std::logic_error("graph kernel update requires a captured window");
    const auto* graph = graphs_.find(segment, 1);
    if (!graph)
        throw std::out_of_range("graph kernel update has no matching segment");
    graph->set_kernel_rows(node, rows);
}
DecodeWindow::EventWait DecodeWindow::capture_wait_event(const Event& event) {
    if (!recording_segments_)
        throw std::logic_error("event dependency requires active graph recording");
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream_, event.get(), cudaEventWaitExternal));
    cudaStreamCaptureStatus status;
    const cudaGraphNode_t* nodes = nullptr;
    std::size_t count = 0;
#if CUDART_VERSION >= 13000
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamGetCaptureInfo(stream_, &status, nullptr, nullptr, &nodes, nullptr, &count));
#else
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamGetCaptureInfo_v2(stream_, &status, nullptr, nullptr, &nodes, &count));
#endif
    if (status != cudaStreamCaptureStatusActive || count != 1)
        throw std::logic_error("CUDA event wait did not record a unique node");
    return {barriers_.size(), nodes[0]};
}
void DecodeWindow::set_wait_event(EventWait wait, const Event& event) {
    const auto* graph = graphs_.find(wait.segment, 1);
    if (!graph || !graph->valid())
        throw std::logic_error("event wait has no matching graph segment");
    graph->set_wait_event(wait.node, event);
}
void DecodeWindow::host_barrier(std::function<void()> serve) {
    if (active != this)
        throw std::logic_error("host I/O barrier outside window capture");
    if (recording_segments_) {
        // All forked work must rejoin before the current CUDA segment ends.
        SideBranch::Scope::join_for_segment(stream_);
        graphs_.end_segment(barriers_.size(), 1);
    }
    barriers_.push_back({tasks_.size(), std::move(serve)});
    if (recording_segments_)
        graphs_.begin(barriers_.size(), 1);
}
struct DecodeWindow::Capture::Impl {
    DecodeWindow& window;
    std::unique_ptr<HostRegistrationBlock> registration;
    GraphAllocationPlan& plan;
    StreamHandle stream = current_stream();
    std::shared_ptr<Context> primary = default_context(stream.device_index());
    std::chrono::steady_clock::time_point started = std::chrono::steady_clock::now();
    std::vector<std::unique_ptr<GraphWarmupScope>> warmup;
    std::unique_ptr<tyloi::Executor::Scope> ffn_scope;
    bool* ffn_serial = nullptr;
    bool previous_ffn_serial = false;
    bool caller_serial = false, caller_batch_serial = false;
    std::size_t warm_tasks = 0, warm_barriers = 0;
    int pass = -1;
    bool finished = false, complete = false, paused = false, retrying = false;
    DecodeStream::Impl* plans = nullptr;
    std::vector<std::int64_t> layout;
    std::vector<StreamHandle> seeded_branches;
    bool seeded = false;
    bool recording_prepared = false;

    explicit Impl(DecodeWindow& owner) : window(owner), plan(*owner.allocation_plan_) {
        if (active)
            throw std::logic_error("nested MFQ window capture");
        registration = std::make_unique<HostRegistrationBlock>();
        active = &window;
    }
    void release_ffn() noexcept {
        if (ffn_serial)
            *ffn_serial = previous_ffn_serial;
        ffn_serial = nullptr;
        ffn_scope.reset();
    }
    void synchronize() {
        const auto participants = plan.participants();
        std::vector<std::pair<int, cudaStream_t>> synchronized;
        synchronized.reserve(1 + window.branch_pools_.size() + participants.size());
        const auto wait = [&](const StreamHandle& participant) {
            const auto identity = std::pair{participant.device_index(), participant.stream()};
            if (std::ranges::find(synchronized, identity) != synchronized.end())
                return;
            DeviceGuard guard(participant.device_index());
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(participant.stream()));
            synchronized.push_back(identity);
        };
        wait(stream);
        for (const auto& pool : window.branch_pools_)
            wait(pool->stream);
        for (const auto& [context, participant] : participants)
            wait(participant);
    }
    void reset_strict_warmup() {
        primary->graph_strict_warmup(stream.stream(), false);
        for (const auto& pool : window.branch_pools_)
            pool->context->graph_strict_warmup(pool->stream.stream(), false);
        for (const auto& [context, participant] : plan.participants())
            context->graph_strict_warmup(participant.stream(), false);
    }
    void rediscover() {
        const auto found = plans->find_plan(layout);
        if (found != plans->plans.end())
            plans->plans.erase(found);
        reset_strict_warmup();
        plan.discard_sizes();
        window.branch_pools_.clear();
        seeded_branches.clear();
        seeded = false;
        pass = -1;
    }
    bool same_branches() const {
        return std::ranges::all_of(seeded_branches, [&](const auto& expected) {
            return std::ranges::any_of(window.branch_pools_, [&](const auto& pool) {
                return expected.device_index() == pool->stream.device_index() &&
                       expected.stream() == pool->stream.stream();
            });
        });
    }
    bool seed(const DecodeStream::Impl::AllocationPlan& cached) {
        std::vector<StreamHandle> branches;
        branches.reserve(cached.branches.size());
        for (const auto& branch : cached.branches) {
            auto stream = branch.stream.lock();
            if (!stream)
                return false;
            branches.emplace_back(stream->device(), stream->get(), stream);
        }
        plan.seed(cached.primary, primary, stream);
        for (std::size_t i = 0; i < branches.size(); ++i)
            plan.seed(cached.branches[i].sizes, default_context(branches[i].device_index()), branches[i]);
        seeded_branches = std::move(branches);
        return true;
    }
    std::exception_ptr failure;
    ~Impl() {
        release_ffn();
        plan.end();
        plan.end_warmup();
        warmup.clear();
        reset_strict_warmup();
        if (!complete) {
            window.recording_segments_ = false;
            window.retire(true, failure ? failure : std::current_exception());
            window.failed_ = true;
        }
        if (active == &window)
            active = nullptr;
    }
};
void DecodeWindow::prepare_recording_branch(const std::shared_ptr<Context>& context, const StreamHandle& stream) {
    if (!capture_)
        return;
    auto& state = *capture_->impl_;
    if (state.pass != 1 && state.pass != 2)
        return;
    for (const auto& [planned, participant] : state.plan.participants())
        if (participant.device_index() == stream.device_index() && participant.stream() == stream.stream())
            return;
    context->graph_strict_warmup(stream.stream(), true);
    state.warmup.push_back(std::make_unique<GraphWarmupScope>(context, stream.stream()));
}
DecodeWindow::Capture::Capture(DecodeWindow& window) : impl_(std::make_unique<Impl>(window)) { window.capture_ = this; }
DecodeWindow::Capture::~Capture() {
    impl_->window.capture_ = nullptr;
    // Include deferred host-resource release after complete() in this span.
    impl_.reset();
}
bool DecodeWindow::allows_managed_branches(bool parallel) const {
    if (!parallel || active != this || !capture_)
        return false;
    const auto& state = *capture_->impl_;
    return state.ffn_scope && !state.caller_serial && !state.caller_batch_serial &&
           !Executor::current_ffn().batch_serial;
}
std::vector<std::pair<tensor::Device, std::size_t>>
DecodeWindow::fixed_growth(tensor::Device device, bool layer_profile, bool compact_sampling, std::size_t signals,
                           std::vector<std::pair<tensor::Device, std::size_t>>* pinned_growth) {
    std::size_t gpu = compact_sampling ? sizeof(int32_t) : 0;
    const auto pages = signals / SignalPage::capacity + (signals % SignalPage::capacity != 0);
    if (pages > SIZE_MAX / SignalPage::page_bytes)
        throw std::overflow_error("CUDA graph signal growth overflows");
    std::size_t host = pages * SignalPage::page_bytes;
    add_graph_pinned_growth(pinned_growth, device, host);
    if (layer_profile) {
        constexpr std::size_t clock_bytes = ProfileClock::capacity * sizeof(uint64_t);
        if (host > SIZE_MAX - clock_bytes)
            throw std::overflow_error("CUDA graph profiling growth overflows");
        gpu += clock_bytes;
        host += clock_bytes;
    }
    std::vector<std::pair<tensor::Device, std::size_t>> result;
    if (gpu && host)
        result.reserve(2);
    if (gpu)
        result.emplace_back(device, gpu);
    if (host)
        result.emplace_back(tensor::Device{tensor::kCPU, 0}, host);
    return result;
}
tensor::Tensor DecodeWindow::copy_completed_readout(const tensor::Tensor& host) {
    if (!host || host.is_encoded() || !host.device().is_cpu())
        throw std::invalid_argument("completed graph readout must be a host tensor");
    const auto& packet = host.dense();
    auto owned = cuda::empty(packet.sizes(), packet.options().pinned_memory(false));
    owned.copy_(packet);
    return tensor::Tensor(std::move(owned));
}
void DecodeWindow::prepare_verification_readout(std::int64_t rows) {
    if (rows < 1 || rows > 32)
        throw std::invalid_argument("invalid verification readout rows");
    const ResidentAllocationScope resident;
    const auto options = tensor::TensorOptions().device(tensor::Device{tensor::kCUDA, current_stream().device_index()});
    verification_control_ = buffer({1}, options.dtype(tensor::kInt32));
    verification_control_.dense().fill_(1);
    verification_host_ = buffer({rows, 64}, options.device(tensor::kCPU).dtype(tensor::kInt64).pinned_memory(true));
    verification_enabled_ = true;
    verification_rows_ = 0;
}
void DecodeWindow::record_verification_readout(const tensor::Tensor& logits) {
    verification_rows_ = 0;
    if (!verification_host_ || !logits || !logits.device().is_cuda() || logits.dim() < 2 || logits.size(-1) < 64 ||
        (logits.scalar_type() != tensor::kFloat32 && logits.scalar_type() != tensor::kFloat16 &&
         logits.scalar_type() != tensor::kBFloat16))
        return;
    const auto rows = logits.numel() / logits.size(-1);
    if (rows < 1 || rows > verification_host_.size(0))
        return;
    const auto flat = logits.dense().reshape({rows, logits.size(-1)}).contiguous();
    const tensor::Tensor packet =
        sample_top_k_compact_if_cuda(flat, 64, verification_control_.dense().data_ptr<int32_t>());
    publish_readout(packet, verification_host_.dense().narrow(0, 0, rows));
    verification_rows_ = rows;
}
void DecodeWindow::set_compact_sampling(bool enabled, const char* role, int rows) {
    const auto stream = current_stream();
    if (stream.stream() != stream_)
        throw std::logic_error("sampling control requires its graph stream");
    if (!sampling_)
        sampling_ = std::make_unique<Sampling>(tensor::Device{tensor::kCUDA, stream.device_index()});
    auto& state = *sampling_;
    if (state.previous == int(enabled))
        return;
    // Queue the value with its consumer. Reusing a host word can overwrite it
    // before an earlier asynchronous copy has read it.
    state.control.dense().fill_(enabled ? 1 : 0);
    std::cerr << "runtime_mtp_compact_control role=" << role << " rows=" << rows << " enabled=" << int(enabled) << '\n';
    state.previous = int(enabled);
}
void DecodeWindow::publish_readout(const tensor::Tensor& value, const tensor::Tensor& host) {
    publish_readout(value, host, {}, {});
}
void DecodeWindow::publish_readout(const tensor::Tensor& value, const tensor::Tensor& host,
                                   const tensor::Tensor& second, const tensor::Tensor& second_host) {
    if (second && second.device() != value.device())
        throw std::invalid_argument("graph readout packets must share one device");
    const auto map = [](const tensor::Tensor& value, const tensor::Tensor& host) -> int64_t* {
        const auto& packets = value.dense();
        if (!packets.is_cuda() || packets.scalar_type() != tensor::kInt64 || !packets.is_contiguous() ||
            !host.is_cpu() || host.scalar_type() != tensor::kInt64 || !host.dense().is_pinned() ||
            !host.dense().is_contiguous() || packets.sizes() != host.dense().sizes())
            throw std::invalid_argument("invalid graph readout packet");
        void* mapped = nullptr;
        if (cudaHostGetDevicePointer(&mapped, host.dense().data_ptr(), 0) == cudaSuccess && mapped)
            return static_cast<int64_t*>(mapped);
        (void)cudaGetLastError();
        return nullptr;
    };
    auto* mapped = map(value, host);
    auto* second_mapped = second ? map(second, second_host) : nullptr;
    if (mapped && (!second || second_mapped)) {
        sample_publish_packets_cuda(value.dense(), mapped, second ? second.dense() : tensor::DenseTensor{},
                                    second_mapped);
        return;
    }
    TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(host.dense().data_ptr(), value.dense().data_ptr(), value.nbytes(),
                                                cudaMemcpyDeviceToHost, stream_));
    if (second)
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(second_host.dense().data_ptr(), second.dense().data_ptr(),
                                                    second.nbytes(), cudaMemcpyDeviceToHost, stream_));
}
tensor::Tensor DecodeWindow::sample(const tensor::Tensor& logits, const tensor::Tensor& greedy_host,
                                    const tensor::Tensor& compact_host, int rows) {
    auto flat = logits.dense().reshape({rows, -1}).contiguous();
    tensor::Tensor compact;
    if ((rows > 1 || sampling_) && logits.size(-1) >= 64) {
        if (!sampling_)
            throw std::logic_error("compact sampling was not configured");
        compact =
            tensor::Tensor{sample_top_k_compact_if_cuda(flat, 64, sampling_->control.dense().data_ptr<int32_t>())};
    }
    auto greedy = sample_greedy_cuda(flat);
    publish_readout(greedy, greedy_host, compact, compact_host);
    return tensor::Tensor{std::move(greedy)};
}
tensor::Tensor DecodeWindow::buffer(const std::vector<int64_t>& shape, const tensor::TensorOptions& options,
                                    bool zero) {
    tensor::Tensor result = zero ? cuda::zeros(shape, options) : cuda::empty(shape, options);
    buffers_.push_back(result);
    return result;
}
void BatchDecodeInputs::allocate(DecodeWindow& window, tensor::Device device, std::int64_t rows,
                                 bool position_history) {
    const auto opts = tensor::TensorOptions().dtype(tensor::kInt64);
    host_ = window.buffer({position_history ? 4 : 3, rows}, opts.device(tensor::kCPU).pinned_memory(true));
    device_ = window.buffer({3, rows}, opts.device(device));
    window_ = &window;
    window.batch_input_host_ = host_;
    window.batch_input_device_ = device_;
    if (position_history) {
        void* alias = nullptr;
        if (cudaHostGetDevicePointer(&alias, host_.dense().data_ptr(), 0) == cudaSuccess)
            window.mapped_batch_input_ = static_cast<const std::int64_t*>(alias);
        else
            (void)cudaGetLastError();
    }
}

void BatchDecodeInputs::set(std::int64_t row, std::int64_t token, std::int64_t position,
                            std::int64_t cache_position_or_length) {
    const auto rows = host_.size(1);
    if (row < 0 || row >= rows)
        throw std::out_of_range("batch graph input row");
    auto* data = host_.dense().data_ptr<std::int64_t>();
    data[row] = token;
    data[rows + row] = position;
    data[2 * rows + row] = cache_position_or_length;
    if (writes_position_history())
        data[3 * rows + row] = 0;
}

bool BatchDecodeInputs::writes_position_history() const noexcept { return window_->mapped_batch_input_ != nullptr; }

std::int64_t position_history_growth(const tensor::DenseTensor& previous, const tensor::DenseTensor& positions,
                                     const tensor::DenseTensor& storage, std::int64_t maximum) {
    if (positions.dim() < 1 || (previous.defined() && (previous.dim() != positions.dim() ||
                                                       previous.scalar_type() != positions.scalar_type() ||
                                                       previous.device() != positions.device())))
        throw std::runtime_error("invalid decode position history");
    const auto count = previous.defined() ? previous.size(-1) : 0;
    const auto required = count + positions.size(-1);
    if (required > maximum)
        throw std::runtime_error("decode position history exceeds context");
    for (int axis = 0; previous.defined() && axis + 1 < positions.dim(); ++axis)
        if (previous.size(axis) != positions.size(axis))
            throw std::runtime_error("decode position history axes changed");
    const bool owns_prefix = storage.defined() && previous.defined() && previous.data_ptr() == storage.data_ptr();
    if (!owns_prefix || storage.size(-1) < required) {
        auto capacity = owns_prefix ? storage.size(-1) : std::min<std::int64_t>(256, maximum);
        while (capacity < required)
            capacity = capacity > maximum / 2 ? maximum : capacity * 2;
        return capacity;
    }
    return 0;
}

tensor::DenseTensor reserve_position_history(const tensor::DenseTensor& previous, const tensor::DenseTensor& positions,
                                             tensor::DenseTensor& storage, std::int64_t maximum) {
    const auto count = previous.defined() ? previous.size(-1) : 0;
    if (const auto capacity = position_history_growth(previous, positions, storage, maximum)) {
        auto shape = positions.sizes().vec();
        shape.back() = capacity;
        auto expanded = cuda::empty(shape, positions.options());
        if (count)
            expanded.narrow(-1, 0, count).copy_(previous);
        storage = std::move(expanded);
    }
    return storage.narrow(-1, 0, count + positions.size(-1));
}

tensor::DenseTensor BatchDecodeInputs::append_positions(std::int64_t row, const tensor::DenseTensor& previous,
                                                        const tensor::DenseTensor& positions,
                                                        tensor::DenseTensor& storage, std::int64_t maximum) {
    const auto rows = host_.size(1);
    if (!writes_position_history() || positions.dim() != 1 || positions.scalar_type() != tensor::kInt64 ||
        positions.device() != device_.device() || row < 0 || positions.numel() > rows - row)
        throw std::invalid_argument("invalid batch position history destination");
    auto result = reserve_position_history(previous, positions, storage, maximum);
    auto* destination = result.data_ptr<std::int64_t>() + result.size(0) - positions.numel();
    auto* addresses = host_.dense().data_ptr<std::int64_t>() + 3 * rows + row;
    for (std::int64_t i = 0; i < positions.numel(); ++i)
        addresses[i] = static_cast<std::int64_t>(reinterpret_cast<std::uintptr_t>(destination + i));
    return result;
}

void DecodeWindow::upload_batch_input() {
    const auto& destination = batch_input_device_.dense();
    if (mapped_batch_input_) {
        upload_decode_positions_cuda(destination.data_ptr<std::int64_t>(), mapped_batch_input_, destination.size(1),
                                     stream_);
    } else {
        const auto& source = batch_input_host_.dense();
        TYLOINFER_NATIVE_CUDA_CHECK(cudaMemcpyAsync(destination.data_ptr(), source.data_ptr(), destination.nbytes(),
                                                    cudaMemcpyHostToDevice, stream_));
    }
}

void BatchDecodeInputs::upload() {
    if (window_->valid() && window_->batch_input_captured_)
        return;
    if (writes_position_history())
        window_->upload_batch_input();
    else
        cuda::copy_into(device_.dense(), host_.dense().narrow(0, 0, 3), true);
}

tensor::Tensor batch_graph_readout(tensor::Tensor logits, bool greedy) {
    const auto rows = logits.size(0);
    auto flat = logits.dense().reshape({rows, -1});
    if (greedy)
        return sample_greedy_cuda(flat.contiguous()).reshape({rows, 1});
    return flat;
}

void DecodeWindow::retain_result(tensor::Tensor value) {
    if (value)
        buffers_.push_back(std::move(value));
}
void DecodeWindow::retain(std::span<const tensor::Tensor> owners) { retain({}, owners); }
void DecodeWindow::retain(std::span<const tensor::DenseTensor* const> dense, std::span<const tensor::Tensor> owners) {
    if (!ownership_)
        throw std::logic_error("cannot retain storage for a retired CUDA decode window");
    const auto scratch = Executor::current().storage();
    std::vector<tensor::Tensor> retained;
    retained.reserve(dense.size() + owners.size() + scratch.size());
    for (const auto* tensor : dense)
        retained.emplace_back(*tensor);
    retained.insert(retained.end(), owners.begin(), owners.end());
    retained.insert(retained.end(), scratch.begin(), scratch.end());
    std::vector<decode_graph_detail::Layout> layouts;
    layouts.reserve(retained.size());
    for (const auto& tensor : retained)
        layouts.push_back(decode_graph_detail::snapshot_layout(tensor));
    ownership_->dense_bindings = DenseGraphBindings::capture(retained);
    ownership_->owners = std::move(retained);
    ownership_->layouts = std::move(layouts);
    ownership_->has_snapshot = true;
}
std::uint64_t DecodeWindow::binding_generation() const noexcept { return ownership_ ? ownership_->generation : 0; }
bool DecodeWindow::matches(std::span<const tensor::Tensor> owners) const { return matches({}, owners); }
bool DecodeWindow::matches(std::span<const tensor::DenseTensor* const> dense,
                           std::span<const tensor::Tensor> owners) const {
    if (!ownership_ || !ownership_->has_snapshot)
        return false;
    const auto& layouts = ownership_->layouts;
    if (const auto& bindings = ownership_->dense_bindings) {
        std::size_t index = 0;
        bool equal = true;
        for (const auto* tensor : dense) {
            if (!bindings->matches(index++, *tensor)) {
                equal = false;
                break;
            }
        }
        if (equal)
            for (const auto& tensor : owners) {
                if (!bindings->matches(index++, tensor)) {
                    equal = false;
                    break;
                }
            }
        if (equal)
            Executor::current().visit_storage([&](const tensor::DenseTensor& tensor) {
                if (equal && !bindings->matches(index++, tensor))
                    equal = false;
            });
        if (equal && index == bindings->size())
            return true;
        return false;
    }
    if (dense.size() + owners.size() > layouts.size())
        return false;
    auto layout = layouts.begin();
    for (const auto* tensor : dense)
        if (!decode_graph_detail::same_layout(*layout++, *tensor)) {
            return false;
        }
    for (const auto& tensor : owners)
        if (!decode_graph_detail::same_layout(*layout++, tensor)) {
            return false;
        }
    bool scratch_matches = true;
    std::size_t scratch_count = 0;
    Executor::current().visit_storage([&](const tensor::DenseTensor& tensor) {
        ++scratch_count;
        if (!scratch_matches)
            return;
        if (layout == layouts.end() || !decode_graph_detail::same_layout(*layout, tensor)) {
            scratch_matches = false;
        } else
            ++layout;
    });
    return scratch_matches && layout == layouts.end();
}
void DecodeWindow::prepare_pool() {
    if (pool_)
        return;
    auto stream = current_stream();
    if (stream.stream() != stream_)
        throw std::logic_error("decode window pool requires its capture stream");
    pool_ = std::make_shared<StreamPool>(std::move(stream), nullptr);
}
void DecodeWindow::share_pool(DecodeWindow& other) {
    if (stream_ != other.stream_)
        throw std::invalid_argument("CUDA graph variants must share their execution stream");
    pool_ = other.pool_;
    // Host-served replays finish before the next variant can use the arena.
    // Their copy and projection descriptors bind its current addresses.
    if (!routed_upload_)
        routed_upload_ = other.routed_upload();
}
std::size_t DecodeWindow::routed_upload_growth(std::size_t bytes) const {
    return routed_upload_ && routed_upload_->device.defined() && routed_upload_->device.nbytes() >= bytes ? 0 : bytes;
}
void DecodeWindow::reserve_routed_upload(std::size_t bytes, tensor::Device device) {
    if (!bytes)
        return;
    const auto stream = current_stream();
    if (active || !device.is_cuda() || stream.device_index() != device.index || stream.stream() != stream_)
        throw std::logic_error("routed upload reservation requires the graph stream before recording");
    routed_upload()->reserve(bytes, tensor::TensorOptions{}.device(device));
}
std::shared_ptr<weights::RoutedUploadPacket> DecodeWindow::routed_upload() {
    if (!routed_upload_)
        routed_upload_ = std::make_shared<weights::RoutedUploadPacket>();
    return routed_upload_;
}
std::unique_ptr<DecodeWindow::Capture> DecodeWindow::begin_capture(DecodeStream* owner,
                                                                   std::span<const std::int64_t> layout) {
    if (!ownership_)
        throw std::logic_error("cannot record a retired CUDA decode window");
    if (valid())
        throw std::logic_error("MFQ window is already captured");
    if (!allocation_plan_)
        allocation_plan_ = std::make_unique<GraphAllocationPlan>();
    prepare_pool();
    auto capture = std::unique_ptr<Capture>(new Capture(*this));
    if (owner && !layout.empty()) {
        owner->require_current();
        auto& state = *capture->impl_;
        state.plans = owner->impl_.get();
        state.layout.assign(layout.begin(), layout.end());
        auto& plans = state.plans->plans;
        const auto found = state.plans->find_plan(layout);
        if (found != plans.end() && state.seed(found->second)) {
            plans.splice(plans.begin(), plans, found);
            state.pass = 0;
            state.finished = state.seeded = true;
        }
    }
    return capture;
}
bool DecodeWindow::Capture::needs_admission() const noexcept {
    return impl_->seeded && impl_->pass == 0 && !impl_->paused;
}
bool DecodeWindow::Capture::next() {
    auto& state = *impl_;
    auto& window = state.window;
    if (state.paused)
        throw std::logic_error("paused MFQ capture");
    if (state.pass >= 0 && !state.finished)
        throw std::logic_error("unfinished MFQ capture pass");
    if (state.pass == 3)
        return false;
    if (state.retrying) {
        window.tasks_.clear();
        window.barriers_.clear();
        state.retrying = false;
    } else {
        if (state.pass < 2) {
            window.tasks_.clear();
            window.barriers_.clear();
        }
        if (state.pass == 2) {
            state.warm_tasks = window.tasks_.size();
            state.warm_barriers = window.barriers_.size();
            window.tasks_.clear();
            window.barriers_.clear();
        }
        ++state.pass;
    }
    state.finished = false;
    if (state.pass == 0) {
        state.plan.begin();
    }
    if (state.pass == 1 || state.pass == 2) {
        int device = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGetDevice(&device));
        auto primary = default_context(device);
        primary->graph_strict_warmup(window.stream_, true);
        state.warmup.push_back(std::make_unique<GraphWarmupScope>(primary, window.stream_));
        for (const auto& pool : window.branch_pools_) {
            pool->context->graph_strict_warmup(pool->stream.stream(), true);
            state.warmup.push_back(std::make_unique<GraphWarmupScope>(pool->context, pool->stream.stream()));
        }
        for (const auto& [context, stream] : state.plan.participants()) {
            if (stream.device_index() == state.stream.device_index() && stream.stream() == state.stream.stream())
                continue;
            if (std::any_of(window.branch_pools_.begin(), window.branch_pools_.end(), [&](const auto& pool) {
                    return pool->stream.device_index() == stream.device_index() &&
                           pool->stream.stream() == stream.stream();
                }))
                continue;
            context->graph_strict_warmup(stream.stream(), true);
            state.warmup.push_back(std::make_unique<GraphWarmupScope>(context, stream.stream()));
        }
        state.plan.begin_warmup();
    } else if (state.pass == 3) {
        // Warmup can omit operations that only exist in the captured graph.
        // Index the final timestamp sequence in its actual execution order.
        window.layer_point_index_.clear();
        window.layer_points_.clear();
        std::vector<StreamHandle> participants;
        for (const auto& pool : window.branch_pools_)
            participants.push_back(pool->stream);
        for (const auto& [context, stream] : state.plan.participants()) {
            if (stream.device_index() == state.stream.device_index() && stream.stream() == state.stream.stream())
                continue;
            if (std::any_of(window.branch_pools_.begin(), window.branch_pools_.end(), [&](const auto& pool) {
                    return pool->stream.device_index() == stream.device_index() &&
                           pool->stream.stream() == stream.stream();
                }))
                continue;
            participants.push_back(stream);
        }
        window.graphs_.participants(std::move(participants));
        window.recording_segments_ = true;
        window.graphs_.begin(0, 1);
        // Host-served windows already wait for completion before the batch
        // input packet is reused. Include its copy in the graph submission.
        window.batch_input_captured_ =
            window.batch_input_host_ &&
            (state.warm_tasks || state.warm_barriers || window.layer_profile_ || window.mapped_batch_input_);
        if (window.batch_input_captured_) {
            window.upload_batch_input();
        }
    }
    auto& executor = Executor::current();
    auto mode = Executor::current_ffn();
    state.caller_serial = mode.serial;
    state.caller_batch_serial = mode.batch_serial;
    mode.serial = true;
    state.ffn_scope = executor.enter(mode);
    state.ffn_serial = &executor.mode().ffn.serial;
    state.previous_ffn_serial = *state.ffn_serial;
    *state.ffn_serial = true;
    return true;
}
bool DecodeWindow::Capture::finish() {
    auto& state = *impl_;
    auto& window = state.window;
    if (state.pass < 0 || state.finished)
        throw std::logic_error("invalid MFQ capture pass");
    state.release_ffn();
    if (state.pass == 3) {
        window.graphs_.end_segment(window.barriers_.size(), 1);
        window.recording_segments_ = false;
        if (!window.nodes())
            throw Error("CUDA decode window body produced no work");
        if (window.tasks_.size() != state.warm_tasks || window.barriers_.size() != state.warm_barriers)
            throw std::logic_error("MFQ window task order changed during capture");
    } else {
        state.plan.end_warmup();
        state.warmup.clear();
        state.synchronize();
    }
    if (state.seeded && (state.pass == 1 || state.pass == 2) && !state.same_branches())
        state.rediscover();
    // A completed strict pass validates allocations on every participating
    // stream and rebuilds host task descriptors. Repeating it adds another
    // forward pass without changing the validated allocation sizes.
    // Allocation misses retry validation before recording is admitted.
    if (state.pass == 1)
        state.pass = 2;
    state.finished = true;
    return state.pass != 3;
}
bool DecodeWindow::Capture::retry(std::exception_ptr failure) {
    auto& state = *impl_;
    auto& window = state.window;
    state.release_ffn();
    state.failure = failure;
    try {
        if (failure)
            std::rethrow_exception(failure);
        return false;
    } catch (const GraphAllocationPlan::Miss& miss) {
        if (state.pass != 1 && state.pass != 2)
            return false;
        state.plan.end_warmup();
        state.warmup.clear();
        for (auto& task : window.tasks_)
            if (task.cancel)
                task.cancel();
        state.synchronize();
        if (window.transfer_)
            window.transfer_->synchronize();
        if (state.seeded)
            state.rediscover();
        else {
            state.plan.add(miss);
            state.retrying = true;
        }
        state.finished = true;
        state.failure = {};
        return true;
    } catch (...) {
        // Report the original failure before any retirement error can occur.
        // The caller still receives this same exception when cleanup succeeds.
        std::fprintf(stderr, "runtime_decode_capture_failure role=%s rows=%d pass=%d\n", window.profile_role_.c_str(),
                     window.profile_rows_, state.pass);
        report_window_error("capture", "record");
        return false;
    }
}
void DecodeWindow::Capture::pause() {
    auto& state = *impl_;
    if (state.paused || !state.finished || active != &state.window)
        throw std::logic_error("invalid MFQ capture pause");
    state.release_ffn();
    state.plan.end();
    if (state.pass == 0 && !state.seeded)
        state.plan.freeze();
    state.reset_strict_warmup();
    active = nullptr;
    state.registration.reset();
    state.paused = true;
}
std::vector<std::pair<tensor::Device, std::size_t>> DecodeWindow::Capture::growth() const {
    if (!impl_->paused)
        throw std::logic_error("MFQ capture growth requires pause");
    return impl_->plan.growth();
}
GraphPhase DecodeWindow::Capture::admission_phase() const noexcept {
    const auto& state = *impl_;
    if (state.paused && !state.retrying) {
        if (state.pass == 2)
            return GraphPhase::before_recording;
        if (state.pass == 0 && !state.seeded)
            return GraphPhase::before_validation;
    }
    return GraphPhase::admit;
}
bool DecodeWindow::Capture::prepare_recording() {
    auto& state = *impl_;
    if (admission_phase() != GraphPhase::before_recording || !state.plan.growth().empty())
        return false;
    const auto matches = [](const StreamHandle& a, const StreamHandle& b) {
        return a.device_index() == b.device_index() && a.stream() == b.stream();
    };
    for (const auto& [context, participant] : state.plan.participants()) {
        if (!matches(participant, state.stream) &&
            std::ranges::none_of(state.window.branch_pools_,
                                 [&](const auto& pool) { return matches(participant, pool->stream); }))
            return false;
    }
    // The window owns these graph pools. Budget reclamation cannot free their
    // materialized scratch while the paused capture retains them.
    state.recording_prepared = true;
    return true;
}
void DecodeWindow::Capture::resume(bool admitted) {
    auto& state = *impl_;
    if (!state.paused || active)
        throw std::logic_error("invalid MFQ capture resume");
    const auto current = current_stream();
    if (current.device_index() != state.stream.device_index() || current.stream() != state.stream.stream())
        throw std::logic_error("MFQ capture resumed on a different stream");
    if (state.recording_prepared) {
        if (!admitted || admission_phase() != GraphPhase::before_recording)
            throw std::logic_error("final graph recording cannot reject a materialized plan");
    } else if (!admitted) {
        if (!state.seeded)
            throw std::logic_error("required graph growth was not admitted");
        state.rediscover();
    } else {
        try {
            state.plan.materialize();
        } catch (const engine::ResourceExhausted&) {
            if (!state.seeded)
                throw;
            state.rediscover();
        }
    }
    state.registration = std::make_unique<HostRegistrationBlock>();
    active = &state.window;
    state.paused = false;
}
void DecodeWindow::Capture::release_warm_outputs() {
    for (auto& task : impl_->window.tasks_)
        if (task.release_warm_output)
            task.release_warm_output();
}
void DecodeWindow::Capture::complete() {
    auto& state = *impl_;
    auto& window = state.window;
    if (state.pass != 3 || !state.finished)
        throw std::logic_error("incomplete MFQ window capture");
    state.synchronize();
    window.capture_ns_ =
        std::chrono::duration_cast<std::chrono::nanoseconds>(std::chrono::steady_clock::now() - state.started).count();
    // Host work is rebuilt in strict warmup. Only the sizes of known stream
    // owners are reusable, and the cache keeps no branch pools alive.
    if (state.plans) {
        const auto matches = [](const StreamHandle& a, const StreamHandle& b) {
            return a.device_index() == b.device_index() && a.stream() == b.stream();
        };
        const auto participants = state.plan.participants();
        const bool known_streams = std::ranges::all_of(participants, [&](const auto& participant) {
            return matches(participant.second, state.stream) ||
                   std::ranges::any_of(window.branch_pools_,
                                       [&](const auto& pool) { return matches(participant.second, pool->stream); });
        });
        if (known_streams) {
            DecodeStream::Impl::AllocationPlan sizes;
            sizes.primary = state.plan.sizes_for(state.stream);
            for (const auto& pool : window.branch_pools_) {
                auto scratch = state.plan.sizes_for(pool->stream);
                if (!scratch.empty())
                    sizes.branches.push_back({pool->stream.weak_owner(), std::move(scratch)});
            }
            auto& plans = state.plans->plans;
            const auto previous = state.plans->find_plan(state.layout);
            if (previous != plans.end())
                plans.erase(previous);
            plans.emplace_front(std::move(state.layout), std::move(sizes));
            if (plans.size() > 16)
                plans.pop_back();
        }
    }
    state.complete = true;
}
void DecodeWindow::replay_to(DecodeStream& producer, const StreamHandle& consumer) {
    if (enqueue_if_device_only())
        producer.publish_to(consumer);
    else
        run();
}

bool DecodeWindow::enqueue_if_device_only() {
    if (!tasks_.empty() || !barriers_.empty() || layer_profile_ || mapped_batch_input_)
        return false;
    if (verification_rows_) {
        const auto* readout = VerificationReadout::current();
        if (readout && readout->rows() > 0)
            return false;
        if (verification_enabled_) {
            verification_control_.dense().fill_(0);
            verification_enabled_ = false;
        }
    }
    if (!valid() || failed_)
        throw std::logic_error("MFQ device graph is not ready");
    std::string error;
    if (!graphs_.find(0, 1)->launch(stream_, error)) {
        failed_ = true;
        throw std::runtime_error(error);
    }
    ++async_replays_;
    return true;
}

void DecodeWindow::run() {
    if (failed_ || !valid())
        throw std::runtime_error("MFQ window is unavailable after a failed execution");
    auto* readout = VerificationReadout::current();
    const bool ranked = readout && readout->rows() > 0 && verification_rows_ > 0;
    if (verification_control_ && ranked != verification_enabled_) {
        verification_control_.dense().fill_(ranked ? 1 : 0);
        verification_enabled_ = ranked;
    }
    const HostRegistrationBlock registration;
    const tyloi::memory::ScopedHostAffinity placement(-1);
    const char* phase = "reset";
    const auto checkpoint = [&](const char* next) { phase = next; };
    std::vector<std::shared_ptr<void>> retained;
    try {
        std::optional<RoutedReplayProfile> route_profile;
        WindowSubmission submission(routed_replay_profile);
        using Clock = std::chrono::steady_clock;
        const auto reset_before = reset_ns_, launch_before = launch_ns_, serve_before = serve_ns_,
                   wait_before = wait_ns_, finish_before = finish_ns_;
        auto previous = Clock::now();
        const auto started = previous;
        const auto sample = [&](int64_t& total) {
            const auto now = Clock::now();
            total += std::chrono::duration_cast<std::chrono::nanoseconds>(now - previous).count();
            previous = now;
        };
        checkpoint("reset");
        for (auto& task : tasks_)
            task.reset();
        sample(reset_ns_);
        std::string error;
        std::size_t task_begin = 0;
        std::int64_t host_io_ns = 0;
        for (std::size_t segment = 0; segment < segments(); ++segment) {
            const auto task_end = segment < barriers_.size() ? barriers_[segment].task_end : tasks_.size();
            for (auto task = task_begin; task < task_end; ++task)
                if (tasks_[task].retain_replay)
                    retained.push_back(tasks_[task].retain_replay());
            const auto* graph = graphs_.find(segment, 1);
            checkpoint("launch");
            if (!graph->launch(stream_, error))
                throw std::runtime_error(error);
            checkpoint("submit");
            check_stream_progress(stream_);
            flushed_window_stream = stream_;
            has_flushed_window = true;
            sample(launch_ns_);
            checkpoint("serve");
            {
                const WaitingComputeScope submission;
                for (; task_begin < task_end; ++task_begin) {
                    tasks_[task_begin].serve();
                }
            }
            sample(serve_ns_);
            checkpoint("wait");
            if (!graph->wait_ms(60000))
                throw std::runtime_error("MFQ model window did not finish");
            sample(wait_ns_);
            retained.clear();
            if (segment < barriers_.size()) {
                checkpoint("host_io");
                const auto before = serve_ns_;
                barriers_[segment].serve();
                sample(serve_ns_);
                host_io_ns += serve_ns_ - before;
            }
        }
        if (ranked) {
            const auto packet = verification_host_.dense().narrow(0, 0, verification_rows_);
            readout->append(copy_completed_readout(packet));
        }
        // Only after all GPU consumers finish may adaptation overwrite L1.
        checkpoint("finish");
        for (auto& task : tasks_)
            if (task.finish)
                task.finish();
        sample(finish_ns_);
        observe_layers();
        sample(profile_ns_);
        replay_ns_ += std::chrono::duration_cast<std::chrono::nanoseconds>(previous - started).count();
        ++replays_;
        if (layer_profile_)
            report_layer_profile();
        const auto elapsed = std::chrono::duration<double, std::milli>(previous - started).count();
        if (route_profile) {
            const auto& routed = *route_profile;
            double gpu_ms = 0;
            if (profile_clock_ && !layer_points_.empty()) {
                const auto first = profile_clock_->host.front();
                const auto last = profile_clock_->host[layer_points_.size() - 1];
                if (first && last >= first)
                    gpu_ms = double(last - first) / 1e6;
            }
            std::fprintf(
                stderr,
                "runtime_decode_window_step role=%s rows=%d replay=%llu ms=%.6f reset_ms=%.6f "
                "launch_ms=%.6f serve_ms=%.6f wait_ms=%.6f finish_ms=%.6f gpu_ms=%.6f host_io_ms=%.6f "
                "route_wait_ms=%.6f expert_prepare_ms=%.6f expert_upload_bytes=%llu expert_source_bytes=%llu "
                "expert_upload_images=%llu expert_upload_payload_bytes=%llu expert_unique_upload_images=%llu "
                "expert_unique_upload_bytes=%llu "
                "reused_expert_payload_images=%llu "
                "expert_device_hit_images=%llu expert_device_hit_bytes=%llu cpu_selected_images=%llu "
                "cpu_selected_bytes=%llu "
                "route_slots=%llu grouped_experts=%llu unique_experts=%llu repeated_expert_payload_bytes=%llu "
                "reused_expert_payload_bytes=%llu host_expert_math_ms=%.6f cpu_experts=%llu cpu_split_samples=%llu "
                "host_gate_up_ms=%.6f host_down_ms=%.6f host_pool_wait_ms=%.6f host_pool_wake_ms=%.6f "
                "host_pool_work_ms=%.6f "
                "source_snapshot_ms=%.6f source_pinning_ms=%.6f source_read_ms=%.6f transfer_plan_ms=%.6f "
                "operator_plan_ms=%.6f source_packing_ms=%.6f source_pin_copy_ms=%.6f "
                "source_pin_lock_ms=%.6f source_pin_prepare_ms=%.6f source_pin_publish_ms=%.6f "
                "source_pin_retire_ms=%.6f "
                "source_pin_bytes=%llu source_pin_images=%llu source_pin_batches=%llu "
                "source_pin_donor_probes=%llu source_pin_donor_capacity=%llu "
                "source_pin_donor_busy=%llu source_pin_donor_missing=%llu\n",
                profile_role_.c_str(), profile_rows_, static_cast<unsigned long long>(replays_), elapsed,
                (reset_ns_ - reset_before) / 1e6, (launch_ns_ - launch_before) / 1e6, (serve_ns_ - serve_before) / 1e6,
                (wait_ns_ - wait_before) / 1e6, (finish_ns_ - finish_before) / 1e6, gpu_ms, host_io_ns / 1e6,
                routed.route_wait.count() / 1e6, routed.host_prepare.count() / 1e6,
                static_cast<unsigned long long>(routed.upload_bytes),
                static_cast<unsigned long long>(routed.source_bytes),
                static_cast<unsigned long long>(routed.upload_images),
                static_cast<unsigned long long>(routed.upload_payload_bytes),
                static_cast<unsigned long long>(routed.unique_upload_images),
                static_cast<unsigned long long>(routed.unique_upload_bytes),
                static_cast<unsigned long long>(routed.reused_payload_images),
                static_cast<unsigned long long>(routed.device_hit_images),
                static_cast<unsigned long long>(routed.device_hit_bytes),
                static_cast<unsigned long long>(routed.cpu_selected_images),
                static_cast<unsigned long long>(routed.cpu_selected_bytes),
                static_cast<unsigned long long>(routed.route_slots),
                static_cast<unsigned long long>(routed.grouped_experts),
                static_cast<unsigned long long>(routed.unique_experts),
                static_cast<unsigned long long>(routed.repeated_payload_bytes),
                static_cast<unsigned long long>(routed.reused_payload_bytes), routed.host_expert_math.count() / 1e6,
                static_cast<unsigned long long>(routed.cpu_experts),
                static_cast<unsigned long long>(routed.cpu_split_samples), routed.host_gate_up_ns / 1e6,
                routed.host_down_ns / 1e6, routed.host_pool_wait_ns / 1e6, routed.host_pool_wake_ns / 1e6,
                routed.host_pool_work_ns / 1e6, routed.source_snapshot.count() / 1e6,
                routed.source_pinning.count() / 1e6, routed.source_read.count() / 1e6,
                routed.transfer_plan.count() / 1e6, routed.operator_plan.count() / 1e6,
                routed.source_packing.count() / 1e6, routed.source_pin_copy.count() / 1e6,
                routed.source_pin_lock.count() / 1e6, routed.source_pin_prepare.count() / 1e6,
                routed.source_pin_publish.count() / 1e6, routed.source_pin_retire.count() / 1e6,
                static_cast<unsigned long long>(routed.source_pin_bytes),
                static_cast<unsigned long long>(routed.source_pin_images),
                static_cast<unsigned long long>(routed.source_pin_batches),
                static_cast<unsigned long long>(routed.source_pin_donor_probes),
                static_cast<unsigned long long>(routed.source_pin_donor_capacity),
                static_cast<unsigned long long>(routed.source_pin_donor_busy),
                static_cast<unsigned long long>(routed.source_pin_donor_missing));
            std::fprintf(stderr,
                         "runtime_resident_payload role=%s rows=%d replay=%llu "
                         "experts=%llu route_slots=%llu gate_up_bytes=%llu down_bytes=%llu\n",
                         profile_role_.c_str(), profile_rows_, static_cast<unsigned long long>(replays_),
                         static_cast<unsigned long long>(routed.resident_kernel_experts),
                         static_cast<unsigned long long>(routed.resident_kernel_route_slots),
                         static_cast<unsigned long long>(routed.resident_gate_up_bytes),
                         static_cast<unsigned long long>(routed.resident_down_bytes));
            if (routed.collect_host_copy_details) {
                const auto report_copies = [&](const char* phase, const memory::HostCopyProfile& copy) {
                    if (!copy.calls)
                        return;
                    std::fprintf(
                        stderr,
                        "runtime_host_copy role=%s rows=%d replay=%llu phase=%s "
                        "calls=%llu serial=%llu parallel=%llu busy_fallback=%llu bytes=%llu ranges=%llu "
                        "wall_ms=%.6f range_wall_ms=%.6f max_range_ms=%.6f max_range_bytes=%llu "
                        "max_range_cpu_ms=%.6f max_range_cycles=%llu max_range_cpu_valid=%d max_range_cycles_valid=%d "
                        "max_range_process_page_faults=%llu max_range_faults_valid=%d "
                        "thread_cpu_ms=%.6f thread_cycles=%llu cpu_time_samples=%llu cpu_cycle_samples=%llu "
                        "process_page_faults=%llu process_fault_samples=%llu "
                        "source_probe_ms=%.6f source_probe_calls=%llu source_pages_resident=%llu "
                        "source_pages_nonresident=%llu source_pages_unknown=%llu "
                        "destination_probe_ms=%.6f destination_probe_calls=%llu destination_pages_resident=%llu "
                        "destination_pages_nonresident=%llu destination_pages_unknown=%llu "
                        "destination_pages_writable=%llu "
                        "destination_pages_copy_on_write=%llu destination_pages_shared=%llu "
                        "pool_wait_ms=%.6f pool_wake_max_ms=%.6f participants=%d failed=%d\n",
                        profile_role_.c_str(), profile_rows_, static_cast<unsigned long long>(replays_), phase,
                        static_cast<unsigned long long>(copy.calls), static_cast<unsigned long long>(copy.serial_calls),
                        static_cast<unsigned long long>(copy.parallel_calls),
                        static_cast<unsigned long long>(copy.busy_fallback_calls),
                        static_cast<unsigned long long>(copy.bytes), static_cast<unsigned long long>(copy.ranges),
                        copy.wall_ns / 1e6, copy.range_wall_ns / 1e6, copy.max_range_wall_ns / 1e6,
                        static_cast<unsigned long long>(copy.max_range_bytes), copy.max_range_cpu_ns / 1e6,
                        static_cast<unsigned long long>(copy.max_range_cycles), int(copy.max_range_cpu_valid),
                        int(copy.max_range_cycles_valid),
                        static_cast<unsigned long long>(copy.max_range_process_page_faults),
                        int(copy.max_range_faults_valid), copy.thread_cpu_ns / 1e6,
                        static_cast<unsigned long long>(copy.thread_cycles),
                        static_cast<unsigned long long>(copy.cpu_time_samples),
                        static_cast<unsigned long long>(copy.cpu_cycle_samples),
                        static_cast<unsigned long long>(copy.process_page_faults),
                        static_cast<unsigned long long>(copy.process_fault_samples), copy.source_probe_ns / 1e6,
                        static_cast<unsigned long long>(copy.source_probe_calls),
                        static_cast<unsigned long long>(copy.source_pages_resident),
                        static_cast<unsigned long long>(copy.source_pages_nonresident),
                        static_cast<unsigned long long>(copy.source_pages_unknown), copy.destination_probe_ns / 1e6,
                        static_cast<unsigned long long>(copy.destination_probe_calls),
                        static_cast<unsigned long long>(copy.destination_pages_resident),
                        static_cast<unsigned long long>(copy.destination_pages_nonresident),
                        static_cast<unsigned long long>(copy.destination_pages_unknown),
                        static_cast<unsigned long long>(copy.destination_pages_writable),
                        static_cast<unsigned long long>(copy.destination_pages_copy_on_write),
                        static_cast<unsigned long long>(copy.destination_pages_shared),
                        copy.parallel.caller_wait_ns / 1e6, copy.parallel.worker_wake_max_ns / 1e6,
                        copy.parallel.participants, int(copy.failed));
                };
                report_copies("pin", routed.pin_copies);
                report_copies("packing", routed.packing_copies);
            }
            const auto& retired = routed.source_pin_release;
            if (retired.pool_release_calls ||
                retired.release[static_cast<std::size_t>(memory::HostReleaseReason::unpooled)].calls) {
                std::fprintf(stderr,
                             "runtime_pin_retire_storage role=%s rows=%d replay=%llu "
                             "pool_return_calls=%zu pool_return_bytes=%zu retained_peak_bytes=%zu idle_peak_bytes=%zu "
                             "pending_peak_bytes=%zu pending_slots_peak=%zu sync_at_full_queue=%zu "
                             "byte_full_calls=%zu byte_full_bytes=%zu byte_full_ms=%.6f "
                             "queue_full_calls=%zu queue_full_bytes=%zu queue_full_ms=%.6f "
                             "no_worker_calls=%zu no_worker_bytes=%zu no_worker_ms=%.6f "
                             "no_idle_calls=%zu no_idle_bytes=%zu no_idle_ms=%.6f "
                             "closed_calls=%zu closed_bytes=%zu closed_ms=%.6f "
                             "oversize_calls=%zu oversize_bytes=%zu oversize_ms=%.6f "
                             "unpooled_calls=%zu unpooled_bytes=%zu unpooled_ms=%.6f\n",
                             profile_role_.c_str(), profile_rows_, static_cast<unsigned long long>(replays_),
                             retired.pool_release_calls, retired.pool_release_bytes, retired.pool_retained_peak,
                             retired.pool_idle_peak, retired.pool_pending_peak, retired.pool_pending_slots_peak,
                             retired.pool_sync_at_full_queue,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::byte_full)].calls,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::byte_full)].bytes,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::byte_full)].ms,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::queue_full)].calls,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::queue_full)].bytes,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::queue_full)].ms,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::no_worker)].calls,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::no_worker)].bytes,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::no_worker)].ms,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::no_idle)].calls,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::no_idle)].bytes,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::no_idle)].ms,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::closed)].calls,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::closed)].bytes,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::closed)].ms,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::oversize)].calls,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::oversize)].bytes,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::oversize)].ms,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::unpooled)].calls,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::unpooled)].bytes,
                             retired.release[static_cast<std::size_t>(memory::HostReleaseReason::unpooled)].ms);
            }
        }
        checkpoint("complete");
    } catch (...) {
        report_window_error("replay", phase);
        failed_ = true;
        retire(false, std::current_exception(), std::move(retained));
        throw;
    }
}
} // namespace tyloi::cuda
