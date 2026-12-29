#include "env.h"
#include "graph.h"
#include "context.h"
#include "device.h"
#include <cuda.h>

#include <algorithm>
#include <cstdlib>
#include <exception>
#include <iostream>
#include <unordered_set>
#include <utility>
#include <vector>

namespace tyloi::cuda {

Graph::Graph() = default;

GraphWarmupScope::GraphWarmupScope(std::shared_ptr<Context> context, cudaStream_t stream)
    : context_(std::move(context)), stream_(stream) {
    context_->begin_graph_warmup(stream_);
}

GraphWarmupScope::~GraphWarmupScope() { context_->end_graph_warmup(stream_); }

Graph::~Graph() noexcept {
    const auto original = std::current_exception();
    try {
        reset();
    } catch (...) {
        defer_retirement(original ? original : std::current_exception(),
                         original ? std::current_exception() : std::exception_ptr{});
    }
}

Graph::Graph(Graph&& other) noexcept
    : device_(other.device_), stream_(std::move(other.stream_)), context_(std::move(other.context_)),
      retirement_(std::move(other.retirement_)), participants_(std::move(other.participants_)),
      graph_(std::exchange(other.graph_, nullptr)), executable_(std::exchange(other.executable_, nullptr)),
      capture_active_(std::exchange(other.capture_active_, false)), capture_id_(std::exchange(other.capture_id_, 0)),
      shared_pool_(std::exchange(other.shared_pool_, false)) {}

Graph& Graph::operator=(Graph&& other) noexcept {
    if (this != &other) {
        const auto original = std::current_exception();
        try {
            reset();
        } catch (...) {
            defer_retirement(original ? original : std::current_exception(),
                             original ? std::current_exception() : std::exception_ptr{});
        }
        device_ = other.device_;
        stream_ = std::move(other.stream_);
        context_ = std::move(other.context_);
        retirement_ = std::move(other.retirement_);
        participants_ = std::move(other.participants_);
        graph_ = std::exchange(other.graph_, nullptr);
        executable_ = std::exchange(other.executable_, nullptr);
        capture_active_ = std::exchange(other.capture_active_, false);
        capture_id_ = std::exchange(other.capture_id_, 0);
        shared_pool_ = std::exchange(other.shared_pool_, false);
    }
    return *this;
}

void Graph::prepare_memory() { prepare_memory({}); }

void Graph::prepare_memory(const std::vector<StreamHandle>& participant_streams) {
    reset();
    stream_ = current_stream();
    device_ = stream_.device_index();
    context_ = default_context(device_);
    retirement_ = std::make_unique<FailedGraphRetirement>();
    retirement_->devices.push_back(device_);
    try {
        prepare_participants(participant_streams);
    } catch (...) {
        const auto failure = std::current_exception();
        try {
            reset();
        } catch (...) {
            defer_retirement(failure, std::current_exception());
        }
        std::rethrow_exception(failure);
    }
}

void Graph::prepare_participants(const std::vector<StreamHandle>& streams) {
    participants_.reserve(streams.size() + 1);
    retirement_->participants.reserve(streams.size() + 1);
    retirement_->events.reserve(streams.size() + 1);
    const auto add = [&](const StreamHandle& candidate, bool origin) {
        if (!candidate)
            return;
        if (std::any_of(participants_.begin(), participants_.end(), [&](const Participant& existing) {
                return existing.stream.device_index() == candidate.device_index() &&
                       existing.stream.stream() == candidate.stream();
            }))
            return;
        Participant participant{candidate, default_context(candidate.device_index())};
        auto retained = candidate;
        const auto& lifetime = candidate.lifetime();
        // A Context owns its primary Stream. Its retirement record cannot
        // retain that same Context through an aliasing StreamHandle.
        if (lifetime && !lifetime.owner_before(context_) && !context_.owner_before(lifetime))
            retained = StreamHandle(candidate.device_index(), candidate.stream());
        retirement_->participants.emplace_back(
            std::move(retained), participant.context == context_ ? std::shared_ptr<Context>{} : participant.context);
        if (std::find(retirement_->devices.begin(), retirement_->devices.end(), candidate.device_index()) ==
            retirement_->devices.end())
            retirement_->devices.push_back(candidate.device_index());
        if (!shared_pool_ && !participant.context->supports_async_allocations())
            throw Error("CUDA graph participant does not support async allocations");
        if (!origin) {
            DeviceGuard guard(candidate.device_index());
            // Cleanup after resource exhaustion cannot allocate a new event.
            participant.abort_event.emplace();
        }
        if (!shared_pool_)
            participant.context->begin_graph_pool(candidate.stream());
        participants_.push_back(std::move(participant));
        if (!shared_pool_) {
            auto& stored = participants_.back();
            stored.context->begin_graph_warmup(candidate.stream());
            stored.mark = Participant::Mark::warmup;
        }
    };
    add(stream_, true);
    for (const auto& participant : streams)
        add(participant, false);
}

void Graph::release_participant_marks() noexcept {
    for (auto& participant : participants_) {
        if (participant.mark == Participant::Mark::capture)
            participant.context->end_graph_capture(participant.stream.stream());
        if (participant.mark == Participant::Mark::warmup)
            participant.context->end_graph_warmup(participant.stream.stream());
        participant.mark = Participant::Mark::none;
    }
}

void Graph::capture_begin() {
    if (!stream_) {
        prepare_memory();
    }
    const auto active = current_stream();
    if (active.device_index() != device_ || active.stream() != stream_.stream()) {
        throw Error("CUDA graph capture stream differs from its prepared memory stream");
    }
    begin_capture(cudaStreamCaptureModeThreadLocal);
}

void Graph::capture_begin_shared(const std::vector<StreamHandle>& participants) {
    if (stream_ || graph_ || executable_)
        throw Error("graph already owns a capture");
    stream_ = current_stream();
    device_ = stream_.device_index();
    context_ = default_context(device_);
    retirement_ = std::make_unique<FailedGraphRetirement>();
    retirement_->devices.push_back(device_);
    shared_pool_ = true;
    try {
        prepare_participants(participants);
        begin_capture(cudaStreamCaptureModeThreadLocal);
    } catch (...) {
        // Beginning a shared capture does not acquire any pool leases. No
        // work belongs to this graph until CUDA has accepted its origin.
        participants_.clear();
        stream_ = {};
        shared_pool_ = false;
        throw;
    }
}

void Graph::begin_capture(cudaStreamCaptureMode mode) {
    if (capture_active_)
        throw Error("graph already owns a capture");
    DeviceGuard guard(device_);
    try {
        for (auto& participant : participants_) {
            participant.context->begin_graph_capture(participant.stream.stream());
            participant.mark = Participant::Mark::capture;
        }
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamBeginCapture(stream_.stream(), mode));
        capture_active_ = true;
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamGetCaptureInfo(stream_.stream(), &status, &capture_id_));
    } catch (...) {
        release_participant_marks();
        throw;
    }
}

std::size_t Graph::nodes() const {
    if (!graph_)
        return 0;
    DeviceGuard guard(device_);
    std::size_t count = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphGetNodes(graph_, nullptr, &count));
    return count;
}

cudaEvent_t Graph::record_completion_event() {
    if (!capture_active_ || !retirement_)
        throw Error("completion event requires an active graph capture");
    DeviceGuard guard(device_);
    // Failure retirement appends participant events without allocating.
    retirement_->events.reserve(retirement_->events.size() + participants_.size() + 1);
    auto& event = retirement_->events.emplace_back();
    TYLOINFER_NATIVE_CUDA_CHECK(cudaEventRecordWithFlags(event.get(), stream_.stream(), cudaEventRecordExternal));
    return event.get();
}

void Graph::capture_end() {
    if (!capture_active_) {
        throw Error("CUDA graph capture_end called without capture_begin");
    }
    DeviceGuard guard(device_);
    const auto capture_status = cudaStreamEndCapture(stream_.stream(), &graph_);
    if (capture_status == cudaSuccess || capture_status == cudaErrorStreamCaptureInvalidated) {
        capture_active_ = false;
        capture_id_ = 0;
    } else {
        cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
        unsigned long long id = 0;
        if (cudaStreamGetCaptureInfo(stream_.stream(), &status, &id) == cudaSuccess &&
            status == cudaStreamCaptureStatusNone) {
            capture_active_ = false;
            capture_id_ = 0;
        }
    }
    release_participant_marks();
    TYLOINFER_NATIVE_CUDA_CHECK(capture_status);
    if (const char* dot_path = tyloi::cuda::env_lookup("TYLOINFER_NATIVE_CUDA_GRAPH_DOT");
        dot_path != nullptr && dot_path[0] != '\0') {
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphDebugDotPrint(graph_, dot_path, cudaGraphDebugDotFlagsVerbose));
    }
    if (const char* trace = tyloi::cuda::env_lookup("TYLOINFER_TRACE_NATIVE_CUDA_GRAPH");
        trace != nullptr && std::atoi(trace) != 0) {
        std::size_t count = 0;
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphGetNodes(graph_, nullptr, &count));
        std::vector<cudaGraphNode_t> nodes(count);
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphGetNodes(graph_, nodes.data(), &count));
        std::unordered_set<void*> allocations;
        std::unordered_set<void*> frees;
        std::unordered_set<void*> reported_kernels;
        const char* resources = tyloi::cuda::env_lookup("TYLOINFER_TRACE_NATIVE_CUDA_KERNEL_RESOURCES");
        std::size_t kernels = 0;
        std::size_t copies = 0;
        std::size_t memops = 0;
        for (auto node : nodes) {
            // The Runtime API cannot classify a driver BatchMemOp node in
            // older toolkits, even though capture/instantiate/replay support
            // it. Query through the API that defines that node type.
            CUgraphNodeType type = CU_GRAPH_NODE_TYPE_EMPTY;
            const auto queried = cuGraphNodeGetType(reinterpret_cast<CUgraphNode>(node), &type);
            if (queried != CUDA_SUCCESS) {
                const char* error = nullptr;
                cuGetErrorString(queried, &error);
                throw Error(std::string("CUDA graph node type: ") + (error ? error : "driver error"));
            }
            if (type == CU_GRAPH_NODE_TYPE_KERNEL) {
                ++kernels;
                if (resources && std::atoi(resources) != 0) {
                    cudaKernelNodeParams params{};
                    TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphKernelNodeGetParams(node, &params));
                    if (reported_kernels.insert(params.func).second) {
                        cudaFuncAttributes attributes{};
                        TYLOINFER_NATIVE_CUDA_CHECK(cudaFuncGetAttributes(&attributes, params.func));
                        std::cerr << "native_cuda_kernel function=" << params.func << " grid=" << params.gridDim.x
                                  << ',' << params.gridDim.y << ',' << params.gridDim.z
                                  << " block=" << params.blockDim.x << ',' << params.blockDim.y << ','
                                  << params.blockDim.z << " registers=" << attributes.numRegs
                                  << " local_bytes=" << attributes.localSizeBytes
                                  << " static_shared_bytes=" << attributes.sharedSizeBytes
                                  << " dynamic_shared_bytes=" << params.sharedMemBytes << '\n';
                    }
                }
            } else if (type == CU_GRAPH_NODE_TYPE_MEMCPY) {
                ++copies;
            } else if (type == CU_GRAPH_NODE_TYPE_BATCH_MEM_OP) {
                ++memops;
            } else if (type == CU_GRAPH_NODE_TYPE_MEM_ALLOC) {
                cudaMemAllocNodeParams params{};
                TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphMemAllocNodeGetParams(node, &params));
                allocations.insert(reinterpret_cast<void*>(params.dptr));
            } else if (type == CU_GRAPH_NODE_TYPE_MEM_FREE) {
                void* pointer = nullptr;
                TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphMemFreeNodeGetParams(node, &pointer));
                frees.insert(pointer);
            }
        }
        std::size_t allocation_only = 0;
        std::size_t free_only = 0;
        for (auto pointer : allocations) {
            allocation_only += frees.contains(pointer) ? 0 : 1;
        }
        for (auto pointer : frees) {
            free_only += allocations.contains(pointer) ? 0 : 1;
        }
        std::cerr << "native_cuda_graph nodes=" << count << " kernels=" << kernels << " copies=" << copies
                  << " memops=" << memops << " allocations=" << allocations.size() << " frees=" << frees.size()
                  << " allocation_only=" << allocation_only << " free_only=" << free_only << '\n';
    }
    const bool trace_submission = tyloi::cuda::env_flag("TYLOINFER_TRACE_MOE_SERVE", false);
    if (trace_submission)
        std::cerr << "native_cuda_graph instantiate=begin\n";
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphInstantiate(&executable_, graph_, 0));
    if (trace_submission)
        std::cerr << "native_cuda_graph instantiate=end\n";
    // A first replay may block in the driver while it uploads a large graph.
    // Prepare it before replay can wait for CPU-produced mapped flags.
    if (const char* upload = tyloi::cuda::env_lookup("TYLOINFER_NATIVE_CUDA_GRAPH_UPLOAD");
        upload == nullptr || std::atoi(upload) != 0) {
        if (trace_submission)
            std::cerr << "native_cuda_graph upload=begin\n";
        TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphUpload(executable_, stream_.stream()));
        if (trace_submission)
            std::cerr << "native_cuda_graph upload_sync=begin\n";
        TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream_.stream()));
        if (trace_submission)
            std::cerr << "native_cuda_graph upload_sync=end\n";
        default_context(stream_.device_index())->check_memory_limit();
    }
}

void Graph::replay() {
    if (executable_ == nullptr || !stream_) {
        throw Error("CUDA graph replay called before capture");
    }
    context_->check_failure();
    for (const auto& participant : participants_)
        participant.context->check_failure();
    DeviceGuard guard(device_);
    TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphLaunch(executable_, stream_.stream()));
}

void Graph::abort_capture() {
    if (!capture_active_)
        return;
    DeviceGuard guard(device_);
    cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
    unsigned long long capture_id = 0;
    TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamGetCaptureInfo(stream_.stream(), &status, &capture_id));
    if (status != cudaStreamCaptureStatusNone && (!capture_id_ || capture_id != capture_id_))
        throw Error("cannot abort a CUDA capture owned by another graph");
    if (status == cudaStreamCaptureStatusActive) {
        // Operator scopes may already have unwound, and their last tensor
        // consumers may have added dependencies after a normal branch join.
        // Only this capture's participants can be joined into its origin.
        for (auto& participant : participants_) {
            if (!participant.abort_event)
                continue;
            cudaStreamCaptureStatus participant_status = cudaStreamCaptureStatusNone;
            unsigned long long participant_id = 0;
            {
                DeviceGuard selected(participant.stream.device_index());
                TYLOINFER_NATIVE_CUDA_CHECK(
                    cudaStreamGetCaptureInfo(participant.stream.stream(), &participant_status, &participant_id));
                if (participant_status != cudaStreamCaptureStatusActive || participant_id != capture_id)
                    continue;
                participant.abort_event->record(participant.stream.stream());
            }
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamWaitEvent(stream_.stream(), participant.abort_event->get(), 0));
        }
    }
    if (status != cudaStreamCaptureStatusNone) {
        cudaGraph_t abandoned = nullptr;
        const auto result = cudaStreamEndCapture(stream_.stream(), &abandoned);
        if (abandoned)
            graph_ = abandoned;
        if (result != cudaErrorStreamCaptureInvalidated)
            TYLOINFER_NATIVE_CUDA_CHECK(result);
    }
    capture_active_ = false;
    capture_id_ = 0;
    release_participant_marks();
}

void Graph::defer_retirement(std::exception_ptr failure, std::exception_ptr cleanup) noexcept {
    if (context_)
        context_->remember_failure(failure, cleanup);
    for (auto& participant : participants_)
        participant.context->remember_failure(failure, cleanup);
    if (retirement_) {
        for (auto& participant : participants_)
            if (participant.abort_event)
                retirement_->events.push_back(std::move(*participant.abort_event));
        retirement_->graph = std::exchange(graph_, nullptr);
        retirement_->executable = std::exchange(executable_, nullptr);
        retirement_->capturing = std::exchange(capture_active_, false);
        retirement_->capture_id = std::exchange(capture_id_, 0);
        retirement_->capture_stream = stream_.stream();
        if (context_)
            context_->retain_failed_graph(std::move(retirement_), failure);
    }
    release_participant_marks();
    if (!shared_pool_)
        for (const auto& participant : participants_)
            participant.context->end_graph_pool(participant.stream.stream());
    participants_.clear();
    stream_ = {};
    context_.reset();
    shared_pool_ = false;
}

void Graph::reset() {
    if (context_) {
        try {
            context_->check_failure();
        } catch (...) {
            defer_retirement(std::current_exception());
            return;
        }
    }
    abort_capture();
    std::exception_ptr failure;
    const auto wait = [&](const StreamHandle& stream) {
        try {
            DeviceGuard guard(stream.device_index());
            cudaStreamCaptureStatus status = cudaStreamCaptureStatusNone;
            TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamIsCapturing(stream.stream(), &status));
            // The capture owned here has ended. Synchronization on a stream
            // in another capture can invalidate that independent graph.
            if (status == cudaStreamCaptureStatusNone)
                TYLOINFER_NATIVE_CUDA_CHECK(cudaStreamSynchronize(stream.stream()));
        } catch (...) {
            if (!failure)
                failure = std::current_exception();
        }
    };
    // A shared recorder only borrows the participants' pools. If recording
    // was abandoned before instantiation, it submitted no executable work
    // to retire. Its caller owns the eager warmup and its stream ordering.
    // Direct pools still need their warmup fenced, and an executable may
    // have been uploaded or replayed.
    if (!shared_pool_ || executable_)
        for (const auto& participant : participants_)
            wait(participant.stream);
    if (failure)
        std::rethrow_exception(failure);
    if (executable_ || graph_) {
        DeviceGuard guard(device_);
        if (executable_) {
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphExecDestroy(executable_));
            executable_ = nullptr;
        }
        if (graph_) {
            TYLOINFER_NATIVE_CUDA_CHECK(cudaGraphDestroy(graph_));
            graph_ = nullptr;
        }
    }
    release_participant_marks();
    if (!shared_pool_) {
        for (const auto& participant : participants_)
            participant.context->end_graph_pool(participant.stream.stream());
    }
    participants_.clear();
    stream_ = {};
    context_.reset();
    retirement_.reset();
    shared_pool_ = false;
}

} // namespace tyloi::cuda
