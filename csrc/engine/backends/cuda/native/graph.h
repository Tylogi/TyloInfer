#pragma once

#include "stream.h"

#include <cstddef>
#include <exception>
#include <memory>
#include <optional>
#include <vector>

namespace tyloi::cuda {

class Context;
struct FailedGraphRetirement;

class Graph final {
public:
    Graph();
    ~Graph() noexcept;

    Graph(Graph&& other) noexcept;
    Graph& operator=(Graph&& other) noexcept;
    Graph(const Graph&) = delete;
    Graph& operator=(const Graph&) = delete;

    void prepare_memory();
    void prepare_memory(
        const std::vector<StreamHandle>& participant_streams);
    void capture_begin();
    // Record in a pool already owned by a decoder or expert-cache lifetime.
    void capture_begin_shared(const std::vector<StreamHandle>& participants = {});
    void capture_end();
    // Owned through normal destruction and deferred failed-graph retirement.
    cudaEvent_t record_completion_event();
    void replay();
    void abort_capture();
    void reset();
    bool valid() const noexcept { return executable_ != nullptr; }
    cudaGraphExec_t native_executable() const noexcept { return executable_; }
    std::size_t nodes() const;

private:
    struct Participant {
        enum class Mark { none, warmup, capture };
        StreamHandle stream;
        std::shared_ptr<Context> context;
        std::optional<Event> abort_event;
        Mark mark = Mark::none;
    };
    void prepare_participants(const std::vector<StreamHandle>& streams);
    void begin_capture(cudaStreamCaptureMode mode);
    void release_participant_marks() noexcept;
    void defer_retirement(std::exception_ptr failure, std::exception_ptr cleanup = {}) noexcept;

    int device_ = 0;
    StreamHandle stream_;
    std::shared_ptr<Context> context_;
    std::unique_ptr<FailedGraphRetirement> retirement_;
    std::vector<Participant> participants_;
    cudaGraph_t graph_ = nullptr;
    cudaGraphExec_t executable_ = nullptr;
    bool capture_active_ = false;
    unsigned long long capture_id_ = 0;
    bool shared_pool_ = false;
};

class GraphWarmupScope {
public:
    GraphWarmupScope(std::shared_ptr<Context> context, cudaStream_t stream);
    ~GraphWarmupScope();
    GraphWarmupScope(const GraphWarmupScope&) = delete;

private:
    std::shared_ptr<Context> context_;
    cudaStream_t stream_;
};

}  // namespace tyloi::cuda
